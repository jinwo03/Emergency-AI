import pytest

import algorithm
from algorithm import acceptance, ranking
from algorithm.acceptance import Prediction
from contracts.schemas import RecommendationMode

LAT, LON = 37.4979, 127.0276          # 가까운 순: 강남세브란스(A1100015, 과밀) → 삼성서울(A1100010) → 강동경희대(A1100043)


def fake_predictions(monkeypatch, p_full: dict[str, float], confident: bool | None = None):
    def predict(eta_min, now=None):
        return {h: Prediction(accept_prob=1 - p, p_full=p, contributions={"hvec": -(p - 0.5), "occupancy": 0.3},
                              confident=confident)
                for h, p in p_full.items() if h in eta_min}
    monkeypatch.setattr(acceptance, "predict_accept_prob", predict)


def test_cost_trades_eta_against_acceptance():
    assert ranking.cost(10, 1.0) == 10
    assert ranking.cost(5, 0.5) == 5 + ranking.PENALTY_MIN * 0.5


def test_no_model_falls_back():
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    assert result.mode == RecommendationMode.fallback
    assert all(h.accept_prob is None for h in result.hospitals)
    assert result.warning.startswith("AI 예측 모델 준비 중")


def test_ai_mode_ranks_by_cost(monkeypatch):
    # 경증(KTAS 4): 가장 가까운 A1100015 는 도착 시 만실일 확률이 높아 뒤로 간다
    fake_predictions(monkeypatch, {"A1100015": 0.9, "A1100010": 0.05, "A1100043": 0.1})
    result = algorithm.rank_hospitals(LAT, LON, 4, ["외과"], [], 3)
    assert result.mode == RecommendationMode.ai
    assert result.warning is None
    assert [h.hpid for h in result.hospitals][0] == "A1100010"
    assert result.hospitals[-1].hpid == "A1100015"
    first = result.hospitals[0]
    assert first.accept_prob == pytest.approx(0.95)
    assert "가능성을 높인 요인" in first.reason and "수용 가능성 높음" in first.reason


def test_difficult_message_halves_acceptance(monkeypatch):
    from tests.test_safety_filter import add_message
    add_message("A1100010", "외과 수술 어려우니 연락 바랍니다", dept="외과")
    fake_predictions(monkeypatch, {"A1100015": 0.0, "A1100010": 0.0, "A1100043": 0.0})
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    by_id = {h.hpid: h for h in result.hospitals}
    assert by_id["A1100010"].accept_prob == pytest.approx(0.5)
    assert by_id["A1100043"].accept_prob == pytest.approx(ranking.DISPLAY_MAX_PROB)   # 1.0 은 99% 로 보여줌


def test_safety_filter_beats_high_probability(monkeypatch):
    from tests.test_safety_filter import add_message
    add_message("A1100010", "심근경색 시술 불가", "중증", "Y0010", "심근경색", "순환기내과")
    fake_predictions(monkeypatch, {"A1100015": 0.5, "A1100010": 0.0, "A1100043": 0.5})
    result = algorithm.rank_hospitals(LAT, LON, 2, ["순환기내과"], ["Y0010"], 3, patient_conditions=["성인", "중증"])
    assert result.mode == RecommendationMode.ai
    assert "A1100010" not in [h.hpid for h in result.hospitals]
    assert "1곳은 목록에서 뺐습니다" in result.warning


def test_too_few_predictions_falls_back(monkeypatch):
    fake_predictions(monkeypatch, {"A1100010": 0.1})          # 3곳 중 1곳만 예측
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    assert result.mode == RecommendationMode.fallback


def test_unpredicted_hospital_uses_current_beds_but_hides_probability(monkeypatch):
    fake_predictions(monkeypatch, {"A1100010": 0.1, "A1100043": 0.1})   # A1100015(과밀) 예측 없음
    result = algorithm.rank_hospitals(LAT, LON, 4, ["외과"], [], 3)
    assert result.mode == RecommendationMode.ai
    crowded = next(h for h in result.hospitals if h.hpid == "A1100015")
    assert crowded.accept_prob is None and crowded.rank == 3     # 경증: 만실 모름 0.5 + 병상 여유 없음 → 맨 뒤


def test_factors_only_when_full_risk_is_real(monkeypatch):
    fake_predictions(monkeypatch, {"A1100015": 0.01, "A1100010": 0.3, "A1100043": 0.01})
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    by_id = {h.hpid: h for h in result.hospitals}
    assert "요인" not in by_id["A1100043"].reason
    assert "요인" in by_id["A1100010"].reason


def test_low_confidence_warns_but_keeps_ai_order(monkeypatch):
    fake_predictions(monkeypatch, {"A1100015": 0.9, "A1100010": 0.3, "A1100043": 0.4}, confident=False)
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    assert result.mode == RecommendationMode.ai
    assert result.hospitals[0].hpid == "A1100010" and result.hospitals[0].accept_prob is not None
    assert result.warning == ranking.LOW_CONFIDENCE_NOTE


def test_confident_top_has_no_warning(monkeypatch):
    fake_predictions(monkeypatch, {"A1100015": 0.9, "A1100010": 0.01, "A1100043": 0.4}, confident=True)
    assert algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3).warning is None


def test_unpredicted_top_warns(monkeypatch):
    # 과밀이 아닌 병원(A1100010)이 예측 없이 1순위가 되면 경고
    fake_predictions(monkeypatch, {"A1100015": 0.9, "A1100043": 0.9}, confident=True)
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    assert result.mode == RecommendationMode.ai and result.hospitals[0].hpid == "A1100010"
    assert result.warning == ranking.LOW_CONFIDENCE_NOTE


def _recommend(hpid, n, ktas=3):
    from egen import store
    with store.connect() as conn:
        for i in range(n):      # 서로 다른 위치 칸에서 온 추천
            store.log_recommendation(conn, store.iso(store.now_kst()), hpid, ktas, f"area{i}")


def test_crowd_load():
    assert ranking.crowd_load(0, 5) == 0
    assert ranking.crowd_load(2, 4) == 0.5
    assert ranking.crowd_load(3, -2) == 1.0 and ranking.crowd_load(3, None) == 1.0


def test_top_recommendation_is_recorded(monkeypatch):
    from egen import store
    fake_predictions(monkeypatch, {"A1100015": 0.9, "A1100010": 0.05, "A1100043": 0.1})
    algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)       # 같은 위치 반복 요청은 한 번으로 셈
    with store.connect() as conn:
        assert store.recent_recommendations(conn, "2000", ["A1100010", "A1100043"]) == {"A1100010": 1}


def test_crowding_moves_mild_patients_to_close_alternative(monkeypatch):
    # 경증 비용: A1100010 = 10분 + 60×0.3 + 여유 0 = 28, A1100043 = 25분 + 0 + 여유(병상 2) 6 = 31 (차이 3분 < CROWD_MAX_MIN)
    fake_predictions(monkeypatch, {"A1100015": 0.9, "A1100010": 0.3, "A1100043": 0.0})
    assert algorithm.rank_hospitals(LAT, LON, 4, ["외과"], [], 3).hospitals[0].hpid == "A1100010"
    _recommend("A1100010", 5)                                     # 부하 5/5 = 1 → +5분 → 33
    assert algorithm.rank_hospitals(LAT, LON, 4, ["외과"], [], 3).hospitals[0].hpid == "A1100043"
    assert algorithm.rank_hospitals(LAT, LON, 2, ["외과"], [], 3).hospitals[0].hpid == "A1100010"   # KTAS 2 는 그대로


def test_crowding_does_not_override_large_gap(monkeypatch):
    # 비용 차이 15분: 몰려 있어도 바뀌지 않는다
    fake_predictions(monkeypatch, {"A1100015": 0.9, "A1100010": 0.0, "A1100043": 0.0})
    _recommend("A1100010", 5)
    assert algorithm.rank_hospitals(LAT, LON, 4, ["외과"], [], 3).hospitals[0].hpid == "A1100010"


def test_unpredicted_hospital_is_treated_as_unknown(monkeypatch):
    # 병상 정보가 오래돼 예측이 없는 병원은 병상값과 상관없이 만실 확률 0.5 로 본다:
    # 확률 높은 병원들보다 뒤, 만실이 거의 확실한 병원보다는 앞
    fake_predictions(monkeypatch, {"A1100015": 0.95, "A1100043": 0.0})
    result = algorithm.rank_hospitals(LAT, LON, 4, ["외과"], [], 3)
    assert [h.hpid for h in result.hospitals] == ["A1100043", "A1100010", "A1100015"]
    assert result.hospitals[1].accept_prob is None


def test_severity_cost_urgent_weighs_beds_less_mild_wants_margin():
    # 급한 환자: 가깝고(5분) 만실 위험 0.5 인 병원이 멀고(20분) 여유 있는 병원보다 앞
    assert ranking.severity_cost(5, 0.5, 1.0, 2, 0) < ranking.severity_cost(20, 0.0, 1.0, 2, 10)
    # 경증: 같은 상황이면 여유 있는 먼 병원이 앞
    assert ranking.severity_cost(5, 0.5, 1.0, 4, 0) > ranking.severity_cost(20, 0.0, 1.0, 4, 10)
    # 급한 환자라도 진료가 안 되면(장비·메시지) 크게 밀린다
    assert ranking.severity_cost(5, 0.0, ranking.capability.MISSING_FACTOR, 2, 10) > ranking.severity_cost(40, 0.0, 1.0, 2, 10)
    # 경증 여유 벌점: 병상 5 이상 0, 0 이면 최대, 모르면 최대
    assert ranking.margin_min(5) == 0 and ranking.margin_min(0) == ranking.MARGIN_MAX_MIN
    assert ranking.margin_min(None) == ranking.MARGIN_MAX_MIN and ranking.margin_min(-3) == ranking.MARGIN_MAX_MIN


def test_urgent_patient_goes_to_close_hospital_despite_full_risk(monkeypatch):
    # KTAS 2: 가장 가까운(약 4분) A1100015 가 만실 위험 0.2 여도 1순위 (병상 벌점 20 × 0.2 = 4분 < 도착 차이 약 6분)
    fake_predictions(monkeypatch, {"A1100015": 0.2, "A1100010": 0.0, "A1100043": 0.0})
    assert algorithm.rank_hospitals(LAT, LON, 2, ["외과"], [], 3).hospitals[0].hpid == "A1100015"
    # 같은 병원이 경증(KTAS 5)에게는 뒤로 (60 × 0.2 = 12분 + 과밀이라 여유 벌점 10분)
    assert algorithm.rank_hospitals(LAT, LON, 5, ["외과"], [], 3).hospitals[0].hpid != "A1100015"


def test_missing_equipment_pushes_hospital_down_with_notice(monkeypatch):
    from egen import store
    now = store.now_kst()
    with store.connect() as conn:   # 가장 가까운 A1100015 의 혈관조영 불가
        store.save_bed_snapshots(conn, [{"hpid": "A1100015", "hvidate": (now).strftime("%Y%m%d%H%M%S"),
                                         "hvec": "3", "hvangioayn": "N1", "hvctayn": "Y"}], store.iso(now))
    fake_predictions(monkeypatch, {"A1100015": 0.0, "A1100010": 0.0, "A1100043": 0.0})
    result = algorithm.rank_hospitals(LAT, LON, 2, ["순환기내과"], ["Y0010"], 3, patient_conditions=["성인", "중증"])
    by_id = {h.hpid: h for h in result.hospitals}
    assert result.hospitals[0].hpid != "A1100015"
    assert by_id["A1100015"].notices[0] == "필요 장비 지금 사용 불가: 혈관조영"
    assert by_id["A1100015"].accept_prob == pytest.approx(0.1)
    # 장비가 필요 없는 환자에게는 영향 없음
    other = algorithm.rank_hospitals(LAT, LON, 2, ["외과"], [], 3)
    assert other.hospitals[0].hpid == "A1100015" and not other.hospitals[0].notices[:1] == ["필요 장비 지금 사용 불가: 혈관조영"]


def test_split_notices_puts_patient_relevant_first():
    from algorithm.ranking import split_notices
    notices = ["피부과 진료 불가", "[위장관 응급내시경(성인)] 내시경 불가"]
    shown, relevant = split_notices(notices, ("내시경 불가",), ["필요 장비 지금 사용 불가: CT", None])
    assert relevant == ["필요 장비 지금 사용 불가: CT", "[위장관 응급내시경(성인)] 내시경 불가"]
    assert shown == relevant + ["피부과 진료 불가"]
    assert split_notices(notices, (), [None, None]) == (notices, [])


def test_cost_parts_sum_to_severity_cost():
    from algorithm.ranking import cost_parts, severity_cost
    for ktas, beds in [(2, 3), (3, 0), (4, 2), (5, None)]:
        parts = cost_parts(12, 0.3, 0.5, ktas, beds)
        assert abs(sum(parts.values()) - severity_cost(12, 0.3, 0.5, ktas, beds)) < 1e-9
    assert cost_parts(12, 0.3, 0.5, 2, 3)["margin"] == 0.0


def test_accept_level_grades():
    from contracts.schemas import accept_level
    assert [accept_level(p) for p in (0.99, 0.8, 0.79, 0.45, 0.44, 0.0, None)] == \
        ["높음", "높음", "보통", "보통", "낮음", "낮음", None]
    assert accept_level(0.99 * 0.5) == "보통"            # 어려움 알림 + 자리 있음
    assert accept_level(0.99 * 0.1) == "낮음"            # 필요 장비 불가


# ---------- 질환 수용 가능 정보 (MKioskTy) ----------

def test_disease_factor():
    from algorithm import capability
    item = capability.DISEASE_ITEMS["Y0120"]                 # 중증화상 = 19번째 코드
    assert item == "MKioskTy19"
    assert capability.disease_factor(["Y0120"], {item: "Y"}, True) == (1.0, None)
    f, note = capability.disease_factor(["Y0120"], {item: "불가능"}, True)
    assert f == capability.MISSING_FACTOR and note == "질환 수용 지금 불가: 중증화상"
    f, note = capability.disease_factor(["Y0120"], {item: "정보미제공"}, True)
    assert f == capability.UNDECLARED_FACTOR and "정보 없음" in note
    assert capability.disease_factor(["Y0120"], None, True)[0] == capability.UNDECLARED_FACTOR   # 목록에 없는 병원
    assert capability.disease_factor(["Y0120"], None, False) == (1.0, None)                      # 수집 없음 → 모름
    assert capability.disease_factor([], {item: "불가능"}, True) == (1.0, None)                    # 코드 없는 환자


def test_disease_acceptance_saved_only_when_changed_and_needs_fresh_collection():
    from datetime import timedelta
    from egen import store
    now = store.now_kst()
    with store.connect() as conn:
        assert store.current_disease_acceptance(conn, store.iso(now)) is None      # 수집한 적 없음
        item = {"hpid": "A1100015", "dutyName": "x", "MKioskTy1": "Y"}
        assert store.save_disease_acceptance(conn, [item], store.iso(now)) == 1
        assert store.save_disease_acceptance(conn, [item], store.iso(now + timedelta(minutes=5))) == 0
        assert store.save_disease_acceptance(conn, [{**item, "MKioskTy1": "불가능"}],
                                             store.iso(now + timedelta(minutes=10))) == 1
        store.log_run(conn, store.iso(now), "acceptance", ok=True)
        assert store.current_disease_acceptance(conn, store.iso(now - timedelta(minutes=30))) == \
            {"A1100015": {"MKioskTy1": "불가능"}}
        assert store.current_disease_acceptance(conn, store.iso(now + timedelta(minutes=1))) is None   # 오래됨


def test_declared_capable_hospital_ranks_first_for_coded_patient(monkeypatch):
    from egen import store
    now = store.now_kst()
    fake_predictions(monkeypatch, {"A1100015": 0.0, "A1100010": 0.0, "A1100043": 0.0})
    with store.connect() as conn:   # 화상: 가장 먼 A1100043 만 Y, 가장 가까운 A1100015 는 정보미제공, A1100010 은 목록에 없음
        store.save_disease_acceptance(conn, [{"hpid": "A1100043", "MKioskTy19": "Y"},
                                             {"hpid": "A1100015", "MKioskTy19": "정보미제공"}], store.iso(now))
        store.log_run(conn, store.iso(now), "acceptance", ok=True)
    burn = algorithm.rank_hospitals(LAT, LON, 2, ["외과"], ["Y0120"], 3, patient_conditions=["성인", "외상"])
    by_id = {h.hpid: h for h in burn.hospitals}
    assert burn.hospitals[0].hpid == "A1100043" and not burn.hospitals[0].relevant_notices
    assert by_id["A1100015"].relevant_notices[0] == "질환 수용 가능 정보 없음: 중증화상"
    assert by_id["A1100010"].accept_prob == pytest.approx(capability_factor())
    # 질환 코드가 없는 환자는 영향 없음 → 가장 가까운 곳이 1위
    plain = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3, patient_conditions=["성인"])
    assert plain.hospitals[0].hpid == "A1100015"


def capability_factor():
    from algorithm import capability
    return capability.UNDECLARED_FACTOR


def test_fallback_still_pushes_down_hospital_that_cannot_treat():
    from egen import store
    now = store.now_kst()
    with store.connect() as conn:   # 예측 모델 없음(fallback). 화상: A1100043 만 Y
        store.save_disease_acceptance(conn, [{"hpid": "A1100043", "MKioskTy19": "Y"}], store.iso(now))
        store.log_run(conn, store.iso(now), "acceptance", ok=True)
    burn = algorithm.rank_hospitals(LAT, LON, 2, ["외과"], ["Y0120"], 3, patient_conditions=["성인", "외상"])
    plain = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3, patient_conditions=["성인"])
    assert burn.mode.value == "fallback"
    assert [h.hpid for h in burn.hospitals].index("A1100043") < [h.hpid for h in plain.hospitals].index("A1100043")
