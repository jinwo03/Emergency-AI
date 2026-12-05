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
    # 가장 가까운 A1100015 는 도착 시 만실일 확률이 높아 뒤로 간다
    fake_predictions(monkeypatch, {"A1100015": 0.9, "A1100010": 0.05, "A1100043": 0.1})
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    assert result.mode == RecommendationMode.ai
    assert result.warning is None
    assert [h.hpid for h in result.hospitals][0] == "A1100010"
    assert result.hospitals[-1].hpid == "A1100015"
    first = result.hospitals[0]
    assert first.accept_prob == pytest.approx(0.95)
    assert "확률을 높인 요인" in first.reason and "수용 확률 95%" in first.reason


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
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    assert result.mode == RecommendationMode.ai
    crowded = next(h for h in result.hospitals if h.hpid == "A1100015")
    assert crowded.accept_prob is None and crowded.rank == 3     # 과밀이라 만실 추정 1.0 → 맨 뒤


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
    # 비용: A1100010 = 10분 + 60×0.2 = 22, A1100043 = 25분 + 0 = 25 (차이 3분 < CROWD_MAX_MIN)
    fake_predictions(monkeypatch, {"A1100015": 0.9, "A1100010": 0.2, "A1100043": 0.0})
    assert algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3).hospitals[0].hpid == "A1100010"
    _recommend("A1100010", 5)                                     # 부하 5/5 = 1 → +5분 → 27
    assert algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3).hospitals[0].hpid == "A1100043"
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
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 3)
    assert [h.hpid for h in result.hospitals] == ["A1100043", "A1100010", "A1100015"]
    assert result.hospitals[1].accept_prob is None
