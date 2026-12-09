import json
from datetime import datetime, timedelta

import pytest

import algorithm
from algorithm import safety_filter
from egen import store
from preprocessing.clean import normalize_message

LAT, LON = 37.4979, 127.0276          # 강남역. 가까운 순: 강남세브란스 → 삼성서울 → 강동경희대


def _dtm(dt) -> str:
    return dt.strftime("%Y%m%d%H%M%S")


def add_message(hpid, msg, msg_type="응급", code="Y000", name="응급실", dept=""):
    now = store.now_kst()
    with store.connect() as conn:
        seen = store.latest_success(conn, "messages")
        store.save_messages(conn, [{
            "hpid": hpid, "symBlkMsgTyp": msg_type, "symTypCod": code, "symTypCodMag": name,
            "trtPrtCodMag": dept, "symBlkMsg": msg,
            "symBlkSttDtm": _dtm(now - timedelta(hours=1)), "symBlkEndDtm": _dtm(now + timedelta(days=1)),
        }], seen)


def hpids(result):
    return [h.hpid for h in result.hospitals]


def test_chest_pain_patient_skips_hospital_with_severe_block():
    add_message("A1100010", "심근경색 시술 불가", "중증", "Y0010", "심근경색", "순환기내과")
    result = algorithm.rank_hospitals(LAT, LON, 2, ["순환기내과"], ["Y0010"], 5, patient_conditions=["성인", "중증"])
    assert "A1100010" not in hpids(result)
    assert "1곳은 목록에서 뺐습니다" in result.warning


def test_other_patient_still_sees_that_hospital():
    add_message("A1100010", "심근경색 시술 불가", "중증", "Y0010", "심근경색", "순환기내과")
    result = algorithm.rank_hospitals(LAT, LON, 4, ["정형외과"], [], 5, patient_conditions=["성인", "경증"])
    assert "A1100010" in hpids(result)
    assert "뺐습니다" not in result.warning


def test_general_message_blocks_only_its_department():
    add_message("A1100043", "소아 진료 불가합니다", dept="소아청소년과")
    child = algorithm.rank_hospitals(LAT, LON, 4, ["소아청소년과"], [], 5, patient_conditions=["소아", "경증"])
    adult = algorithm.rank_hospitals(LAT, LON, 4, ["외과"], [], 5, patient_conditions=["성인", "경증"])
    assert "A1100043" not in hpids(child)
    assert "A1100043" in hpids(adult)


def test_difficult_is_kept_with_notice():
    add_message("A1100043", "정형외과 수술 어려우니 연락 바랍니다", dept="정형외과")
    result = algorithm.rank_hospitals(LAT, LON, 4, ["정형외과"], [], 5)
    hospital = next(h for h in result.hospitals if h.hpid == "A1100043")
    assert any("어려우니" in n for n in hospital.notices)


def test_all_blocked_still_returns_list_with_warning():
    for h in ("A1100010", "A1100015", "A1100043"):
        add_message(h, "응급실 진료 불가", dept="")
    result = algorithm.rank_hospitals(LAT, LON, 3, ["외과"], [], 5)
    assert len(result.hospitals) == 3
    assert "모두" in result.warning


def test_time_condition_uses_arrival_time(tmp_path, monkeypatch):
    msg = "[내과] 23시 이후 진료 불가"
    labels = tmp_path / "labels"
    labels.mkdir()
    record = {"msg_norm": normalize_message(msg), "source": "classifier", "reason": "",
              "lines": [["", "소화기내과", "", "", "23:00-08:00", "불가", ""]]}
    (labels / "message_cls.jsonl").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setenv("LABELS_DIR", str(labels))

    rows = [{"hpid": "H1", "msg_type": "응급", "sym_code": "Y000", "dept": "내과", "msg": msg}]
    night = safety_filter.verdicts(rows, ["소화기내과"], [], ["성인"], {"H1": datetime(2026, 11, 25, 23, 30)})
    day = safety_filter.verdicts(rows, ["소화기내과"], [], ["성인"], {"H1": datetime(2026, 11, 25, 14, 0)})
    assert night["H1"].excluded and night["H1"].message == msg
    assert "H1" not in day


def test_unparsed_message_is_not_treated_as_blocked():
    rows = [{"hpid": "H1", "msg_type": "응급", "sym_code": "Y000", "dept": "", "msg": "CT 장비 점검 예정"}]
    out = safety_filter.verdicts(rows, ["외과"], [], [], {"H1": datetime(2026, 11, 25, 14)})
    assert not out.get("H1", safety_filter.Verdict()).excluded


def test_broad_internal_medicine_only_downgrades_subspecialty_block():
    rows = [{"hpid": "H1", "msg_type": "응급", "sym_code": "Y000", "dept": "혈액·종양내과", "msg": "신환 수용불가"}]
    at = {"H1": datetime(2026, 11, 25, 14)}
    broad = safety_filter.verdicts(rows, ["내과"], [], ["성인"], at)
    exact = safety_filter.verdicts(rows, ["혈액·종양내과"], [], ["성인"], at)
    assert broad["H1"].status == "어려움" and not broad["H1"].excluded
    assert exact["H1"].excluded


def test_renamed_department_is_not_downgraded():
    rows = [{"hpid": "H1", "msg_type": "응급", "sym_code": "Y000", "dept": "흉부외과", "msg": "흉부외과 진료 불가"}]
    out = safety_filter.verdicts(rows, ["심장혈관흉부외과"], [], ["성인"], {"H1": datetime(2026, 11, 25, 14)})
    assert out["H1"].excluded


@pytest.mark.parametrize("text, months", [
    ("2개월 미만 신생아 진료 불가", 2),
    ("3개월이하 소아환자 발열 진료불가", 4),
    ("만 1세 미만 영아 불가", 12),
    ("15세 이하 소아 진료 불가", 192),
    ("생후 28일 이내 신생아 불가", 28 / 30 + 1),
    ("소아청소년과 진료 불가", None),
    ("23시까지 진료 가능", None),
])
def test_age_limit_months(text, months):
    assert safety_filter.age_limit_months(text) == months


def test_age_limit_downgrades_only_older_patients():
    rows = [{"hpid": "H1", "msg_type": "응급", "sym_code": "Y000", "dept": "소아청소년과",
             "msg": "3개월이하 소아환자 발열 진료불가"}]
    at = {"H1": datetime(2026, 11, 25, 14)}
    older = safety_filter.verdicts(rows, ["소아청소년과"], [], ["소아"], at, age=5)
    infant = safety_filter.verdicts(rows, ["소아청소년과"], [], ["소아"], at, age=0)
    unknown = safety_filter.verdicts(rows, ["소아청소년과"], [], ["소아"], at, age=None)
    assert older["H1"].status == "어려움"
    assert infant["H1"].excluded and unknown["H1"].excluded


def test_older_child_sees_infant_only_block_hospital():
    add_message("A1100043", "3개월이하 소아환자 발열 진료불가", dept="소아청소년과")
    older = algorithm.rank_hospitals(LAT, LON, 4, ["소아청소년과"], [], 5, age=7, patient_conditions=["소아"])
    infant = algorithm.rank_hospitals(LAT, LON, 4, ["소아청소년과"], [], 5, age=0, patient_conditions=["소아"])
    assert "A1100043" in hpids(older)
    assert "A1100043" not in hpids(infant)


# ---------- 메시지 1건 판정 (서버와 재생 평가가 같이 쓴다) ----------

AGE_LINES = [["", "소아청소년과", "", "소아", "", "불가", ""]]
AT = datetime(2026, 11, 25, 14)


def test_judge_downgrades_age_limit_like_verdicts():
    patient = safety_filter.patient_of(["소아청소년과"], [], ["소아"])
    direct = safety_filter.direct_patient(["소아청소년과"], [], ["소아"])
    text = "3개월이하 소아환자 발열 진료불가"
    assert safety_filter.judge(AGE_LINES, patient, direct, AT, text, age=5)[0] == "어려움"
    assert safety_filter.judge(AGE_LINES, patient, direct, AT, text, age=0)[0] == "불가"
    assert safety_filter.judge(AGE_LINES, patient, direct, AT, normalize_message(text), age=5)[0] == "어려움"


def test_judge_downgrades_broad_department_only():
    lines = [["", "혈액·종양내과", "", "", "", "불가", ""]]
    broad = safety_filter.patient_of(["내과"], [], ["성인"])
    exact = safety_filter.patient_of(["혈액·종양내과"], [], ["성인"])
    assert safety_filter.judge(lines, broad, safety_filter.direct_patient(["내과"], [], ["성인"]), AT, "")[0] == "어려움"
    assert safety_filter.judge(lines, exact, safety_filter.direct_patient(["혈액·종양내과"], [], ["성인"]),
                               AT, "")[0] == "불가"


def test_holiday_block_applies_on_christmas(tmp_path, monkeypatch):
    msg = "공휴일 외과 진료 불가"
    labels = tmp_path / "labels"
    labels.mkdir()
    record = {"msg_norm": normalize_message(msg), "source": "classifier", "reason": "",
              "lines": [["", "외과", "", "", "휴일", "불가", ""]]}
    (labels / "message_cls.jsonl").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setenv("LABELS_DIR", str(labels))
    rows = [{"hpid": "H1", "msg_type": "응급", "sym_code": "Y000", "dept": "외과", "msg": msg}]
    xmas = safety_filter.verdicts(rows, ["외과"], [], ["성인"], {"H1": datetime(2026, 12, 25, 14)})
    eve = safety_filter.verdicts(rows, ["외과"], [], ["성인"], {"H1": datetime(2026, 12, 24, 14)})
    assert xmas["H1"].excluded
    assert "H1" not in eve


ENDOSCOPY_LINES = [["", "전체", "Y0081", "", "", "불가", ""]]


def _judge_related(lines, departments, patient_conditions, age=None):
    patient = safety_filter.patient_of(departments, [], patient_conditions)
    direct = safety_filter.direct_patient(departments, [], patient_conditions)
    related = safety_filter.related_patient(patient, direct, patient_conditions, age)
    return safety_filter.judge(lines, patient, direct, AT, "", age, related=related)[0]


def test_related_disease_block_downgrades_to_difficult():
    # "배가 아파요" → 소화기내과·내과, 질환 코드 없음. 위장관 응급내시경(성인) 불가 병원은 어려움
    assert _judge_related(ENDOSCOPY_LINES, ["소화기내과", "내과"], ["성인"], age=45) == "어려움"


def test_related_disease_ignores_unrelated_department_and_age():
    assert _judge_related(ENDOSCOPY_LINES, ["정형외과"], ["성인"]) == "가능"
    assert _judge_related(ENDOSCOPY_LINES, ["내과"], ["성인"]) == "가능"          # 넓은 진료과로는 보지 않는다
    assert _judge_related(ENDOSCOPY_LINES, ["소화기내과"], ["소아"], age=5) == "가능"   # 성인 내시경은 소아와 무관


def test_related_disease_does_not_soften_real_code_block():
    patient = safety_filter.patient_of(["소화기내과"], ["Y0081"], ["성인"])
    direct = safety_filter.direct_patient(["소화기내과"], ["Y0081"], ["성인"])
    related = safety_filter.related_patient(patient, direct, ["성인"], 45)
    assert safety_filter.judge(ENDOSCOPY_LINES, patient, direct, AT, "", 45, related=related)[0] == "불가"


def test_verdict_keeps_every_affecting_message():
    rows = [
        {"hpid": "H1", "msg_type": "응급", "sym_code": "Y000", "dept": "혈액·종양내과", "msg": "신환 수용불가"},
        {"hpid": "H1", "msg_type": "응급", "sym_code": "Y000", "dept": "흉부외과", "msg": "흉부외과 진료 불가"},
        {"hpid": "H1", "msg_type": "응급", "sym_code": "Y000", "dept": "피부과", "msg": "피부과 진료 불가"},
    ]
    out = safety_filter.verdicts(rows, ["내과", "흉부외과"], [], ["성인"], {"H1": datetime(2026, 11, 25, 14)})
    assert out["H1"].excluded and out["H1"].message == "흉부외과 진료 불가"
    assert out["H1"].messages == ("신환 수용불가", "흉부외과 진료 불가")


# ---------- 특정 환자군·세부 분야·해석 없는 문구 ----------

ALL_BLOCK = [["", "전체", "", "", "", "불가", ""]]


def _judge(lines, departments, patient_conditions, text, interpreted=True):
    patient = safety_filter.patient_of(departments, [], patient_conditions)
    direct = safety_filter.direct_patient(departments, [], patient_conditions)
    return safety_filter.judge(lines, patient, direct, AT, text, interpreted=interpreted)[0]


@pytest.mark.parametrize("text, condition", [
    ("음압격리실 사용중으로 적응증 환자 수용 불가", "격리 필요"),
    ("DI, ROSC 환자 수용 불가", "중독"),
    ("입원치료가 필요한 가스 중독 환자는 일시적으로 수용이 불가합니다.", "중독"),
    ("본원 중환자실 부재로 ICU care 필요 환자 수용 불가능 합니다.", "중환자실 필요"),
])
def test_group_message_blocks_only_that_group(text, condition):
    assert _judge(ALL_BLOCK, ["외과"], ["성인"], text) == "어려움"
    assert _judge(ALL_BLOCK, ["외과"], ["성인", condition], text) == "불가"


def test_subpart_message_downgrades_department_block():
    lines = [["", "정형외과", "", "", "", "불가", ""]]
    assert _judge(lines, ["정형외과"], ["성인", "외상"], "hip part 수용불가") == "어려움"
    assert _judge(lines, ["정형외과"], ["성인", "외상"], "OS 의료진 부재로 수부파트 진료 및 수술 불가합니다.") == "어려움"
    assert _judge(lines, ["정형외과"], ["성인", "외상"], "정형외과 진료 불가") == "불가"


def test_scope_hint_ignored_when_line_already_has_condition_or_code():
    with_cond = [["", "전체", "", "격리 필요", "", "불가", ""]]
    with_code = [["", "전체", "Y0010", "", "", "불가", ""]]
    assert _judge(with_cond, ["외과"], ["성인"], "음압격리실 사용중") == "가능"     # 줄이 맞지 않음
    patient = safety_filter.patient_of(["순환기내과"], ["Y0010"], ["성인"])
    direct = safety_filter.direct_patient(["순환기내과"], ["Y0010"], ["성인"])
    assert safety_filter.judge(with_code, patient, direct, AT, "심근경색 혈관 시술 불가")[0] == "불가"


def test_uninterpreted_time_message_is_difficult_not_excluded():
    lines = [["", "외과", "", "", "항상", "불가", ""]]   # 단어 규칙은 시간을 못 읽어 '항상'
    text = "외과 진료가능 시간 평일 07:00-19:00 / 주말 및 공휴일 진료 불가"
    assert _judge(lines, ["외과"], ["성인"], text, interpreted=False) == "어려움"
    assert _judge(lines, ["외과"], ["성인"], "외과 진료 불가", interpreted=False) == "불가"      # 시간 없는 문구는 그대로
    assert _judge(lines, ["외과"], ["성인"], "외과 주말 진료 불가", interpreted=True) == "불가"  # 해석이 있으면 그대로
    coded = [["", "전체", "Y0032", "", "항상", "불가", ""]]
    patient = safety_filter.patient_of(["신경외과"], ["Y0032"], ["성인"])
    assert safety_filter.judge(coded, patient, patient, AT, "불가능메세지등록", interpreted=False)[0] == "불가"
