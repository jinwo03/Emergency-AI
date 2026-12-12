"""증상 분석(triage) v2 후처리·안전장치 테스트. LLM 응답은 가짜(monkeypatch)로 대체한다."""
import pytest

from algorithm import triage
from algorithm import triage_rules as rules
from contracts.schemas import TriageStatus


def _fake_llm(response: dict):
    """정해진 응답을 돌려주는 가짜 LLM"""
    return lambda text, age, history: response


def _llm(ktas=3, departments=(), conditions=()):
    return {"ktas": ktas, "departments": list(departments), "conditions": list(conditions)}


@pytest.fixture
def llm_backend(monkeypatch):
    monkeypatch.setenv("TRIAGE_BACKEND", "llm")


def test_llm_result_is_normalized(llm_backend, monkeypatch):
    # 허용 목록 밖 진료과·질환 코드는 제거되고, 별칭은 E-Gen 표기로 바뀐다
    monkeypatch.setattr(triage, "_call_llm", _fake_llm(_llm(3, ["심장내과", "없는과", "심장내과"], ["y0010", "AMI"])))
    r = triage.analyze_symptoms("아버지가 계속 속이 안 좋다고 하세요", 68, [])
    assert r.status == TriageStatus.complete
    assert r.departments == ["순환기내과"]
    assert r.conditions == ["Y0010"]


def test_red_flag_overrides_under_triage(llm_backend, monkeypatch):
    # LLM이 KTAS 5로 낮게 봐도 마비·말 어눌함이 있으면 2 이하로 강제
    monkeypatch.setattr(triage, "_call_llm", _fake_llm(_llm(5, ["신경과"], ["Y0020"])))
    r = triage.analyze_symptoms("엄마가 갑자기 말이 어눌해지고 오른쪽 팔에 힘이 없어요", 70, [])
    assert r.ktas == 2


def test_condition_code_sets_ceiling(llm_backend, monkeypatch):
    # 규칙엔 안 걸려도 LLM이 위급 질환 코드를 냈으면 그 질환의 상한 적용
    monkeypatch.setattr(triage, "_call_llm", _fake_llm(_llm(4, ["안과"], ["Y0160"])))
    r = triage.analyze_symptoms("공사 현장에서 뭔가 튀어서 다쳤어요 계속 아프대요", 40, [])
    assert r.ktas == 2


def test_rule_adds_missed_condition(llm_backend, monkeypatch):
    # LLM이 질환과 KTAS를 모두 놓쳐도 화상 규칙이 코드와 상한을 보충
    monkeypatch.setattr(triage, "_call_llm", _fake_llm(_llm(5, ["외과"], [])))
    r = triage.analyze_symptoms("아이가 끓는 물을 뒤집어써서 배가 다 데었어요", 4, [])
    assert r.ktas == 2
    assert r.conditions == ["Y0120"]
    assert "소아청소년과" in r.departments


def test_negation_and_chronic_do_not_trigger(llm_backend, monkeypatch):
    # "안 아프고", "한 달 됐어요" 같은 표현에서는 규칙이 KTAS를 올리지 않음
    monkeypatch.setattr(triage, "_call_llm", _fake_llm(_llm(5, ["내과"], [])))
    assert triage.analyze_symptoms("가슴은 안 아프고 그냥 감기 기운이에요", 30, []).ktas == 5
    monkeypatch.setattr(triage, "_call_llm", _fake_llm(_llm(4, ["신경과"], ["Y0020"])))
    assert triage.analyze_symptoms("할머니 팔에 힘이 없으신 지 한 달 됐어요", 79, []).ktas == 4


def test_age_plausibility(llm_backend, monkeypatch):
    # 성인에게 소아청소년과·영유아 코드는 빠지고, 영유아 코드 쌍은 나이에 맞게 바뀐다
    monkeypatch.setattr(triage, "_call_llm", _fake_llm(_llm(2, ["소아청소년과", "내과"], ["Y0092"])))
    r = triage.analyze_symptoms("아버지가 기침하면서 피가 반 컵 정도 나왔어요", 66, [])
    assert "소아청소년과" not in r.departments
    assert r.conditions == ["Y0091"]
    assert r.departments[0] == "호흡기내과"


def test_symptomatic_text_is_not_delayed(llm_backend, monkeypatch):
    # 증상을 말했으면 되묻지 않고 바로 분류 (v1은 위급 환자에게 되묻는 문제가 있었음)
    monkeypatch.setattr(triage, "_call_llm", _fake_llm(_llm(3, ["신경과"], [])))
    r = triage.analyze_symptoms("할머니 얼굴 한쪽이 처지고 침을 흘리세요 아침엔 괜찮으셨어요", 81, [])
    assert r.status == TriageStatus.complete
    assert r.ktas == 2


def test_vague_text_asks_then_classifies(llm_backend, monkeypatch):
    # 짧고 증상이 없으면 되묻고, 되묻기는 최대 2번
    monkeypatch.setattr(triage, "_call_llm", _fake_llm(_llm(3, [], [])))
    first = triage.analyze_symptoms("할머니가 좀 이상하세요", 80, [])
    assert first.status == TriageStatus.need_more_info
    assert first.follow_up_question
    final = triage.analyze_symptoms("모르겠어요", 80, ["할머니가 좀 이상하세요", "그냥 이상해요"])
    assert final.status == TriageStatus.complete
    assert final.departments == ["응급의학과"]


def test_llm_failure_falls_back_to_rules(llm_backend, monkeypatch):
    # LLM 연결 실패 시 규칙 기반 결과로 대체 (서버가 죽지 않음)
    def broken(text, age, history):
        raise ConnectionError("ollama 꺼짐")
    monkeypatch.setattr(triage, "_call_llm", broken)
    r = triage.analyze_symptoms("아버지가 가슴이 쥐어짜듯 아프대요", 68, [])
    assert r.status == TriageStatus.complete
    assert r.ktas == 2
    assert r.conditions == ["Y0010"]
    assert r.departments[0] == "순환기내과"
    assert triage.LAST_SOURCE == "rule"


def test_short_text_with_red_flag_is_not_delayed():
    # 짧아도 위험 신호가 있으면 되묻지 않음
    r = triage.analyze_symptoms("숨을 안 쉬어요", None, [])
    assert r.status == TriageStatus.complete
    assert r.ktas == 1


@pytest.mark.parametrize("text", ["손목이 붓고 못 움직임", "발목이 부었어요", "팔목이 부어서 아파요"])
def test_limb_swelling_is_not_airway_swelling(text):
    assert rules.scan(text, 30)[1] is None          # "손목"의 "목" 이 기도 부종 규칙(상한 2)에 걸리지 않는다


@pytest.mark.parametrize("text", ["목이 부어서 숨쉬기 힘들어요", "입술이 부었어요", "목구멍이 붓는 느낌"])
def test_airway_swelling_still_caps_at_2(text):
    assert rules.scan(text, 30)[1] == 2


def test_head_injury_on_anticoagulant_not_disabled_by_now_fine():
    text = "할아버지가 낙상하셨는데 머리를 찧으시고 피가 조금 났어요 와파린 드세요 지금은 괜찮다고 하시는데"
    codes, ceiling = rules.scan(text, 80)
    assert "Y0032" in codes and ceiling == 2


@pytest.mark.parametrize("text,age", [
    ("아이가 할머니 혈압약을 몇 알 먹은 것 같아요", 3),                       # 어른 약 삼킴
    ("아내가 37주인데 진통이 2분마다 오고 힘을 주고 싶대요", 30),              # 분만 임박
    ("딸이 갑자기 오른쪽 아랫배를 붙잡고 데굴데굴 굴러요", 19),               # 극심한 복통
    ("엄마가 기름이 튀어서 얼굴하고 목에 물집이 크게 잡혔어요", 56),           # 얼굴·목 화상
    ("아들이 계단에서 굴러서 허벅지가 부어오르고 다리가 짧아 보여요", 15),     # 다리 변형
])
def test_holdout1_under_triage_types_cap_at_2(text, age):
    assert rules.scan(text, age)[1] == 2


@pytest.mark.parametrize("text,age", [
    ("할아버지가 열이 39도 넘고 몸이 덜덜 떨리면서 소변을 거의 못 보세요", 79),    # 패혈증 의심
    ("딸이 당뇨가 있는데 숨을 몰아쉬고 입에서 이상한 냄새가 나요", 14),           # 당뇨병성 케톤산증
    ("아빠가 신장이식 받으셨는데 열이 38도 나요", 58),                          # 면역저하 + 발열
    ("당뇨 있는 할머니가 혈당이 35라고 나와요", 80),                            # 저혈당 수치
])
def test_holdout2_under_triage_types_cap_at_2(text, age):
    assert rules.scan(text, age)[1] == 2


@pytest.mark.parametrize("text,age", [
    ("열이 38도 정도 있고 목이 칼칼해요", 30),                     # 열만 있음
    ("추워서 몸이 덜덜 떨려요 열은 없어요", 40),                   # 떨림 + 열 없음
    ("당뇨 있는데 오늘 혈당이 180 나왔어요", 60),                  # 당뇨 + 위험 신호 없음
    ("당뇨 있는 아빠가 어제 저혈당이 왔는데 지금은 괜찮아요", 65),  # 회복된 저혈당 (비급성)
    ("약통을 열어서 확인했는데 혈압약을 안 먹었어요", 70),          # '열어'는 발열이 아님
])
def test_sepsis_and_diabetic_rules_do_not_fire_on_mild_cases(text, age):
    ceiling = rules.scan(text, age)[1]
    assert ceiling is None or ceiling > 2


@pytest.mark.parametrize("text,age", [
    ("아이가 감기약 먹고 나서 졸려해요", 5),
    ("아이가 해열제 먹었는데 열이 안 떨어져요", 4),
    ("손등을 다리미에 살짝 데어서 빨개요", 34),
    ("진통이 10분 간격이에요 38주예요", 30),
])
def test_new_rules_do_not_over_trigger(text, age):
    assert rules.scan(text, age)[1] != 2
