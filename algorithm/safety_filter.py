"""안전 필터: 지금 떠 있는 병원 메시지로 이 환자를 도착 시각에 받을 수 있는지 판정한다.

메시지 1건 → 줄 목록은 전처리와 같은 함수(message_status.message_lines)로 만들고,
줄과 환자를 맞추는 것도 재생 평가와 같은 함수(message_match.status_for)를 쓴다.
병원에 메시지가 여러 건이면 가장 나쁜 상태를 따른다.

- 불가 / 기존 환자만: 추천에서 뺀다 (EXCLUDE).
- 어려움: 남긴다. 랭킹 조립 단계에서 수용 확률을 낮춘다.
- 판단 불가 / 미해석: 남긴다. 불가로 취급하지 않고 원문 메시지를 그대로 보여준다.

불가를 어려움으로 낮추는 경우 (빼지 않고 메시지를 보여준다)
- 넓은 진료과로만 걸림: 증상 분석의 '내과'를 세부 내과로 넓혀서 걸린 경우 (예: 복통 환자 ↔ [혈액내과] 불가).
  환자가 그 세부 과가 필요한지 모르기 때문이다.
- 나이 기준 밖: 문구에 'N개월 미만', 'N세 이하' 같은 기준이 있고 환자 나이가 그보다 많은 경우.
  한 문구에 다른 제한이 섞여 있을 수 있어서 아주 빼지는 않는다.
- 특정 환자군 문구: 걸린 줄에 조건·질환이 비었는데 문구가 환자군을 말하는 경우 (SCOPE_CONDITIONS).
  예: "음압격리실 사용중으로 적응증 환자 수용 불가" → 격리가 필요하지 않은 환자는 어려움. 그 조건이 있는 환자는 불가.
  해석(분류 모델·정답 시트)이 조건을 빠뜨려도 진료과 전체를 막지 않게 하는 안전장치다.
- 세부 분야 문구: 걸린 줄에 질환이 비었는데 문구가 세부 분야만 말하는 경우 (SUBPART: 'hip part', '수부파트', '소아 내분비').
  환자가 그 분야인지 모르기 때문이다.
- 해석 없는 시간 문구: 분류 모델·정답 시트에 없는 새 문구는 단어 규칙으로만 줄을 만드는데, 단어 규칙은 시간을 못 읽어
  "평일 07~19시 가능, 주말 불가" 도 '항상 불가'가 된다. 문구에 시간 표현(TIME_HINT)이 있고 줄에 질환 코드가 없으면 어려움.
  "응급실 진료 불가" 처럼 시간 없는 문구는 단어 규칙 그대로 둔다.
  새 문구는 `python -m preprocessing.classify_messages --apply` 로 분류해 두면 정확해진다.

'가능'이어도 어려움으로 올리는 경우 (관련 질환)
- 증상 분석이 질환 코드를 못 붙였지만 진료과에 관련된 질환이 막힌 경우 (contracts.vocab.RELATED_DISEASE_CODES).
  예: "배가 아파요"(소화기내과, 코드 없음) ↔ [위장관 응급내시경(성인)] 불가. 그 시술이 필요할지 모르기 때문이다.

공휴일은 preprocessing.time_rule.KOREAN_HOLIDAYS (2026-11 ~ 2027-01) 를 쓴다. 평일 공휴일은 '휴일'로 맞는다.
"""
import os
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from algorithm.message_match import CODES, CONDS, Patient, status_for, values
from contracts.vocab import message_departments, related_disease_codes
from preprocessing import message_answers, message_status, time_rule
from preprocessing.clean import PLACEHOLDER_MSG, mask_personal_info, normalize_message

DIFFICULT = "어려움"
# 문구가 이 환자군을 말하면 그 조건이 없는 환자에게는 어려움 (조건 이름은 contracts.vocab.PATIENT_CONDITIONS)
SCOPE_CONDITIONS = {
    "중독": re.compile(r"중독|(?<![A-Za-z])(DI|intox\w*)(?![A-Za-z])", re.I),
    "CPR": re.compile(r"ROSC|CPR|심정지|심폐소생", re.I),
    "격리 필요": re.compile(r"격리|음압"),
    "중환자실 필요": re.compile(r"(?<![A-Za-z])N?ICU(?![A-Za-z])|중환자실", re.I),
    "입원 필요": re.compile(r"입원\s*(치료)?\s*(가|이)?\s*필요"),
}
TIME_HINT = re.compile(r"\d{1,2}\s*(시|:\d{2}|am|pm)|주말|평일|휴일|야간|주간|요일|외래\s*시간|[월화수목금토일]\s*요?일?\s*[,~/]",
                       re.I)
SUBPART = re.compile(r"part|파트|분과|내분비|신경과적|소아\s*신경|수부|족부|고관절|(?<![A-Za-z])hip(?![A-Za-z])|혈관|ERCP|내시경",
                     re.I)
SEVERITY = ["가능", "판단 불가", "미해석", "어려움", "기존 환자만", "불가"]
EXCLUDE = {"불가", "기존 환자만"}
BROAD_DEPARTMENTS = {"내과"}   # 여러 세부 과로 넓히는 진료과 (심장혈관흉부외과 → 흉부외과 같은 이름 바꿈은 아님)
LINE_KEYS = ["target", "departments", "disease_codes", "conditions", "time", "status", "caution"]


@dataclass(frozen=True)
class Verdict:
    status: str = "가능"
    caution: str = ""
    message: str | None = None   # 이 상태를 만든 메시지 원문
    messages: tuple[str, ...] = ()   # 이 환자에게 '가능'이 아닌 판정을 낸 메시지 원문 전부 (화면 강조용)

    @property
    def excluded(self) -> bool:
        return self.status in EXCLUDE


def labels_dir() -> Path:
    return Path(os.getenv("LABELS_DIR") or Path(__file__).resolve().parents[1] / "data" / "labels")


_cache: dict = {"key": None, "answers": {}}


def answers() -> dict[str, dict]:
    """정규화 문구 → 해석 결과 (message_answers.load). 정답 폴더 파일이 바뀌면 다시 읽는다."""
    folder = labels_dir()
    key = (str(folder), tuple(sorted((p.name, p.stat().st_mtime_ns) for p in folder.glob("*") if p.is_file()))
           if folder.exists() else ())
    if _cache["key"] != key:
        _cache["answers"] = message_answers.load(folder) if folder.exists() else {}
        _cache["key"] = key
    return _cache["answers"]


def lines_of(row, answer_map: dict[str, dict]) -> list[list]:
    """DB 메시지 행 → message_match 형식의 줄 목록."""
    msg = mask_personal_info(row["msg"])
    lines = message_status.message_lines(row["msg_type"], msg, normalize_message(msg), row["sym_code"],
                                         row["dept"] or "", row["msg"] == PLACEHOLDER_MSG, answer_map)
    return [[line[k] for k in LINE_KEYS] for line in lines]


_AGE_LIMIT = re.compile(r"(\d+)\s*(개월|세|살)\s*(미만|이하|이내|까지)")
_AFTER_BIRTH = re.compile(r"생후\s*(\d+)\s*(일|개월)")


def age_limit_months(text: str) -> float | None:
    """문구의 나이 상한(개월, 이 값 미만이 대상). 여러 개면 가장 넓은 것. 없으면 None.
    'N세 이하'는 N세 11개월까지라서 (N+1)×12 로 본다."""
    limits = []
    for n, unit, kind in _AGE_LIMIT.findall(text):
        months = int(n) * (1 if unit == "개월" else 12)
        inclusive = kind != "미만"
        limits.append(months + (1 if unit == "개월" else 12) * inclusive)
    for n, unit in _AFTER_BIRTH.findall(text):
        limits.append(int(n) / 30 + 1 if unit == "일" else int(n) + 1)
    return max(limits) if limits else None


def older_than_limit(text: str, age: int | None) -> bool:
    """환자 나이(세)가 문구의 나이 기준보다 확실히 많으면 True. 0세는 개월을 몰라 False."""
    limit = age_limit_months(text)
    return age is not None and limit is not None and age * 12 >= limit


def patient_of(departments, disease_codes, patient_conditions) -> Patient:
    return Patient.of(departments or [], disease_codes or [], patient_conditions or [])


def direct_patient(departments, disease_codes, patient_conditions) -> Patient:
    """넓히지 않은 진료과만 가진 환자. 이 환자로는 안 걸리면 넓힌 진료과 때문에 걸린 것이다."""
    narrow = [d for d in departments or [] if d not in BROAD_DEPARTMENTS]
    return Patient(frozenset(message_departments(narrow) | (set(departments or []) & BROAD_DEPARTMENTS)),
                   frozenset(disease_codes or []), frozenset(patient_conditions or []))


def related_patient(patient: Patient, direct: Patient, patient_conditions, age: int | None) -> Patient | None:
    """질환 코드에 진료과 관련 코드를 더한 환자. 더할 코드가 없으면 None.
    넓히지 않은 진료과(direct)로만 고른다 ('내과'로 넓힌 세부 과의 시술까지 보지 않는다)."""
    extra = related_disease_codes(direct.departments, patient_conditions, age) - patient.disease_codes
    if not extra:
        return None
    return Patient(patient.departments, patient.disease_codes | extra, patient.conditions)


def scope_limited(line: list, text: str, patient: Patient) -> bool:
    """조건·질환이 빈 줄인데 문구가 특정 환자군(환자에게 그 조건이 없음)이나 세부 분야만 말하면 True."""
    if values(line[CODES]) or values(line[CONDS]):
        return False
    hints = {c for c, rx in SCOPE_CONDITIONS.items() if rx.search(text or "")}
    if hints:
        return not hints & patient.conditions
    return bool(SUBPART.search(text or ""))


def judge(lines: list[list], patient: Patient, direct: Patient, at: datetime, text: str,
          age: int | None = None, holidays: frozenset[date] = time_rule.KOREAN_HOLIDAYS,
          related: Patient | None = None, interpreted: bool = True) -> tuple[str, str]:
    """메시지 1건의 (상태, 주의). 불가·기존 환자만이어도 넓은 진료과로만 걸렸거나 나이 기준 밖이면 어려움.
    특정 환자군·세부 분야 문구(scope_limited), 해석 없는(interpreted=False) 시간 문구의 코드 없는 줄도 어려움.
    related(관련 질환 코드를 더한 환자)로만 불가·기존 환자만이면 어려움.
    text 는 원문이나 정규화 문구 (나이 기준 찾기용). 재생 평가(forecast.evaluate_ranking)도 이 함수를 쓴다."""
    status, caution, i = status_for(lines, patient, at, holidays)
    if status in EXCLUDE and (status_for(lines, direct, at, holidays)[0] not in EXCLUDE
                              or older_than_limit(text, age)
                              or scope_limited(lines[i], text, patient)
                              or (not interpreted and not values(lines[i][CODES]) and TIME_HINT.search(text or ""))):
        status = DIFFICULT
    elif (related is not None and SEVERITY.index(status) < SEVERITY.index(DIFFICULT)
          and status_for(lines, related, at, holidays)[0] in EXCLUDE):
        status = DIFFICULT
    return status, caution


def verdicts(rows, departments, disease_codes, patient_conditions, arrive_at: dict[str, datetime],
             age: int | None = None, holidays: frozenset[date] = time_rule.KOREAN_HOLIDAYS) -> dict[str, Verdict]:
    """병원별 판정. rows 는 store.active_message_rows 결과, arrive_at 은 병원 → 도착 시각(KST, tz 없음)."""
    answer_map = answers()
    patient = patient_of(departments, disease_codes, patient_conditions)
    direct = direct_patient(departments, disease_codes, patient_conditions)
    related = related_patient(patient, direct, patient_conditions, age)
    out: dict[str, Verdict] = {}
    for row in rows:
        h = row["hpid"]
        if h not in arrive_at:
            continue
        interpreted = (row["msg"] == PLACEHOLDER_MSG
                       or normalize_message(mask_personal_info(row["msg"])) in answer_map)
        status, caution = judge(lines_of(row, answer_map), patient, direct, arrive_at[h], row["msg"], age, holidays,
                                related, interpreted)
        current = out.get(h, Verdict())
        messages = current.messages
        if status != "가능" and row["msg"] not in messages:
            messages = (*messages, row["msg"])
        if SEVERITY.index(status) > SEVERITY.index(current.status):
            current = Verdict(status, caution, row["msg"], current.messages)
        if messages != current.messages:
            current = Verdict(current.status, current.caution, current.message, messages)
        if current != Verdict():
            out[h] = current
    return out
