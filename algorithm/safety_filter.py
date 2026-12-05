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

from algorithm.message_match import Patient, status_for
from contracts.vocab import message_departments, related_disease_codes
from preprocessing import message_answers, message_status, time_rule
from preprocessing.clean import PLACEHOLDER_MSG, mask_personal_info, normalize_message

DIFFICULT = "어려움"
SEVERITY = ["가능", "판단 불가", "미해석", "어려움", "기존 환자만", "불가"]
EXCLUDE = {"불가", "기존 환자만"}
BROAD_DEPARTMENTS = {"내과"}   # 여러 세부 과로 넓히는 진료과 (심장혈관흉부외과 → 흉부외과 같은 이름 바꿈은 아님)
LINE_KEYS = ["target", "departments", "disease_codes", "conditions", "time", "status", "caution"]


@dataclass(frozen=True)
class Verdict:
    status: str = "가능"
    caution: str = ""
    message: str | None = None   # 이 상태를 만든 메시지 원문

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


def judge(lines: list[list], patient: Patient, direct: Patient, at: datetime, text: str,
          age: int | None = None, holidays: frozenset[date] = time_rule.KOREAN_HOLIDAYS,
          related: Patient | None = None) -> tuple[str, str]:
    """메시지 1건의 (상태, 주의). 불가·기존 환자만이어도 넓은 진료과로만 걸렸거나 나이 기준 밖이면 어려움.
    related(관련 질환 코드를 더한 환자)로만 불가·기존 환자만이면 어려움.
    text 는 원문이나 정규화 문구 (나이 기준 찾기용). 재생 평가(forecast.evaluate_ranking)도 이 함수를 쓴다."""
    status, caution, _ = status_for(lines, patient, at, holidays)
    if status in EXCLUDE and (status_for(lines, direct, at, holidays)[0] not in EXCLUDE
                              or older_than_limit(text, age)):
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
        status, caution = judge(lines_of(row, answer_map), patient, direct, arrive_at[h], row["msg"], age, holidays,
                                related)
        current = out.get(h, Verdict())
        if SEVERITY.index(status) > SEVERITY.index(current.status):
            out[h] = Verdict(status, caution, row["msg"])
    return out
