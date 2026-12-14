"""진료 가능 여부: 환자에게 필요한 장비를 병원이 지금 쓸 수 있는지.

E-Gen 실시간 병상 정보의 장비 항목(hvctayn 등)은 Y(가능) / N / N1(불가·미보유) 세 값이다.
값이 없으면(수집 안 됨) 모르는 것이므로 불가로 보지 않는다.

필요 장비
- 질환 코드(REQUIRED_BY_CODE): 예) 심근경색 재관류(Y0010) → 혈관조영, 뇌경색 재관류(Y0020) → CT·혈관조영.
- 환자 조건(REQUIRED_BY_CONDITION): CPR → 인공호흡기, 외상 → CT.
필요한 장비가 하나라도 불가면 랭킹에서 진료 가능성에 MISSING_FACTOR 를 곱한다 (아주 빼지는 않는다:
응급 처치·안정화 후 전원은 가능하고, 장비값이 실제와 다를 수 있다).
재생 평가(forecast.evaluate_ranking)도 이 정의를 쓴다.

질환 수용 가능 (중증질환자 수용가능정보, getSrsillDissAceptncPosblInfoInqire)
- 병원별 MKioskTy1~27 = contracts.vocab.DISEASE_CODES 순서 (Y0010 … Y0172). 28 은 쓰지 않는다.
  12/9 확인: 그 코드에 '불가' 메시지를 올린 병원의 해당 항목이 '불가능'인 비율 99/102, 한 칸 밀면 50~65%.
- 값: Y(가능) / 불가능 / 정보미제공. 'Y'는 큰 응급의료센터만 낸다 (예: 중증화상 52곳, 438곳 중).
- 증상 분석이 질환 코드를 붙인 환자만 본다: Y ×1, 불가능 ×MISSING_FACTOR, 정보미제공·목록에 없음 ×UNDECLARED_FACTOR.
  정보미제공은 대개 그 진료를 하지 않는 작은 응급실이라 감점하되, 실제와 다를 수 있어 빼지는 않는다.
- 수집이 오래됐거나 없으면(None) 아무도 감점하지 않는다. 재생 평가에는 기록이 없어 넣지 않았다 (12/9 수집 시작).
"""
from contracts.vocab import DISEASE_CODES

EQUIPMENT_FIELDS = {          # 이름 → E-Gen 항목 (preprocessing.clean.EQUIPMENT_FIELDS 의 이름과 같다)
    "ct": "hvctayn",
    "mri": "hvmriayn",
    "angio": "hvangioayn",
    "vent": "hvventiayn",
    "crrt": "hvcrrtayn",
    "incubator": "hvincuayn",
}
EQUIPMENT_KO = {"ct": "CT", "mri": "MRI", "angio": "혈관조영", "vent": "인공호흡기", "crrt": "CRRT", "incubator": "인큐베이터"}

REQUIRED_BY_CODE = {
    "Y0010": {"angio"},                 # 심근경색 재관류중재술
    "Y0020": {"ct", "angio"},           # 뇌경색 재관류중재술
    "Y0031": {"ct"}, "Y0032": {"ct"},   # 뇌출혈
    "Y0041": {"ct", "angio"}, "Y0042": {"ct", "angio"},   # 대동맥 응급
    "Y0051": {"ct"}, "Y0052": {"ct"}, "Y0060": {"ct"},     # 담낭담관, 복부 응급수술
    "Y0142": {"crrt"},                  # 응급투석(CRRT)
    "Y0171": {"angio"}, "Y0172": {"angio"},               # 영상의학 혈관중재
    "Y0100": {"incubator"},             # 저출생체중아
}
REQUIRED_BY_CONDITION = {"CPR": {"vent"}, "외상": {"ct"}}
MISSING_FACTOR = 0.1
UNDECLARED_FACTOR = 0.3
DISEASE_ITEMS = {code: f"MKioskTy{i}" for i, code in enumerate(DISEASE_CODES, start=1)}


def required(conditions=(), patient_conditions=()) -> frozenset[str]:
    """질환 코드·환자 조건으로 필요한 장비 이름."""
    out: set[str] = set()
    for c in conditions or []:
        out |= REQUIRED_BY_CODE.get(c, set())
    for c in patient_conditions or []:
        out |= REQUIRED_BY_CONDITION.get(c, set())
    return frozenset(out)


def missing(needed, available: dict) -> list[str]:
    """필요한데 지금 불가인 장비. available 은 이름 → True/False/None (None = 모름, 불가로 보지 않음)."""
    return sorted(n for n in needed if available.get(n) is False)


def from_status(row) -> dict[str, bool | None]:
    """E-Gen 원본 값(Y/N/N1) → 이름 → 가능 여부. row 는 EQUIPMENT_FIELDS 의 항목을 키로 가진 mapping."""
    out: dict[str, bool | None] = {}
    for name, field in EQUIPMENT_FIELDS.items():
        try:
            v = row[field]
        except (KeyError, IndexError):
            v = None
        out[name] = None if v in (None, "") else v == "Y"
    return out


def factor(missing_list) -> float:
    return MISSING_FACTOR if missing_list else 1.0


def notice(missing_list) -> str | None:
    if not missing_list:
        return None
    return "필요 장비 지금 사용 불가: " + ", ".join(EQUIPMENT_KO[n] for n in missing_list)


def disease_factor(codes, raw: dict | None, known: bool) -> tuple[float, str | None]:
    """(진료 가능 배수, 알림). raw = 이 병원의 MKioskTy 값 (목록에 없으면 None), known = 수집이 최신인지."""
    if not known or not codes:
        return 1.0, None
    worst, notes_off, notes_unknown = 1.0, [], []
    for code in sorted(codes):
        item = DISEASE_ITEMS.get(code)
        if item is None:
            continue
        v = (raw or {}).get(item)
        if v == "Y":
            continue
        if v == "불가능":
            worst = min(worst, MISSING_FACTOR)
            notes_off.append(DISEASE_CODES[code])
        else:
            worst = min(worst, UNDECLARED_FACTOR)
            notes_unknown.append(DISEASE_CODES[code])
    if notes_off:
        return worst, "질환 수용 지금 불가: " + ", ".join(notes_off)
    if notes_unknown:
        return worst, "질환 수용 가능 정보 없음: " + ", ".join(notes_unknown)
    return worst, None
