"""병원 순위 산출: 안전 필터 → 수용 확률 → 도착 시간 → 설명.

1. 후보: 현재 위치에서 가까운 CANDIDATE_POOL 곳.
2. 안전 필터(algorithm.safety_filter): 도착 시각에 이 환자가 불가·기존 환자만인 병원은 뺀다.
   점수 계산 전에 거르므로 확률이 아무리 높아도 다시 들어오지 않는다.
3. 수용 확률(algorithm.acceptance): 도착 시점 만실 확률 p_full 로
   accept_prob = (1 - p_full) × (1 - 메시지 위험). 메시지 위험은 '어려움'만 0.5 (나머지는 이미 빠짐).
   도착 시간은 algorithm.eta: 카카오 길찾기 실제 주행 시간, 안 되면 직선거리 추정(estimate_eta_min)으로 대체.
4. 순위: 비용 = 도착 시간(분) + PENALTY_MIN × (1 - accept_prob) 이 작은 순.
   PENALTY_MIN 은 거절당했을 때 잃는 시간이다. 최종 재생 평가(forecast.evaluate_ranking)에서 30·60 을 비교해 60 을 쓴다.
   NDCG@5 는 같고, 1순위가 도착 시 만실인 비율이 0.23% → 0.13% 로 줄며 도착 시간은 +0.03분.
   중증도별 규칙 (severity_cost):
   - 급한 환자(KTAS 1~2, URGENT_KTAS): '진료 가능'이 먼저다. 메시지·필요 장비(algorithm.capability)로 진료가
     안 되면 PENALTY_MIN 을 그대로 물리고, 병상 만실 위험에는 URGENT_BED_PENALTY_MIN 만 물린다.
     급한 환자는 응급실 병상이 차 있어도 소생실 등에서 받는 경우가 많다고 보고, 가깝고 진료되는 병원을 앞에 둔다.
   - 경증(KTAS 4~5): 병상 여유가 먼저다. 만실 위험에 PENALTY_MIN, 그리고 가용 병상이 MARGIN_TARGET_BEDS 보다
     적으면 최대 MARGIN_MAX_MIN 분을 더한다 (자리가 넉넉한 병원을 위해 조금 더 간다).
   cost = 도착 + PENALTY_MIN × (1 - 진료 가능) + 병상 벌점 × 진료 가능 × p_full (+ 경증 여유 벌점).
   병상 벌점이 PENALTY_MIN 이면 위의 비용 식과 같다.
5. 설명(algorithm.explain): 모델 기여도(SHAP)를 넘겨 문장을 만든다. 순위는 바꾸지 않는다.
   만실 위험이 EXPLAIN_MIN_P_FULL 미만이면 기여도를 넘기지 않는다 (확률이 거의 1인데 '낮춘 요인'이 나오면 헷갈림).
   보여주는 확률은 DISPLAY_MAX_PROB 로 자른다 (보정 전 모델이 100% 를 말하지 않게). 순위는 자르기 전 값으로 정한다.

mode=ai: 모델이 있고 병상 수집이 최근(acceptance.FRESH_MIN 이내)이며 후보의 절반 이상을 예측했을 때.
예측이 없는 병원(병상 정보가 오래됐거나 비정상)은 만실 확률을 모름(UNKNOWN_P_FULL 0.5)으로 보고 비용을 매기며
accept_prob 는 비워 둔다. 오래된 병상값이 '여유'로 보여도 믿지 않는다 (예전에는 그 값으로 추정해 앞 순위에 오기도 했다).
비용이 약 30분 늘어 보통은 예측이 있는 병원들 뒤로 가지만, 만실이 거의 확실한 병원보다는 앞에 온다.
조건이 안 되면 mode=fallback: 병상 있는 곳 거리순, 경고 문구.

쏠림 방지: 우리 앱이 최근 CROWD_WINDOW_MIN 분 동안 그 병원을 1순위로 추천한 수 ÷ 지금 가용 병상(최소 1) = 부하.
KTAS 3~5 환자의 mode=ai(비용 공식 순위)에만 비용 CROWD_MAX_MIN × min(부하, 1) 분을 더한다.
더하는 값이 최대 CROWD_MAX_MIN 분이라서 비용(도착 시간 기준) 차이가 그 안인 병원끼리만 순서가 바뀐다.
KTAS 1~2 는 가장 좋은 병원으로 바로 보낸다. 추천 기록은 모든 요청의 1순위를 남긴다 (store.recommendations).

확신 낮음(Conformal, forecast.conformal): mode=ai 인데 1순위 병원의 도착 시 만실 확률이 conformal 상한 이상이거나
1순위에 모델 예측이 없으면 LOW_CONFIDENCE_NOTE 경고를 붙인다. 순서와 mode 는 바꾸지 않는다.
재생 시뮬레이션(11/22~25, 환자 15,000명)에서 이런 요청은 1.0% 였고, 그 요청들에서도 비용 공식 순서가
거리·병상순보다 총 소요 시간이 2.2분 짧았다 (95% 구간 0.6~3.9분). 그래서 fallback 으로 바꾸지 않고 경고만 한다.
"""
import logging
import math
from datetime import datetime, timedelta

from algorithm import acceptance, capability, safety_filter
from algorithm import eta as road_eta
from algorithm.errors import DataUnavailableError
from algorithm.explain import explain
from contracts.schemas import RankedHospital, RecommendationMode, RecommendationResult, accept_level
from egen import store

log = logging.getLogger(__name__)

CANDIDATE_POOL = 30          # 가까운 순으로 이만큼 뽑은 뒤 정렬
ROAD_FACTOR = 1.3            # 직선거리 → 도로거리 보정
AVG_SPEED_KMH = 40           # 추정 ETA 가정 (도심). 추천은 algorithm.eta(카카오 길찾기)를 쓰고 안 될 때만 이 추정. 재생 평가는 이 추정
CITY_ROAD_KM = 13.0          # 도로거리 13km(= 직선 10km, 카카오 길찾기 반경)까지는 도심 속도. 그 안의 추정은 예전과 같다
FAR_SPEED_KMH = 70           # 그 너머는 국도·고속도로 평균 속도. 40 으로 두면 영월→원주가 96분처럼 지나치게 길었다
PENALTY_MIN = 60
MESSAGE_RISK = {"어려움": 0.5}
MIN_PREDICTED_RATIO = 0.5    # 후보 중 이 비율 이상을 예측해야 mode=ai
UNKNOWN_P_FULL = 0.5
DISPLAY_MAX_PROB = 0.99
EXPLAIN_MIN_P_FULL = 0.05
CROWD_WINDOW_MIN = 30        # 추천받은 환자가 도착해 병상값에 반영되기 전까지로 잡은 시간
CROWD_MAX_MIN = 5
CROWD_KTAS = {3, 4, 5}
ACCEPTANCE_FRESH_MIN = 30    # 질환 수용 가능 정보가 이보다 오래되면 쓰지 않는다 (capability.disease_factor)
URGENT_KTAS = {1, 2}         # 진료 가능 우선 (KTAS 3 은 병상 벌점 PENALTY_MIN: 12/5 200건 평가에서 만실 도착 4.2% → 0%)
MILD_KTAS = {4, 5}           # 병상 여유 우선
URGENT_BED_PENALTY_MIN = 20  # 급한 환자의 만실 위험 벌점 (분)
MARGIN_TARGET_BEDS = 5       # 경증: 이만큼 병상이 남아 있으면 여유 벌점 없음
MARGIN_MAX_MIN = 10          # 경증: 병상 0 일 때 더하는 최대 분
FALLBACK_WARNING = (
    "AI 예측 모델 준비 중입니다. 가용 병상이 있는 가까운 병원 순으로 보여드립니다. "
    "출발 전 병원에 전화로 수용 가능 여부를 확인하세요."
)
EXCLUDED_NOTE = "응급 메시지상 이 환자를 받기 어려운 병원 {n}곳은 목록에서 뺐습니다."
LOW_CONFIDENCE_NOTE = "1순위 병원도 도착할 때 병상이 없을 수 있습니다. 출발 전 전화로 확인하세요."
ALL_EXCLUDED_NOTE = "가까운 병원이 모두 응급 메시지상 이 환자를 받기 어렵다고 알렸습니다. 반드시 전화로 확인하세요."


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def estimate_parts(distance_km: float) -> tuple[float, float]:
    """직선거리 추정 이동 시간 (분)을 (도심 구간, 먼 구간)으로 나눈다.
    algorithm.eta 는 카카오 합의 비율(도심 교통)을 도심 구간에만 곱한다."""
    road = distance_km * ROAD_FACTOR
    city = min(road, CITY_ROAD_KM) / AVG_SPEED_KMH * 60
    far = max(0.0, road - CITY_ROAD_KM) / FAR_SPEED_KMH * 60
    return city, far


def estimate_eta_min(distance_km: float) -> int:
    return max(1, round(sum(estimate_parts(distance_km))))


def cost(eta_min: float, accept_prob: float, penalty: float = PENALTY_MIN) -> float:
    return eta_min + penalty * (1 - accept_prob)


def margin_min(beds: int | float | None) -> float:
    """경증 병상 여유 벌점: 가용 병상이 MARGIN_TARGET_BEDS 보다 적을수록 크다. 모르면 최대."""
    if beds is None or beds != beds:   # None 또는 NaN
        return float(MARGIN_MAX_MIN)
    return MARGIN_MAX_MIN * max(0.0, 1 - max(beds, 0) / MARGIN_TARGET_BEDS)


def severity_cost(eta_min: float, p_full: float, treat: float, ktas: int, beds: int | float | None,
                  penalty: float = PENALTY_MIN, urgent_bed_penalty: float = URGENT_BED_PENALTY_MIN) -> float:
    """중증도별 비용. treat = 진료 가능 정도 (메시지 위험·장비), p_full = 도착 시 만실 확률.
    penalty·urgent_bed_penalty 는 재생 평가에서 값을 바꿔 비교할 때만 넘긴다."""
    return sum(cost_parts(eta_min, p_full, treat, ktas, beds, penalty, urgent_bed_penalty).values())


def cost_parts(eta_min: float, p_full: float, treat: float, ktas: int, beds: int | float | None,
               penalty: float = PENALTY_MIN, urgent_bed_penalty: float = URGENT_BED_PENALTY_MIN) -> dict[str, float]:
    """severity_cost 의 항목별 값 (분): 이동, 진료 불가 벌점, 만실 벌점, 병상 여유 벌점(경증만)."""
    bed_penalty = urgent_bed_penalty if ktas in URGENT_KTAS else penalty
    return {
        "eta": float(eta_min),
        "treat": penalty * (1 - treat),
        "full": bed_penalty * treat * p_full,
        "margin": margin_min(beds) if ktas in MILD_KTAS else 0.0,
    }


def _estimated_p_full(beds: int | None) -> float:
    """모델 예측이 없을 때 지금 병상으로 추정한 만실 확률."""
    if beds is None:
        return UNKNOWN_P_FULL
    return 1.0 if beds <= 0 else 0.0


def rank_hospitals(
    lat: float,
    lon: float,
    ktas: int,
    departments: list[str],
    conditions: list[str],
    limit: int,
    age: int | None = None,
    patient_conditions: list[str] | None = None,
) -> RecommendationResult:
    """현재 위치와 환자 상태로 병원 순위를 산출한다.

    departments, conditions, patient_conditions 는 응급 메시지의 줄(진료과·질환·조건)과 환자를 맞추는 데 쓴다.
    age 는 문구의 나이 기준(예: '3개월 이하 소아 불가')과 비교한다.

    신뢰도가 낮으면 mode=fallback, accept_prob=None, warning 에 안내 문구를 채운다.
    hospitals 는 rank 오름차순, 최대 limit 개.
    """
    now = store.now_kst()
    with store.connect() as conn:
        states = store.current_hospital_states(conn)
        if not states:
            raise DataUnavailableError("수집된 병상 데이터가 없습니다. 수집기를 실행하세요.")

        nearest = sorted(states, key=lambda s: haversine_km(lat, lon, s["lat"], s["lon"]))[:CANDIDATE_POOL]
        hpids = [s["hpid"] for s in nearest]
        notices = store.active_messages(conn, hpids)
        message_rows = store.active_message_rows(conn, hpids)
        recent = store.recent_recommendations(conn, store.iso(now - timedelta(minutes=CROWD_WINDOW_MIN)), hpids)
        acceptance_raw = store.current_disease_acceptance(conn, store.iso(now - timedelta(minutes=ACCEPTANCE_FRESH_MIN)))

    # 1·2. 안전 필터: 도착 시각 기준으로 판정 (시간 조건이 있는 메시지 때문)
    dist = {s["hpid"]: haversine_km(lat, lon, s["lat"], s["lon"]) for s in nearest}
    eta = {h: e.minutes for h, e in road_eta.eta_minutes(lat, lon, nearest, now).items()}
    local_now = now.replace(tzinfo=None)
    verdicts = safety_filter.verdicts(message_rows, departments, conditions, patient_conditions,
                                      {h: local_now + timedelta(minutes=m) for h, m in eta.items()}, age=age)
    allowed = [s for s in nearest if not verdicts.get(s["hpid"], safety_filter.Verdict()).excluded]
    n_excluded = len(nearest) - len(allowed)
    notes = [EXCLUDED_NOTE.format(n=n_excluded)] if n_excluded else []
    if not allowed:   # 모두 빠지면 빈 목록 대신 그대로 보여주고 경고한다
        allowed, notes = nearest, [ALL_EXCLUDED_NOTE]

    # 3. 수용 확률
    preds = acceptance.predict_accept_prob({s["hpid"]: eta[s["hpid"]] for s in allowed})
    ai = len(preds) >= MIN_PREDICTED_RATIO * len(allowed)

    def message_risk(h: str) -> float:
        return MESSAGE_RISK.get(verdicts.get(h, safety_filter.Verdict()).status, 0.0)

    needed = capability.required(conditions, patient_conditions)
    missing = {s["hpid"]: capability.missing(needed, capability.from_status(s)) for s in allowed}
    disease = {s["hpid"]: capability.disease_factor(conditions, (acceptance_raw or {}).get(s["hpid"]),
                                                    acceptance_raw is not None) for s in allowed}

    def p_full_of(s) -> float:
        h = s["hpid"]
        return preds[h].p_full if h in preds else UNKNOWN_P_FULL   # 예측이 없으면 병상값을 믿지 않는다

    def treat(s) -> float:
        h = s["hpid"]
        return (1 - message_risk(h)) * capability.factor(missing[h]) * disease[h][0]

    def accept_prob(s) -> float:
        return (1 - p_full_of(s)) * treat(s)

    def crowd_min(s) -> float:
        if ktas not in CROWD_KTAS:
            return 0.0
        return CROWD_MAX_MIN * crowd_load(recent.get(s["hpid"], 0), s["hvec"])

    # 4. 순위
    if ai:
        ordered = sorted(allowed, key=lambda s: (severity_cost(eta[s["hpid"]], p_full_of(s), treat(s), ktas, s["hvec"])
                                                 + crowd_min(s), dist[s["hpid"]]))
        top = preds.get(ordered[0]["hpid"])
        if top is None or top.confident is False:
            notes.append(LOW_CONFIDENCE_NOTE)
        mode, warning = RecommendationMode.ai, " ".join(notes) or None
    else:
        def sort_key(s):   # 병상 있는 곳 먼저, 그 안에서 이동 시간 + 진료 불가 벌점 (장비·질환 수용·메시지는 예측 없이도 유효)
            has_beds = s["hvec"] is not None and s["hvec"] > 0
            return (not has_beds, eta[s["hpid"]] + PENALTY_MIN * (1 - treat(s)), dist[s["hpid"]])
        ordered = sorted(allowed, key=sort_key)
        mode, warning = RecommendationMode.fallback, " ".join([FALLBACK_WARNING, *notes])

    # 5. 응답과 설명
    hospitals = []
    for rank, s in enumerate(ordered[:limit], start=1):
        h = s["hpid"]
        age_min = int((now - datetime.fromisoformat(s["hvidate"])).total_seconds() // 60)
        shown = round(min(accept_prob(s), DISPLAY_MAX_PROB), 3) if ai and h in preds else None
        item = RankedHospital(
            rank=rank,
            hpid=h,
            name=s["name"],
            tel=s["er_tel"] or s["tel"],
            er_tel=s["er_tel"] or None,
            lat=s["lat"],
            lon=s["lon"],
            distance_km=round(dist[h], 2),
            eta_min=eta[h],
            accept_prob=shown,
            accept_level=accept_level(shown),
            beds_available=s["hvec"],
            data_age_min=max(0, age_min),
        )
        item.notices, item.relevant_notices = split_notices(
            notices.get(h, []), verdicts.get(h, safety_filter.Verdict()).messages,
            [capability.notice(missing[h]), disease[h][1]])
        if ai:
            parts = cost_parts(eta[h], p_full_of(s), treat(s), ktas, s["hvec"])
            parts["crowd"] = crowd_min(s)
            item.cost = {k: round(v, 2) for k, v in parts.items()}
        risky = ai and h in preds and preds[h].p_full >= EXPLAIN_MIN_P_FULL
        contributions = preds[h].contributions if risky else None
        item.reason = explain(item, ktas, departments, conditions, contributions)
        hospitals.append(item)

    if hospitals:
        _record(now, hospitals[0].hpid, ktas, lat, lon)
    return RecommendationResult(mode=mode, warning=warning, hospitals=hospitals)


def split_notices(notices: list[str], affecting, own_notices) -> tuple[list[str], list[str]]:
    """(환자 관련을 앞으로 옮긴 전체 알림, 환자 관련 알림).

    notices 는 store.active_messages 형태('[질환명] 원문'), affecting 은 판정 메시지 원문이라 끝부분으로 맞춘다.
    """
    relevant = [n for n in notices if any(n == m or n.endswith("] " + m) for m in affecting)]
    relevant[:0] = [n for n in own_notices if n]   # 서버가 만든 알림(필요 장비·질환 수용)이 맨 앞
    return relevant + [n for n in notices if n not in relevant], relevant


def crowd_load(recent: int, beds: int | None) -> float:
    """최근 1순위 추천 수 ÷ 가용 병상(최소 1), 1 에서 자른다."""
    return min(recent / max(beds or 0, 1), 1.0)


def area_of(lat: float, lon: float) -> str:
    """약 1km 칸 이름. 정확한 위치는 남기지 않는다."""
    return f"{lat:.2f},{lon:.2f}"


def _record(now: datetime, hpid: str, ktas: int, lat: float, lon: float) -> None:
    try:
        with store.connect() as conn:
            store.log_recommendation(conn, store.iso(now), hpid, ktas, area_of(lat, lon))
    except Exception:          # 기록 실패로 추천 응답을 막지 않는다
        log.warning("추천 기록 실패", exc_info=True)
