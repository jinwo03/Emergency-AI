"""도착 시간(ETA): 카카오모빌리티 다중 목적지 길찾기 API, 안 되면 직선거리 추정으로 자동 대체.

두 층으로 나뉜다.
- fetch_durations: API 한 번 호출 → 목적지별 주행 시간(초). 캐시·대체 없음, 요청 전체 실패는 EtaApiError.
  (2단계 ETA 수집 스크립트가 그대로 재사용한다)
- eta_minutes: 추천에서 쓰는 쪽. 백오프, 일부 실패 보정. 어떤 경우에도 예외를 밖으로 던지지 않는다.
  **캐시 없음, 매 요청 실시간 호출.** 카카오 운영정책(제5조 20호)상 API 결과 저장·캐싱이 허용되지 않는다
  (docs/22 참고). 합의 비율도 그 요청 안에서 계산하고 버린다.

일부 목적지만 실패할 때 (반경 10km 밖이면 그 route 만 result_code 304):
추정식은 교통을 몰라 실제보다 체계적으로 짧다. 그대로 섞으면 추정치를 받은 병원이 부당하게 앞으로 온다.
그래서 같은 요청의 성공분으로 합의 비율 Σ(API 분) / Σ(연속 추정 분) 을 구해 실패분의 추정에 곱한다
(source=estimate_scaled). 비율은 추정의 도심 구간(도로 13km 까지)에만 곱하고, 그 너머 국도·고속도로 구간은
ranking.FAR_SPEED_KMH 추정을 그대로 더한다 (도심 정체 비율을 고속도로에까지 곱하면 먼 병원이 지나치게 늦게 나온다). 합의 비율은 긴 이동에 가중치가 실려, 실패하는 먼 병원을 덜 과대추정한다.
직선 RATIO_MIN_KM 미만 성공분은 분모가 너무 작아 빼고, 남은 성공이 MIN_SUCCESS_FOR_SCALE 곳 미만이면
그 요청은 전부 추정으로 한다 (몇 곳만 API 값이고 나머지가 짧은 추정인 상태가 가장 편향이 크다).

요청 전체가 실패하면 전부 원래 추정 = 현행 서비스·재생 평가(ranking.estimate_eta_min)와 같은 동작.

출발지는 환자 현재 위치이므로 카카오(외부)에는 소수 ORIGIN_DECIMALS 자리(약 100m)로 낮춰 보낸다.
로그에는 출처별 개수, 지연, ranking.area_of(약 1km 칸)만 남긴다. 입력 위경도·키·API 결과값(분, 비율)은 남기지 않는다.
"""
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

log = logging.getLogger(__name__)

API_URL = "https://apis-navi.kakaomobility.com/v1/destinations/directions"
KEY_ENV = "KAKAO_REST_API_KEY"
MAX_RADIUS_M = 10000          # 실측 상한. 넘기면 목적지별 결과가 아니라 요청 전체가 실패한다 (code -2)
                              # 반경은 직선거리 기준 (실측: 직선 9.93km 성공, 10.40km 부터 304)
MAX_DESTINATIONS = 30         # 실측 상한. 31곳이면 HTTP 400 {"code": -2, "msg": "destinations must be between 1 and 30"}
PRIORITY = "TIME"
CONNECT_TIMEOUT_S = 0.5       # 추천은 동기 처리. 최악 약 2.5초 뒤 추정으로 대체, 재시도 없음
READ_TIMEOUT_S = 2.0          # 실측 30곳 지연: 첫 호출 1.24초, 이후 0.9~1.0초. 1.5초는 여유가 0.3~0.5초뿐이었다
MIN_SUCCESS_FOR_SCALE = 5
RATIO_MIN_KM = 1.0
ORIGIN_DECIMALS = 3           # 개인정보: 출발지 = 환자 현재 위치. 외부(카카오)로는 약 100m 정밀도로만 보낸다 (ETA 차이 1분 미만)
BACKOFF = {                               # 이 오류 뒤에는 그 시간 동안 API 를 부르지 않고 바로 추정 (API 결과 저장 아님)
    "timeout": timedelta(seconds=60),
    "conn": timedelta(seconds=60),
    "http5xx": timedelta(seconds=60),
    "auth": timedelta(minutes=10),
    "rate": timedelta(minutes=10),
}


@dataclass(frozen=True)
class Eta:
    minutes: int     # 최소 1 (RankedHospital.eta_min 이 int)
    source: str      # "api" | "estimate" | "estimate_scaled"


class EtaApiError(Exception):
    """요청 전체 실패. kind: timeout | conn | http5xx | auth | rate | request | format"""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


# ── API 계층 ─────────────────────────────────────────────────────────────

_local = threading.local()    # 요청이 스레드풀에서 돌므로 Session 은 스레드마다 하나


def _new_session() -> requests.Session:
    s = requests.Session()
    s.headers["Content-Type"] = "application/json"
    return s


def _session() -> requests.Session:
    s = getattr(_local, "session", None)
    if s is None:
        s = _local.session = _new_session()
    return s


def request_body(origin: tuple[float, float], dests: list[tuple[str, float, float]]) -> dict:
    """origin=(lat, lon), dests=[(key, lat, lon)]. 카카오는 x=경도, y=위도 — 순서를 바꾸는 곳은 여기뿐이다."""
    lat, lon = origin
    return {
        "origin": {"x": lon, "y": lat},
        "destinations": [{"x": d_lon, "y": d_lat, "key": k} for k, d_lat, d_lon in dests],
        "radius": MAX_RADIUS_M,
        "priority": PRIORITY,
    }


def fetch_durations(api_key: str, origin: tuple[float, float], dests: list[tuple[str, float, float]],
                    session: requests.Session | None = None) -> dict[str, int | None]:
    """목적지 key → 주행 시간(초). 그 목적지만 실패하면 None. 요청 전체 실패는 EtaApiError."""
    try:
        resp = (session or _session()).post(
            API_URL,
            json=request_body(origin, dests),
            headers={"Authorization": f"KakaoAK {api_key}"},
            timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S),
        )
    except requests.Timeout as e:
        raise EtaApiError("timeout", type(e).__name__) from None
    except requests.RequestException as e:
        raise EtaApiError("conn", type(e).__name__) from None

    status = resp.status_code
    if status in (401, 403):
        raise EtaApiError("auth", f"HTTP {status}")
    if status == 429:
        raise EtaApiError("rate", "HTTP 429")
    if status >= 500:
        raise EtaApiError("http5xx", f"HTTP {status}")
    try:
        body = resp.json()
    except ValueError:
        raise EtaApiError("format", f"JSON 아님 (HTTP {status})") from None
    if not isinstance(body, dict):
        raise EtaApiError("format", "본문이 객체가 아님")
    # 요청 전체 오류는 {"code": -2, "msg": ...} 모양 (실측 HTTP 400). 상태코드에 기대지 않고 본문으로 판정한다
    if "routes" not in body:
        if "code" in body:
            raise EtaApiError("request", f"code={body.get('code')} msg={body.get('msg')}")
        raise EtaApiError("format", "routes 없음")
    routes = body["routes"]
    if not isinstance(routes, list):
        raise EtaApiError("format", "routes 가 목록이 아님")

    wanted = {k for k, _, _ in dests}
    out: dict[str, int | None] = dict.fromkeys(wanted)
    for r in routes:
        if not isinstance(r, dict) or r.get("key") not in wanted:
            continue
        out[r["key"]] = _route_seconds(r)
    return out


def _route_seconds(route: dict) -> int | None:
    if route.get("result_code") != 0:
        return None
    summary = route.get("summary")
    sec = summary.get("duration") if isinstance(summary, dict) else None
    if isinstance(sec, bool) or not isinstance(sec, (int, float)) or not math.isfinite(sec) or sec < 0:
        return None
    return int(sec)


# ── 서비스 계층 ──────────────────────────────────────────────────────────

_lock = threading.Lock()
_backoff_until: datetime | None = None
_warned_no_key = False


def reset_state() -> None:
    """백오프·경고 상태·스레드별 Session 을 비운다 (테스트용)."""
    global _backoff_until, _warned_no_key, _local
    with _lock:
        _backoff_until = None
        _warned_no_key = False
        _local = threading.local()


def to_minutes(seconds: float) -> int:
    return max(1, round(seconds / 60))


def eta_minutes(lat: float, lon: float, hospitals: list[dict], now: datetime) -> dict[str, Eta]:
    """hpid → Eta. hospitals 는 hpid, lat, lon 을 가진 dict. 예외를 던지지 않는다."""
    try:
        return _eta_minutes(lat, lon, hospitals, now)
    except Exception:
        log.warning("ETA 계산 실패, 전부 추정으로 대체", exc_info=True)
        return _estimates(lat, lon, hospitals)


def _estimates(lat, lon, hospitals) -> dict[str, Eta]:
    # ranking 이 이 모듈을 import 하므로 순환을 피해 함수 안에서 가져온다 (estimate_eta_min 은 옮기지 않는다)
    from algorithm.ranking import estimate_eta_min, haversine_km
    return {h["hpid"]: Eta(estimate_eta_min(haversine_km(lat, lon, h["lat"], h["lon"])), "estimate")
            for h in hospitals}


def _eta_minutes(lat, lon, hospitals, now) -> dict[str, Eta]:
    global _backoff_until, _warned_no_key
    from algorithm.ranking import area_of, estimate_eta_min, estimate_parts, haversine_km

    if not hospitals:
        return {}
    area = area_of(lat, lon)
    key = os.getenv(KEY_ENV, "").strip()
    if not key:
        with _lock:
            warn, _warned_no_key = not _warned_no_key, True
        if warn:
            log.warning("%s 가 없어 ETA 를 직선거리로 추정합니다", KEY_ENV)
        return _estimates(lat, lon, hospitals)

    hpids = [h["hpid"] for h in hospitals]
    with _lock:
        if _backoff_until is not None and now < _backoff_until:
            return _estimates(lat, lon, hospitals)

    t0 = time.perf_counter()
    try:
        origin = (round(lat, ORIGIN_DECIMALS), round(lon, ORIGIN_DECIMALS))   # 직선거리·추정은 원래 좌표로 계산
        # 넘치면 요청 전체가 실패하므로 앞(ranking 은 가까운 순으로 준다) 30곳만 보내고, 나머지는 실패분으로 보정한다
        seconds = fetch_durations(key, origin, [(h["hpid"], h["lat"], h["lon"]) for h in hospitals[:MAX_DESTINATIONS]])
    except EtaApiError as e:
        ms = round((time.perf_counter() - t0) * 1000)
        wait = BACKOFF.get(e.kind)
        if wait is not None:
            with _lock:
                _backoff_until = now + wait
        if e.kind == "auth":
            msg = "카카오 길찾기 권한 오류 (키 또는 카카오모빌리티 API 권한 미승인)"
        elif e.kind == "rate":
            msg = "카카오 길찾기 호출 한도 초과 (429)"
        else:
            msg = "카카오 길찾기 요청 실패"
        log.warning("%s: %s, %dms, 전부 추정%s", msg, e, ms,
                    f", {int(wait.total_seconds())}초 동안 호출 안 함" if wait else "")
        return _estimates(lat, lon, hospitals)
    ms = round((time.perf_counter() - t0) * 1000)

    # 직선거리는 원래 입력 좌표 기준 (ranking 의 distance_km·추정과 같게)
    dist = {h["hpid"]: haversine_km(lat, lon, h["lat"], h["lon"]) for h in hospitals}
    parts = {h: estimate_parts(d) for h, d in dist.items()}   # (도심 분, 먼 구간 분)
    est_cont = {h: p[0] for h, p in parts.items()}             # 합의 비율은 도심 구간에만
    ok = {h: s for h, s in seconds.items() if s is not None}
    failed = [h for h in hpids if seconds.get(h) is None]

    if not failed:
        result = {h: Eta(to_minutes(ok[h]), "api") for h in hpids}
    else:
        pool = [h for h in ok if dist[h] >= RATIO_MIN_KM]
        if len(pool) >= MIN_SUCCESS_FOR_SCALE:
            ratio = sum(ok[h] / 60 for h in pool) / sum(est_cont[h] for h in pool)
            result = {h: Eta(to_minutes(ok[h]), "api") if h in ok
                      else Eta(max(1, round(est_cont[h] * ratio + parts[h][1])), "estimate_scaled") for h in hpids}
        else:
            result = {h: Eta(estimate_eta_min(dist[h]), "estimate") for h in hpids}

    counts = {src: sum(e.source == src for e in result.values()) for src in ("api", "estimate_scaled", "estimate")}
    log.info("ETA area=%s api=%d scaled=%d estimate=%d %dms", area, counts["api"],
             counts["estimate_scaled"], counts["estimate"], ms)
    return result
