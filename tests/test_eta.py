"""algorithm.eta — HTTP 는 전부 가짜 Session. 응답 모양은 2026-12-01 실측 그대로 (result_code 304 는 summary 키 없음)."""
import logging
import statistics
from datetime import timedelta

import pytest
import requests

import algorithm
from algorithm import acceptance, eta, ranking
from algorithm.acceptance import Prediction
from algorithm.eta import Eta
from egen import store

LAT, LON = 37.4979, 127.0276          # 강남역
OUT_MSG = "다중 목적지: 목적지가 설정한 길 찾기 반경 범위를 벗어남"
REQ_ERR = {"code": -2, "msg": "radius should not be greater than 10000"}


def hosp(hpid, dlat, dlon=0.0):
    return {"hpid": hpid, "lat": LAT + dlat, "lon": LON + dlon}


def ok(key, sec, meters=1000):
    return {"key": key, "result_code": 0, "summary": {"distance": meters, "duration": sec}}


def out(key):
    return {"key": key, "result_code": 304, "result_msg": OUT_MSG}


def km(h):
    return ranking.haversine_km(LAT, LON, h["lat"], h["lon"])


def est_cont(h):
    return ranking.estimate_parts(km(h))[0]      # 도심 구간 (합의 비율을 곱하는 부분)


class FakeResp:
    def __init__(self, status=200, body=None, broken=False):
        self.status_code, self._body, self._broken = status, body, broken

    def json(self):
        if self._broken:
            raise requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)
        return self._body


class FakeSession:
    def __init__(self):
        self.calls = []
        self.reply = FakeResp(200, {"routes": []})

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply

    def routes(self, *routes):
        self.reply = FakeResp(200, {"routes": list(routes)})


@pytest.fixture
def api(monkeypatch):
    eta.reset_state()
    monkeypatch.setenv(eta.KEY_ENV, "test-key")
    s = FakeSession()
    monkeypatch.setattr(eta, "_new_session", lambda: s)
    yield s
    eta.reset_state()


@pytest.fixture
def now():
    return store.now_kst()


# 1
def test_no_key_estimates_without_http(monkeypatch, now, caplog):
    eta.reset_state()
    monkeypatch.setenv(eta.KEY_ENV, "")
    monkeypatch.setattr(eta, "_new_session", lambda: pytest.fail("키가 없는데 Session 을 만들었다"))
    hs = [hosp("H1", 0.01), hosp("H2", 0.05)]
    with caplog.at_level(logging.WARNING, logger="algorithm.eta"):
        r1 = eta.eta_minutes(LAT, LON, hs, now)
        r2 = eta.eta_minutes(LAT, LON, hs, now)
    assert r1 == r2 == {h["hpid"]: Eta(ranking.estimate_eta_min(km(h)), "estimate") for h in hs}
    assert sum(eta.KEY_ENV in m for m in caplog.messages) == 1


# 2
def test_api_seconds_to_minutes(api, now):
    api.routes(ok("H1", 1500), ok("H2", 30))
    r = eta.eta_minutes(LAT, LON, [hosp("H1", 0.05), hosp("H2", 0.001)], now)
    assert r == {"H1": Eta(25, "api"), "H2": Eta(1, "api")}


# 3
def test_request_body_x_is_lon(api, now):
    hs = [hosp("A1100010", 0.01, 0.06), hosp("A1100015", -0.005, 0.02)]
    api.routes(ok("A1100010", 600), ok("A1100015", 300))
    eta.eta_minutes(LAT, LON, hs, now)
    (call,) = api.calls
    body = call["json"]
    # 개인정보: 환자 위치는 소수 3자리(약 100m)로만 외부에 보낸다
    assert body["origin"] == {"x": round(LON, 3), "y": round(LAT, 3)} == {"x": 127.028, "y": 37.498}
    assert all(len(repr(v).split(".")[1]) <= 3 for v in body["origin"].values())
    assert {d["key"]: (d["x"], d["y"]) for d in body["destinations"]} == {h["hpid"]: (h["lon"], h["lat"]) for h in hs}
    assert all(126 < d["x"] < 128 and 37 < d["y"] < 38 for d in body["destinations"])   # 서울: 경도 127, 위도 37.5
    assert body["radius"] <= 10000
    assert body["priority"] == "TIME"
    assert call["headers"]["Authorization"] == "KakaoAK test-key"
    assert call["timeout"] == (eta.CONNECT_TIMEOUT_S, eta.READ_TIMEOUT_S)
    assert sum(call["timeout"]) <= 2.5          # 동기 추천의 최악 대기


# 4a — 성공 5곳(1km 이상) + 304 1곳 → 그 병원만 합의 비율로 보정
FAR = [hosp(f"H{i}", d) for i, d in enumerate((0.015, 0.02, 0.025, 0.03, 0.085))]   # 약 1.7~9.5km, 먼 곳 하나
OUTSIDE = hosp("OUT", 0.12)                               # 약 13km → 304
TINY = hosp("TINY", 0.005)                                # 약 0.56km → 비율 계산에서 제외


def far_seconds():
    return {h["hpid"]: round(est_cont(h) * 60 * 2 + 600) for h in FAR}   # 고정 10분: 짧을수록 비율이 큼


def expected_scaled(sec: dict):
    ratio = sum(s / 60 for s in sec.values()) / sum(est_cont(h) for h in FAR)
    return max(1, round(est_cont(OUTSIDE) * ratio + ranking.estimate_parts(km(OUTSIDE))[1]))


def test_partial_failure_scales_by_sum_ratio(api, now):
    sec = far_seconds()
    api.routes(*[ok(h, s) for h, s in sec.items()], out("OUT"))
    r = eta.eta_minutes(LAT, LON, [*FAR, OUTSIDE], now)
    assert r["OUT"] == Eta(expected_scaled(sec), "estimate_scaled")
    assert r["OUT"].minutes > ranking.estimate_eta_min(km(OUTSIDE))
    median = statistics.median(sec[h["hpid"]] / 60 / est_cont(h) for h in FAR)
    assert r["OUT"].minutes != round(est_cont(OUTSIDE) * median + ranking.estimate_parts(km(OUTSIDE))[1])      # 중앙값이 아니라 합의 비율
    assert all(r[h] == Eta(eta.to_minutes(s), "api") for h, s in sec.items())


def test_under_1km_success_excluded_from_ratio(api, now):
    sec = far_seconds()
    api.routes(*[ok(h, s) for h, s in sec.items()], ok("TINY", 3000), out("OUT"))   # TINY 가 들어가면 비율이 크게 뜀
    r = eta.eta_minutes(LAT, LON, [TINY, *FAR, OUTSIDE], now)
    assert r["OUT"] == Eta(expected_scaled(sec), "estimate_scaled")
    assert r["TINY"] == Eta(50, "api")


def test_sends_at_most_30_destinations(api, now):
    hs = [hosp(f"H{i:02d}", 0.002 * (i + 1)) for i in range(32)]     # 31·32번째는 보내지 않는다
    api.routes(*[ok(h["hpid"], 600) for h in hs[:30]])
    r = eta.eta_minutes(LAT, LON, hs, now)
    assert len(api.calls[0]["json"]["destinations"]) == eta.MAX_DESTINATIONS == 30
    assert sum(e.source == "api" for e in r.values()) == 30
    assert r["H30"].source == r["H31"].source == "estimate_scaled"


# 4b
def test_few_successes_after_exclusion_all_estimate(api, now):
    sec = far_seconds()
    four = FAR[:4]
    api.routes(*[ok(h["hpid"], sec[h["hpid"]]) for h in four], ok("TINY", 300), out("OUT"))   # 성공 5곳이지만 1km 이상은 4곳
    hs = [TINY, *four, OUTSIDE]
    r = eta.eta_minutes(LAT, LON, hs, now)
    assert r == {h["hpid"]: Eta(ranking.estimate_eta_min(km(h)), "estimate") for h in hs}


# 5
@pytest.mark.parametrize("reply", [
    requests.Timeout("read timed out"),
    requests.ConnectionError("refused"),
    FakeResp(500, {"msg": "internal"}),
    FakeResp(403, {"code": -5, "msg": "forbidden"}),
    FakeResp(401, {}),
    FakeResp(429, {}),
    FakeResp(200, broken=True),
    FakeResp(200, REQ_ERR),
    FakeResp(400, REQ_ERR),
    FakeResp(200, {"routes": {"key": "H1"}}),
    FakeResp(200, ["routes"]),
], ids=["timeout", "conn", "500", "403", "401", "429", "broken_json", "code-2_200", "code-2_400",
        "routes_dict", "list_body"])
def test_whole_failure_all_estimate(api, now, reply, caplog):
    api.reply = reply
    hs = [hosp("H1", 0.01), hosp("H2", 0.05)]
    with caplog.at_level(logging.WARNING, logger="algorithm.eta"):
        r = eta.eta_minutes(LAT, LON, hs, now)
    assert r == {h["hpid"]: Eta(ranking.estimate_eta_min(km(h)), "estimate") for h in hs}
    assert len(api.calls) == 1
    if getattr(reply, "status_code", None) in (401, 403):
        assert "권한" in caplog.text
    if getattr(reply, "status_code", None) == 429:
        assert "한도" in caplog.text


@pytest.mark.parametrize("reply,wait", [
    (FakeResp(500, {}), timedelta(seconds=60)),
    (requests.Timeout(), timedelta(seconds=60)),
    (FakeResp(403, {}), timedelta(minutes=10)),
    (FakeResp(429, {}), timedelta(minutes=10)),
], ids=["500", "timeout", "403", "429"])
def test_backoff_after_failure(api, now, reply, wait):
    hs = [hosp("H1", 0.01)]
    api.reply = reply
    eta.eta_minutes(LAT, LON, hs, now)
    eta.eta_minutes(LAT, LON, hs, now + wait - timedelta(seconds=1))
    assert len(api.calls) == 1
    api.routes(ok("H1", 600))
    assert eta.eta_minutes(LAT, LON, hs, now + wait)["H1"] == Eta(10, "api")
    assert len(api.calls) == 2


def test_never_raises_on_unexpected_error(api, now, monkeypatch):
    monkeypatch.setattr(eta, "fetch_durations", lambda *a, **k: 1 / 0)
    hs = [hosp("H1", 0.01)]
    assert eta.eta_minutes(LAT, LON, hs, now) == {"H1": Eta(ranking.estimate_eta_min(km(hs[0])), "estimate")}


# 6 — 캐시 없음 (카카오 운영정책: API 결과 저장·캐싱 불가). 같은 출발지·같은 시각이어도 매번 호출
def test_no_cache_same_origin_calls_twice(api, now):
    hs = [hosp("H1", 0.01), hosp("H2", 0.05)]
    api.routes(ok("H1", 300), ok("H2", 900))
    eta.eta_minutes(LAT, LON, hs, now)
    api.routes(ok("H1", 360), ok("H2", 960))
    second = eta.eta_minutes(LAT, LON, hs, now)
    assert len(api.calls) == 2
    assert second == {"H1": Eta(6, "api"), "H2": Eta(16, "api")}      # 두 번째 응답 값 그대로


def test_session_per_thread(api, monkeypatch):
    import threading
    made = []
    monkeypatch.setattr(eta, "_new_session", lambda: made.append(object()) or made[-1])
    seen = []
    t = threading.Thread(target=lambda: seen.append(eta._session()))
    t.start(); t.join()
    assert eta._session() is eta._session()
    assert eta._session() is not seen[0]
    assert len(made) == 2


# 로그: 출처별 개수·지연·area_of 만, 입력 좌표는 없음
def test_log_has_area_not_coordinates(api, now, caplog):
    sec = far_seconds()
    with caplog.at_level(logging.INFO, logger="algorithm.eta"):
        api.routes(*[ok(h, s) for h, s in sec.items()], out("OUT"))
        eta.eta_minutes(LAT, LON, [*FAR, OUTSIDE], now)
        eta.reset_state()
        api.reply = FakeResp(403, {})
        eta.eta_minutes(LAT, LON, [*FAR, OUTSIDE], now)
    text = caplog.text
    assert ranking.area_of(LAT, LON) in text
    assert "api=5 scaled=1 estimate=0" in text and "ms" in text
    assert "ratio" not in text                                     # API 결과에서 나온 값은 로그에 남기지 않음
    for s in (str(LAT), str(LON), f"{round(LAT, 3)}", f"{round(LON, 3)}", "test-key"):
        assert s not in text


# 7 — ETA 가 실제로 순위에 쓰인다
def test_ranking_uses_eta_module(monkeypatch):
    lat, lon = 37.4979, 127.0276

    def predict(eta_min, now=None):
        return {h: Prediction(accept_prob=1.0, p_full=0.0, contributions={}, confident=True) for h in eta_min}
    monkeypatch.setattr(acceptance, "predict_accept_prob", predict)

    base = algorithm.rank_hospitals(lat, lon, 2, ["외과"], [], 3)
    assert [h.hpid for h in base.hospitals] == ["A1100015", "A1100010", "A1100043"]   # 거리순 = ETA 순

    real = eta.eta_minutes

    def slow_first(lat_, lon_, hospitals, now_):
        r = real(lat_, lon_, hospitals, now_)
        r["A1100015"] = Eta(120, "api")
        return r
    monkeypatch.setattr(eta, "eta_minutes", slow_first)
    result = algorithm.rank_hospitals(lat, lon, 2, ["외과"], [], 3)
    assert [h.hpid for h in result.hospitals][-1] == "A1100015"
    assert {h.hpid: h.eta_min for h in result.hospitals}["A1100015"] == 120


def test_estimate_unchanged_within_kakao_radius():
    for d in (0.5, 3.0, 9.9):                                    # 직선 10km 안은 예전 식 그대로
        assert ranking.estimate_eta_min(d) == max(1, round(d * ranking.ROAD_FACTOR / ranking.AVG_SPEED_KMH * 60))


def test_estimate_far_part_uses_highway_speed():
    city, far = ranking.estimate_parts(50.0)                     # 영월→원주 정도 (직선 약 50km)
    assert city == pytest.approx(ranking.CITY_ROAD_KM / ranking.AVG_SPEED_KMH * 60)
    assert far == pytest.approx((50 * ranking.ROAD_FACTOR - ranking.CITY_ROAD_KM) / ranking.FAR_SPEED_KMH * 60)
    assert ranking.estimate_eta_min(50.0) < round(50 * ranking.ROAD_FACTOR / ranking.AVG_SPEED_KMH * 60)
    assert ranking.estimate_eta_min(20.0) < ranking.estimate_eta_min(30.0)   # 거리에 따라 계속 늘어난다
