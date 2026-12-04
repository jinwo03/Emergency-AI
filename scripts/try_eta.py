"""카카오 길찾기 ETA 를 실제로 불러 직선거리 추정과 비교하는 스크립트. 출력은 커밋하지 않는다.

사용: .venv/Scripts/python.exe -m scripts.try_eta [--lat 37.4979 --lon 127.0276] [--repeat 3] [--probe-max]
- 후보: 수집 DB 에서 가장 가까운 30곳 (ranking 과 같음). 캐시·대체 없이 eta.fetch_durations 를 직접 부른다.
- 출력: 병원별 비교표, 거리 구간별 비율, 중앙값 vs 합의 비율, 304 가 시작되는 직선거리, 지연, 응답 헤더.
- --probe-max: 목적지를 31·50·100·200개로 늘려(같은 병원 반복, key 만 다르게) 최대 개수를 확인한다.
"""
import argparse
import os
import statistics
import sys
import time

import requests

from algorithm import eta
from algorithm.ranking import AVG_SPEED_KMH, CANDIDATE_POOL, ROAD_FACTOR, estimate_eta_min, haversine_km
from egen import store

BANDS = [(0, 1), (1, 3), (3, 6), (6, 10), (10, 999)]


def raw_post(key, origin, dests):
    t0 = time.perf_counter()
    resp = requests.post(eta.API_URL, json=eta.request_body(origin, dests),
                         headers={"Authorization": f"KakaoAK {key}", "Content-Type": "application/json"}, timeout=10)
    return resp, (time.perf_counter() - t0) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=37.4979)
    ap.add_argument("--lon", type=float, default=127.0276)
    ap.add_argument("--repeat", type=int, default=3, help="지연 측정용 반복 횟수")
    ap.add_argument("--probe-max", action="store_true")
    args = ap.parse_args()

    key = os.getenv(eta.KEY_ENV, "").strip()
    if not key:
        sys.exit(f".env 에 {eta.KEY_ENV} 가 없습니다.")
    origin = (args.lat, args.lon)

    with store.connect() as conn:
        states = store.current_hospital_states(conn)
    nearest = sorted(states, key=lambda s: haversine_km(*origin, s["lat"], s["lon"]))[:CANDIDATE_POOL]
    dests = [(s["hpid"], s["lat"], s["lon"]) for s in nearest]

    # 1. 원응답 한 번: 헤더(쿼터 표시가 있는지)와 route 별 결과
    resp, ms = raw_post(key, origin, dests)
    print(f"HTTP {resp.status_code}, {ms:.0f}ms, 목적지 {len(dests)}곳")
    print("응답 헤더:", {k: v for k, v in resp.headers.items() if k.lower() not in ("set-cookie",)})
    quota = [k for k in resp.headers if "limit" in k.lower() or "quota" in k.lower() or "remain" in k.lower()]
    print("쿼터 관련 헤더:", quota or "없음 → 카카오 개발자 콘솔에서 확인")
    body = resp.json()
    if "routes" not in body:
        sys.exit(f"요청 전체 실패: {body}")
    routes = {r.get("key"): r for r in body["routes"]}

    rows = []
    print(f"\n{'병원':<22}{'직선km':>7}{'추정분':>7}{'API분':>7}{'비율':>6}  code")
    for s in nearest:
        d = haversine_km(*origin, s["lat"], s["lon"])
        cont = d * ROAD_FACTOR / AVG_SPEED_KMH * 60
        r = routes.get(s["hpid"], {})
        sec = eta._route_seconds(r) if r else None
        api_min = sec / 60 if sec is not None else None
        ratio = api_min / cont if api_min is not None else None
        rows.append((d, cont, api_min, ratio))
        print(f"{s['name'][:20]:<22}{d:7.2f}{estimate_eta_min(d):7d}"
              f"{(f'{api_min:.1f}' if api_min is not None else '-'):>7}{(f'{ratio:.2f}' if ratio else '-'):>6}"
              f"  {r.get('result_code')} {r.get('result_msg', '') if r.get('result_code') else ''}")

    ok = [(d, c, a) for d, c, a, _ in rows if a is not None]
    print("\n거리 구간별 비율 (API 분 / 연속 추정 분)")
    for lo, hi in BANDS:
        rs = [a / c for d, c, a in ok if lo <= d < hi]
        print(f"  {lo:>2}~{hi:<3}km  n={len(rs):2d}  "
              + (f"중앙값 {statistics.median(rs):.2f}  합의 {sum(a for d, c, a in ok if lo <= d < hi) / sum(c for d, c, a in ok if lo <= d < hi):.2f}" if rs else "-"))
    pool = [(d, c, a) for d, c, a in ok if d >= eta.RATIO_MIN_KM]
    if pool:
        print(f"전체(직선 {eta.RATIO_MIN_KM}km 이상, n={len(pool)}): 중앙값 {statistics.median(a / c for _, c, a in pool):.2f}"
              f"  합의 {sum(a for *_, a in pool) / sum(c for _, c, _ in pool):.2f}")
    failed = sorted(d for d, _, a, _ in rows if a is None)
    succ = sorted(d for d, _, a, _ in rows if a is not None)
    print(f"실패 {len(failed)}곳. 가장 가까운 실패 {failed[0]:.2f}km, 가장 먼 성공 {succ[-1]:.2f}km" if failed and succ
          else f"실패 {len(failed)}곳")

    # 2. 지연
    lat_ms = [raw_post(key, origin, dests)[1] for _ in range(args.repeat)]
    if lat_ms:
        print(f"\n지연 {args.repeat}회: 중앙값 {statistics.median(lat_ms):.0f}ms, 최대 {max(lat_ms):.0f}ms "
              f"(read timeout {eta.READ_TIMEOUT_S}s)")

    # 3. 목적지 최대 개수
    if args.probe_max:
        print("\n목적지 개수 확인")
        for n in (31, 50, 100, 200):
            many = [(f"{dests[i % len(dests)][0]}_{i}", *dests[i % len(dests)][1:]) for i in range(n)]
            resp, ms = raw_post(key, origin, many)
            b = resp.json()
            if "routes" in b:
                print(f"  {n:3d}곳: HTTP {resp.status_code}, routes {len(b['routes'])}개, {ms:.0f}ms")
            else:
                print(f"  {n:3d}곳: HTTP {resp.status_code}, {b}")


if __name__ == "__main__":
    main()
