"""통합 테스트: 실행 중인 서버(내 PC 또는 ngrok 주소)에 앱과 같은 순서로 요청을 보내 계약과 응답 시간을 확인한다.

    python scripts/smoke_test.py                                  # http://127.0.0.1:8000
    python scripts/smoke_test.py --base https://<고정주소>.ngrok-free.app

API 키는 --key 또는 APP_API_KEY (.env) 를 쓴다. 키가 있으면 키 없는 요청이 401 인지도 본다.
흐름: /health → (시나리오마다) 증상 분석 → 되묻기면 준비된 답으로 한 번 더 → 병원 추천 → 1순위 병원 상세.
실패가 하나라도 있으면 종료 코드 1.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from contracts.schemas import HospitalDetail, RecommendationResponse, TriageResponse  # noqa: E402

# (이름, 발화, 나이, 되묻기 답, 위도, 경도)
SCENARIOS = [
    ("흉통 성인", "아버지가 갑자기 가슴이 쥐어짜듯 아프다고 하세요", 68, "식은땀을 흘리고 숨이 차대요", 37.4979, 127.0276),
    ("소아 발열", "아이가 열이 39도까지 나고 축 처져요", 3, "어제부터 열이 났고 물도 잘 안 마셔요", 37.5045, 127.0049),
    ("골절 의심", "넘어져서 손목이 퉁퉁 붓고 못 움직여요", 35, "통증이 심하고 모양이 좀 휘었어요", 37.2636, 127.0286),
]
HEADERS = {"ngrok-skip-browser-warning": "1"}     # ngrok 무료 주소의 안내 화면 건너뛰기


class Runner:
    def __init__(self, base: str, key: str | None):
        self.base, self.key = base.rstrip("/"), key
        self.failures: list[str] = []

    def call(self, method: str, path: str, *, key: bool = True, **kw) -> tuple[requests.Response, float]:
        headers = dict(HEADERS)
        if key and self.key:
            headers["X-API-Key"] = self.key
        t = time.perf_counter()
        r = requests.request(method, self.base + path, headers=headers, timeout=60, **kw)
        return r, time.perf_counter() - t

    def check(self, ok: bool, label: str, detail: str = "") -> bool:
        print(f"  {'OK ' if ok else 'FAIL'} {label} {detail}")
        if not ok:
            self.failures.append(f"{label} {detail}")
        return ok

    def scenario(self, name, text, age, answer, lat, lon) -> None:
        print(f"[{name}]")
        r, dt = self.call("POST", "/v1/triage", json={"text": text, "age": age})
        if not self.check(r.status_code == 200, "증상 분석", f"{r.status_code} {dt:.2f}s"):
            return
        tri = TriageResponse.model_validate(r.json())
        if tri.status.value == "need_more_info":
            r, dt = self.call("POST", "/v1/triage", json={"text": answer, "age": age, "session_id": tri.session_id})
            if not self.check(r.status_code == 200, "되묻기 답", f"{r.status_code} {dt:.2f}s"):
                return
            tri = TriageResponse.model_validate(r.json())
        print(f"       KTAS {tri.ktas}, {tri.departments}, {tri.conditions}, {tri.patient_conditions}")
        body = {"lat": lat, "lon": lon, "ktas": tri.ktas or 3, "departments": tri.departments,
                "conditions": tri.conditions, "age": age, "patient_conditions": tri.patient_conditions, "limit": 5}
        r, dt = self.call("POST", "/v1/recommendations", json=body)
        if not self.check(r.status_code == 200, "병원 추천", f"{r.status_code} {dt:.2f}s"):
            return
        rec = RecommendationResponse.model_validate(r.json())
        self.check(bool(rec.hospitals), "추천 결과 있음", f"mode={rec.mode.value}")
        self.check([h.rank for h in rec.hospitals] == list(range(1, len(rec.hospitals) + 1)), "순위 연속")
        if rec.mode.value == "fallback":
            self.check(all(h.accept_prob is None for h in rec.hospitals), "fallback 이면 확률 없음")
        if rec.warning:
            print(f"       경고: {rec.warning}")
        for h in rec.hospitals[:3]:
            print(f"       {h.rank}. {h.name} {h.eta_min}분 확률 {h.accept_prob} 병상 {h.beds_available}")
        if rec.hospitals:
            r, dt = self.call("GET", f"/v1/hospitals/{rec.hospitals[0].hpid}")
            if self.check(r.status_code == 200, "병원 상세", f"{r.status_code} {dt:.2f}s"):
                HospitalDetail.model_validate(r.json())

    def run(self) -> int:
        r, dt = self.call("GET", "/health", key=False)
        self.check(r.status_code == 200, "/health", f"{r.status_code} {dt:.2f}s")
        if self.key:
            r, _ = self.call("POST", "/v1/recommendations", key=False, json={"lat": 37.5, "lon": 127.0, "ktas": 3})
            self.check(r.status_code == 401, "키 없는 요청 거절", str(r.status_code))
        else:
            print("  (API 키 없음: 키 검사 확인은 건너뜀)")
        for s in SCENARIOS:
            try:
                self.scenario(*s)
            except Exception as e:                       # 응답 형식 오류·연결 오류도 실패로 센다
                self.check(False, f"{s[0]} 예외", repr(e)[:200])
        print(f"\n실패 {len(self.failures)}건" if self.failures else "\n모두 통과")
        return 1 if self.failures else 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--key", default=os.getenv("APP_API_KEY") or None)
    args = parser.parse_args()
    sys.exit(Runner(args.base, args.key).run())


if __name__ == "__main__":
    main()
