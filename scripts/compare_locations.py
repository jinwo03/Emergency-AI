"""같은 환자를 위치만 바꿔 추천 순위를 비교하고, 순위 비용(분) 막대그래프를 SVG 로 그린다 (발표·보고서용).

실행:  python scripts/compare_locations.py --patient chest --places 강남역 영월
결과:  docs/figures/compare_<patient>.svg, .json

- 위치마다 실제 추천(algorithm.rank_hospitals)을 1번 돌린다 → 카카오 경로 API 를 위치 수만큼 쓴다 (하루 1,000회).
- 비교용 실행이 실제 쏠림 기록(recommendations)에 남지 않게 기록은 끈다.
- 막대 = 순위 비용 내역(RankedHospital.cost). 합이 작을수록 위. 모든 그래프가 같은 눈금을 쓴다.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cost_chart  # noqa: E402  (scripts/)
from algorithm import ranking  # noqa: E402
from egen import store  # noqa: E402

PLACES = {
    "강남역": (37.4979, 127.0276),
    "영월": (37.1837, 128.4617),
    "정선": (37.3807, 128.6608),
    "해남": (34.5733, 126.5989),
}
PATIENTS = {   # 증상 분석이 내는 형태 그대로
    "chest": dict(label="가슴 통증 (심근경색 의심, KTAS 2)", ktas=2, departments=["순환기내과"], conditions=["Y0010"],
                  patient_conditions=["성인", "중증"], age=60),
    "belly": dict(label="복통 (KTAS 3)", ktas=3, departments=["소화기내과", "내과"], conditions=[],
                  patient_conditions=["성인"], age=45),
    "ankle": dict(label="발목 부상 (KTAS 4)", ktas=4, departments=["정형외과"], conditions=[],
                  patient_conditions=["성인", "경증"], age=30),
}
def run(place: str, patient: dict, limit: int) -> dict:
    lat, lon = PLACES[place]
    with store.connect() as conn:
        states = store.current_hospital_states(conn)
    nearest = min(states, key=lambda s: ranking.haversine_km(lat, lon, s["lat"], s["lon"]))
    args = {k: v for k, v in patient.items() if k != "label"}
    result = ranking.rank_hospitals(lat, lon, limit=limit, **args)
    return {
        "place": place,
        "mode": result.mode.value,
        "warning": result.warning,
        "nearest": {"hpid": nearest["hpid"], "name": nearest["name"],
                    "km": round(ranking.haversine_km(lat, lon, nearest["lat"], nearest["lon"]), 1)},
        "hospitals": [{
            "rank": h.rank, "hpid": h.hpid, "name": h.name, "eta_min": h.eta_min, "km": h.distance_km,
            "beds": h.beds_available, "cost": h.cost, "relevant_notices": h.relevant_notices,
        } for h in result.hospitals],
    }


def panel(p: dict) -> dict:
    """run() 결과 → cost_chart 패널."""
    first = p["hospitals"][0] if p["hospitals"] else None
    title = f'{p["place"]}  ·  가장 가까운 응급실 {p["nearest"]["km"]}km'
    if first:
        title += f'  ·  1위까지 이동 {first["eta_min"]}분'
    return {
        "title": title,
        "subtitle": None if p["mode"] == "ai" else "AI 예측 불가 (기본 추천) — 비용 내역 없음",
        "hospitals": [{"rank": h["rank"], "name": h["name"], "cost": h["cost"],
                       "tag": "가장 가까움" if h["hpid"] == p["nearest"]["hpid"] else "",
                       "note": (h["relevant_notices"] or [""])[0]} for h in p["hospitals"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--patient", choices=PATIENTS, default="chest")
    ap.add_argument("--places", nargs="+", default=["강남역", "영월"], choices=PLACES)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    a = ap.parse_args()

    ranking._record = lambda *args, **kwargs: None    # 비교 실행은 쏠림 기록에 남기지 않는다
    patient = PATIENTS[a.patient]
    panels = [run(p, patient, a.limit) for p in a.places]
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.out / f"compare_{a.patient}_{'_'.join(a.places)}"
    stem.with_suffix(".json").write_text(json.dumps({"patient": patient, "panels": panels}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    chart = cost_chart.render(f'같은 환자, 다른 위치 — {patient["label"]}',
                              '막대 = 순위 비용(분). 짧을수록 위. 이동 시간에 "못 받을 위험"을 분으로 바꾼 벌점을 더한 값',
                              [panel(p) for p in panels])
    stem.with_suffix(".svg").write_text(chart, encoding="utf-8")
    for p in panels:
        print(f'[{p["place"]}] mode={p["mode"]} 가장 가까움={p["nearest"]["name"]} {p["nearest"]["km"]}km')
        for h in p["hospitals"]:
            print(f'  {h["rank"]}. {h["name"][:18]} 이동 {h["eta_min"]}분 {h["km"]}km 병상 {h["beds"]} 비용 {h["cost"]} '
                  f'{h["relevant_notices"][:1]}')
    print("저장:", stem.with_suffix(".svg"))


if __name__ == "__main__":
    main()
