"""같은 환자·같은 위치를 시각만 바꿔 추천 순위를 비교한다 (재생 평가, 발표·보고서용).

실행:  python scripts/compare_times.py --place 강남역 --profile "성인 복통"
결과:  docs/figures/times_<위치>_<유형>.svg, .json

- 과거 기록(예측이 있는 시험 기간)으로 그 시각의 병상·메시지·만실 예측을 재현해 서버와 같은 규칙(evaluate_ranking.order_ai)으로 순위를 매긴다.
- 혼잡 시각 = 평일 9~21시 중 가까운 10곳에 만실이 가장 많았던 때, 한산 시각 = 주말 9~21시 중 가장 적었던 때.
- 각 병원 옆에 '도착했을 때 실제로 어땠는지'(실제 기록)를 적는다. 그래서 비용 공식이 피한 병원이 실제로 꽉 찼는지 보인다.
- 이동 시간은 재생 평가와 같은 추정값(직선거리 × 1.3 ÷ 40km/h)이다. 카카오 API 는 쓰지 않는다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cost_chart  # noqa: E402  (scripts/)
from algorithm import capability, ranking  # noqa: E402
from egen import store  # noqa: E402
from forecast import evaluate_ranking as ev  # noqa: E402
from forecast import simulate as sim  # noqa: E402
from compare_locations import PLACES  # noqa: E402

NEAR_N = 10
DAY_HOURS = range(9, 21)
WEEKDAY = "월화수목금토일"


def label(t: pd.Timestamp) -> str:
    return f"{t.month}/{t.day}({WEEKDAY[t.weekday()]}) {t:%H:%M}"


def busy_counts(world: sim.World, lat: float, lon: float) -> pd.Series:
    """시각 → 가까운 NEAR_N 곳 중 만실(병상 0 이하) 수. 예측이 있는 시험 기간만, 병상값이 다 있는 데이터만."""
    h = world.hospitals
    near = pd.Series(sim.km(lat, lon, h["lat"].to_numpy(), h["lon"].to_numpy()), index=h.index).nsmallest(NEAR_N).index
    beds = world.hvec.loc[(world.slots >= world.test_start) & (world.slots <= world.test_end), near]
    beds = beds[beds.notna().all(axis=1)]
    return (beds <= 0).sum(axis=1)


def pick(counts: pd.Series, weekend: bool, busiest: bool) -> pd.Timestamp:
    idx = counts.index
    mask = (idx.day_of_week >= 5) == weekend
    mask &= np.isin(idx.hour, list(DAY_HOURS))
    part = counts[mask]
    return part.idxmax() if busiest else part.idxmin()


def summary(counts: pd.Series) -> list[dict]:
    """평일/주말 × 시간대별 가까운 10곳 평균 만실 수."""
    idx = counts.index
    band = pd.cut(idx.hour, [-1, 8, 17, 23], labels=["새벽 0~9시", "낮 9~18시", "저녁 18~24시"])
    day = np.where(idx.day_of_week >= 5, "주말", "평일")
    g = counts.groupby([day, band], observed=True).mean().round(2)
    return [{"day": d, "band": str(b), "mean_full": float(v)} for (d, b), v in g.items()]


def rank_at(world: sim.World, profile: str, lat: float, lon: float, at: pd.Timestamp, top: int) -> dict:
    ktas = ev.KTAS[profile]
    c = ev.candidate_facts(world, sim.PROFILES[profile], lat, lon, at, ev.DIRECT[profile], ev.AGE[profile],
                           ev.RELATED[profile], ev.NEEDED[profile])
    order, ai = ev.order_ai(c, ranking.PENALTY_MIN, ktas)
    nearest = c["km"].idxmin()
    show = order[:top] + ([nearest] if nearest in order[top:] else [])
    rows = []
    for i in show:
        r = c.loc[i]
        risk = ranking.MESSAGE_RISK.get(r["msg_now"], 0.0)
        treat = (1 - risk) * (capability.MISSING_FACTOR if r["cap_missing_now"] else 1.0)
        beds_now = None if np.isnan(r["beds_now"]) else float(r["beds_now"])
        cost = ranking.cost_parts(r["eta"], r["p_full"], treat, ktas, beds_now) if ai else None
        if r["unknown"]:
            truth, color = "도착 시 실제: 병상 정보 없음", cost_chart.GREY
        elif r["blocked_true"]:
            truth, color = "도착 시 실제: 메시지로 진료 불가", cost_chart.RED
        elif r["full_true"]:
            truth, color = f"도착 시 실제: 만실 (병상 {r['beds_true']:.0f})", cost_chart.RED
        else:
            truth, color = f"도착 시 실제: 자리 있음 (병상 {r['beds_true']:.0f})", cost_chart.GREY
        rows.append({
            "rank": order.index(i) + 1, "hpid": r["hpid"], "name": world.hospitals.at[r["hpid"], "name"],
            "km": round(float(r["km"]), 2), "eta_min": int(r["eta"]), "beds_now": beds_now,
            "p_full": round(float(r["p_full"]), 3), "msg_now": r["msg_now"],
            "cost": None if cost is None else {k: round(float(v), 2) for k, v in cost.items()},
            "tag": "가장 가까움" if i == nearest else "", "note": truth, "note_color": color,
            "accept_true": bool(r["accept"]),
        })
    return {"at": str(at), "label": label(at), "ai_mode": ai, "hospitals": rows,
            "nearest_accept_true": bool(c.loc[nearest, "accept"]), "top1_accept_true": bool(c.loc[order[0], "accept"])}


def main() -> None:
    data = store.DEFAULT_DB.parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--place", choices=PLACES, default="강남역")
    ap.add_argument("--profile", choices=list(ev.KTAS), default="성인 복통")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--processed", type=Path, default=data / "processed")
    ap.add_argument("--models", type=Path, default=data / "models")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    lat, lon = PLACES[a.place]
    world = sim.World(a.processed, a.models, model=ev.COLUMN)
    counts = busy_counts(world, lat, lon)
    busy, quiet = pick(counts, weekend=False, busiest=True), pick(counts, weekend=True, busiest=False)
    panels = []
    for name, t in (("혼잡", busy), ("한산", quiet)):
        res = rank_at(world, a.profile, lat, lon, t, a.top)
        res.update(kind=name, full_near=int(counts[t]))
        panels.append(res)

    ktas = ev.KTAS[a.profile]
    title = f"같은 환자·같은 위치, 다른 시각 — {a.place}, {a.profile} (KTAS {ktas})"
    sub = "막대 = 순위 비용(분), 짧을수록 위. 오른쪽 = 그 병원에 도착했을 때의 실제 기록 (과거 데이터 재현)"
    chart = cost_chart.render(title, sub, [{
        "title": f'{p["kind"]}: {p["label"]}  ·  가까운 {NEAR_N}곳 중 만실 {p["full_near"]}곳',
        "subtitle": None if p["ai_mode"] else "AI 예측 불가 (기본 추천) — 비용 내역 없음",
        "hospitals": p["hospitals"],
    } for p in panels])
    stem = a.out / f"times_{a.place}_{a.profile.replace(' ', '')}"
    a.out.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".svg").write_text(chart, encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(
        {"place": a.place, "profile": a.profile, "ktas": ktas, "near_n": NEAR_N, "panels": panels,
         "summary_mean_full_near": summary(counts),
         "test_period": [str(world.test_start), str(world.test_end)]}, ensure_ascii=False, indent=1), encoding="utf-8")

    for p in panels:
        print(f'[{p["kind"]}] {p["label"]} 가까운 {NEAR_N}곳 중 만실 {p["full_near"]} ai={p["ai_mode"]} '
              f'1위 실제 수용={p["top1_accept_true"]} 가장 가까운 곳 실제 수용={p["nearest_accept_true"]}')
        for h in p["hospitals"]:
            print(f'  {h["rank"]}. {h["name"][:16]} {h["km"]}km {h["eta_min"]}분 병상 {h["beds_now"]} p_full {h["p_full"]} '
                  f'{h["msg_now"]} 비용 {h["cost"]} | {h["note"]} {h["tag"]}')
    print("시간대별 가까운 10곳 평균 만실 수:", summary(counts))
    print("저장:", stem.with_suffix(".svg"))


if __name__ == "__main__":
    main()
