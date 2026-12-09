"""최종 재생 평가: 실제 랭킹 규칙으로 과거 시점의 가상 환자에게 상위 5곳을 뽑고, 도착 시점의 실제 기록과 비교한다.

실행 (forecast.full_risk 를 먼저 실행해 구간 이동 예측 파일이 있어야 한다):
    python -m forecast.evaluate_ranking                     # 결과: data/models/ranking_eval_report.json
    python -m forecast.evaluate_ranking --patients 5000 --penalty 30 60 --groups 500

환경(병상·메시지·예측 찾기, 환자 위치·시각·유형 뽑기)은 forecast.simulate 와 같다. 예측은 서비스 모델과 같은 특징 묶음.
랭킹은 algorithm.ranking 의 상수·함수(CANDIDATE_POOL, cost, MESSAGE_RISK, 예측 없을 때 추정, 쏠림 부하)를 그대로 쓴다.
요청 시점 메시지 판정은 서버 안전 필터와 같은 함수(safety_filter.judge)라서 넓은 진료과로만 걸렸거나
나이 기준 밖인 불가는 '어려움'(메시지 위험 0.5)으로 낮춘다. 환자 나이는 AGE (유형별 대표 나이).
서버 랭킹과 다른 점: 메시지 줄은 전처리된 결과(message_targets)를 쓴다.
도착 시점 정답은 진료과를 넓히지 않은 환자(truth_patient)로 문구를 맞춘다.
- 넓은 진료과: 증상 분석의 '내과'는 세부 내과 전부로 넓혀 대조하지만, 정답에서는 '내과'라고 적힌 메시지만 맞는다.
  예) 복통 환자 ↔ [혈액내과] 불가: 요청 시점에는 어려움(위험 0.5), 정답은 수용 가능.
- 나이 기준: 정답도 문구 그대로라 기준 밖이어도 불가로 센다 (보수적인 쪽).
- 관련 질환: 요청 시점에는 진료과 관련 질환(RELATED, 예: 복통 ↔ 위장관 응급내시경)이 불가인 병원을 어려움으로 올리지만,
  정답은 환자가 그 시술이 필요한지 모르므로 수용 가능으로 센다. 대신 top1_related_blocked 로
  "그 시술이 필요했다면 1순위가 못 받았을" 비율을 따로 본다.
- 모델 예측이 없는 병원은 서버와 같이 만실 확률 ranking.UNKNOWN_P_FULL 로 본다.

방식
- distance:  거리순 (NDCG 목표의 기준)
- beds_now:  지금 병상 있는 곳 먼저, 그다음 거리순 (서버의 fallback 과 같음)
- ai_p{벌점}: 서버 랭킹 (안전 필터 → 수용 확률 → 비용). 후보 절반 이상을 예측하지 못하면 beds_now 순서

정답 (도착 시점)
- 수용 가능 = 실제 기록된 가용 병상 > 0 이고, 그 시각 떠 있던 메시지로 이 환자가 불가·기존 환자만이 아님.
  병상 기록이 없으면 수용 불가로 센다 (unknown 비율은 따로 보고).
- 관련도 = 수용 가능 × max(0, 1 - ETA / REL_ETA_MIN). 가깝고 받아 주는 병원일수록 높다.
  NDCG@5 = 상위 5곳의 DCG ÷ 후보 전체로 만든 이상적인 DCG. 참고로 0/1 관련도(ndcg5_binary)도 같이 낸다.

지표
- ndcg5: 목표 거리순 대비 +15%
- top3_hit: 상위 3곳 중 수용 가능 병원이 하나라도 있는 비율. 목표 80% 이상
- KTAS 1~2 의 1순위 부적합 비율. 목표 0%
  - top1_blocked_known: 요청 시각에 이미 떠 있던 메시지로 문구상 불가였던 병원을 1순위로 (낮추기 전 기준)
  - top1_downgraded: 그중 안전 필터가 '어려움'으로 낮춰서 남긴 경우 (나이 기준 밖 등)
  - top1_blocked_later: 요청 뒤 새로 올라온 메시지로 도착 시 불가 (요청 시점에는 알 수 없음)
  - top1_related_blocked: 도착 시 1순위가 진료과 관련 질환(시술) 불가 (환자에게 그 시술이 필요했다면 실패)
  - top1_full: 도착 시 만실

쏠림 시나리오 (--groups)
같은 시각, 같은 지역(반경 GROUP_RADIUS_KM)에서 KTAS 3 환자 GROUP_SIZE 명이 차례로 요청한다.
먼저 간 환자가 병상을 차지한다고 보고(병상 - 앞서 같은 병원에 간 사람 수 > 0 이어야 수용),
쏠림 방지 있음/없음의 1순위 실패율과 한 병원에 몰린 최대 인원을 비교한다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from algorithm import capability, ranking, safety_filter
from algorithm.acceptance import p_full_at
from algorithm.message_match import Patient
from forecast import simulate as sim
from forecast.calibrate import COLUMN
from egen import store

TOP_K = 5
REL_ETA_MIN = 60
KTAS = {"성인 복통": 3, "뇌경색 의심": 2, "심근경색 의심": 2, "소아 발열": 4, "성인 골절": 4, "눈 외상": 4,
        "임신 중 복통": 3}
AGE = {"성인 복통": 45, "뇌경색 의심": 70, "심근경색 의심": 60, "소아 발열": 5, "성인 골절": 45, "눈 외상": 45,
       "임신 중 복통": 30}
DIRECT = {name: safety_filter.direct_patient(*args) for name, args in sim.PROFILE_INPUTS.items()}
RELATED = {name: safety_filter.related_patient(sim.PROFILES[name], DIRECT[name], args[2], AGE[name])
           for name, args in sim.PROFILE_INPUTS.items()}
NEEDED = {name: capability.required(args[1], args[2]) for name, args in sim.PROFILE_INPUTS.items()}
# 중증도×자리 평가 (--stratified): 가장 가까운 병원이 요청 시점에 만실(병상 0 이하)인지로 '자리 없음'
STRATA = {("high", "full"): 80, ("high", "free"): 40, ("low", "free"): 30, ("low", "full"): 50}


def truth_patient(profile: str) -> Patient:
    """도착 시점 정답에 쓰는 환자: 진료과를 넓히지 않는다."""
    return DIRECT[profile]

GROUP_SIZE = 5
GROUP_RADIUS_KM = 1.0


# ---------- 후보와 사실 ----------

def candidate_facts(world: sim.World, patient: Patient, lat: float, lon: float, at: pd.Timestamp,
                    direct: Patient | None = None, age: int | None = None,
                    related: Patient | None = None, needed: frozenset = frozenset()) -> pd.DataFrame:
    """가까운 CANDIDATE_POOL 곳의 요청 시점 정보(병상·메시지·예측)와 도착 시점 정답.
    msg_now 는 서버 안전 필터 판정(direct 를 주면 어려움으로 낮추기 포함), msg_now_raw 는 문구 그대로.
    정답(blocked_true)은 direct 가 있으면 그 환자(넓히지 않은 진료과)로 맞춘다.
    needed(필요 장비)를 주면 요청 시점 장비 불가(cap_missing_now)와 도착 시점 장비 가능(cap_ok_true)을 더한다.
    related 를 주면 요청 시점 판정에 관련 질환 올리기를 넣고, related_blocked_true(관련 질환까지 필요한 환자 기준 정답)를 더한다."""
    h = world.hospitals
    d = sim.km(lat, lon, h["lat"].to_numpy(), h["lon"].to_numpy())
    c = pd.DataFrame({"hpid": h.index, "km": d}).nsmallest(ranking.CANDIDATE_POOL, "km").reset_index(drop=True)
    c["eta"] = [ranking.estimate_eta_min(x) for x in c["km"]]
    slot = world.slot(at)
    truth = direct or patient
    related_truth = (Patient(truth.departments, related.disease_codes, truth.conditions)
                     if related is not None else None)
    rows = []
    for r in c.itertuples():
        arrive = at + pd.Timedelta(minutes=int(r.eta))
        beds_now = world.beds(r.hpid, at)
        p30, p60 = world.preds[30].get((slot, r.hpid)), world.preds[60].get((slot, r.hpid))
        predicted = not np.isnan(beds_now) and p30 is not None and p60 is not None
        p_full = (p_full_at(1.0 if beds_now <= 0 else 0.0, p30, p60, r.eta) if predicted
                  else ranking.UNKNOWN_P_FULL)
        beds_true = world.beds(r.hpid, arrive)
        msg_true = world.msg_status(r.hpid, arrive, direct or patient, arrive)
        msg_raw = world.msg_status(r.hpid, at, patient, arrive)
        msg_now = (world.msg_status(r.hpid, at, patient, arrive, direct, age, related)
                   if direct is not None and (msg_raw in sim.BLOCKED or related is not None) else msg_raw)
        related_true = (world.msg_status(r.hpid, arrive, related_truth, arrive) in sim.BLOCKED
                        if related_truth is not None else msg_true in sim.BLOCKED)
        rows.append({
            "beds_now": beds_now, "msg_now": msg_now, "msg_now_raw": msg_raw,
            "predicted": predicted, "p_full": p_full,
            "beds_true": beds_true, "unknown": bool(np.isnan(beds_true)),
            "full_true": bool(not np.isnan(beds_true) and beds_true <= 0),
            "blocked_true": msg_true in sim.BLOCKED, "related_blocked_true": related_true,
            "cap_missing_now": bool(needed and capability.missing(needed, world.equipment_at(r.hpid, at))),
            "cap_ok_true": not (needed and capability.missing(needed, world.equipment_at(r.hpid, arrive))),
        })
    c = pd.concat([c, pd.DataFrame(rows)], axis=1)
    c["accept"] = ~c["unknown"] & ~c["full_true"] & ~c["blocked_true"]
    c["rel"] = c["accept"] * np.clip(1 - c["eta"] / REL_ETA_MIN, 0, None)
    return c


# ---------- 방식 ----------

def order_distance(c: pd.DataFrame) -> list[int]:
    return list(c.sort_values("km").index)


def order_beds_now(c: pd.DataFrame) -> list[int]:
    has_beds = c["beds_now"].fillna(0) > 0
    return list(c.assign(nb=~has_beds).sort_values(["nb", "km"]).index)


def order_ai(c: pd.DataFrame, penalty: float, ktas: int, recent: dict[str, int] | None = None,
             severity: bool = True, urgent_bed_penalty: float = ranking.URGENT_BED_PENALTY_MIN) -> tuple[list[int], bool]:
    """서버 랭킹과 같은 규칙. (순서, mode=ai 여부).
    severity=False 는 12/5 이전 규칙 (모든 중증도에 같은 비용, 장비 안 봄) — 비교용."""
    allowed = c[~c["msg_now"].isin(sim.BLOCKED)]
    if allowed.empty:
        allowed = c
    if allowed["predicted"].sum() < ranking.MIN_PREDICTED_RATIO * len(allowed):
        return order_beds_now(allowed), False
    risk = allowed["msg_now"].map(ranking.MESSAGE_RISK).fillna(0.0)
    if severity:
        cap_missing = allowed["cap_missing_now"] if "cap_missing_now" in allowed else pd.Series(False, allowed.index)
        treat = (1 - risk) * np.where(cap_missing, capability.MISSING_FACTOR, 1.0)
        cost = pd.Series([ranking.severity_cost(e, p, t, ktas, None if np.isnan(b) else b, penalty, urgent_bed_penalty)
                          for e, p, t, b in zip(allowed["eta"], allowed["p_full"], treat, allowed["beds_now"])],
                         index=allowed.index)
    else:
        accept = (1 - allowed["p_full"]) * (1 - risk)
        cost = allowed["eta"] + penalty * (1 - accept)
    if recent and ktas in ranking.CROWD_KTAS:
        cost = cost + [ranking.CROWD_MAX_MIN * ranking.crowd_load(recent.get(h, 0), None if np.isnan(b) else int(b))
                       for h, b in zip(allowed["hpid"], allowed["beds_now"])]
    return list(allowed.assign(cost=cost).sort_values(["cost", "km"]).index), True


# ---------- 지표 ----------

def dcg(rel: np.ndarray) -> float:
    return float(np.sum(rel / np.log2(np.arange(2, len(rel) + 2))))


def ndcg(c: pd.DataFrame, order: list[int], col: str) -> float:
    ideal = dcg(np.sort(c[col].to_numpy(float))[::-1][:TOP_K])
    return dcg(c.loc[order[:TOP_K], col].to_numpy(float)) / ideal if ideal > 0 else np.nan


def score(c: pd.DataFrame, order: list[int]) -> dict:
    top = c.loc[order[0]]
    return {
        "ndcg5": ndcg(c, order, "rel"),
        "ndcg5_binary": ndcg(c.assign(acc=c["accept"].astype(float)), order, "acc"),
        "top3_hit": bool(c.loc[order[:3], "accept"].any()),
        "top1_accept": bool(top["accept"]),
        "top1_full": bool(top["full_true"]),
        "top1_blocked_known": bool(top["msg_now_raw"] in sim.BLOCKED),
        "top1_downgraded": bool(top["msg_now_raw"] in sim.BLOCKED and top["msg_now"] not in sim.BLOCKED),
        "top1_blocked_later": bool(top["blocked_true"] and top["msg_now_raw"] not in sim.BLOCKED),
        "top1_related_blocked": bool(top.get("related_blocked_true", top["blocked_true"])),
        "top1_treatable": bool(not top["blocked_true"] and top.get("cap_ok_true", True)),
        "top1_cap_missing": bool(not top.get("cap_ok_true", True)),
        "top1_beds_true": float(top["beds_true"]),
        "top1_unknown": bool(top["unknown"]),
        "top1_eta": int(top["eta"]),
        "top1_hpid": top["hpid"],
    }


def evaluate(world: sim.World, patients: pd.DataFrame, penalties: list[float], extra: tuple = ()) -> pd.DataFrame:
    rows = []
    for i, p in enumerate(patients.itertuples()):
        patient, ktas = sim.PROFILES[p.profile], KTAS[p.profile]
        c = candidate_facts(world, patient, p.lat, p.lon, p.t, DIRECT[p.profile], AGE[p.profile], RELATED[p.profile],
                            NEEDED[p.profile])
        base = {"patient": i, "profile": p.profile, "ktas": ktas, **{k: getattr(p, k) for k in extra if hasattr(p, k)}}
        rows.append({**base, "policy": "distance", "ai_mode": False, **score(c, order_distance(c))})
        rows.append({**base, "policy": "beds_now", "ai_mode": False, **score(c, order_beds_now(c))})
        order, ai = order_ai(c, ranking.PENALTY_MIN, ktas, severity=False)
        rows.append({**base, "policy": "ai_old", "ai_mode": ai, **score(c, order)})
        for pen in penalties:
            order, ai = order_ai(c, pen, ktas)
            rows.append({**base, "policy": f"ai_p{int(pen)}", "ai_mode": ai, **score(c, order)})
        if (i + 1) % 500 == 0:
            print(f"  환자 {i + 1}/{len(patients)}", flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    out = {"patients": len(df)}
    for k in ("ndcg5", "ndcg5_binary", "top3_hit", "top1_accept", "top1_full", "top1_blocked_known",
              "top1_downgraded", "top1_blocked_later", "top1_related_blocked", "top1_unknown", "ai_mode",
              "top1_treatable", "top1_cap_missing"):
        out[k] = round(float(df[k].astype(float).mean()), 4)
    out["top1_beds_true_mean"] = round(float(df["top1_beds_true"].mean()), 2)   # 모르는 값(NaN)은 빼고
    out["top1_eta_mean"] = round(float(df["top1_eta"].mean()), 2)
    return out


def paired_ci(a: pd.Series, b: pd.Series, reps: int = 1000, seed: int = 0) -> dict:
    d = (a - b).dropna().to_numpy(float)
    rng = np.random.default_rng(seed)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(x), 4) for x in np.percentile(means, [2.5, 97.5])]}


def report(df: pd.DataFrame) -> dict:
    out = {"overall": {pol: summarize(g) for pol, g in df.groupby("policy")}}
    out["ktas_1_2"] = {pol: summarize(g) for pol, g in df[df["ktas"] <= 2].groupby("policy")}
    out["by_profile"] = {prof: {pol: summarize(g) for pol, g in part.groupby("policy")}
                         for prof, part in df.groupby("profile")}
    wide = df.pivot(index="patient", columns="policy", values="ndcg5")
    dist = wide["distance"].mean()
    out["ndcg5_vs_distance"] = {
        pol: {"relative": round(float(wide[pol].mean() / dist - 1), 4), **paired_ci(wide[pol], wide["distance"])}
        for pol in wide.columns if pol != "distance"}
    # NDCG 는 1 이 상한이라 거리순이 이미 높으면 올릴 수 있는 폭이 정해져 있다 (목표 +15% 와 비교할 때 함께 본다)
    out["ndcg5_vs_distance"]["ceiling_relative"] = round(float(1 / dist - 1), 4)
    return out


# ---------- 쏠림 시나리오 ----------

def crowd_groups(world: sim.World, n_groups: int, penalty: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    centers = sim.sample_patients(world, n_groups, seed)
    profile = "성인 복통"
    patient = sim.PROFILES[profile]
    res = {"without": [], "with": []}
    for g in centers.itertuples():
        members = []
        for _ in range(GROUP_SIZE):
            r, th = GROUP_RADIUS_KM * np.sqrt(rng.random()), rng.random() * 2 * np.pi
            members.append((g.lat + r * np.cos(th) / 111.0, g.lon + r * np.sin(th) / (111.0 * np.cos(np.radians(g.lat)))))
        facts = [candidate_facts(world, patient, la, lo, g.t, DIRECT[profile], AGE[profile], RELATED[profile],
                                 NEEDED[profile]) for la, lo in members]
        for mode in res:
            taken: dict[str, int] = {}
            fails = 0
            for c in facts:
                order, _ = order_ai(c, penalty, 3, taken if mode == "with" else None)
                top = c.loc[order[0]]
                h = top["hpid"]
                left = top["beds_true"] - taken.get(h, 0)
                fails += int(top["unknown"] or top["blocked_true"] or not left > 0)
                taken[h] = taken.get(h, 0) + 1
            res[mode].append({"fail_rate": fails / GROUP_SIZE, "max_same": max(taken.values())})
    return {mode: {"groups": len(v), "fail_rate": round(float(np.mean([x["fail_rate"] for x in v])), 4),
                   "max_same_hospital_mean": round(float(np.mean([x["max_same"] for x in v])), 2),
                   "all_same_hospital_rate": round(float(np.mean([x["max_same"] == GROUP_SIZE for x in v])), 4)}
            for mode, v in res.items()}


def stratified_patients(world: sim.World, seed: int, pool: int = 20000) -> pd.DataFrame:
    """중증도(KTAS 1~3 high / 4~5 low) × 가장 가까운 병원의 요청 시점 병상(0 이하 full / 초과 free)으로 STRATA 만큼 뽑는다.
    병상 기록이 없으면 뺀다. 한 칸이 모자라면 있는 만큼만 쓴다 (보고서의 patients 로 확인)."""
    cand = sim.sample_patients(world, pool, seed)
    h = world.hospitals
    lat, lon = h["lat"].to_numpy(), h["lon"].to_numpy()
    sev, room = [], []
    for p in cand.itertuples():
        nearest = h.index[int(np.argmin(sim.km(p.lat, p.lon, lat, lon)))]
        beds = world.beds(nearest, p.t)
        sev.append("high" if KTAS[p.profile] <= 3 else "low")
        room.append(None if np.isnan(beds) else ("full" if beds <= 0 else "free"))
    cand = cand.assign(severity=sev, room=room).dropna(subset=["room"])
    parts = [cand[(cand["severity"] == s) & (cand["room"] == r)].head(n) for (s, r), n in STRATA.items()]
    return pd.concat(parts, ignore_index=True)


def stratified_report(df: pd.DataFrame) -> dict:
    """칸별·방식별 요약. 성공 = 급한 환자는 진료 가능(top1_treatable), 경증은 도착 시 병상 있음(top1_accept)."""
    out = {}
    for (s, r), part in df.groupby(["severity", "room"]):
        key = f"{s}_{r}"
        out[key] = {pol: summarize(g) for pol, g in part.groupby("policy")}
        for pol, g in part.groupby("policy"):
            out[key][pol]["success"] = round(float(g["top1_treatable" if s == "high" else "top1_accept"].mean()), 4)
    return out


def main() -> None:
    data = store.DEFAULT_DB.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=data / "processed")
    parser.add_argument("--models", type=Path, default=data / "models")
    parser.add_argument("--patients", type=int, default=3000)
    parser.add_argument("--penalty", type=float, nargs="+", default=[30.0, 60.0])
    parser.add_argument("--groups", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stratified", action="store_true",
                        help="중증도×자리 200건 평가만 (결과: ranking_eval_stratified.json)")
    parser.add_argument("--urgent-bed-penalty", type=float, nargs="+", default=[],
                        help="--stratified 에서 급한 환자 병상 벌점을 바꿔 비교 (예: 10 20 40)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    world = sim.World(args.processed, args.models, model=COLUMN)
    if args.stratified:
        patients = stratified_patients(world, args.seed)
        results = evaluate(world, patients, [ranking.PENALTY_MIN], extra=("severity", "room"))
        extra_rows = []
        for ubp in args.urgent_bed_penalty:   # 급한 환자 병상 벌점 민감도
            for i, p in enumerate(patients.itertuples()):
                if KTAS[p.profile] > 3:
                    continue
                c = candidate_facts(world, sim.PROFILES[p.profile], p.lat, p.lon, p.t, DIRECT[p.profile],
                                    AGE[p.profile], RELATED[p.profile], NEEDED[p.profile])
                order, ai = order_ai(c, ranking.PENALTY_MIN, KTAS[p.profile], urgent_bed_penalty=ubp)
                extra_rows.append({"patient": i, "profile": p.profile, "ktas": KTAS[p.profile], "severity": p.severity,
                                   "room": p.room, "policy": f"ai_urgent_bed{int(ubp)}", "ai_mode": ai, **score(c, order)})
        results = pd.concat([results, pd.DataFrame(extra_rows)], ignore_index=True)
        out = {"assumptions": {"strata": {f"{s}_{r}": n for (s, r), n in STRATA.items()}, "high_ktas": [1, 2, 3],
                               "room": "가장 가까운 병원의 요청 시점 병상 0 이하 = full", "seed": args.seed,
                               "urgent_bed_penalty": ranking.URGENT_BED_PENALTY_MIN,
                               "margin": [ranking.MARGIN_TARGET_BEDS, ranking.MARGIN_MAX_MIN],
                               "missing_equipment_factor": capability.MISSING_FACTOR,
                               "needed_by_profile": {k: sorted(v) for k, v in NEEDED.items()},
                               "patients_by_stratum": {f"{s}_{r}": int(n) for (s, r), n
                                                       in patients.groupby(["severity", "room"]).size().items()}},
               **stratified_report(results)}
        path = args.models / "ranking_eval_stratified.json"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(path)
        return
    patients = sim.sample_patients(world, args.patients, args.seed)
    results = evaluate(world, patients, args.penalty)
    results.to_parquet(args.models / "ranking_eval_results.parquet", index=False)
    out = {"assumptions": {"patients": args.patients, "radius_km": sim.RADIUS_KM, "candidates": ranking.CANDIDATE_POOL,
                           "rel_eta_min": REL_ETA_MIN, "ktas_by_profile": KTAS, "age_by_profile": AGE,
                           "safety_downgrade": True, "model": COLUMN,
                           "period": [str(world.test_start), str(world.test_end)]},
           **report(results)}
    if args.groups:
        out["crowding"] = {"group_size": GROUP_SIZE, "radius_km": GROUP_RADIUS_KM,
                           **crowd_groups(world, args.groups, ranking.PENALTY_MIN, args.seed + 1)}
    path = args.models / "ranking_eval_report.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
