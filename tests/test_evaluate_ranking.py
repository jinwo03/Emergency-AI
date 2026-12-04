import numpy as np
import pandas as pd
import pytest

from algorithm import ranking
from forecast import evaluate_ranking as ev


def cands(**over):
    """A(가까움, 만실 위험 큼), B(조금 멂, 안전), C(멂, 지금 메시지로 불가)."""
    c = pd.DataFrame({
        "hpid": ["A", "B", "C"], "km": [1.0, 3.0, 5.0], "eta": [2, 6, 10],
        "beds_now": [1.0, 5.0, 8.0], "msg_now": ["가능", "가능", "불가"],
        "predicted": [True, True, True], "p_full": [0.9, 0.0, 0.0],
        "beds_true": [0.0, 4.0, 8.0], "unknown": [False] * 3,
        "full_true": [True, False, False], "blocked_true": [False, False, True],
    })
    for k, v in over.items():
        c[k] = v
    if "msg_now_raw" not in over:
        c["msg_now_raw"] = c["msg_now"]
    c["accept"] = ~c["unknown"] & ~c["full_true"] & ~c["blocked_true"]
    c["rel"] = c["accept"] * np.clip(1 - c["eta"] / ev.REL_ETA_MIN, 0, None)
    return c


def test_ndcg_perfect_and_worse():
    c = cands()
    assert ev.ndcg(c, [1, 0, 2], "rel") == pytest.approx(1.0)       # 받아 주는 곳은 B 하나
    assert ev.ndcg(c, [0, 1, 2], "rel") == pytest.approx(1 / np.log2(3))


def test_ai_filters_known_block_and_avoids_full_risk():
    order, ai = ev.order_ai(cands(), 30, 3)
    assert ai and order == [1, 0]                    # C 는 빠지고, A(2 + 27분) 보다 B(6분) 먼저
    s = ev.score(cands(), order)
    assert s["top1_accept"] and not s["top1_blocked_known"]


def test_distance_top1_counts_full():
    s = ev.score(cands(), ev.order_distance(cands()))
    assert s["top1_full"] and not s["top1_accept"]


def test_too_few_predictions_uses_beds_order():
    order, ai = ev.order_ai(cands(predicted=[False, False, True]), 30, 3)
    assert not ai and order[0] == 0                   # 병상 있는 곳 거리순 (A 도 지금은 1자리)


def test_crowding_only_for_mild_and_close_costs():
    c = cands(p_full=[0.0, 0.0, 0.0])                 # A 2분, B 6분 → 차이 4분 < CROWD_MAX_MIN
    assert ev.order_ai(c, 30, 3, {"A": 1})[0][0] == 1     # A 병상 1, 추천 1 → 부하 1 → +5분
    assert ev.order_ai(c, 30, 2, {"A": 1})[0][0] == 0     # KTAS 2 는 그대로
    assert ranking.CROWD_MAX_MIN == 5


def test_crowding_with_unknown_beds():
    c = cands(p_full=[0.0, 0.0, 0.0], beds_now=[np.nan, 5.0, 8.0], predicted=[False, True, True])
    assert ev.order_ai(c, 30, 3, {"A": 1})[0][0] == 1     # 병상 모름 → 분모 1


# ---------- 안전 필터의 '어려움으로 낮추기' ----------

from datetime import datetime

from algorithm import safety_filter
from forecast import simulate as sim

T0 = pd.Timestamp("2026-11-20 14:00", tz="Asia/Seoul")


def world_with_message(text, lines):
    w = object.__new__(sim.World)
    w.messages = {"H1": [(T0 - pd.Timedelta(hours=1), T0 + pd.Timedelta(hours=3), lines, text)]}
    return w


def test_msg_status_applies_server_downgrade_only_when_asked():
    w = world_with_message("3개월이하소아환자발열진료불가", [["", "소아청소년과", "", "소아", "", "불가", ""]])
    patient = sim.PROFILES["소아 발열"]
    direct = ev.DIRECT["소아 발열"]
    assert w.msg_status("H1", T0, patient, T0) == "불가"                              # 정답: 문구 그대로
    assert w.msg_status("H1", T0, patient, T0, direct, 5) == "어려움"                 # 서버: 나이 기준 밖
    assert w.msg_status("H1", T0, patient, T0, direct, 0) == "불가"


def test_profiles_have_direct_patient_and_age():
    assert set(ev.DIRECT) == set(sim.PROFILES) and set(ev.AGE) == set(sim.PROFILES)
    assert ev.AGE["소아 발열"] < 15 <= ev.AGE["성인 복통"]


def test_downgraded_hospital_kept_with_half_acceptance():
    c = cands(msg_now=["어려움", "가능", "불가"], msg_now_raw=["불가", "가능", "불가"], p_full=[0.0, 0.0, 0.0])
    order, ai = ev.order_ai(c, 60, 2)
    assert ai and order == [1, 0]                    # A 2 + 60 × 0.5 = 32분 > B 6분, C 는 빠짐
    order, _ = ev.order_ai(c.assign(eta=[2, 40, 10]), 60, 2)
    assert order[0] == 0                             # B 가 40분이면 A(32분)가 1순위
    s = ev.score(c, order)
    assert s["top1_downgraded"] and s["top1_blocked_known"]


def test_profiles_follow_triage_internal_medicine():
    for name in ("성인 복통", "뇌경색 의심", "심근경색 의심", "소아 발열", "성인 골절"):
        assert "내과" in sim.PROFILE_INPUTS[name][0]
    assert "내과" not in sim.PROFILE_INPUTS["눈 외상"][0]


def test_broad_department_block_is_difficult_now_but_not_blocked_at_arrival():
    w = world_with_message("[혈액내과]신환수용불가", [["", "혈액·종양내과", "", "", "", "불가", ""]])
    name = "성인 복통"
    patient, direct = sim.PROFILES[name], ev.DIRECT[name]
    assert w.msg_status("H1", T0, patient, T0) == "불가"                        # 넓힌 진료과로는 걸림
    assert w.msg_status("H1", T0, patient, T0, direct, ev.AGE[name]) == "어려움"  # 서버: 낮춤
    assert w.msg_status("H1", T0, ev.truth_patient(name), T0) == "가능"          # 정답: 넓히지 않은 환자
