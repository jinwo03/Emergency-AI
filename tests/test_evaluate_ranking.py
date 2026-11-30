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
