import json
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from algorithm import acceptance
from egen import store
from forecast import features

HPIDS = ["A1100010", "A1100015", "A1100043"]


def _dtm(dt) -> str:
    return dt.strftime("%Y%m%d%H%M%S")


def test_p_full_at_interpolates():
    assert acceptance.p_full_at(0.0, 0.3, 0.6, 0) == 0.0
    assert acceptance.p_full_at(0.0, 0.3, 0.6, 15) == pytest.approx(0.15)
    assert acceptance.p_full_at(0.0, 0.3, 0.6, 45) == pytest.approx(0.45)
    assert acceptance.p_full_at(0.0, 0.3, 0.6, 90) == pytest.approx(0.6)


def save_tiny_model(root):
    """특징 이름만 맞춘 작은 모델 (hvec 가 작을수록 만실)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, len(features.ALL_FEATURES))), columns=features.ALL_FEATURES)
    X["hvec"] = rng.integers(-3, 10, 400)
    y = (X["hvec"] <= 1).astype(int)
    for horizon in acceptance.HORIZONS:
        d = root / f"{horizon}min"
        d.mkdir(parents=True)
        booster = lgb.train({"objective": "binary", "verbose": -1, "min_data_in_leaf": 5}, lgb.Dataset(X, y), 20)
        booster.save_model(str(d / "seed0.txt"))
        meta = {"horizon": horizon, "features": features.ALL_FEATURES, "seeds": [0], "hospitals": HPIDS,
                "emcls_categories": []}
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        pd.DataFrame({"hpid": HPIDS, "hvec": [3.0, 1.0, 2.0]}).to_parquet(d / "hosp_mean.parquet")
        pd.DataFrame({"hpid": HPIDS * 24, "hour_int": [h for h in range(24) for _ in HPIDS], "hvec": 2.0}) \
            .to_parquet(d / "profile.parquet")


def add_live_beds(minutes_ago_runs=range(60, -1, -5)):
    now = store.now_kst()
    with store.connect() as conn:
        seen = store.iso(now - timedelta(minutes=20))
        store.save_bed_snapshots(conn, [
            {"hpid": "A1100010", "hvidate": _dtm(now - timedelta(minutes=21)), "hvec": "8", "hvs01": "20"},
            {"hpid": "A1100015", "hvidate": _dtm(now - timedelta(minutes=21)), "hvec": "-1", "hvs01": "20"},
        ], seen)
        for m in minutes_ago_runs:
            store.log_run(conn, store.iso(now - timedelta(minutes=m)), "beds", ok=True)


def test_predict_returns_probability_and_contributions(tmp_path):
    save_tiny_model(tmp_path)
    add_live_beds()
    model = acceptance.AcceptanceModel.load(tmp_path)
    out = model.predict({"A1100010": 10, "A1100015": 10, "A1100043": 10})
    assert set(out) == {"A1100010", "A1100015"}        # A1100043 은 최근 정상 병상값이 없어 빠짐
    assert out["A1100010"].accept_prob > out["A1100015"].accept_prob
    for p in out.values():
        assert 0 <= p.accept_prob <= 1 and p.accept_prob == pytest.approx(1 - p.p_full)
        assert set(p.contributions) <= set(features.ALL_FEATURES)
        assert len(p.contributions) <= acceptance.TOP_CONTRIBUTIONS


def test_no_prediction_when_collection_is_stale(tmp_path):
    save_tiny_model(tmp_path)
    add_live_beds(minutes_ago_runs=[90, 60, 30])
    assert acceptance.AcceptanceModel.load(tmp_path).predict({"A1100010": 10}) == {}


def test_missing_model_gives_empty_result(tmp_path, monkeypatch):
    monkeypatch.setenv("FULL_RISK_MODEL_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(acceptance, "_model", None)
    monkeypatch.setattr(acceptance, "_load_failed", False)
    assert acceptance.predict_accept_prob({"A1100010": 10}) == {}


def test_calibration_file_is_applied(tmp_path):
    save_tiny_model(tmp_path)
    add_live_beds()
    raw = acceptance.AcceptanceModel.load(tmp_path).predict({"A1100010": 30})["A1100010"].p_full
    for h in acceptance.HORIZONS:      # 모든 확률을 0.5 로 바꾸는 보정
        (tmp_path / f"{h}min" / "calibration.json").write_text(json.dumps({"method": "isotonic", "x": [0, 1], "y": [0.5, 0.5]}))
    calibrated = acceptance.AcceptanceModel.load(tmp_path).predict({"A1100010": 30})["A1100010"].p_full
    assert calibrated == pytest.approx(0.5) and raw != pytest.approx(0.5)


def test_calibrate_fit_and_apply():
    from forecast import calibrate
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < p ** 2).astype(int)      # 실제 확률은 p² (모델이 과대평가)
    for method in ("platt", "isotonic"):
        cal = calibrate.fit(method, p, y)
        out = calibrate.apply(json.loads(json.dumps(cal)), np.array([0.5]))[0]
        assert out == pytest.approx(0.25, abs=0.08)
    assert calibrate.apply({"method": "none"}, np.array([0.3]))[0] == 0.3


def test_conformal_file_sets_confidence(tmp_path):
    save_tiny_model(tmp_path)
    add_live_beds()
    assert acceptance.AcceptanceModel.load(tmp_path).predict({"A1100010": 30})["A1100010"].confident is None
    for h, t in ((30, 1.01), (60, 0.0)):       # 30분 상한은 늘 통과, 60분 상한은 늘 실패
        (tmp_path / f"{h}min" / "conformal.json").write_text(json.dumps({"alpha": 0.1, "full_threshold": t}))
    model = acceptance.AcceptanceModel.load(tmp_path)
    assert model.predict({"A1100010": 30})["A1100010"].confident is True
    assert model.predict({"A1100010": 60})["A1100010"].confident is False


def test_conformal_threshold_covers_full_cases():
    from forecast import conformal
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 5000)
    y = (rng.uniform(0, 1, 5000) < p).astype(int)
    t = conformal.full_threshold(p, y, 0.1)
    p2 = rng.uniform(0, 1, 5000)
    y2 = (rng.uniform(0, 1, 5000) < p2).astype(int)
    assert (p2[y2 == 1] >= t).mean() == pytest.approx(0.9, abs=0.03)
