"""만실 확률 보정: Platt(로지스틱) / Isotonic 을 비교하고 고른 방법을 서비스 모델 폴더에 저장한다.

실행:
    python -m forecast.calibrate                    # 비교만. 결과: data/models/calibration_report.json
    python -m forecast.calibrate --save isotonic    # 고른 방법을 data/models/full_risk/{30,60}min/calibration.json 에 저장

보정 학습 자료는 구간 이동 평가(full_risk)의 시험 구간 예측이다 (모델이 학습하지 않은 시각, 서비스 모델과 같은 특징).
서비스 모델의 검증 구간 예측(valid_predictions)은 조기 종료에 쓴 구간이라 보정 학습에 쓰지 않는다.

평가 두 가지
- 시간순: 앞 구간들로 보정을 맞추고 마지막 구간에서 잰다.
- 서비스 모델: 모든 구간으로 맞추고, 서비스 모델의 검증 구간(더 나중 시각, 다른 학습 기간)에서 잰다.
지표: Brier, 로그 손실, ECE (전체 / 거의 만실 1~3자리), 그리고 '수용 확률 99% 이상'이라고 말한 데이터의 실제 만실 비율.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from egen import store
from forecast.full_risk import MODEL_DIR, NEAR_FULL, metrics

MODELS = store.DEFAULT_DB.parent / "models"
COLUMN = "lgbm_base+spatial+message"    # 서비스 모델과 같은 특징 묶음
METHODS = ["none", "platt", "isotonic"]
EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit(method: str, p: np.ndarray, y: np.ndarray) -> dict:
    """보정 함수를 JSON 으로 저장할 수 있는 dict 로 돌려준다."""
    if method == "none":
        return {"method": "none"}
    if method == "platt":
        lr = LogisticRegression(C=1e6).fit(_logit(p)[:, None], y)
        return {"method": "platt", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
        return {"method": "isotonic", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    raise ValueError(method)


def apply(cal: dict | None, p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    if not cal or cal["method"] == "none":
        return p
    if cal["method"] == "platt":
        return 1 / (1 + np.exp(-(cal["a"] * _logit(p) + cal["b"])))
    if cal["method"] == "isotonic":
        return np.interp(p, cal["x"], cal["y"])
    raise ValueError(cal["method"])


def report(y: np.ndarray, p: np.ndarray, hvec: np.ndarray) -> dict:
    near = (hvec >= NEAR_FULL[0]) & (hvec <= NEAR_FULL[1])
    sure = p <= 0.01                                   # 화면에 '수용 확률 99% 이상'으로 나갈 데이터
    return {
        "all": metrics(y, p),
        "near_full_1_3": metrics(y[near], p[near]),
        "said_99pct_accept": {"n": int(sure.sum()), "actual_full_rate": round(float(y[sure].mean()), 5) if sure.any() else None},
    }


def compare(horizon: int) -> dict:
    pred = pd.read_parquet(MODELS / f"full_risk_predictions_{horizon}min.parquet")
    valid = pd.read_parquet(MODEL_DIR / f"{horizon}min" / "valid_predictions.parquet")
    last = pred["fold"].max()
    early, late = pred[pred["fold"] < last], pred[pred["fold"] == last]
    out = {"time_split": {}, "service_model": {}}
    for method in METHODS:
        cal = fit(method, early[COLUMN].to_numpy(), early["full_future"].to_numpy())
        out["time_split"][method] = report(late["full_future"].to_numpy(), apply(cal, late[COLUMN]), late["hvec"].to_numpy())
        cal = fit(method, pred[COLUMN].to_numpy(), pred["full_future"].to_numpy())
        out["service_model"][method] = report(valid["full_future"].to_numpy(), apply(cal, valid["p_full"]),
                                              valid["hvec"].to_numpy())
    return out


def save(horizon: int, method: str) -> Path:
    pred = pd.read_parquet(MODELS / f"full_risk_predictions_{horizon}min.parquet")
    cal = fit(method, pred[COLUMN].to_numpy(), pred["full_future"].to_numpy())
    cal |= {"fitted_on": f"full_risk_predictions_{horizon}min.parquet [{COLUMN}]", "rows": len(pred),
            "fitted_at": store.iso(store.now_kst())}
    path = MODEL_DIR / f"{horizon}min" / "calibration.json"
    path.write_text(json.dumps(cal, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", type=int, nargs="+", default=[30, 60])
    parser.add_argument("--save", choices=METHODS, help="이 방법으로 보정을 맞춰 서비스 모델 폴더에 저장")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.save:
        for h in args.horizons:
            print(save(h, args.save))
        return
    result = {f"{h}min": compare(h) for h in args.horizons}
    out = MODELS / "calibration_report.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
