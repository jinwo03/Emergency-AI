"""Conformal 기준: '이 병원은 도착 시 만실이 아니다'라고 말해도 되는 만실 확률 상한을 정한다.

실행:
    python -m forecast.conformal                 # 비교 + 저장. 결과: data/models/conformal_report.json,
                                                 #   data/models/full_risk/{30,60}min/conformal.json
    python -m forecast.conformal --alpha 0.05

방법 (분할 conformal, 만실 데이터만 따로 맞춤 = Mondrian)
- 자료: 구간 이동 평가(full_risk)의 시험 구간 예측. 서비스 모델과 같은 특징 묶음이고, 저장된 보정이 있으면 먼저 적용한다.
- 실제로 만실이었던 데이터의 점수 1 - p 의 (1 - alpha) 분위수 q 를 구한다.
  만실 확률 p < 1 - q 이면 conformal 예측 집합에서 '만실'이 빠진다.
  즉, 실제 만실 데이터 가운데 이렇게 낮은 확률을 받는 경우는 alpha 이하다 (만실 데이터가 드물어서 전체가 아니라 만실 데이터만 따로 맞춘다).
- 보고서는 앞 구간으로 맞추고 마지막 구간에서 실제 범위(coverage)를 잰 값, 저장은 모든 구간으로 맞춘 값.

랭킹에서의 쓰임 (algorithm.ranking): 1순위 병원의 도착 시 만실 확률이 이 상한 이상이거나 예측이 없으면
'확신 낮음' 경고를 붙인다. 순서는 바꾸지 않는다. 재생 시뮬레이션에서 확신 낮은 요청에도 비용 공식 순서가
거리·병상순보다 총 소요 시간이 짧았기 때문이다 (docs 참고).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import calibrate
from forecast.full_risk import MODEL_DIR

ALPHA = 0.1


def quantile(scores: np.ndarray, alpha: float) -> float:
    """분할 conformal 분위수: 정렬한 점수의 ceil((n+1)(1-alpha)) 번째."""
    s = np.sort(np.asarray(scores, float))
    k = min(len(s), int(np.ceil((len(s) + 1) * (1 - alpha))))
    return float(s[k - 1])


def full_threshold(p: np.ndarray, y: np.ndarray, alpha: float) -> float:
    """만실 확률이 이 값 미만이면 예측 집합에서 '만실'이 빠진다."""
    return 1 - quantile(1 - p[y == 1], alpha)


def _predictions(horizon: int) -> pd.DataFrame:
    pred = pd.read_parquet(calibrate.MODELS / f"full_risk_predictions_{horizon}min.parquet",
                           columns=["fold", "full_future", calibrate.COLUMN])
    cal_path = MODEL_DIR / f"{horizon}min" / "calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None
    return pred.assign(p=calibrate.apply(cal, pred[calibrate.COLUMN]))


def evaluate(horizon: int, alpha: float) -> dict:
    pred = _predictions(horizon)
    last = pred["fold"].max()
    early, late = pred[pred["fold"] < last], pred[pred["fold"] == last]
    t = full_threshold(early["p"].to_numpy(), early["full_future"].to_numpy(), alpha)
    y, p = late["full_future"].to_numpy(), late["p"].to_numpy()
    return {
        "threshold": round(t, 4),
        "coverage_full": round(float((p[y == 1] >= t).mean()), 4),     # 1 - alpha 근처여야 함
        "share_confident": round(float((p < t).mean()), 4),           # '만실 아님'이라 말할 수 있는 데이터 비율
        "full_rate_when_confident": round(float(y[p < t].mean()), 5),
    }


def save(horizon: int, alpha: float) -> Path:
    pred = _predictions(horizon)
    out = {"alpha": alpha, "full_threshold": full_threshold(pred["p"].to_numpy(), pred["full_future"].to_numpy(), alpha),
           "fitted_on": f"full_risk_predictions_{horizon}min.parquet [{calibrate.COLUMN}]",
           "full_rows": int(pred["full_future"].sum())}
    path = MODEL_DIR / f"{horizon}min" / "conformal.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", type=int, nargs="+", default=[30, 60])
    parser.add_argument("--alpha", type=float, default=ALPHA)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    report = {f"{h}min": {a: evaluate(h, a) for a in sorted({0.2, 0.1, 0.05, args.alpha})} for h in args.horizons}
    out = calibrate.MODELS / "conformal_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out)
    for h in args.horizons:
        print(save(h, args.alpha))


if __name__ == "__main__":
    main()
