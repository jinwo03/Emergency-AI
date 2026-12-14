"""도착 시점 수용 확률 (B 모델 서비스).

저장된 LightGBM(forecast.full_risk --save)으로 병원별 30·60분 뒤 만실 확률을 구하고,
도착 시간(ETA)에 맞춰 잇는다. 특징은 학습과 같은 코드(forecast.features)로, DB 의 최근 WINDOW_MIN 분만 읽어 만든다.

- 수용 확률 = 1 - 도착 시 만실 확률. 메시지(안전 필터) 반영은 랭킹 조립 단계에서 곱한다.
- 모델 폴더에 calibration.json 이 있으면 확률 보정(forecast.calibrate)을 적용한다. 지금은 'none'
  (보정 전 확률이 이미 잘 맞아서. data/models/calibration_report.json 참고).
- 모델 폴더에 conformal.json 이 있으면 도착 시간에 맞는 쪽(45분 이하 30분 모델, 넘으면 60분 모델)의 상한과 비교해
  confident 를 채운다. 상한 미만이면 '만실 아님'을 conformal 보장(alpha) 아래에서 말할 수 있다 (forecast.conformal).
- 0·30·60분 사이는 선형으로 잇는다 (0분 = 지금 만실 여부). 재생 평가(forecast.simulate)와 같은 식이다.
- 기여도(SHAP)는 LightGBM pred_contrib 의 seed 평균이다. explain() 형식에 맞춰 부호를 바꿔
  양수 = 수용 확률을 높임으로 돌려준다.
- 병상 수집 결과가 FRESH_MIN 분보다 오래됐거나 병원 병상값이 정상값이 아니면 그 병원은 예측하지 않는다 (None).

새 병상 수집이 들어올 때(격자 시각이 바뀔 때)만 다시 계산하고, 그 사이에는 캐시를 쓴다.
다시 계산에 몇 초 걸리므로 서버는 start_refresher() 로 백그라운드에서 미리 계산해 둔다.
"""
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from egen import store
from forecast import calibrate, features
from preprocessing import clean, grid as grid_mod, message_status

log = logging.getLogger(__name__)

HORIZONS = (30, 60)
FRESH_MIN = 15          # 마지막 병상 수집이 이보다 오래되면 예측하지 않는다
BED_BUFFER_MIN = 60     # 창 시작보다 이만큼 앞선 갱신까지 읽는다 (격자 첫 데이터 값을 채우려고)
TOP_CONTRIBUTIONS = 5


def model_dir() -> Path:
    return Path(os.getenv("FULL_RISK_MODEL_DIR") or store.DEFAULT_DB.parent / "models" / "full_risk")


def p_full_at(p0: float, p30: float, p60: float, eta_min: float) -> float:
    """도착 시 만실 확률. 0·30·60분 사이는 선형으로 잇고 60분 뒤는 60분 값을 쓴다."""
    if eta_min <= 30:
        return p0 + (p30 - p0) * eta_min / 30
    return p30 + (p60 - p30) * min(eta_min - 30, 30) / 30


@dataclass
class HorizonModel:
    horizon: int
    boosters: list
    meta: dict
    tables: dict
    calibration: dict | None = None
    conformal: dict | None = None

    @classmethod
    def load(cls, d: Path) -> "HorizonModel":
        import lightgbm as lgb
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        boosters = [lgb.Booster(model_file=str(d / f"seed{s}.txt")) for s in meta["seeds"]]
        hosp = pd.read_parquet(d / "hosp_mean.parquet").set_index("hpid")["hvec"]
        prof = pd.read_parquet(d / "profile.parquet").set_index(["hpid", "hour_int"])["hvec"]
        cal_path = d / "calibration.json"
        cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None
        conf_path = d / "conformal.json"
        conf = json.loads(conf_path.read_text(encoding="utf-8")) if conf_path.exists() else None
        return cls(meta["horizon"], boosters, meta, {"hosp_mean": hosp, "prof": prof}, cal, conf)

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(보정한 만실 확률, 기여도 행렬[행, 특징]). 기여도는 보정 전 로그 오즈 단위, 만실 쪽이 양수."""
        x = X[self.meta["features"]]
        p = calibrate.apply(self.calibration, np.mean([b.predict(x) for b in self.boosters], axis=0))
        contrib = np.mean([b.predict(x, pred_contrib=True)[:, :-1] for b in self.boosters], axis=0)
        return p, contrib


@dataclass
class Forecast:
    slot: pd.Timestamp | None
    hvec_now: dict[str, float] = field(default_factory=dict)
    p: dict[int, dict[str, float]] = field(default_factory=dict)                     # 시간 → 병원 → 만실 확률
    contributions: dict[int, dict[str, dict[str, float]]] = field(default_factory=dict)


@dataclass(frozen=True)
class Prediction:
    accept_prob: float
    p_full: float
    contributions: dict[str, float]      # 양수 = 수용 확률을 높임 (explain 형식)
    confident: bool | None = None        # conformal 상한 미만이면 True. 기준 파일이 없으면 None


class AcceptanceModel:
    def __init__(self, models: dict[int, HorizonModel]):
        self.models = models
        first = next(iter(models.values())).meta
        self.hospitals: list[str] = first["hospitals"]
        self.categories: list = first["emcls_categories"]
        self._cache: Forecast | None = None
        self._lock = threading.Lock()       # 요청과 백그라운드 계산이 겹쳐도 한 번만 계산

    @classmethod
    def load(cls, d: Path | None = None) -> "AcceptanceModel":
        d = d or model_dir()
        return cls({h: HorizonModel.load(d / f"{h}min") for h in HORIZONS})

    # ---------- 입력 ----------

    def live_inputs(self, now: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """DB 최근 구간으로 전처리와 같은 형식의 격자·병원·메시지 격자를 만든다."""
        from algorithm import safety_filter     # 정답 폴더 읽기를 안전 필터와 같이 쓴다
        start = now - pd.Timedelta(minutes=features.WINDOW_MIN)
        with clean.open_readonly(store.db_path()) as conn:
            runs = clean.load_bed_runs(conn, store.iso(start.to_pydatetime()))
            beds, _ = clean.clean_beds(conn, store.iso((start - pd.Timedelta(minutes=BED_BUFFER_MIN)).to_pydatetime()),
                                       self.hospitals)
            messages, _ = clean.clean_messages(conn, store.iso(start.to_pydatetime()))
            hospitals = clean._read(conn, "SELECT hpid, lat, lon, emcls FROM hospitals")
        grid, _ = grid_mod.build_grid(beds, runs)
        targets, _ = message_status.build_targets(messages, safety_filter.answers())
        message_grid, _ = message_status.build_message_grid(targets, grid["t"])
        return grid, hospitals, message_grid[features.MESSAGE_COLUMNS]

    # ---------- 예측 ----------

    def forecast(self, now: pd.Timestamp | None = None) -> Forecast:
        now = now or pd.Timestamp(store.now_kst())
        with clean.open_readonly(store.db_path()) as conn:
            recent = _recent_runs(conn, now - pd.Timedelta(minutes=FRESH_MIN))
        if not recent:
            return Forecast(slot=None)
        slot = pd.Timestamp(recent[-1]).floor(grid_mod.SLOT)
        if self._cache is not None and self._cache.slot == slot:
            return self._cache
        with self._lock:
            if self._cache is not None and self._cache.slot == slot:
                return self._cache
            self._cache = self._compute(now, slot)
            return self._cache

    def _compute(self, now: pd.Timestamp, slot: pd.Timestamp) -> Forecast:
        grid, hospitals, messages = self.live_inputs(now)
        out = Forecast(slot=slot)
        for horizon, model in self.models.items():
            frames, hvec = features.feature_frames(grid, hospitals, messages, horizon,
                                                   columns=pd.Index(self.hospitals), categories=self.categories)
            mask = np.zeros(hvec.shape, bool)
            mask[-1] = hvec.iloc[-1].notna().to_numpy()       # 마지막 격자 시각, 정상값이 있는 병원만
            X = features.apply_profile(features.add_time_keys(features.to_rows(frames, mask), horizon), model.tables)
            p, contrib = model.predict(X)
            names = model.meta["features"]
            out.p[horizon] = dict(zip(X["hpid"], p.tolist()))
            out.contributions[horizon] = {h: dict(zip(names, row.tolist())) for h, row in zip(X["hpid"], contrib)}
            out.hvec_now = dict(zip(X["hpid"], X["hvec"].tolist()))
        return out

    def predict(self, eta_min: dict[str, float], now: pd.Timestamp | None = None) -> dict[str, Prediction]:
        """병원 → 도착 시점 수용 확률. 예측할 수 없는 병원은 결과에 없다."""
        fc = self.forecast(now)
        out = {}
        for h, eta in eta_min.items():
            if h not in fc.hvec_now or any(h not in fc.p[k] for k in HORIZONS):
                continue
            p0 = 1.0 if fc.hvec_now[h] <= 0 else 0.0
            p = p_full_at(p0, fc.p[30][h], fc.p[60][h], eta)
            horizon = 30 if eta <= 45 else 60
            raw = fc.contributions[horizon][h]
            top = sorted(raw.items(), key=lambda kv: -abs(kv[1]))[:TOP_CONTRIBUTIONS]
            conf = self.models[horizon].conformal
            out[h] = Prediction(accept_prob=round(1 - p, 4), p_full=round(p, 4),
                                contributions={k: round(-v, 4) for k, v in top},
                                confident=None if conf is None else bool(p < conf["full_threshold"]))
        return out


def _recent_runs(conn, since: pd.Timestamp) -> list[str]:
    """since 이후 병상 수집 성공 시각 (오래된 순). load_bed_runs 는 비어 있으면 오류라서 따로 둔다."""
    rows = conn.execute("SELECT started_at FROM collection_runs WHERE kind='beds' AND ok=1 AND started_at >= ? "
                        "ORDER BY started_at", (store.iso(since.to_pydatetime()),)).fetchall()
    return [r[0] for r in rows]


_model: AcceptanceModel | None = None
_load_failed = False


def get_model() -> AcceptanceModel | None:
    """저장된 모델. 없거나 읽기에 실패하면 None (랭킹은 fallback 으로 응답)."""
    global _model, _load_failed
    if _model is None and not _load_failed:
        try:
            _model = AcceptanceModel.load()
        except Exception:
            log.warning("수용 확률 모델을 읽지 못했습니다: %s", model_dir(), exc_info=True)
            _load_failed = True
    return _model


def predict_accept_prob(eta_min: dict[str, float], now: pd.Timestamp | None = None) -> dict[str, Prediction]:
    """병원 → 도착 시점 수용 확률과 기여도. 모델이 없거나 데이터가 오래됐으면 빈 dict."""
    model = get_model()
    if model is None:
        return {}
    try:
        return model.predict(eta_min, now)
    except Exception:
        log.warning("수용 확률 예측 실패", exc_info=True)
        return {}


def start_refresher(interval_s: float = 30) -> threading.Thread | None:
    """interval_s 마다 예측을 미리 계산해 두는 백그라운드 스레드. 모델이 없으면 시작하지 않는다."""
    if get_model() is None:
        return None

    def loop():
        stop = threading.Event()
        while not stop.wait(interval_s):
            try:
                get_model().forecast()
            except Exception:
                log.warning("수용 확률 미리 계산 실패", exc_info=True)

    try:
        get_model().forecast()          # 서버 시작 직후 첫 요청도 기다리지 않게
    except Exception:
        log.warning("수용 확률 첫 계산 실패", exc_info=True)
    thread = threading.Thread(target=loop, name="acceptance-refresher", daemon=True)
    thread.start()
    return thread
