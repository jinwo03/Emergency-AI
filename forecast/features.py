"""만실 예측 특징: 학습(full_risk)과 서비스(algorithm.acceptance)가 같은 코드로 만든다.

입력은 전처리 결과와 같은 형식의 표 세 개다.
- grid: 병원 × 5분 격자 병상 (preprocessing.grid.build_grid)
- hospitals: hpid, lat, lon, emcls
- messages: 격자 시각별 메시지 줄 (preprocessing.message_status.build_message_grid)
학습은 전체 기간 parquet 을, 서비스는 최근 WINDOW_MIN 분만 DB 에서 바로 만든 표를 넣는다.

시각마다 달라지지 않는 학습 기간 정보(병원 평소 패턴, emcls 범주, 병원 목록)는 모델과 함께 저장해서
서비스 때 그대로 쓴다 (profile_tables / apply_profile, emcls_categories, hospitals).
"""
import numpy as np
import pandas as pd

SLOT_MIN = 5
NEIGHBORS = 5
LAGS_MIN = [5, 15, 30, 60, 120]
# 서비스 때 DB 에서 읽을 기간: 가장 긴 지난값(120분) + 여유
WINDOW_MIN = 180

FEATURE_SETS = {
    "base": ["hvec", "hvs01", "occupancy", *[f"d{m}" for m in LAGS_MIN], "min60", "max60", "data_age_min",
             "hour", "dow", "weekend", "target_hour", "emcls", "hosp_mean", "prof_now", "prof_target", "prof_delta"],
    "spatial": ["nb_full", "nb_occ", "nb_docc30"],
    "message": ["msg_blocked", "msg_all_blocked", "msg_ask", "severe_blocked", "msg_series"],
}
ALL_FEATURES = [f for fs in FEATURE_SETS.values() for f in fs]
MESSAGE_COLUMNS = ["hpid", "t", "series_id", "msg_type", "departments", "disease_codes", "conditions", "status",
                   "caution"]


def _matrix(grid: pd.DataFrame, column: str) -> pd.DataFrame:
    return grid.pivot(index="t", columns="hpid", values=column)


def neighbors(hospitals: pd.DataFrame, columns: pd.Index, k: int = NEIGHBORS) -> dict[str, list[str]]:
    """위경도 기준 가까운 병원 k 곳 (자기 자신 제외)."""
    h = hospitals.set_index("hpid").reindex(columns)
    lat, lon = np.radians(h["lat"].to_numpy(float)), np.radians(h["lon"].to_numpy(float))
    d = (np.sin((lat[:, None] - lat[None]) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2)
    np.fill_diagonal(d, np.inf)
    d = np.where(np.isnan(d), np.inf, d)
    order = np.argsort(d, axis=1)[:, :k]
    return {columns[i]: [columns[j] for j in order[i]] for i in range(len(columns))}


def message_features(messages: pd.DataFrame, index: pd.Index, columns: pd.Index) -> dict[str, pd.DataFrame]:
    m = messages
    general, severe = m["msg_type"] == "응급", m["msg_type"] == "중증"
    blocked = m["status"].isin(["불가", "기존 환자만"])
    whole = (m["departments"] == "전체") & (m["disease_codes"] == "") & (m["conditions"] == "")
    flags = {
        "msg_blocked": general & blocked,
        "msg_all_blocked": general & blocked & whole,
        "msg_ask": general & (m["caution"].str.contains("문의", na=False) | (m["status"] == "어려움")),
        "severe_blocked": severe & blocked,
    }
    out = {}
    for name, mask in flags.items():
        counts = m.loc[mask].groupby(["t", "hpid"]).size().unstack(fill_value=0)
        out[name] = counts.reindex(index=index, columns=columns, fill_value=0).astype(float)
    series = m.loc[general].groupby(["t", "hpid"])["series_id"].nunique().unstack(fill_value=0)
    out["msg_series"] = series.reindex(index=index, columns=columns, fill_value=0).astype(float)
    return out


def emcls_categories(hospitals: pd.DataFrame, columns: pd.Index) -> list:
    """emcls 범주 순서. 학습 때 정해서 저장하고 서비스 때 같은 순서로 숫자를 매긴다."""
    return list(hospitals.set_index("hpid")["emcls"].reindex(columns).astype("category").cat.categories)


def feature_frames(grid: pd.DataFrame, hospitals: pd.DataFrame, messages: pd.DataFrame, horizon: int,
                   columns: pd.Index | None = None, categories: list | None = None
                   ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """시각 × 병원 특징 표들과 정상값만 남긴 병상(hvec) 표. 학습 기간 패턴 특징(hosp_mean 등)은 빠져 있다.

    columns: 병원 목록(이웃 계산 기준). 서비스 때는 학습 때 목록을 넣는다. 없으면 grid 의 병원.
    categories: emcls 범주. 서비스 때는 학습 때 범주를 넣는다.
    """
    grid = grid.copy()
    grid["ok"] = ~grid["is_stale"] & ~grid["collection_gap"] & (grid["hvec_suspect"] != True) & grid["hvec"].notna()
    hvec = _matrix(grid, "hvec").astype(float)
    T = hvec.index
    H = pd.Index(columns) if columns is not None else hvec.columns
    hvec = hvec.reindex(columns=H)
    ok = _matrix(grid, "ok").reindex(index=T, columns=H).fillna(False).astype(bool)
    hvec = hvec.where(ok)
    cap = _matrix(grid, "hvs01").astype(float).reindex(index=T, columns=H)
    cap = cap.where(cap > 0).ffill()
    age = _matrix(grid, "data_age_min").astype(float).reindex(index=T, columns=H)

    f: dict[str, pd.DataFrame] = {"hvec": hvec, "hvs01": cap, "occupancy": 1 - hvec / cap, "data_age_min": age}
    for lag in LAGS_MIN:
        f[f"d{lag}"] = hvec - hvec.shift(lag // SLOT_MIN)
    f["min60"] = hvec.rolling(60 // SLOT_MIN, min_periods=1).min()
    f["max60"] = hvec.rolling(60 // SLOT_MIN, min_periods=1).max()

    def broadcast(values) -> pd.DataFrame:
        return pd.DataFrame(np.repeat(np.asarray(values, float)[:, None], len(H), axis=1), index=T, columns=H)

    target_time = T + pd.Timedelta(minutes=horizon)
    f["hour"] = broadcast(T.hour + T.minute / 60)
    f["dow"] = broadcast(T.day_of_week)
    f["weekend"] = broadcast(T.day_of_week >= 5)
    f["target_hour"] = broadcast(target_time.hour + target_time.minute / 60)
    cats = categories if categories is not None else emcls_categories(hospitals, H)
    emcls = pd.Categorical(hospitals.set_index("hpid")["emcls"].reindex(H), categories=cats).codes
    f["emcls"] = pd.DataFrame(np.repeat(np.asarray(emcls, float)[None], len(T), axis=0), index=T, columns=H)

    # 주변 병원: 만실 비율, 평균 점유율, 30분 점유율 변화
    nb = neighbors(hospitals, H)
    full_now = (hvec <= 0).astype(float).where(hvec.notna())
    occ = f["occupancy"]
    f["nb_full"] = pd.DataFrame({h: full_now[nb[h]].mean(axis=1) for h in H})
    f["nb_occ"] = pd.DataFrame({h: occ[nb[h]].mean(axis=1) for h in H})
    f["nb_docc30"] = f["nb_occ"] - f["nb_occ"].shift(30 // SLOT_MIN)

    f |= message_features(messages, T, H)
    return {name: frame.reindex(index=T, columns=H) for name, frame in f.items()}, hvec


def to_rows(frames: dict[str, pd.DataFrame], mask: np.ndarray) -> pd.DataFrame:
    """특징 표들을 mask 가 참인 (시각, 병원) 데이터의 행으로 편다."""
    any_frame = next(iter(frames.values()))
    T, H = any_frame.index, any_frame.columns
    rows = {name: frame.to_numpy(float)[mask] for name, frame in frames.items()}
    tt = np.broadcast_to(np.asarray(T)[:, None], mask.shape)[mask]
    hh = np.broadcast_to(np.asarray(H)[None], mask.shape)[mask]
    return pd.DataFrame({"t": tt, "hpid": hh, **rows})


def add_time_keys(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    t_index = pd.DatetimeIndex(df["t"])
    df["day"] = t_index.normalize()
    df["hour_int"] = t_index.hour
    df["target_hour_int"] = (t_index + pd.Timedelta(minutes=horizon)).hour
    return df


def profile_tables(train: pd.DataFrame) -> dict[str, pd.Series]:
    """병원 평균 병상, 병원 × 시간대 평균 병상. 학습 기간 행으로만 만든다."""
    return {"hosp_mean": train.groupby("hpid")["hvec"].mean(),
            "prof": train.groupby(["hpid", "hour_int"])["hvec"].mean()}


def apply_profile(df: pd.DataFrame, tables: dict[str, pd.Series]) -> pd.DataFrame:
    out = df.copy()
    prof = tables["prof"]
    out["hosp_mean"] = out["hpid"].map(tables["hosp_mean"])
    out["prof_now"] = pd.MultiIndex.from_arrays([out["hpid"], out["hour_int"]]).map(prof).to_numpy(float)
    out["prof_target"] = pd.MultiIndex.from_arrays([out["hpid"], out["target_hour_int"]]).map(prof).to_numpy(float)
    out["prof_delta"] = out["prof_target"] - out["prof_now"]
    return out
