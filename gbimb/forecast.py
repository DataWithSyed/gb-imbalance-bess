"""Causal multi-lead imbalance-price forecasts.

Timing convention (see README): the decision for settlement period t is taken at gate closure,
one hour (2 SPs) before t starts. The latest *published* imbalance price is then conservatively
taken as SP t-4 (t-3 has just ended and its price may not be out yet). Every feature for a
forecast of period t+k (lead k = 0..H-1) uses only data at index <= t-4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

LAG = 4            # SPs between last known price and decision period
WEEK = 336         # SPs in a week
FEATURES = ["lead", "y0", "y1", "y2", "y4", "niv0", "niv1", "mid0", "y_day", "y_week", "mid_day",
            "roll_med", "roll_std", "hod_sin", "hod_cos", "dow", "weekend"]


def design(panel: pd.DataFrame, H: int = 12) -> pd.DataFrame:
    """Long table with one row per (decision t, lead k). Rows need t-4-WEEK >= 0."""
    y = panel["imb"].to_numpy(float)
    niv = panel["niv"].to_numpy(float)
    mid = panel["mid"].to_numpy(float)
    n = len(y)
    known = pd.Series(y)
    roll_med = known.rolling(WEEK, min_periods=WEEK // 2).median().to_numpy()
    roll_std = known.rolling(48, min_periods=24).std().to_numpy()
    local = panel.index.tz_convert("Europe/London")
    hod = (local.hour + local.minute / 60).to_numpy()
    dow = local.dayofweek.to_numpy()
    t0 = LAG + WEEK
    ts = np.arange(t0, n)
    frames = []
    for k in range(H):
        j = ts + k
        ok = j < n
        t, j = ts[ok], j[ok]
        i = t - LAG
        frames.append(pd.DataFrame({
            "t": t, "j": j, "lead": k,
            "y0": y[i], "y1": y[i - 1], "y2": y[i - 2], "y4": y[i - 4],
            "niv0": niv[i], "niv1": niv[i - 1], "mid0": mid[i],
            "y_day": y[j - 48], "y_week": y[j - WEEK], "mid_day": mid[j - 48],
            "roll_med": roll_med[i], "roll_std": roll_std[i],
            "hod_sin": np.sin(2 * np.pi * hod[j] / 24), "hod_cos": np.cos(2 * np.pi * hod[j] / 24),
            "dow": dow[j], "weekend": (dow[j] >= 5).astype(int),
            "target": y[j],
        }))
    return pd.concat(frames, ignore_index=True)


def fit_predict(D: pd.DataFrame, test_t0: int, refit_every: int, quantiles=(0.1, 0.5, 0.9),
                mean: bool = True, max_iter: int = 300, seed: int = 0,
                winsor: tuple[float, float] | None = (0.001, 0.999), raw_mean: bool = False) -> pd.DataFrame:
    """Expanding-window refits (mean model: training target winsorised at the training-window `winsor`
    quantiles; set raw_mean=True to also fit the un-winsorised squared-error model as `mean_raw`).

    Expanding-window refits at test_t0, test_t0+refit_every, ...; training rows need target index j < refit start."""
    out = []
    T_end = int(D["t"].max()) + 1
    starts = list(range(test_t0, T_end, refit_every))
    for s in starts:
        tr = D[D["j"] < s]
        te = D[(D["t"] >= s) & (D["t"] < s + refit_every)]
        if te.empty:
            continue
        pred = te[["t", "j", "lead", "target"]].copy()
        X, Xt = tr[FEATURES].to_numpy(), te[FEATURES].to_numpy()
        for q in quantiles:
            m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=max_iter,
                                              learning_rate=0.06, max_leaf_nodes=31,
                                              min_samples_leaf=50, random_state=seed)
            m.fit(X, tr["target"].to_numpy())
            pred[f"q{int(q * 100)}"] = m.predict(Xt)
        ytr = tr["target"].to_numpy()
        variants = []
        if mean:
            lo, hi = np.quantile(ytr, winsor) if winsor else (-np.inf, np.inf)
            variants.append(("mean", np.clip(ytr, lo, hi)))
        if raw_mean:
            variants.append(("mean_raw", ytr))
        for name, yy in variants:
            m = HistGradientBoostingRegressor(loss="squared_error", max_iter=max_iter, learning_rate=0.06,
                                              max_leaf_nodes=31, min_samples_leaf=50, random_state=seed)
            m.fit(X, yy)
            pred[name] = m.predict(Xt)
        out.append(pred)
    P = pd.concat(out, ignore_index=True)
    if {"q10", "q50", "q90"} <= set(P.columns):  # enforce non-crossing
        qs = np.sort(P[["q10", "q50", "q90"]].to_numpy(), axis=1)
        P[["q10", "q50", "q90"]] = qs
    return P


def clim_profile(y: np.ndarray, t: np.ndarray, j: np.ndarray, days: int = 7) -> np.ndarray:
    """Median of the same settlement period over the previous `days` days (all at index <= t-LAG)."""
    cols = [y[j - 48 * d] for d in range(1, days + 1)]
    return np.median(np.vstack(cols), axis=0)


def to_matrix(P: pd.DataFrame, col: str, t_index: np.ndarray, H: int) -> np.ndarray:
    M = np.full((len(t_index), H), np.nan)
    pos = {t: r for r, t in enumerate(t_index)}
    sub = P[P["t"].isin(pos)]
    rows = sub["t"].map(pos).to_numpy()
    M[rows, sub["lead"].to_numpy()] = sub[col].to_numpy()
    return M


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))
