from __future__ import annotations

import numpy as np
import pandas as pd


def describe(P: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for yr, g in P.groupby("year"):
        sp = g["imb"] - g["mid"]
        rows[yr] = {
            "n_sp": len(g), "imb_mean": g["imb"].mean(), "imb_std": g["imb"].std(),
            "imb_min": g["imb"].min(), "imb_max": g["imb"].max(),
            "imb_p01": g["imb"].quantile(0.01), "imb_p99": g["imb"].quantile(0.99),
            "imb_neg_share_pct": 100 * (g["imb"] < 0).mean(),
            "mid_mean": g["mid"].mean(), "mid_std": g["mid"].std(),
            "spread_mean": sp.mean(), "spread_abs_mean": sp.abs().mean(),
            "spread_abs_gt50_pct": 100 * (sp.abs() > 50).mean(),
            "corr_imb_mid": g["imb"].corr(g["mid"]),
            "niv_short_pct": 100 * (g["niv"] > 0).mean(),
            "corr_spread_niv": sp.corr(g["niv"]),
            "imb_filled_sp": int(g["imb_missing"].sum()), "mid_filled_sp": int(g["mid_missing"].sum()),
        }
    return pd.DataFrame(rows)


def block_bootstrap_mean(x: np.ndarray, block: int = 7, n_boot: int = 2000, seed: int = 0):
    """Moving-block bootstrap 95 % CI for the mean of a daily series."""
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for b in range(n_boot):
        st = rng.integers(0, n - block + 1, nb)
        idx = (st[:, None] + np.arange(block)).ravel()[:n]
        means[b] = x[idx].mean()
    return float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def causal_previous_day(x: np.ndarray, idx: np.ndarray, day_id: np.ndarray, lag: int = 4) -> np.ndarray:
    """Previous-day profile usable for a schedule fixed before the day starts.

    For position p in the day, use x[i-48] if that value is published by the planning time
    (i-48 <= day_start-lag), otherwise fall back to x[i-96] (two days back).
    """
    out = np.empty(len(idx))
    day_id = np.asarray(day_id)
    starts = {d: idx[np.argmax(day_id == d)] for d in np.unique(day_id)}
    for r, (i, d) in enumerate(zip(idx, day_id)):
        out[r] = x[i - 48] if i - 48 <= starts[d] - lag else x[i - 96]
    return out
