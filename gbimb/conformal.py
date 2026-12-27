"""Causal rolling conformal recalibration of the GBM P10-P90 imbalance-price band.

The stored gradient-boosted quantile band is too narrow: on the test year its P10-P90 band covers
about 71 % of outcomes instead of 80 %, mostly because prices land above P90 (about 17 %).
This module widens (or narrows) each tail separately with past, already published forecast errors.

Scores for a past forecast of target period j at lead k:
    lower tail:  s_lo = q10 - y_j      (positive when the outcome fell below P10)
    upper tail:  s_hi = y_j - q90      (positive when the outcome rose above P90)
For a forecast issued at decision t, only past forecasts of the *same lead* whose target period was
already published at the decision (j <= t - LAG, LAG = 4) and whose target lies in the last
`window_days` days are used. The adjustment of each tail is the conformal quantile
    Q(level) = the ceil((m + 1) * level)-th smallest score   (Romano et al. 2019 finite-sample rule)
with level 0.90, so each tail is pushed to about 10 % misses. If fewer than `min_scores` past
scores exist, no adjustment is made (warm-up). A negative adjustment narrows an over-wide tail.

    q10' = q10 - Q_lo,   q90' = q90 + Q_hi

The symmetric variant (CQR, one score max(s_lo, s_hi) at level 0.80) is also provided.
Nothing here uses a target that was not published at the decision time (tested).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gbimb.forecast import LAG


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """ceil((m+1)*level)-th smallest score; 0 if no scores, +inf if the rank exceeds m."""
    m = len(scores)
    if m == 0:
        return 0.0
    k = int(np.ceil((m + 1) * level))
    if k > m:
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


def rolling_conformal(F: pd.DataFrame, window_days: int | None = 28, asymmetric: bool = True,
                      min_scores: int = 200, lag: int = LAG, per_lead: bool = True,
                      lower_level: float = 0.90, upper_level: float = 0.90,
                      band_level: float = 0.80) -> pd.DataFrame:
    """Return F with added columns q10_cal, q90_cal, adj_lo, adj_hi, n_cal.

    F needs columns t (decision index), j (target index), lead, target, q10, q90.
    """
    need = {"t", "j", "lead", "target", "q10", "q90"}
    if not need <= set(F.columns):
        raise ValueError(f"missing columns {sorted(need - set(F.columns))}")
    t = F["t"].to_numpy(np.int64)
    j = F["j"].to_numpy(np.int64)
    lead = F["lead"].to_numpy()
    y = F["target"].to_numpy(float)
    q10 = F["q10"].to_numpy(float)
    q90 = F["q90"].to_numpy(float)
    adj_lo = np.zeros(len(F))
    adj_hi = np.zeros(len(F))
    n_cal = np.zeros(len(F), dtype=np.int64)
    groups = np.unique(lead) if per_lead else [None]
    for L in groups:
        idx = np.arange(len(F)) if L is None else np.where(lead == L)[0]
        order = idx[np.argsort(j[idx], kind="stable")]
        js = j[order]
        s_lo = q10[order] - y[order]
        s_hi = y[order] - q90[order]
        s_c = np.maximum(s_lo, s_hi)
        for r in idx:
            cut = t[r] - lag
            hi_pos = np.searchsorted(js, cut, side="right")
            lo_pos = 0 if window_days is None else np.searchsorted(js, cut - 48 * window_days, side="right")
            m = hi_pos - lo_pos
            n_cal[r] = m
            if m < min_scores:
                continue
            if asymmetric:
                adj_lo[r] = conformal_quantile(s_lo[lo_pos:hi_pos], lower_level)
                adj_hi[r] = conformal_quantile(s_hi[lo_pos:hi_pos], upper_level)
            else:
                adj_lo[r] = adj_hi[r] = conformal_quantile(s_c[lo_pos:hi_pos], band_level)
    out = F.copy()
    out["adj_lo"] = adj_lo
    out["adj_hi"] = adj_hi
    out["n_cal"] = n_cal
    out["q10_cal"] = q10 - adj_lo
    out["q90_cal"] = q90 + adj_hi
    # an infinite adjustment cannot happen with min_scores >= 1 and levels < 1 for large m; guard anyway
    bad = ~np.isfinite(out["q10_cal"]) | ~np.isfinite(out["q90_cal"])
    out.loc[bad, "q10_cal"] = q10[bad.to_numpy()]
    out.loc[bad, "q90_cal"] = q90[bad.to_numpy()]
    lo = np.minimum(out["q10_cal"].to_numpy(), out["q90_cal"].to_numpy())
    hi = np.maximum(out["q10_cal"].to_numpy(), out["q90_cal"].to_numpy())
    out["q10_cal"], out["q90_cal"] = lo, hi
    return out


def winkler_score(y, lo, hi, alpha: float = 0.2) -> np.ndarray:
    """Interval (Winkler) score of a central (1-alpha) band; lower is better."""
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def band_metrics(y, lo, hi, alpha: float = 0.2) -> dict:
    from gbimb.forecast import pinball
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    return {
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "below_share": float(np.mean(y < lo)),
        "above_share": float(np.mean(y > hi)),
        "mean_width": float(np.mean(hi - lo)),
        "pinball_lower": pinball(y, lo, alpha / 2),
        "pinball_upper": pinball(y, hi, 1 - alpha / 2),
        "winkler": float(np.mean(winkler_score(y, lo, hi, alpha))),
    }
