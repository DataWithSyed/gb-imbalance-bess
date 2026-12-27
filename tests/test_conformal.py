import numpy as np
import pandas as pd

from gbimb.conformal import band_metrics, conformal_quantile, rolling_conformal, winkler_score
from gbimb.forecast import LAG


def _forecasts(n_dec=1500, H=3, seed=0, widen=1.0):
    rng = np.random.default_rng(seed)
    rows = []
    y = 60 + rng.standard_t(3, n_dec + H) * 20
    for t in range(LAG + 10, n_dec):
        for k in range(H):
            j = t + k
            centre = 60 + rng.normal(0, 5)
            rows.append({"t": t, "j": j, "lead": k, "target": y[j],
                         "q10": centre - 15 * widen, "q50": centre, "q90": centre + 15 * widen})
    return pd.DataFrame(rows)


def test_conformal_quantile_rank():
    s = np.arange(1, 10, dtype=float)  # m = 9
    # ceil(10 * 0.9) = 9 -> largest
    assert conformal_quantile(s, 0.9) == 9
    assert conformal_quantile(np.array([]), 0.9) == 0.0
    assert conformal_quantile(np.array([1.0, 2.0]), 0.9) == float("inf")


def test_too_narrow_band_is_widened_towards_nominal():
    F = _forecasts(widen=0.4)
    C = rolling_conformal(F, window_days=14, min_scores=50)
    raw = band_metrics(F.target, F.q10, F.q90)["coverage"]
    cal = band_metrics(C.target, C.q10_cal, C.q90_cal)["coverage"]
    assert raw < 0.7
    assert cal > raw + 0.1
    assert 0.72 < cal < 0.88


def test_overwide_band_is_narrowed():
    F = _forecasts(widen=4.0)
    C = rolling_conformal(F, window_days=14, min_scores=50)
    ok = C.n_cal >= 50
    assert (C.loc[ok, "q90_cal"] - C.loc[ok, "q10_cal"]).mean() < (C.loc[ok, "q90"] - C.loc[ok, "q10"]).mean()


def test_adjustment_is_causal():
    """Changing outcomes of targets published after a decision must not change that decision's band."""
    F = _forecasts()
    C1 = rolling_conformal(F, window_days=14, min_scores=50)
    t_star = 900
    F2 = F.copy()
    F2.loc[F2.j > t_star - LAG, "target"] += 5000.0
    C2 = rolling_conformal(F2, window_days=14, min_scores=50)
    m = F.t.to_numpy() <= t_star
    assert np.allclose(C1.loc[m, ["q10_cal", "q90_cal"]], C2.loc[m, ["q10_cal", "q90_cal"]])
    later = F.t.to_numpy() > t_star + 2
    assert not np.allclose(C1.loc[later, "q90_cal"], C2.loc[later, "q90_cal"])


def test_warmup_leaves_band_unchanged_and_output_ordered():
    F = _forecasts(n_dec=300)
    C = rolling_conformal(F, window_days=14, min_scores=10_000)
    assert np.allclose(C.q10_cal, F.q10) and np.allclose(C.q90_cal, F.q90)
    C = rolling_conformal(F, window_days=7, min_scores=20, asymmetric=False)
    assert (C.q10_cal <= C.q90_cal).all()
    assert np.allclose(C.adj_lo, C.adj_hi)


def test_winkler_penalises_misses():
    assert winkler_score([5.0], [0.0], [10.0])[0] == 10.0
    assert winkler_score([12.0], [0.0], [10.0])[0] == 10.0 + 10 * 2.0
