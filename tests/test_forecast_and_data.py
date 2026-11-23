import numpy as np
import pandas as pd
import pytest

from gbimb.data import merge_panel
from gbimb.forecast import LAG, WEEK, design, fit_predict, pinball, to_matrix
from gbimb.stats import block_bootstrap_mean


def _panel(n=WEEK + 600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="30min", tz="UTC")
    y = 70 + 30 * np.sin(np.arange(n) / 48 * 2 * np.pi) + rng.normal(0, 5, n)
    return pd.DataFrame({"imb": y, "niv": rng.normal(0, 100, n), "mid": y + rng.normal(0, 3, n)}, index=idx)


def test_design_is_causal():
    P = _panel()
    D = design(P, H=6)
    y = P["imb"].to_numpy()
    # every lagged feature equals values at index <= t-LAG
    r = D.sample(50, random_state=0)
    for _, row in r.iterrows():
        t, j = int(row.t), int(row.j)
        assert row.y0 == y[t - LAG] and row.y1 == y[t - LAG - 1]
        assert row.y_day == y[j - 48] and j - 48 <= t - LAG
        assert row.target == y[j]


def test_future_leak_changes_nothing():
    """Perturbing prices after t-LAG must not change features for decision t."""
    P = _panel()
    D1 = design(P, H=4)
    t = WEEK + 300
    P2 = P.copy()
    P2.iloc[t - LAG + 1:, P2.columns.get_loc("imb")] += 1000.0
    D2 = design(P2, H=4)
    cols = [c for c in D1.columns if c != "target"]
    a = D1[D1.t == t][cols].reset_index(drop=True)
    b = D2[D2.t == t][cols].reset_index(drop=True)
    # y_day / y_week for later leads may reference j-48 <= t-LAG only
    pd.testing.assert_frame_equal(a, b)


def test_fit_predict_and_matrix_shapes():
    P = _panel()
    D = design(P, H=4)
    t0 = WEEK + LAG + 400
    F = fit_predict(D, t0, refit_every=100, quantiles=(0.1, 0.5, 0.9), mean=True, max_iter=30)
    assert (F["j"] >= 0).all() and (F["t"] >= t0).all()
    assert (F["q10"] <= F["q50"]).all() and (F["q50"] <= F["q90"]).all()
    M = to_matrix(F, "mean", np.arange(t0, len(P)), 4)
    assert M.shape == (len(P) - t0, 4)
    assert np.isfinite(M[:, 0]).all()
    assert np.mean(np.abs(F["mean"] - F["target"])) < 15


def test_pinball():
    y = np.array([0.0, 10.0])
    assert pinball(y, np.array([0.0, 10.0]), 0.5) == 0
    assert pinball(np.array([10.0]), np.array([0.0]), 0.9) == pytest.approx(9.0)


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(0).normal(5, 1, 365)
    m, lo, hi = block_bootstrap_mean(x, n_boot=300)
    assert lo < m < hi and lo > 4.5


def test_merge_panel_fills_and_flags():
    sp = pd.DataFrame({"settlementDate": ["2025-03-01"] * 3, "settlementPeriod": [1, 2, 4],
                       "startTime": ["2025-03-01T00:00:00Z", "2025-03-01T00:30:00Z", "2025-03-01T01:30:00Z"],
                       "systemSellPrice": [50, 60, 80], "systemBuyPrice": [50, 60, 80],
                       "netImbalanceVolume": [1, -1, 2], "reserveScarcityPrice": [0, 0, 0]})
    mid = pd.DataFrame({"startTime": sp["startTime"], "settlementDate": sp["settlementDate"],
                        "settlementPeriod": sp["settlementPeriod"], "price": [40, 0, 45], "volume": [10, 0, 5]})
    from datetime import date
    P = merge_panel(sp, mid, date(2025, 3, 1), date(2025, 3, 2))
    assert len(P) == 48
    assert P["imb_missing"].iloc[2] and P["imb"].iloc[2] == 60
    assert P["mid_missing"].iloc[1] and P["mid"].iloc[1] == 40


def test_clim_profile_causal_and_median():
    from gbimb.forecast import clim_profile
    y = np.arange(48 * 10, dtype=float)
    t = np.array([48 * 8 + LAG]); j = np.array([48 * 8 + LAG + 3])
    v = clim_profile(y, t, j, days=7)
    assert v[0] == np.median([j[0] - 48 * d for d in range(1, 8)])


def test_winsorised_mean_ignores_single_spike():
    P = _panel(seed=3)
    P.iloc[WEEK + 50:WEEK + 58, P.columns.get_loc("imb")] = 5000.0
    D = design(P, H=2)
    t0 = WEEK + LAG + 400
    F = fit_predict(D, t0, refit_every=200, quantiles=(0.5,), mean=True, raw_mean=True, max_iter=40)
    assert F["mean"].max() < 1000


def test_causal_previous_day_never_uses_unpublished_values():
    from gbimb.stats import causal_previous_day
    x = np.arange(48 * 5, dtype=float)
    idx = np.arange(48 * 3, 48 * 4)
    day = np.zeros(48, dtype=int)
    v = causal_previous_day(x, idx, day)
    assert np.all(v <= 48 * 3 - 4)          # value == index here, so value is the source index
    assert v[0] == 48 * 2 and v[-1] == 48 * 4 - 1 - 96
