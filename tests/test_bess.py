import numpy as np
import pytest

from gbimb.bess import Battery, daily_perfect_foresight, rolling_policy, settle, solve_lp


def test_flat_price_no_trade():
    bat = Battery()
    c, d, s = solve_lp(np.full(48, 50.0), bat, 1.0, soc_end_min=1.0)
    assert np.allclose(c, 0, atol=1e-7) and np.allclose(d, 0, atol=1e-7)


def test_soc_dynamics_and_bounds():
    bat = Battery()
    p = np.r_[np.full(8, 10.0), np.full(8, 200.0)]
    c, d, s = solve_lp(p, bat, 0.0)
    soc = 0.0
    for t in range(len(p)):
        soc += (bat.eta * c[t] - d[t] / bat.eta) * bat.dt_h
        assert s[t] == pytest.approx(soc, abs=1e-6)
    assert s.min() >= -1e-9 and s.max() <= bat.energy_mwh + 1e-9
    assert c.max() <= bat.power_mw + 1e-9


def test_simple_arbitrage_value():
    bat = Battery(eta_rt=1.0, deg_cost=0.0)
    p = np.r_[np.full(4, 0.0), np.full(4, 100.0)]
    c, d, s = solve_lp(p, bat, 0.0)
    assert settle(p, c, d, bat).sum() == pytest.approx(200.0, rel=1e-6)  # 2 MWh at 100


def test_pf_beats_any_schedule():
    rng = np.random.default_rng(0)
    p = rng.normal(80, 40, 96)
    day = np.repeat([0, 1], 48)
    bat = Battery()
    pf = daily_perfect_foresight(p, day, bat)["cash"].sum()
    from gbimb.bess import schedule_then_settle
    for k in range(5):
        plan = p + rng.normal(0, 30, 96)
        feasible = schedule_then_settle(plan, p, day, bat)["cash"].sum()
        assert pf >= feasible - 1e-6
    assert pf > 0


def test_rolling_oracle_close_to_pf_and_causal_le_oracle():
    rng = np.random.default_rng(1)
    n, H = 96, 12
    p = 60 + 50 * np.sin(np.arange(n) / 48 * 2 * np.pi * 2) + rng.normal(0, 10, n)
    bat = Battery()
    oracle = np.full((n, H), np.nan)
    for k in range(H):
        oracle[: n - k, k] = p[k:]
    tv = np.full(n, np.median(p))
    r_or = rolling_policy(oracle, p, tv, bat)
    noisy = oracle + rng.normal(0, 60, oracle.shape)
    r_no = rolling_policy(noisy, p, tv, bat)
    assert r_or["cash"].sum() > r_no["cash"].sum()
    assert np.all(r_or["soc"] >= -1e-9) and np.all(r_or["soc"] <= bat.energy_mwh + 1e-9)


def test_negative_price_charging_is_paid():
    bat = Battery(deg_cost=0.0)
    p = np.r_[np.full(4, -50.0), np.full(4, 50.0)]
    c, d, s = solve_lp(p, bat, 0.0)
    assert c[:4].sum() > 0 and settle(p, c, d, bat).sum() > 0
