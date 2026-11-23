"""Small LP dispatch for a paper 1 MW / 2 MWh battery on half-hourly prices (scipy HiGHS)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, diags


@dataclass(frozen=True)
class Battery:
    power_mw: float = 1.0
    energy_mwh: float = 2.0
    eta_rt: float = 0.88          # ASSUMED round-trip efficiency (AC-AC)
    deg_cost: float = 5.0         # ASSUMED GBP per MWh discharged (wear proxy)
    dt_h: float = 0.5             # GB settlement period

    @property
    def eta(self) -> float:
        return float(np.sqrt(self.eta_rt))


def solve_lp(prices: np.ndarray, bat: Battery, soc0: float, terminal_value: float | None = None,
             soc_end_min: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Maximise sum p*(d-c)*dt - deg*d*dt + terminal_value*soc_T.

    Variables x = [c (n), d (n), s (n)]; s_t = s_{t-1} + (eta*c_t - d_t/eta)*dt.
    Returns (charge MW, discharge MW, soc MWh at end of each period).
    """
    p = np.asarray(prices, dtype=float)
    n = len(p)
    dt, eta = bat.dt_h, bat.eta
    cost = np.concatenate([p * dt, -(p - bat.deg_cost) * dt, np.zeros(n)])
    if terminal_value is not None:
        cost[3 * n - 1] -= terminal_value
    # equality: s_t - s_{t-1} - eta*dt*c_t + dt/eta*d_t = 0 (s_{-1}=soc0)
    I = identity(n, format="csr")
    shift = diags([np.ones(n - 1)], [-1], shape=(n, n), format="csr")
    A_eq = hstack([-eta * dt * I, (dt / eta) * I, I - shift], format="csr")
    b_eq = np.zeros(n)
    b_eq[0] = soc0
    bounds = [(0, bat.power_mw)] * (2 * n) + [(0, bat.energy_mwh)] * n
    if soc_end_min is not None:
        bounds[3 * n - 1] = (soc_end_min, bat.energy_mwh)
    res = linprog(cost, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:  # pragma: no cover
        raise RuntimeError(res.message)
    x = res.x
    c, d, s = x[:n], x[n:2 * n], x[2 * n:]
    # clean numerical simultaneity (only harmless when both ~0)
    return c, d, s


def settle(prices: np.ndarray, c: np.ndarray, d: np.ndarray, bat: Battery) -> np.ndarray:
    """Per-period paper cash in GBP."""
    return (np.asarray(prices) * (d - c) - bat.deg_cost * d) * bat.dt_h


def daily_perfect_foresight(prices: np.ndarray, day_id: np.ndarray, bat: Battery) -> dict:
    """Day-by-day LP with SoC starting and ending at 50 % each day (upper bound for that price)."""
    cash = np.zeros(len(prices))
    dis = np.zeros(len(prices))
    half = bat.energy_mwh / 2
    for dd in np.unique(day_id):
        idx = np.where(day_id == dd)[0]
        c, d, _ = solve_lp(prices[idx], bat, half, soc_end_min=half)
        cash[idx] = settle(prices[idx], c, d, bat)
        dis[idx] = d
    return {"cash": cash, "discharge": dis}


def schedule_then_settle(plan_prices: np.ndarray, settle_prices: np.ndarray, day_id: np.ndarray,
                         bat: Battery) -> dict:
    """Plan each day on `plan_prices` (e.g. a forecast), settle the fixed schedule on realised prices."""
    cash = np.zeros(len(settle_prices))
    dis = np.zeros(len(settle_prices))
    half = bat.energy_mwh / 2
    for dd in np.unique(day_id):
        idx = np.where(day_id == dd)[0]
        c, d, _ = solve_lp(plan_prices[idx], bat, half, soc_end_min=half)
        cash[idx] = settle(settle_prices[idx], c, d, bat)
        dis[idx] = d
    return {"cash": cash, "discharge": dis}


def rolling_policy(forecasts: np.ndarray, realised: np.ndarray, terminal_values: np.ndarray,
                   bat: Battery, soc0: float | None = None) -> dict:
    """Receding-horizon paper dispatch.

    forecasts[t, k] = forecast for period t+k made with information available at decision time for t.
    Only the first action is executed and settled at realised[t].
    """
    T, H = forecasts.shape
    soc = bat.energy_mwh / 2 if soc0 is None else soc0
    cash = np.zeros(T)
    dis = np.zeros(T)
    socs = np.zeros(T)
    for t in range(T):
        f = forecasts[t]
        ok = ~np.isnan(f)
        f = f[ok] if ok.any() else np.array([realised[t - 1] if t else 0.0])
        c, d, s = solve_lp(f, bat, soc, terminal_value=terminal_values[t])
        c0, d0 = c[0], d[0]
        if c0 > 1e-9 and d0 > 1e-9:  # net out any simultaneity
            net = d0 - c0
            c0, d0 = max(-net, 0.0), max(net, 0.0)
        soc = soc + (bat.eta * c0 - d0 / bat.eta) * bat.dt_h
        soc = min(max(soc, 0.0), bat.energy_mwh)
        cash[t] = (realised[t] * (d0 - c0) - bat.deg_cost * d0) * bat.dt_h
        dis[t] = d0
        socs[t] = soc
    return {"cash": cash, "discharge": dis, "soc": socs}
