"""Full study: descriptive stats, causal forecasts, paper BESS dispatch on the test year.

Run after scripts/fetch_data.py. Writes results/*.csv, results/*.png and results/summary.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gbimb.bess import Battery, daily_perfect_foresight, rolling_policy, schedule_then_settle  # noqa: E402
from gbimb.data import load_panel  # noqa: E402
from gbimb.forecast import LAG, WEEK, clim_profile, design, fit_predict, pinball, to_matrix  # noqa: E402
from gbimb.stats import block_bootstrap_mean, causal_previous_day, describe  # noqa: E402

H = 12
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
TEST_START = pd.Timestamp("2025-11-01").tz_localize("Europe/London").tz_convert("UTC")


def main() -> None:
    tic = time.time()
    P = load_panel(ROOT / "data" / "panel.csv")
    local = P.index.tz_convert("Europe/London")
    P["year"] = np.where(P.index < TEST_START, "Y1 2024/25", "Y2 2025/26")
    desc = describe(P)
    desc.to_csv(RES / "descriptive.csv")
    print(desc.round(2).to_string())

    # ---------------- forecasts ----------------
    D = design(P, H=H)
    t0 = int(np.searchsorted(P.index, TEST_START))
    refit = 48 * 91
    F = fit_predict(D, t0, refit, raw_mean=True)
    y = P["imb"].to_numpy()
    F["persist_last"] = y[F["t"] - LAG]
    F["persist_day"] = y[F["j"] - 48]
    F["clim_profile"] = clim_profile(y, F["t"].to_numpy(), F["j"].to_numpy())
    # rolling climatology quantiles of the last week of known prices
    s = pd.Series(y)
    for q in (0.1, 0.5, 0.9):
        clim = s.rolling(WEEK).quantile(q).to_numpy()
        F[f"clim{int(q * 100)}"] = clim[F["t"] - LAG]
    rows = []
    for lead in ["all", 0, 3, 7, 11]:
        G = F if lead == "all" else F[F["lead"] == lead]
        yt = G["target"].to_numpy()
        r = {"lead": lead, "n": len(G)}
        for c in ["q50", "mean", "mean_raw", "persist_last", "persist_day", "clim_profile", "clim50"]:
            r[f"MAE_{c}"] = float(np.mean(np.abs(yt - G[c])))
        r["RMSE_mean"] = float(np.sqrt(np.mean((yt - G["mean"]) ** 2)))
        r["RMSE_persist_day"] = float(np.sqrt(np.mean((yt - G["persist_day"]) ** 2)))
        for tau in (0.1, 0.5, 0.9):
            r[f"pinball{int(tau * 100)}_gbm"] = pinball(yt, G[f"q{int(tau * 100)}"].to_numpy(), tau)
            r[f"pinball{int(tau * 100)}_clim"] = pinball(yt, G[f"clim{int(tau * 100)}"].to_numpy(), tau)
        r["cov80_gbm"] = float(np.mean((yt >= G["q10"]) & (yt <= G["q90"])))
        r["cov80_clim"] = float(np.mean((yt >= G["clim10"]) & (yt <= G["clim90"])))
        rows.append(r)
    fm = pd.DataFrame(rows)
    fm.to_csv(RES / "forecast_metrics.csv", index=False)
    print(fm.round(2).T.to_string())
    print(f"forecasts done {time.time() - tic:.0f}s")

    # ---------------- dispatch (test year) ----------------
    bat = Battery()
    test = np.arange(t0, len(P))
    T = P.iloc[test]
    day_id = T.index.tz_convert("Europe/London").date
    day_id = pd.factorize(pd.Index(day_id))[0]
    imb, mid = T["imb"].to_numpy(), T["mid"].to_numpy()
    strat = {}
    strat["PF daily on MID (bound)"] = daily_perfect_foresight(mid, day_id, bat)
    strat["PF daily on imbalance (bound)"] = daily_perfect_foresight(imb, day_id, bat)
    mid_yday = causal_previous_day(P["mid"].to_numpy(), test, day_id)
    strat["D-1 persistence schedule, settled MID"] = schedule_then_settle(mid_yday, mid, day_id, bat)
    strat["D-1 persistence schedule, settled imbalance"] = schedule_then_settle(mid_yday, imb, day_id, bat)
    tv = pd.Series(y).rolling(WEEK, min_periods=WEEK // 2).median().to_numpy()[test - LAG]
    yfull = P["imb"].to_numpy()
    oracle = np.full((len(test), H), np.nan)
    for k in range(H):
        jj = test + k
        ok = jj < len(P)
        oracle[ok, k] = yfull[jj[ok]]
    fc = {"rolling 6h LP, oracle prices": oracle,
          "rolling 6h LP, GBM mean": to_matrix(F, "mean", test, H),
          "rolling 6h LP, GBM P50": to_matrix(F, "q50", test, H),
          "rolling 6h LP, GBM mean (un-winsorised)": to_matrix(F, "mean_raw", test, H),
          "rolling 6h LP, 7-day same-SP median": to_matrix(F, "clim_profile", test, H),
          "rolling 6h LP, persistence (t-4)": to_matrix(F, "persist_last", test, H),
          "rolling 6h LP, same SP yesterday": to_matrix(F, "persist_day", test, H)}
    for name, M in fc.items():
        a = time.time()
        strat[name] = rolling_policy(M, imb, tv, bat)
        print(f"{name}: {strat[name]['cash'].sum():,.0f} GBP ({time.time() - a:.0f}s)")
    pf_imb = strat["PF daily on imbalance (bound)"]["cash"].sum()
    rows, daily = [], {}
    for name, r in strat.items():
        cash = r["cash"]
        daily[name] = pd.Series(cash).groupby(day_id).sum()
        rows.append({"strategy": name, "cash_gbp_per_mw_yr": cash.sum(),
                     "efc": r["discharge"].sum() * bat.dt_h / bat.energy_mwh,
                     "pct_of_pf_imbalance": 100 * cash.sum() / pf_imb,
                     "daily_p10": daily[name].quantile(0.1), "daily_p50": daily[name].median(),
                     "daily_p90": daily[name].quantile(0.9), "worst_day": daily[name].min()})
    summ = pd.DataFrame(rows)
    summ.to_csv(RES / "dispatch_summary.csv", index=False)
    print(summ.round(1).to_string())
    dd = pd.DataFrame(daily)
    dd.to_csv(RES / "daily_cash.csv")
    comps = {}
    pairs = [("rolling 6h LP, GBM mean", "rolling 6h LP, same SP yesterday"),
             ("rolling 6h LP, GBM mean", "rolling 6h LP, persistence (t-4)"),
             ("rolling 6h LP, GBM mean", "D-1 persistence schedule, settled MID"),
             ("rolling 6h LP, GBM P50", "rolling 6h LP, GBM mean"),
             ("rolling 6h LP, GBM P50", "D-1 persistence schedule, settled MID"),
             ("rolling 6h LP, GBM P50", "rolling 6h LP, 7-day same-SP median"),
             ("D-1 persistence schedule, settled imbalance", "D-1 persistence schedule, settled MID")]
    for a, b in pairs:
        m, lo, hi = block_bootstrap_mean((dd[a] - dd[b]).to_numpy(), block=7, n_boot=2000, seed=1)
        comps[f"{a} minus {b}"] = {"mean_gbp_per_day": m, "ci95": [lo, hi]}
    # concentration of the imbalance bound in extreme periods
    c_pf = strat["PF daily on imbalance (bound)"]["cash"]
    thr = np.quantile(np.abs(imb - mid), 0.99)
    share_top1 = float(c_pf[np.abs(imb - mid) >= thr].sum() / c_pf.sum())
    summary = {"test_window": "2025-11-01 to 2026-10-31 (Europe/London)", "n_sp_test": int(len(test)),
               "battery": bat.__dict__, "horizon_sp": H, "pf_imbalance_share_from_top1pct_spread_periods": share_top1,
               "top1pct_abs_spread_threshold_gbp": float(thr), "bootstrap_daily_differences": comps,
               "runtime_s": round(time.time() - tic)}
    F.to_csv(ROOT / "data" / "forecasts_test.csv.gz", index=False)
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(comps, indent=1, default=float), share_top1)
    from gbimb.plots import make_plots
    make_plots(P, dd, summ, fm, RES)


if __name__ == "__main__":
    main()
