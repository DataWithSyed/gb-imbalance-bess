from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def make_plots(P: pd.DataFrame, daily: pd.DataFrame, summ: pd.DataFrame, fm: pd.DataFrame, out: Path) -> None:
    loc = P.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    m = loc.resample("MS")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(m["imb"].mean().index, m["imb"].mean(), label="imbalance price, monthly mean", color="C3")
    ax[0].fill_between(m["imb"].mean().index, m["imb"].quantile(0.05), m["imb"].quantile(0.95), color="C3",
                       alpha=0.15, label="imbalance P5-P95")
    ax[0].plot(m["mid"].mean().index, m["mid"].mean(), label="APX MID, monthly mean", color="C0")
    ax[0].set_ylabel("GBP/MWh"); ax[0].legend(fontsize=8); ax[0].set_title("GB prices, Nov 2024 - Oct 2026")
    hod = loc.index.hour + loc.index.minute / 60
    sp = (loc["imb"] - loc["mid"]).groupby(hod)
    ax[1].plot(sp.mean().index, sp.mean(), label="mean (imbalance - MID)")
    ax[1].fill_between(sp.mean().index, sp.quantile(0.1), sp.quantile(0.9), alpha=0.2, label="P10-P90")
    ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel("hour (Europe/London)")
    ax[1].set_ylabel("GBP/MWh"); ax[1].legend(fontsize=8); ax[1].set_title("Imbalance minus MID by time of day")
    fig.tight_layout(); fig.savefig(out / "prices_and_spread.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    s = summ.sort_values("cash_gbp_per_mw_yr")
    ax[0].barh(s["strategy"], s["cash_gbp_per_mw_yr"] / 1000, color=["C2" if "bound" in x or "oracle" in x else "C0"
                                                                   for x in s["strategy"]])
    ax[0].set_xlabel("paper cash, k GBP per MW per year (test year)"); ax[0].tick_params(axis="y", labelsize=7)
    ax[0].set_title("1 MW / 2 MWh paper battery, Nov 2025 - Oct 2026")
    for c in daily.columns:
        if "bound" in c:
            continue
        ax[1].plot(pd.to_datetime(daily.index.map(lambda i: i), unit="D", origin="2025-11-01"),
                   daily[c].cumsum() / 1000, label=c, lw=1)
    ax[1].set_ylabel("cumulative k GBP"); ax[1].legend(fontsize=6); ax[1].set_title("Cumulative paper cash")
    fig.tight_layout(); fig.savefig(out / "dispatch_results.png", dpi=130); plt.close(fig)

    f = fm[fm["lead"] != "all"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c, lab in [("MAE_mean", "GBM mean"), ("MAE_q50", "GBM P50"), ("MAE_persist_last", "persistence t-4"),
                   ("MAE_persist_day", "same SP yesterday"), ("MAE_clim50", "rolling 7-day median")]:
        ax.plot(f["lead"].astype(int) + 4, f[c], marker="o", label=lab)
    ax.set_xlabel("steps ahead of last published price (SPs)"); ax.set_ylabel("MAE GBP/MWh")
    ax.set_title("Imbalance-price forecast error, test year"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "forecast_mae.png", dpi=130); plt.close(fig)
