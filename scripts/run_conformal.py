"""Causal rolling conformal recalibration of the GBM P10-P90 imbalance-price band (enhancement 2026-12-27).

Reads the stored test-year forecasts written by scripts/run_study.py (data/forecasts_test.csv.gz,
git-ignored) and the panel (data/panel.csv). Writes results/conformal_*.csv, results/conformal_summary.json
and results/conformal_coverage.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gbimb.conformal import band_metrics, rolling_conformal, winkler_score  # noqa: E402
from gbimb.data import load_panel  # noqa: E402
from gbimb.stats import block_bootstrap_mean  # noqa: E402

RES = ROOT / "results"
PRIMARY_WINDOW = 28  # days; fixed before looking at the window sensitivity below
WINDOWS = (14, 28, 56, None)


def main() -> None:
    F = pd.read_csv(ROOT / "data" / "forecasts_test.csv.gz")
    P = load_panel(ROOT / "data" / "panel.csv")
    y = F["target"].to_numpy(float)
    bands = {"GBM raw": (F["q10"].to_numpy(), F["q90"].to_numpy()),
             "rolling 7-day climatology": (F["clim10"].to_numpy(), F["clim90"].to_numpy())}
    cal = {}
    for w in WINDOWS:
        for asym in (True, False):
            C = rolling_conformal(F, window_days=w, asymmetric=asym)
            name = f"{'asymmetric' if asym else 'symmetric CQR'} {'expanding' if w is None else str(w) + ' d'}"
            cal[name] = C
            bands[name] = (C["q10_cal"].to_numpy(), C["q90_cal"].to_numpy())
    primary = f"asymmetric {PRIMARY_WINDOW} d"

    rows = []
    for lead in ["all", 0, 3, 7, 11]:
        m = np.ones(len(F), bool) if lead == "all" else (F["lead"].to_numpy() == lead)
        for name, (lo, hi) in bands.items():
            rows.append({"lead": lead, "band": name, "n": int(m.sum()), **band_metrics(y[m], lo[m], hi[m])})
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "conformal_metrics.csv", index=False)

    # warm-up: rows with < min_scores past scores (start of the test year, no earlier stored forecasts)
    warm = cal[primary]["n_cal"].to_numpy() < 200
    warm_rows = []
    for name, (lo, hi) in bands.items():
        warm_rows.append({"band": name, "subset": "warm-up", "n": int(warm.sum()), **band_metrics(y[warm], lo[warm], hi[warm])})
        warm_rows.append({"band": name, "subset": "after warm-up", "n": int((~warm).sum()),
                          **band_metrics(y[~warm], lo[~warm], hi[~warm])})
    pd.DataFrame(warm_rows).to_csv(RES / "conformal_warmup.csv", index=False)

    # monthly coverage (London month of the target period)
    month = P.index[F["j"].to_numpy()].tz_convert("Europe/London").strftime("%Y-%m")
    mrows = {"month": sorted(set(month))}
    for name in ("GBM raw", primary, "rolling 7-day climatology"):
        lo, hi = bands[name]
        s = pd.Series(((y >= lo) & (y <= hi)).astype(float)).groupby(month).mean()
        mrows[name] = s.reindex(mrows["month"]).to_numpy()
        w = pd.Series(hi - lo).groupby(month).mean()
        mrows[name + " width"] = w.reindex(mrows["month"]).to_numpy()
    monthly = pd.DataFrame(mrows)
    monthly.to_csv(RES / "conformal_monthly.csv", index=False)

    # ex-post terciles of |outcome - 7-day same-SP median| (descriptive only)
    dev = np.abs(y - F["clim50"].to_numpy())
    q1, q2 = np.quantile(dev, [1 / 3, 2 / 3])
    trows = []
    for lab, m in (("low", dev <= q1), ("mid", (dev > q1) & (dev <= q2)), ("high", dev > q2)):
        for name in ("GBM raw", primary, "rolling 7-day climatology"):
            lo, hi = bands[name]
            trows.append({"tercile": lab, "band": name, **band_metrics(y[m], lo[m], hi[m])})
    terc = pd.DataFrame(trows)
    terc.to_csv(RES / "conformal_deviation_terciles.csv", index=False)

    # daily means (London day of the target) and moving-block bootstrap of differences
    day = P.index[F["j"].to_numpy()].tz_convert("Europe/London").strftime("%Y-%m-%d")
    def daily(v):
        return pd.Series(v).groupby(day).mean()
    comps = {}
    lo_p, hi_p = bands[primary]
    series = {
        "winkler": {n: winkler_score(y, lo, hi) for n, (lo, hi) in bands.items()},
        "coverage": {n: ((y >= lo) & (y <= hi)).astype(float) for n, (lo, hi) in bands.items()},
        "pinball_upper": {n: np.maximum(0.9 * (y - hi), -0.1 * (y - hi)) for n, (lo, hi) in bands.items()},
        "pinball_lower": {n: np.maximum(0.1 * (y - lo), -0.9 * (y - lo)) for n, (lo, hi) in bands.items()},
    }
    for metric, d in series.items():
        for a, b in ((primary, "GBM raw"), (primary, "rolling 7-day climatology"),
                     ("asymmetric 14 d", "GBM raw"), ("asymmetric 56 d", "GBM raw"),
                     ("symmetric CQR 28 d", "GBM raw")):
            diff = (daily(d[a]) - daily(d[b])).to_numpy()
            m_, lo_, hi_ = block_bootstrap_mean(diff, block=7, n_boot=2000, seed=1)
            comps[f"{metric}: {a} minus {b}"] = {"mean": m_, "ci95": [lo_, hi_]}

    summary = {"primary": primary, "warm_up_rows": int(warm.sum()), "n_rows": int(len(F)),
               "deviation_tercile_edges_gbp": [float(q1), float(q2)],
               "bootstrap_daily_differences": comps}
    (RES / "conformal_summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(monthly))
    for name, c in (("GBM raw", "C3"), (primary, "C0"), ("rolling 7-day climatology", "C2")):
        ax[0].plot(x, monthly[name], marker="o", ms=3, label=name, color=c)
    ax[0].axhline(0.8, color="k", ls="--", lw=1, label="nominal 80 %")
    ax[0].set_xticks(x, monthly["month"], rotation=60, fontsize=8)
    ax[0].set_ylabel("P10-P90 coverage")
    ax[0].set_title("Monthly coverage of the 80 % band (test year)")
    ax[0].legend(fontsize=8)
    leads = list(range(12))
    for name, c in (("GBM raw", "C3"), (primary, "C0"), ("rolling 7-day climatology", "C2")):
        lo, hi = bands[name]
        cov = [np.mean(((y >= lo) & (y <= hi))[F["lead"].to_numpy() == L]) for L in leads]
        ax[1].plot(leads, cov, marker="o", ms=3, label=name, color=c)
    ax[1].axhline(0.8, color="k", ls="--", lw=1)
    ax[1].set_xlabel("lead (SPs after the decision period)")
    ax[1].set_ylabel("P10-P90 coverage")
    ax[1].set_title("Coverage by lead")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "conformal_coverage.png", dpi=130)
    print(tab[tab.lead == "all"].round(3).to_string())
    print(monthly.round(3).to_string())
    print(terc.round(3).to_string())
    print(pd.DataFrame(warm_rows).round(3).to_string())
    print(json.dumps(comps, indent=1))


if __name__ == "__main__":
    main()
