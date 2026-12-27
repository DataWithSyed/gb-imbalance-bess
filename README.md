# GB imbalance price vs market index: can a battery chase the imbalance price?

A small, fully reproducible study on **public Elexon (BMRS) data** for Great Britain, Nov 2024 – Oct 2026
(35,040 half-hourly settlement periods):

1. **How different is the GB single imbalance price from the traded market price?** Imbalance price (DISEBSP
   system sell/buy price, single-priced) vs the APX **Market Index Price (MID)**, with the net imbalance volume (NIV).
2. **Can the imbalance price be forecast far enough ahead to act on?** Causal multi-lead forecasts made at gate closure
   (1 h before delivery) using only *published* data: gradient-boosted quantile and mean models vs naive baselines.
3. **What is that worth to a paper 1 MW / 2 MWh battery?** Perfect-foresight bounds on MID and on the imbalance
   price, a causal day-ahead-style schedule on MID, and a receding-horizon LP that "chases" the forecast imbalance price,
   all on the held-out test year **1 Nov 2025 – 31 Oct 2026**, with block-bootstrap confidence intervals.

Everything is paper analysis. No orders, no market connectivity, no claim of real trading performance.

![Dispatch results](results/dispatch_results.png)

## Key results (test year 1 Nov 2025 – 31 Oct 2026, from `python scripts/run_study.py`)

**Prices.** The imbalance price tracks MID on average (mean 102.6 vs 102.2 £/MWh, correlation 0.86) but
differs from it by **20.0 £/MWh on average in absolute terms**, and by more than 50 £/MWh in **6.3 %** of periods.
The gap moves with the NIV (correlation of imbalance − MID with NIV 0.53). The previous year (Nov 2024 – Oct 2025)
contains the 8 Jan 2025 tight-margin event, with eight consecutive periods at **2,900 £/MWh**; the test-year maximum is 800.

**Forecasts (all 12 leads, 210,174 forecasts; lead = 4 to 15 SPs after the last published price).**

| Forecast | MAE £/MWh | note |
|---|---|---|
| GBM mean (training target winsorised at P0.1/P99.9) | **32.6** | best point forecast |
| GBM median (P50) | 34.0 | |
| Rolling 7-day median of known prices | 36.3 | |
| Median of the same SP on the previous 7 days | 36.3 | |
| Last published price (t−4) | 41.1 | 31.7 at the first lead, 46.8 at the last |
| Same SP yesterday | 42.6 | |
| GBM mean, *not* winsorised | 83.7 | **fails**: the Jan-2025 2,900 £/MWh block drives spike leaves |

The gain over the last published price is real but small at the first decision lead (29.5 vs 31.7 £/MWh) and grows
with lead. **The probabilistic forecast is not good**: the GBM P10–P90 band covers only **71 %** of outcomes (target 80 %)
vs 76 % for a rolling climatology, and its P90 pinball loss is *worse* than climatology (10.75 vs 7.33). The P10 and
P50 pinball losses are better (7.41 vs 9.69, 17.02 vs 18.15).

![Forecast MAE by lead](results/forecast_mae.png)

### Enhancement (2026-12-27): causal rolling conformal recalibration of the 80 % band

The under-coverage above is fixable without refitting: `gbimb/conformal.py` recalibrates each tail of the GBM band
separately with **past, already published** forecast errors of the same lead (asymmetric conformal / conformalised
quantile regression, Romano, Patterson & Candès 2019). For a forecast issued at decision *t*, the lower adjustment is the
conformal 90 % quantile of `q10 − y` and the upper adjustment the conformal 90 % quantile of `y − q90`, over same-lead
forecasts whose target was published by *t* (index ≤ *t* − 4) within the last **28 days** (main window; 14 and 56 days and an expanding
window are shown as sensitivity). A negative adjustment narrows an over-wide tail. Until 200 past scores exist (the first
~4 days of the test year, because no earlier out-of-sample forecasts are stored) the band is left unchanged.
Run with `python scripts/run_conformal.py` (about 20 s, uses `data/forecasts_test.csv.gz` from `run_study.py`).

| Band (all 12 leads, test year) | coverage | below P10 | above P90 | mean width £/MWh | P10 pinball | P90 pinball | interval score |
|---|---|---|---|---|---|---|---|
| GBM raw | 71.3 % | 12.1 % | 16.6 % | 110.9 | 7.41 | 10.75 | 181.6 |
| **GBM + asymmetric conformal, 28 d** | **78.6 %** | **10.3 %** | **11.1 %** | 127.6 | **7.36** | **10.09** | **174.5** |
| GBM + symmetric CQR, 28 d | 78.9 % | 9.3 % | 11.8 % | 128.7 | 7.42 | 10.15 | 175.7 |
| GBM + asymmetric conformal, 14 d / 56 d | 79.1 % / 77.9 % | | | 128.7 / 125.5 | | | 174.9 / 175.3 |
| GBM + asymmetric conformal, expanding window | 73.9 % | 11.2 % | 14.9 % | 116.2 | 7.38 | 10.44 | 178.1 |
| Rolling 7-day climatology | 76.0 % | 11.6 % | 12.4 % | 107.3 | 9.69 | 7.33 | 170.1 |

Daily-mean differences, 7-day moving-block bootstrap (2,000 draws, 95 % CI):

* interval score, conformal 28 d − raw: **−7.13 [−10.06, −4.32]**; coverage **+7.3 pp [+5.0, +9.5]**; P90 pinball −0.66 [−0.93, −0.41]; P10 pinball −0.05 [−0.18, +0.06] (unchanged).
* coverage, conformal 28 d − climatology: +2.6 pp [+1.0, +3.9]. Interval score +4.3 [−14.7, +21.7] (no clear difference), but the **P90 pinball is still worse than climatology** (+2.76 [+0.82, +4.53]), while P10 pinball stays better (−2.33 [−2.90, −1.75]).
* By lead, coverage rises from 74.2 → 79.1 % (lead 0) and 70.1 → 78.5 % (lead 11).
* By month: the raw band was already wide in Nov 2025 – Feb 2026 (79.6–84.5 %), where recalibration narrows it slightly (77.5–83.1 %). From March 2026 the raw band drops to 58.7–73.0 %; recalibration lifts those months to 67.3–83.0 %. **March 2026 stays under-covered (67.3 %)**, because a 28-day window lags a sudden regime change.
* Conditional coverage is still poor (ex-post terciles of |outcome − 7-day same-SP median|, descriptive): for the third of forecasts with the largest deviation, coverage is 41.2 % raw, **53.6 %** recalibrated, 39.0 % climatology. Marginal recalibration does not make the band adapt to hard periods.
* An expanding calibration window barely helps (73.9 %): the miscalibration drifts, so recent errors matter.

The point forecasts and the paper-battery dispatch are unchanged: the dispatch uses the GBM mean / P50, not the band.
This enhancement improves the *probabilistic* forecast's calibration; it does not change the revenue conclusion.

![Conformal coverage](results/conformal_coverage.png)

**Paper battery (1 MW / 2 MWh, 88 % round trip, 5 £/MWh discharged wear cost).**

| Strategy (test year) | £ per MW per year | EFC | % of imbalance PF bound |
|---|---|---|---|
| Perfect foresight, daily, on imbalance price (bound) | 111,810 | 1,073 | 100 |
| Rolling 6 h LP with *oracle* imbalance prices | 114,840 | 1,082 | 103 |
| Perfect foresight, daily, on MID (bound) | 41,743 | 528 | 37.3 |
| **Rolling 6 h LP on GBM mean forecast, settled at imbalance** | **19,455** | 584 | **17.4** |
| Rolling 6 h LP on GBM P50 | 18,470 | 596 | 16.5 |
| Previous-day MID profile schedule, settled at imbalance | 18,453 | 532 | 16.5 |
| Previous-day MID profile schedule, settled at MID | 16,325 | 532 | 14.6 |
| Rolling LP on un-winsorised GBM mean | 14,871 | 646 | 13.3 |
| Rolling LP on 7-day same-SP median | 5,242 | 924 | 4.7 |
| Rolling LP on last published price (flat forecast, so it never trades) | −88 | 0.5 | −0.1 |
| Rolling LP on same SP yesterday | −13,013 | 1,082 | −11.6 |

Moving-block bootstrap (7-day blocks, 2,000 draws) of daily cash differences:

| Comparison | mean £/day | 95 % CI |
|---|---|---|
| GBM-mean imbalance chasing − previous-day MID schedule settled at MID | **+8.6** | [+0.6, +18.7] |
| GBM P50 chasing − previous-day MID schedule settled at MID | +5.9 | [−3.5, +15.9] |
| GBM P50 − GBM mean | −2.7 | [−10.4, +4.1] |
| GBM P50 − 7-day same-SP median | +36.2 | [+21.3, +48.6] |
| GBM mean − same SP yesterday | +89.0 | [+75.8, +101.0] |
| MID schedule settled at imbalance − same schedule settled at MID | +5.8 | [+0.1, +12.2] |

**What this says**

* **The imbalance price is worth almost 3× MID in hindsight, but almost none of that is reachable with public lagged data.**
  The perfect-foresight value on the imbalance price is 111.8 k£/MW-yr vs 41.7 k£ on MID. The best causal policy
  here earns 19.5 k£, i.e. **17 %** of the imbalance bound and only ~3 k£/MW-yr (+8.6 £/day, CI barely above 0) more
  than a plain previous-day MID schedule. The rolling LP with oracle prices earns 114.8 k£, so the gap is **forecast
  error, not the 6-hour horizon**.
* **The value is not just a few spikes.** Only 7.3 % of the imbalance PF bound comes from the 1 % of periods with the
  largest |imbalance − MID| gap (≥ 90.1 £/MWh); it is spread across many moderate, hard-to-predict deviations.
* **Chasing raises tail risk.** The worst day for GBM-mean chasing is −533 £ vs −157 £ for the MID schedule, and its
  daily P10 is −79 £ vs −30 £.
* **Naive forecasts lose money.** Re-planning on yesterday's imbalance prices cycles hard (1,082 EFC) and loses 13.0 k£/MW-yr.
* **Robust training matters.** One historic 2,900 £/MWh episode in the training year was enough to wreck a squared-error model
  (MAE 83.7 vs 32.6 after winsorising) and cost ~4.6 k£/MW-yr in dispatch.
* Honest bottom line: with the information set used here (published prices, NIV and MID, ≥ 4 SPs old, plus calendar),
  **imbalance chasing is only marginally better than a simple wholesale schedule, with fatter losses**. Better
  real-time signals (e.g. BM acceptances, system warnings, live NIV estimates, which this repo does not use) would be
  needed to get more of the hindsight value.

![Prices and spread](results/prices_and_spread.png)

## Method

* **Data** (`gbimb/data.py`, `scripts/fetch_data.py`): Elexon Insights API, no key needed.
  `balancing/settlement/system-prices/{date}` (DISEBSP: system sell/buy price, NIV, reserve scarcity price) for every
  settlement date, and `balancing/pricing/market-index` with `dataProviders=APXMIDP` (MID price and volume). Panel on a
  UTC half-hour grid (clock changes handled by the UTC index). MID periods with zero volume (23 of 35,040) are
  forward-filled and flagged; no imbalance periods were missing.
* **Timing / causality** (`gbimb/forecast.py`): the decision for SP *t* is taken at gate closure (1 h = 2 SPs before
  *t*). The latest published imbalance price is conservatively taken as SP *t−4*. Every feature (lagged prices
  t−4…t−8, NIV, MID at t−4, same SP yesterday / last week, rolling 7-day median and 1-day std, calendar of the target
  period) uses indices ≤ t−4. Tests check this directly, including a "perturb the future, features must not change" test.
* **Models**: scikit-learn `HistGradientBoostingRegressor`, one pooled model over leads 0–11 (lead as a feature),
  quantile loss for P10/P50/P90 and squared loss for the mean. Expanding-window training on the year before the test
  year, refitted every 91 days with only targets that have already happened.
* **Dispatch** (`gbimb/bess.py`): LP (SciPy HiGHS) with charge/discharge power, SoC dynamics, √η each way, wear cost on
  discharge. *Perfect foresight*: one LP per London day, SoC 50 % → ≥ 50 %. *Previous-day schedule*: the day is planned
  before it starts on the previous day's MID profile (falling back to two days back for the last periods that are not yet
  published) and the fixed schedule is settled on the realised price. *Rolling*: at each SP an LP over the next 12 SPs on
  the forecasts, with the terminal SoC valued at the rolling 7-day median of known prices; only the first action is
  executed and settled at the realised imbalance price.
* **Statistics** (`gbimb/stats.py`): descriptive tables by year and a moving-block bootstrap of daily cash differences.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_data.py     # ~835 small API calls, cached in data/raw (git-ignored); ~5-20 min
python scripts/run_study.py      # ~6 min on a laptop, < 1 GB RAM; writes results/
python scripts/run_conformal.py  # conformal band recalibration (needs run_study.py output)
python -m pytest -q              # 21 tests, offline
```

## Assumptions (all illustrative unless stated)

| Item | Value | Status |
|---|---|---|
| Battery | 1 MW / 2 MWh, 0–100 % SoC usable | ASSUMED |
| Round-trip efficiency | 88 % AC-AC | ASSUMED |
| Wear cost | 5 £/MWh discharged | ASSUMED proxy for degradation |
| Information lag | last published imbalance price = SP t−4 at the decision for SP t | ASSUMED, conservative |
| Settlement of the chasing strategy | whole metered volume at the single imbalance price | STYLISED (see limitations) |
| Settlement of the schedule strategies | at MID | PROXY: MID is a volume-weighted index of short-term exchange trades, not an executable price |
| Terminal SoC value in rolling LP | rolling 7-day median of known imbalance prices | MODELLING CHOICE |
| Test year | 1 Nov 2025 – 31 Oct 2026 (Europe/London days) | |

## Limitations

* **Stylised imbalance exposure.** A real battery would hold contracted positions and be exposed to imbalance only on
  deviations; BSC rules, the party's own NIV effect, and the fact that many batteries already respond to the same signal
  are ignored. No network charges (BSUoS/TNUoS/DUoS), no supplier or route-to-market fees.
* **No market impact.** A small 1 MW unit is assumed to be a price taker in both MID and imbalance.
* **Cycling.** The bounds and the oracle run ~1,070 EFC/yr (~2.9 cycles/day), far above typical warranties; only a wear
  cost is applied, no cycle cap and no capacity fade.
* **Single year, single asset size.** One test year; bootstrap CIs capture day-to-day noise, not regime change.
* **Information set.** Only lagged prices, NIV, MID and calendar are used. No BM acceptances, wind/demand forecasts or
  system notices, which would likely improve short-lead forecasts.
* Imbalance prices are taken as published by the API at download time (later settlement runs can revise them).
* Not investment or trading advice.

## Data licence and attribution

Contains BMRS data © Elexon Limited copyright and database right 2026, used under the
[BMRS Data Licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/).
The Market Index Data originates from the power exchange (APX/EPEX), so **no raw data is redistributed in this repo**;
`scripts/fetch_data.py` downloads it for you. Committed results are aggregates and derived paper P&L.

## Repository layout

```
gbimb/          data fetch + panel, forecasts, conformal band recalibration, LP dispatch, statistics, plots
scripts/        fetch_data.py, run_study.py, run_conformal.py
tests/          offline unit tests (causality, LP, bootstrap, data merge)
results/        CSV/JSON outputs and figures from the runs (conformal_* from run_conformal.py)
docs/           ci-example.yml (example CI workflow, not active)
```

## License

Code: MIT © 2026 DataWithSyed. See [LICENSE](LICENSE). Data stays under its own licence (above).
