"""Fetch and cache public Elexon Insights (BMRS) data.

Datasets (no API key needed):
- DISEBSP  /balancing/settlement/system-prices/{date}  : system sell/buy price, NIV per settlement period
- MID      /balancing/pricing/market-index              : APX market index price/volume per settlement period

Raw responses are cached as CSV under data/raw/ (git-ignored). Attribution:
"Contains BMRS data (c) Elexon Limited copyright and database right".
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

BASE = "https://data.elexon.co.uk/bmrs/api/v1"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _get(url: str, retries: int = 4) -> dict:
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:  # pragma: no cover - network
            if k == retries - 1:
                raise
            time.sleep(2 * (k + 1))
    raise RuntimeError("unreachable")


def fetch_system_prices(day: date, cache: Path = RAW) -> pd.DataFrame:
    f = cache / "sysprice" / f"{day.isoformat()}.csv"
    if f.exists():
        return pd.read_csv(f)
    d = _get(f"{BASE}/balancing/settlement/system-prices/{day.isoformat()}?format=json")["data"]
    cols = ["settlementDate", "settlementPeriod", "startTime", "systemSellPrice", "systemBuyPrice",
            "netImbalanceVolume", "reserveScarcityPrice", "priceDerivationCode"]
    df = pd.DataFrame(d)[cols] if d else pd.DataFrame(columns=cols)
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


def fetch_mid_week(start: date, cache: Path = RAW) -> pd.DataFrame:
    f = cache / "mid" / f"{start.isoformat()}.csv"
    if f.exists():
        return pd.read_csv(f)
    end = start + timedelta(days=7)
    url = (f"{BASE}/balancing/pricing/market-index?from={start.isoformat()}T00:00Z&to={end.isoformat()}T00:00Z"
           f"&dataProviders=APXMIDP&format=json")
    d = _get(url)["data"]
    cols = ["startTime", "settlementDate", "settlementPeriod", "price", "volume"]
    df = pd.DataFrame(d)[cols] if d else pd.DataFrame(columns=cols)
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


def build_panel(start: date, end: date, cache: Path = RAW) -> pd.DataFrame:
    """Half-hourly panel [start, end) indexed by UTC start time."""
    days = pd.date_range(start, end - timedelta(days=1), freq="D").date
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=6) as ex:  # polite, network-bound
        sp = pd.concat(list(ex.map(lambda d: fetch_system_prices(d, cache), days)), ignore_index=True)
        weeks = pd.date_range(start - timedelta(days=1), end, freq="7D").date
        mid = pd.concat(list(ex.map(lambda w: fetch_mid_week(w, cache), weeks)), ignore_index=True)
    return merge_panel(sp, mid, start, end)


def merge_panel(sp: pd.DataFrame, mid: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    sp = sp.copy()
    sp["time"] = pd.to_datetime(sp["startTime"], utc=True)
    sp = sp.drop_duplicates("time").set_index("time").sort_index()
    out = pd.DataFrame({
        "settlement_date": sp["settlementDate"],
        "sp": sp["settlementPeriod"].astype(int),
        "imb": sp["systemSellPrice"].astype(float),       # single imbalance price (SSP == SBP)
        "sbp": sp["systemBuyPrice"].astype(float),
        "niv": sp["netImbalanceVolume"].astype(float),
        "rsp": sp["reserveScarcityPrice"].astype(float),
    })
    mid = mid.copy()
    mid["time"] = pd.to_datetime(mid["startTime"], utc=True)
    mid = mid.drop_duplicates("time").set_index("time").sort_index()
    m = mid["price"].astype(float).where(mid["volume"].astype(float) > 0)
    out["mid"] = m.reindex(out.index)
    out["mid_missing"] = out["mid"].isna()
    out["mid"] = out["mid"].ffill().bfill()
    lo = pd.Timestamp(start).tz_localize("Europe/London").tz_convert("UTC")
    hi = pd.Timestamp(end).tz_localize("Europe/London").tz_convert("UTC")
    out = out[(out.index >= lo) & (out.index < hi)]
    full = pd.date_range(lo, hi, freq="30min", inclusive="left")
    missing = full.difference(out.index)
    out = out.reindex(full)
    out["imb_missing"] = out["imb"].isna()
    out[["imb", "sbp", "niv", "rsp"]] = out[["imb", "sbp", "niv", "rsp"]].ffill()
    out.attrs["n_missing_sp"] = int(len(missing))
    out.index.name = "time"
    return out


def load_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    df.index = pd.to_datetime(df.index, utc=True)
    return df
