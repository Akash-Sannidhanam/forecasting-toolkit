"""Load NYC TLC yellow-taxi daily pickup counts, cached to parquet."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

CACHE_PATH = Path(__file__).parent / "data" / "daily_taxi.parquet"
URL_TEMPLATE = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_{year:04d}-{month:02d}.parquet"
)


def _download_month(year: int, month: int) -> pd.Series:
    """Download one month of raw trips, return daily pickup counts for that month."""
    url = URL_TEMPLATE.format(year=year, month=month)
    print(f"  downloading {url}")
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()

    df = pd.read_parquet(io.BytesIO(resp.content), columns=["tpep_pickup_datetime"])
    daily = df["tpep_pickup_datetime"].dt.floor("D").value_counts().sort_index()

    # Filter to the target month — TLC files sometimes contain a small amount
    # of spillover from adjacent months (mis-stamped trips).
    month_start = pd.Timestamp(year=year, month=month, day=1)
    month_end = (month_start + pd.offsets.MonthEnd(0))
    daily = daily.loc[month_start:month_end]
    return daily


def load_daily_taxi(start: str = "2022-01-01", end: str = "2024-12-31") -> pd.Series:
    """Return daily pickup counts over [start, end] as a DatetimeIndexed Series.

    Downloads and caches on first call. Subsequent calls read the cache.
    """
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    if CACHE_PATH.exists():
        cached = pd.read_parquet(CACHE_PATH)["trips"]
        cached.index = pd.to_datetime(cached.index)
        return cached.loc[start:end]

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    months = pd.date_range(start_ts, end_ts, freq="MS")

    print(f"Downloading NYC TLC yellow-taxi data for {len(months)} months...")
    parts = [_download_month(m.year, m.month) for m in months]
    series = pd.concat(parts).sort_index()
    series.name = "trips"
    series = series.loc[start:end]

    series.to_frame().to_parquet(CACHE_PATH)
    print(f"Cached {len(series)} daily observations to {CACHE_PATH}")
    return series


if __name__ == "__main__":
    y = load_daily_taxi()
    print(f"\nLoaded {len(y)} observations from {y.index.min().date()} to {y.index.max().date()}")
    print(f"First 5:\n{y.head()}\n")
    print(f"Last 5:\n{y.tail()}")
