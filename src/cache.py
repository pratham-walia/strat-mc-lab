"""Cache read/write for OHLCV frames. Isolated so cache bugs stay cache-local."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

COLS = ["open", "high", "low", "close", "volume"]


def cache_path(cache_dir: Path | str, symbol: str, interval: str, start, end) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{symbol}_{interval}_{pd.Timestamp(start):%Y%m%d}_{pd.Timestamp(end):%Y%m%d}.csv"
    return cache_dir / tag


def read_cache(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    # Idempotent tz handling: aware -> convert, naive -> localize.
    df.index = (
        df.index.tz_convert("UTC") if df.index.tz is not None
        else df.index.tz_localize("UTC")
    )
    df.index.name = "timestamp"
    return df[COLS]


def write_cache(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path)