"""Data loaders. All return a df with UTC DatetimeIndex named 'timestamp'
and columns exactly: open, high, low, close, volume."""

from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

from src.cache import cache_path, read_cache, write_cache, COLS

BINANCE_URL = "https://api.binance.com/api/v3/klines"
BINANCE_COLS_RAW = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore",
]


# ---------- binance ----------

def _ms(dt) -> int:
    return int(pd.Timestamp(dt, tz="UTC").timestamp() * 1000)


def _fetch_page(symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000) -> list:
    params = dict(symbol=symbol, interval=interval, startTime=start_ms, endTime=end_ms, limit=limit)
    for attempt in range(5):
        r = requests.get(BINANCE_URL, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
    raise RuntimeError(f"Binance fetch failed after retries: {params}")


def _fetch_all(symbol: str, interval: str, start_ms: int, end_ms: int) -> list:
    rows: list = []
    cursor = start_ms
    while cursor < end_ms:
        page = _fetch_page(symbol, interval, cursor, end_ms)
        if not page:
            break
        rows.extend(page)
        last_open = page[-1][0]
        if last_open <= cursor:
            break
        cursor = last_open + 1
        time.sleep(0.1)
    return rows


def _binance_rows_to_df(rows: list) -> pd.DataFrame:
    if not rows:
        raise RuntimeError("No rows fetched from Binance")
    raw = pd.DataFrame(rows, columns=BINANCE_COLS_RAW)
    raw = raw.drop_duplicates("open_time").sort_values("open_time")
    df = pd.DataFrame(
        {
            "open":   raw["open"].astype(float).values,
            "high":   raw["high"].astype(float).values,
            "low":    raw["low"].astype(float).values,
            "close":  raw["close"].astype(float).values,
            "volume": raw["volume"].astype(float).values,
        },
        index=pd.to_datetime(raw["open_time"], unit="ms", utc=True),
    )
    df.index.name = "timestamp"
    return df


def load_btc_1h(start="2022-01-01", end=None, symbol="BTCUSDT",
                cache_dir: Path | str = "data", cache: bool = True) -> pd.DataFrame:
    end = end or pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    path = cache_path(cache_dir, symbol, "1h", start, end)

    if cache and path.exists():
        return read_cache(path)

    rows = _fetch_all(symbol, "1h", _ms(start), _ms(end))
    df = _binance_rows_to_df(rows)

    if cache:
        write_cache(df, path)
    return df


# ---------- synthetic ----------

def load_synthetic(n_bars: int = 40000, seed: int = 42, s0: float = 30000.0,
                   mu: float = 0.0, sigma: float = 0.6, regime_prob: float = 0.01,
                   jump_intensity: float = 0.0005, jump_size: float = 0.02) -> pd.DataFrame:
    """GBM + vol regimes (Markov) + Poisson jumps. Deterministic given seed."""
    rng = np.random.default_rng(seed)
    n = int(n_bars)

    vol_state = np.ones(n)
    cur = 1.0
    for i in range(n):
        if rng.random() < regime_prob:
            cur = rng.choice([0.5, 1.0, 2.5])
        vol_state[i] = cur

    dt = 1 / (24 * 365)
    rets = rng.normal(mu * dt, sigma * np.sqrt(dt) * vol_state, size=n)
    jumps = rng.poisson(jump_intensity, size=n) * rng.normal(0, jump_size, size=n)
    rets = rets + jumps
    close = s0 * np.exp(np.cumsum(rets))

    open_ = np.empty(n)
    open_[0] = s0
    open_[1:] = close[:-1]

    hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.002, n)))
    lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.002, n)))
    vol = rng.lognormal(0, 0.3, n) * 1e3

    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC", name="timestamp")
    return pd.DataFrame(
        {"open": open_, "high": hi, "low": lo, "close": close, "volume": vol},
        index=idx,
    )


# ---------- dispatch ----------

def load(cfg: dict) -> pd.DataFrame:
    src = cfg["data"]["source"]
    if src == "binance_btc":
        return load_btc_1h(
            start=cfg["data"]["start"],
            end=cfg["data"].get("end"),
            symbol=cfg["data"].get("symbol", "BTCUSDT"),
            cache_dir=cfg["data"].get("cache_dir", "data"),
        )
    if src == "synthetic":
        return load_synthetic(**{k: v for k, v in cfg["data"].items() if k != "source"})
    raise ValueError(f"Unknown source: {src}")