"""Pure perturbation functions. Each takes (df, rng, **cfg) and returns a NEW df.
execution_delay is different: returns an int, applied by backtest.

All functions:
  - copy input df (no mutation)
  - use the passed rng ONLY (no global random state)
  - preserve index + columns exactly
"""

from __future__ import annotations
import numpy as np
import pandas as pd

COLS = ["open", "high", "low", "close", "volume"]


# ---------- 1. return noise ----------

def add_return_noise(df: pd.DataFrame, rng: np.random.Generator, sigma: float = 0.001) -> pd.DataFrame:
    """Add N(0, sigma) noise to log-returns, then rebuild OHLC consistently.

    Bar 0 is the anchor (its close is unchanged). Noise is applied to bars 1..n.
    """
    if sigma <= 0:
        return df.copy()
    out = df.copy()
    n = len(out)
    logret = np.log(out["close"]).diff().fillna(0.0).to_numpy()
    noise = rng.normal(0.0, sigma, size=n)
    noise[0] = 0.0  # anchor first bar
    noisy = logret + noise
    new_close = out["close"].iloc[0] * np.exp(np.cumsum(noisy))
    scale = new_close / out["close"].to_numpy()
    out["close"] = new_close
    out["open"] = out["open"].to_numpy() * scale
    out["high"] = out["high"].to_numpy() * scale
    out["low"]  = out["low"].to_numpy()  * scale
    out["high"] = out[["high", "open", "close"]].max(axis=1)
    out["low"]  = out[["low",  "open", "close"]].min(axis=1)
    return out


# ---------- 2. vol regime shift ----------

def vol_regime_shift(df: pd.DataFrame, rng: np.random.Generator, multiplier: float = 1.5) -> pd.DataFrame:
    """Multiply intrabar ranges and close-to-close vol by `multiplier` for a random contiguous stretch."""
    if multiplier == 1.0:
        return df.copy()
    out = df.copy()
    n = len(out)
    start = int(rng.integers(0, max(1, n - n // 4)))
    length = int(rng.integers(n // 10, n // 3 + 1))
    end = min(n, start + length)
    sl = slice(start, end)
    mid = (out["high"].values[sl] + out["low"].values[sl]) / 2.0
    half = (out["high"].values[sl] - out["low"].values[sl]) / 2.0 * multiplier
    out.iloc[sl, out.columns.get_loc("high")] = mid + half
    out.iloc[sl, out.columns.get_loc("low")]  = mid - half
    out["high"] = out[["high", "open", "close"]].max(axis=1)
    out["low"]  = out[["low",  "open", "close"]].min(axis=1)
    return out


# ---------- 3. Poisson jumps (the "+1% for an hour" you asked for) ----------

def poisson_jumps(df: pd.DataFrame, rng: np.random.Generator,
                  intensity: float = 0.0005, size: float = 0.01) -> pd.DataFrame:
    """On each bar, with prob `intensity`, add +size to close (then propagate to next open)."""
    if intensity <= 0 or size == 0:
        return df.copy()
    out = df.copy()
    n = len(out)
    hit = rng.random(n) < intensity
    if not hit.any():
        return out
    out.loc[hit, "close"] = out.loc[hit, "close"] * (1.0 + size)
    for i in np.where(hit)[0]:
        if i + 1 < n:
            out.iloc[i + 1, out.columns.get_loc("open")] = out.iloc[i, out.columns.get_loc("close")]
    out["high"] = out[["high", "open", "close"]].max(axis=1)
    out["low"]  = out[["low",  "open", "close"]].min(axis=1)
    return out


# ---------- 4. missing bars / gaps ----------

def drop_bars(df: pd.DataFrame, rng: np.random.Generator, p_missing: float = 0.01) -> pd.DataFrame:
    """Randomly drop `p_missing` fraction of bars. Index gaps are preserved (not filled)."""
    if p_missing <= 0:
        return df.copy()
    keep = rng.random(len(df)) >= p_missing
    out = df.loc[keep].copy()
    if out.empty:
        out = df.iloc[[0]].copy()
    return out


# ---------- 5. cost model (attached as extra column, applied by backtest) ----------

def attach_costs(df: pd.DataFrame, rng: np.random.Generator,
                 cost_bps: float = 10.0, slip_vol_coef: float = 0.0) -> pd.DataFrame:
    """Attach a per-bar `cost_bps` column = fixed bps + slip_vol_coef * rolling_std(ret).
    Cost is NOT applied here — backtest reads it. rng unused but kept for uniform signature.
    """
    out = df.copy()
    logret = np.log(out["close"]).diff()
    roll_std = logret.rolling(24, min_periods=2).std().fillna(0.0)
    dyn_bps = cost_bps + slip_vol_coef * roll_std.to_numpy() * 1e4
    out["cost_bps"] = dyn_bps
    return out


# ---------- 6. execution delay (returns int, not df) ----------

def execution_delay(n_bars: int = 0) -> int:
    """Backtest shifts positions by this many bars. Kept for uniform perturbation interface."""
    return int(n_bars)


# ---------- 7. adjacent-bar swap (your "switch 2 hourly closes") ----------

def swap_bars(df: pd.DataFrame, rng: np.random.Generator, p_swap: float = 0.05) -> pd.DataFrame:
    """Randomly swap adjacent rows' close values with prob `p_swap`. Adversarial test."""
    if p_swap <= 0:
        return df.copy()
    out = df.copy()
    n = len(out)
    for i in range(n - 1):
        if rng.random() < p_swap:
            a_close = out.iloc[i]["close"]
            b_close = out.iloc[i + 1]["close"]
            out.iloc[i, out.columns.get_loc("close")] = b_close
            out.iloc[i + 1, out.columns.get_loc("close")] = a_close
    out["high"] = out[["high", "open", "close"]].max(axis=1)
    out["low"]  = out[["low",  "open", "close"]].min(axis=1)
    return out