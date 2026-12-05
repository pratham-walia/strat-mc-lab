"""Strategy fixture: z-score mean reversion with vol targeting.

Position ∈ [-1, 1]. Signal at bar i uses only data ≤ i (no lookahead).
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def _vol_target_scale(returns: pd.Series, target_vol: float, lookback: int = 24) -> pd.Series:
    roll = returns.rolling(lookback, min_periods=lookback // 2).std()
    scale = (target_vol / roll).clip(upper=1.0).fillna(0.0)
    return scale


def zscore_mr(df: pd.DataFrame, lookback: int = 24, entry_z: float = 2.0,
              exit_z: float = 0.5, vol_target: float = 0.5) -> pd.Series:
    """Z-score mean reversion. Position in [-1, 1], aligned to df.index.

    Params are coerced to int/float so YAML-parsed values (e.g. 48.0) work.
    """
    lookback = int(lookback)
    entry_z = float(entry_z)
    exit_z = float(exit_z)
    vol_target = float(vol_target)

    close = df["close"]
    logret = np.log(close).diff()

    mean = close.rolling(lookback, min_periods=lookback).mean()
    std = close.rolling(lookback, min_periods=lookback).std()
    z = ((close - mean) / std).replace([np.inf, -np.inf], np.nan)

    raw = pd.Series(0.0, index=df.index)
    raw[z <= -entry_z] = -1.0
    raw[z >=  entry_z] =  1.0

    pos = np.zeros(len(df))
    current = 0.0
    z_vals = z.to_numpy()
    raw_vals = raw.to_numpy()
    for i in range(len(df)):
        zi = z_vals[i]
        if current == 0.0:
            current = raw_vals[i]
        elif abs(zi) < exit_z or np.isnan(zi):
            current = 0.0
        pos[i] = current

    scale = _vol_target_scale(logret, target_vol=vol_target, lookback=lookback)
    positions = pd.Series(pos, index=df.index) * scale
    positions = positions.clip(-1.0, 1.0).fillna(0.0)
    positions.name = "position"
    return positions