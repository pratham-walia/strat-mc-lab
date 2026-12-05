"""Backtest: positions + OHLCV(+cost_bps) -> returns, equity, trades, costs.

Convention (no lookahead):
  positions[t] = position decided at close of bar t
  ret[t]       = close[t]/close[t-1] - 1  (return earned during bar t)
  pnl[t]       = positions[t - 1 - delay_bars] * ret[t]

So with delay_bars=0, the position at t-1 earns ret[t]. That's the correct alignment.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series
    gross_returns: pd.Series
    equity: pd.Series
    positions: pd.Series          # effective (post-shift) positions used for pnl
    costs: pd.Series
    n_trades: int
    index: pd.DatetimeIndex = field(init=False)

    def __post_init__(self):
        self.index = self.returns.index


def run(df: pd.DataFrame, positions: pd.Series, delay_bars: int = 0,
        cost_col: str = "cost_bps") -> BacktestResult:
    """Run backtest. Costs read from df[cost_col] (bps); if absent, zero cost."""
    if len(positions) != len(df):
        raise ValueError(f"positions len {len(positions)} != df len {len(df)}")
    if not positions.index.equals(df.index):
        positions = positions.reindex(df.index).fillna(0.0)

    # Effective position applied to ret[t] is positions[t - 1 - delay_bars].
    pos_eff = positions.shift(delay_bars + 1).fillna(0.0)

    close = df["close"].to_numpy()
    ret = np.zeros(len(df))
    ret[1:] = close[1:] / close[:-1] - 1.0

    gross = pd.Series(pos_eff.to_numpy() * ret, index=df.index)

    if cost_col in df.columns:
        bps = df[cost_col].to_numpy()
    else:
        bps = np.zeros(len(df))
    dpos = np.abs(np.diff(pos_eff.to_numpy(), prepend=0.0))
    cost_ret = dpos * bps / 1e4
    costs = pd.Series(cost_ret, index=df.index)

    net = gross - costs
    equity = (1.0 + net).cumprod()

    eps = 1e-9
    n_trades = int((np.abs(np.diff(pos_eff.to_numpy(), prepend=0.0)) > eps).sum())

    return BacktestResult(
        returns=net, gross_returns=gross, equity=equity,
        positions=pos_eff, costs=costs, n_trades=n_trades,
    )