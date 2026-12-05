"""Metrics from BacktestResult. All annualization uses bars_per_year (default 8760 for 1h)."""

from __future__ import annotations
import numpy as np
import pandas as pd
from src.backtest import BacktestResult

BARS_PER_YEAR_1H = 24 * 365


def compute(res: BacktestResult, bars_per_year: int = BARS_PER_YEAR_1H,
            prob_cutoff: float = 0.0) -> dict:
    """Compute metrics. prob_sharpe_neg requires >1 return sample; returns 0.0 otherwise."""
    r = res.returns.to_numpy()
    n = len(r)
    if n < 2:
        return _empty()

    ann_ret = float(np.expm1(np.log1p(r).mean() * bars_per_year))
    vol = float(np.std(r, ddof=1))
    ann_vol = vol * np.sqrt(bars_per_year)
    sharpe = float((np.mean(r) / vol) * np.sqrt(bars_per_year)) if vol > 0 else 0.0

    equity = (1.0 + r).cumprod()
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    mdd = float(dd.min())

    trades = int(res.n_trades)
    # hit rate on bars where we held a non-zero position
    held = np.abs(res.positions.to_numpy()) > 1e-9
    if held.any():
        hit_rate = float((np.sign(res.returns.to_numpy()[held]) == np.sign(res.positions.to_numpy()[held])).mean())
    else:
        hit_rate = 0.0

    gross_mean = float(np.mean(res.gross_returns.to_numpy()))
    cost_mean = float(np.mean(res.costs.to_numpy()))
    cost_drag = float((gross_mean - float(np.mean(r))) * bars_per_year)

    turnover = float(np.abs(np.diff(res.positions.to_numpy(), prepend=0.0)).sum() / max(1, n))

    # prob(Sharpe < prob_cutoff) — single-path estimate, kept for symmetry; MC will recompute
    prob_sharpe_neg = 1.0 if sharpe < prob_cutoff else 0.0

    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "hit_rate": hit_rate,
        "turnover": turnover,
        "cost_drag": cost_drag,
        "n_trades": trades,
        "prob_sharpe_neg": prob_sharpe_neg,
    }


def _empty() -> dict:
    return {
        "ann_return": 0.0, "ann_vol": 0.0, "sharpe": 0.0, "mdd": 0.0,
        "hit_rate": 0.0, "turnover": 0.0, "cost_drag": 0.0,
        "n_trades": 0, "prob_sharpe_neg": 0.0,
    }