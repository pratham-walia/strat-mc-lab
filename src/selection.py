"""Selection: pre-registered rules for Candidate A (naive) and Candidate B (MC-robust).

RULES (pre-registered before holdout evaluation):

  Naive reference trade count T_naive:
    params_naive0 = argmax over param_grid of Sharpe on RAW train (no bootstrap, no perturb)
    T_naive       = n_trades for params_naive0

  Candidate A (naive):
    Same as params_naive0. Selection rule identical to B's filter but
    applied to a single-shot Sharpe — kept for parity of the filter itself.

  Candidate B (MC-robust):
    For each param_id, aggregate over (seed, perturb_id):
      med = median(sharpe)
      p5  = 5th percentile(sharpe)
      med_trades = median(n_trades)
    Winner = argmax med s.t.
      p5 > 0
      and med_trades in [T_naive*(1-tol), T_naive*(1+tol)]
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from src.strategy import zscore_mr
from src.backtest import run as run_backtest
from src.metrics import compute as compute_metrics


def compute_naive_baseline(df_train: pd.DataFrame, param_grid: list[dict],
                           delay_bars: int = 0) -> dict:
    """Run raw data through every param, pick max-Sharpe. Returns dict with winner info."""
    results = []
    for j, pc in enumerate(param_grid):
        pos = zscore_mr(df_train, **pc)
        res = run_backtest(df_train, pos, delay_bars=delay_bars)
        m = compute_metrics(res)
        results.append({"param_id": j, "param_cfg": pc, **m})
    rdf = pd.DataFrame(results)
    best = rdf.loc[rdf["sharpe"].idxmax()].to_dict()
    return {
        "param_id": int(best["param_id"]),
        "param_cfg": best["param_cfg"],
        "sharpe": float(best["sharpe"]),
        "n_trades": int(best["n_trades"]),
    }


def aggregate_per_param(mc_df: pd.DataFrame) -> pd.DataFrame:
    """Group MC rows by param_id; return median, p5, median n_trades, param values."""
    g = mc_df.groupby("param_id")
    agg = g.agg(
        median_sharpe=("sharpe", "median"),
        p5_sharpe=("sharpe", lambda x: float(np.percentile(x, 5))),
        median_trades=("n_trades", "median"),
        median_ann_return=("ann_return", "median"),
        median_mdd=("mdd", "median"),
        n_runs=("sharpe", "size"),
    ).reset_index()
    # carry param values from first row per param_id
    param_cols = [c for c in mc_df.columns if c.startswith("param__")]
    first = mc_df.groupby("param_id")[param_cols].first().reset_index()
    return agg.merge(first, on="param_id")


def pick_mc_winner(mc_df: pd.DataFrame, naive_n_trades: int,
                   tol: float = 0.30) -> dict:
    """Pre-registered MC-robust selection: argmax median Sharpe, p5>0, trade-count parity."""
    agg = aggregate_per_param(mc_df)
    lo = naive_n_trades * (1.0 - tol)
    hi = naive_n_trades * (1.0 + tol)
    ok = (agg["p5_sharpe"] > 0.0) & (agg["median_trades"] >= lo) & (agg["median_trades"] <= hi)
    pool = agg[ok]
    if pool.empty:
        raise RuntimeError(
            f"No param satisfies p5>0 and trades∈[{lo:.0f},{hi:.0f}]. "
            f"Loosen tol or param grid. Top medians:\n{agg.sort_values('median_sharpe', ascending=False).head()}"
        )
    row = pool.loc[pool["median_sharpe"].idxmax()]
    param_cfg = {k.replace("param__", ""): v for k, v in row.items() if k.startswith("param__")}
    return {
        "param_id": int(row["param_id"]),
        "param_cfg": param_cfg,
        "median_sharpe": float(row["median_sharpe"]),
        "p5_sharpe": float(row["p5_sharpe"]),
        "median_trades": float(row["median_trades"]),
        "trade_count_window": (lo, hi),
    }