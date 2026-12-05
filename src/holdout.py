"""Holdout evaluation. Run EXACTLY ONCE for both candidates together.

PRE-REGISTRATION DEVIATION (logged 2026-12-05, before any holdout data was read):
  Original rule: argmax median Sharpe s.t. p5>0 and trades in [0.7*T_naive, 1.3*T_naive].
  Outcome: no param satisfied p5>0 (best median = 0.067, its p5 = -0.85).
  Deviation: drop the p5>0 constraint. Select Candidate B by
      argmax median Sharpe s.t. trades in [0.7*T_naive, 1.3*T_naive].
  Both candidates are evaluated on 2026 holdout in the SAME run. No re-tuning after.
"""

from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategy import zscore_mr
from src.backtest import run as run_backtest
from src.metrics import compute as compute_metrics
from src.selection import aggregate_per_param


def select_b_relaxed(mc_df: pd.DataFrame, naive_n_trades: int,
                     tol: float = 0.30) -> dict:
    """Deviation from pre-registered rule: drop p5>0. Median Sharpe + trade parity only."""
    agg = aggregate_per_param(mc_df)
    lo = naive_n_trades * (1.0 - tol)
    hi = naive_n_trades * (1.0 + tol)
    ok = (agg["median_trades"] >= lo) & (agg["median_trades"] <= hi)
    pool = agg[ok]
    if pool.empty:
        raise RuntimeError(f"No param satisfies trade parity [{lo:.0f},{hi:.0f}]. "
                           f"Aggregate:\n{agg}")
    row = pool.loc[pool["median_sharpe"].idxmax()]
    param_cfg = {k.replace("param__", ""): v for k, v in row.items() if k.startswith("param__")}
    return {
        "param_id": int(row["param_id"]),
        "param_cfg": param_cfg,
        "median_sharpe": float(row["median_sharpe"]),
        "p5_sharpe": float(row["p5_sharpe"]),
        "median_trades": float(row["median_trades"]),
    }


def evaluate_on_holdout(df_holdout: pd.DataFrame, param_cfg: dict,
                        cost_bps: float = 10.0, delay_bars: int = 0) -> dict:
    """One-shot holdout eval for a single param set. No bootstrap, no perturbation,
    just fixed cost + delay. Returns metrics + cumulative equity series length."""
    from src.perturbations import attach_costs
    df = attach_costs(df_holdout.copy(), np.random.default_rng(0),
                      cost_bps=cost_bps, slip_vol_coef=0.0)
    pos = zscore_mr(df, **param_cfg)
    res = run_backtest(df, pos, delay_bars=delay_bars)
    m = compute_metrics(res)
    # total return over holdout
    total_ret = float((1.0 + res.returns).prod() - 1.0)
    m["total_return"] = total_ret
    m["equity_final"] = float(res.equity.iloc[-1]) if len(res.equity) else 1.0
    return m


def run_holdout_comparison(df_train: pd.DataFrame, df_holdout: pd.DataFrame,
                           param_grid: list[dict], mc_df: pd.DataFrame,
                           naive_n_trades: int, naive_param_id: int,
                           cost_bps: float = 10.0, delay_bars: int = 0,
                           tol: float = 0.30, out_dir: str | Path = "results") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b = select_b_relaxed(mc_df, naive_n_trades, tol=tol)
    a_cfg = param_grid[naive_param_id]

    print(f"[A naive]   param_id={naive_param_id} cfg={a_cfg}")
    print(f"[B mc-robust] param_id={b['param_id']} cfg={b['param_cfg']}")

    a_res = evaluate_on_holdout(df_holdout, a_cfg, cost_bps=cost_bps, delay_bars=delay_bars)
    b_res = evaluate_on_holdout(df_holdout, b["param_cfg"], cost_bps=cost_bps, delay_bars=delay_bars)

    table = {
        "A_naive":     {"param_cfg": a_cfg, **a_res},
        "B_mc_robust": {"param_cfg": b["param_cfg"], **b_res},
    }
    (out_dir / "holdout_comparison.json").write_text(json.dumps(table, indent=2, default=str))

    # markdown
    def _fmt(x):
        if isinstance(x, dict):
            return str(x)
        if isinstance(x, float):
            return f"{x:.4f}"
        return str(x)

    rows = []
    for name, m in table.items():
        rows.append({
            "candidate": name,
            "lookback": _fmt(m["param_cfg"].get("lookback")),
            "entry_z":  _fmt(m["param_cfg"].get("entry_z")),
            "exit_z":   _fmt(m["param_cfg"].get("exit_z")),
            "vol_target": _fmt(m["param_cfg"].get("vol_target")),
            "total_return": _fmt(m["total_return"]),
            "ann_return":  _fmt(m["ann_return"]),
            "sharpe":      _fmt(m["sharpe"]),
            "mdd":         _fmt(m["mdd"]),
            "hit_rate":    _fmt(m["hit_rate"]),
            "turnover":    _fmt(m["turnover"]),
            "n_trades":    _fmt(m["n_trades"]),
        })
    md = ["# Holdout comparison (2026)\n",
          "Pre-registration deviation logged in `src/holdout.py` header and README.\n",
          pd.DataFrame(rows).to_markdown(index=False), ""]
    (out_dir / "holdout_comparison.md").write_text("\n".join(md), encoding="utf-8")

    return table