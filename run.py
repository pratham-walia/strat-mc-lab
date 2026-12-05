"""CLI: single | mc | report | holdout.

  python run.py single      # naive baseline on train
  python run.py mc          # MC grid on train, save + report
  python run.py report      # re-render report from saved parquet
  python run.py holdout     # ONE-SHOT holdout comparison A vs B. Logged deviation.
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from src.loader import load
from src.split import split_train_holdout
from src.selection import compute_naive_baseline, pick_mc_winner
from src.montecarlo import run_grid
from src.report import render
from src.holdout import run_holdout_comparison


def load_cfg(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def cmd_single(cfg_path: str) -> None:
    cfg = load_cfg(cfg_path)
    df = load(cfg)
    train, holdout = split_train_holdout(df, **cfg["split"])
    print(f"[data] total={len(df)} train={len(train)} holdout={len(holdout)}")
    nb = compute_naive_baseline(train, cfg["strategy"]["param_grid"],
                                delay_bars=cfg["backtest"].get("delay_bars", 0))
    print(f"[naive] param_id={nb['param_id']} cfg={nb['param_cfg']}")
    print(f"[naive] train Sharpe={nb['sharpe']:.3f} n_trades={nb['n_trades']}")


def cmd_mc(cfg_path: str) -> None:
    cfg = load_cfg(cfg_path)
    df = load(cfg)
    train, _holdout = split_train_holdout(df, **cfg["split"])
    print(f"[data] train bars={len(train)}  ({train.index.min()} .. {train.index.max()})")
    nb = compute_naive_baseline(train, cfg["strategy"]["param_grid"],
                                delay_bars=cfg["backtest"].get("delay_bars", 0))
    print(f"[naive] param_id={nb['param_id']}  Sharpe={nb['sharpe']:.3f}  n_trades={nb['n_trades']}")

    mc_cfg = cfg["montecarlo"]
    mc_df = run_grid(
        train, param_grid=cfg["strategy"]["param_grid"], perturb_grid=cfg["perturbations"],
        n_seeds=mc_cfg["n_seeds"], seed0=mc_cfg.get("seed0", 0),
        bootstrap_mode=mc_cfg.get("bootstrap", "block"),
        block_size=mc_cfg.get("block_size", 20),
        delay_bars=cfg["backtest"].get("delay_bars", 0),
        max_runs=mc_cfg.get("max_runs", 2000),
        n_jobs=mc_cfg.get("n_jobs", 1), verbose=True,
    )
    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    mc_df.to_parquet(out / "mc_results.parquet")
    print(f"[saved] {out / 'mc_results.parquet'}  rows={len(mc_df)}")

    try:
        winner = pick_mc_winner(mc_df, nb["n_trades"],
                                tol=cfg.get("selection", {}).get("trade_count_tolerance", 0.30))
        print(f"[winner] {winner}")
        (out / "winner.json").write_text(json.dumps(winner, indent=2, default=str))
    except RuntimeError as e:
        print(f"[selection] NO WINNER: {e}")
        winner = None
        (out / "winner.json").write_text(
            json.dumps({"status": "no_winner", "reason": str(e)}, indent=2, default=str))

    render(mc_df, out, winner=winner)
    print(f"[report] {out}/figs/*.png, {out}/findings.md")


def cmd_report(cfg_path: str) -> None:
    cfg = load_cfg(cfg_path)
    out = Path(cfg["output"]["dir"])
    parquet = out / "mc_results.parquet"
    if not parquet.exists():
        sys.exit(f"No results at {parquet}. Run `python run.py mc` first.")
    mc_df = pd.read_parquet(parquet)
    winner_path = out / "winner.json"
    winner = None
    if winner_path.exists():
        payload = json.loads(winner_path.read_text())
        if isinstance(payload, dict) and "param_cfg" in payload:
            winner = payload
    render(mc_df, out, winner=winner)
    print(f"[report] re-rendered from {parquet}")


def cmd_holdout(cfg_path: str) -> None:
    cfg = load_cfg(cfg_path)
    df = load(cfg)
    train, holdout = split_train_holdout(df, **cfg["split"])
    out = Path(cfg["output"]["dir"])
    parquet = out / "mc_results.parquet"
    if not parquet.exists():
        sys.exit(f"No MC results at {parquet}. Run `python run.py mc` first.")
    mc_df = pd.read_parquet(parquet)

    nb = compute_naive_baseline(train, cfg["strategy"]["param_grid"],
                                delay_bars=cfg["backtest"].get("delay_bars", 0))
    print(f"[holdout] holdout bars={len(holdout)}  ({holdout.index.min()} .. {holdout.index.max()})")
    print(f"[holdout] running A vs B ONCE. No re-tuning after this.\n")

    table = run_holdout_comparison(
        df_train=train, df_holdout=holdout,
        param_grid=cfg["strategy"]["param_grid"],
        mc_df=mc_df, naive_n_trades=nb["n_trades"], naive_param_id=nb["param_id"],
        cost_bps=cfg["backtest"].get("cost_bps", 10.0),
        delay_bars=cfg["backtest"].get("delay_bars", 0),
        tol=cfg.get("selection", {}).get("trade_count_tolerance", 0.30),
        out_dir=out,
    )
    print("\n=== HOLDOUT RESULT (2026) ===")
    for name, m in table.items():
        print(f"{name}: total_return={m['total_return']:+.4f}  "
              f"ann_return={m['ann_return']:+.4f}  sharpe={m['sharpe']:+.4f}  "
              f"mdd={m['mdd']:+.4f}  trades={m['n_trades']}")
    print(f"\n[saved] {out}/holdout_comparison.json, {out}/holdout_comparison.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["single", "mc", "report", "holdout"])
    ap.add_argument("--config", default="configs/mc.yaml")
    args = ap.parse_args()
    {"single": cmd_single, "mc": cmd_mc, "report": cmd_report, "holdout": cmd_holdout}[args.cmd](args.config)


if __name__ == "__main__":
    main()