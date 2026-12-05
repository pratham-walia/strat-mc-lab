"""Render report artifacts from MC results.

Outputs (all under out_dir/):
  degradation_heatmap.png
  sensitivity_delta_sharpe.png
  sharpe_distribution.png
  param_stability.png
  findings.md
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.sensitivity import degradation_matrix, delta_sharpe, _param_label


def _ensure(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    (out_dir / "figs").mkdir(parents=True, exist_ok=True)
    return out_dir


def plot_degradation_heatmap(mc_df: pd.DataFrame, out_dir: Path) -> Path:
    mat = degradation_matrix(mc_df, agg="median")
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(mat.columns) + 3), 0.5 * len(mat) + 2))
    im = ax.imshow(mat.values, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index, fontsize=8)
    ax.set_title("Degradation heatmap — median Sharpe")
    fig.colorbar(im, ax=ax, label="median Sharpe")
    fig.tight_layout()
    p = out_dir / "figs" / "degradation_heatmap.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def plot_sensitivity_delta(mc_df: pd.DataFrame, out_dir: Path) -> Path:
    ds = delta_sharpe(mc_df).sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(ds) + 1)))
    ax.barh(ds.index, ds.values, color=["#c0392b" if v < 0 else "#27ae60" for v in ds.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Δ Sharpe vs baseline (median across params)")
    ax.set_title("Sensitivity: which perturbations hurt most")
    fig.tight_layout()
    p = out_dir / "figs" / "sensitivity_delta_sharpe.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def plot_sharpe_distribution(mc_df: pd.DataFrame, out_dir: Path) -> Path:
    params = sorted(mc_df["param_id"].unique())
    data = [mc_df[mc_df["param_id"] == p]["sharpe"].values for p in params]
    labels = [_param_label(mc_df, p) for p in params]
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(params) + 3), 4.5))
    ax.boxplot(data, tick_labels=labels, showfliers=False)   # matplotlib>=3.9
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("Sharpe (across seeds × perturbations)")
    ax.set_title("Sharpe distribution per param set")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    p = out_dir / "figs" / "sharpe_distribution.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def plot_param_stability(mc_df: pd.DataFrame, out_dir: Path,
                         highlight_param_id: int | None = None) -> Path:
    params = sorted(mc_df["param_id"].unique())
    medians = [mc_df[mc_df["param_id"] == p]["sharpe"].median() for p in params]
    p5s = [np.percentile(mc_df[mc_df["param_id"] == p]["sharpe"], 5) for p in params]
    p95s = [np.percentile(mc_df[mc_df["param_id"] == p]["sharpe"], 95) for p in params]
    labels = [_param_label(mc_df, p) for p in params]
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(params) + 3), 4.5))
    x = np.arange(len(params))
    ax.errorbar(x, medians,
                yerr=[np.array(medians) - np.array(p5s), np.array(p95s) - np.array(medians)],
                fmt="o", capsize=4, color="black", label="median [p5, p95]")
    if highlight_param_id is not None and highlight_param_id in params:
        i = params.index(highlight_param_id)
        ax.scatter([i], [medians[i]], s=160, facecolors="none", edgecolors="red", lw=2,
                   label=f"selected (param_id={highlight_param_id})")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Sharpe")
    ax.set_title("Param stability — winner must be HIGH and NARROW")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "figs" / "param_stability.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def write_findings(mc_df: pd.DataFrame, winner: dict | None, out_dir: Path,
                   extra: str = "") -> Path:
    lines = ["# Findings\n"]
    lines.append(f"- Total MC runs: **{len(mc_df)}**")
    lines.append(f"- Params × perturbations × seeds: "
                 f"{mc_df['param_id'].nunique()} × {mc_df['perturb_id'].nunique()} × {mc_df['seed'].nunique()}")
    ds = delta_sharpe(mc_df).sort_values()
    if len(ds):
        lines.append(f"- **Worst perturbation**: `{ds.index[0]}` (Δ Sharpe = {ds.iloc[0]:.3f})")
        lines.append(f"- **Mildest perturbation**: `{ds.index[-1]}` (Δ Sharpe = {ds.iloc[-1]:.3f})")
    if winner is not None:
        lines.append(f"- **MC-robust winner**: `{winner['param_cfg']}`")
        lines.append(f"  - median Sharpe = {winner['median_sharpe']:.3f}")
        lines.append(f"  - p5 Sharpe     = {winner['p5_sharpe']:.3f}")
        lines.append(f"  - median trades = {winner['median_trades']:.0f}")
    if extra:
        lines.append("")
        lines.append(extra)
    p = out_dir / "findings.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def render(mc_df: pd.DataFrame, out_dir: Path, winner: dict | None = None,
           extra_findings: str = "") -> dict:
    out_dir = _ensure(out_dir)
    paths = {
        "heatmap":      plot_degradation_heatmap(mc_df, out_dir),
        "sensitivity":  plot_sensitivity_delta(mc_df, out_dir),
        "distribution": plot_sharpe_distribution(mc_df, out_dir),
        "stability":    plot_param_stability(mc_df, out_dir,
                                             highlight_param_id=(winner or {}).get("param_id")),
        "findings":     write_findings(mc_df, winner, out_dir, extra=extra_findings),
    }
    return paths