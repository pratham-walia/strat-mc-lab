"""Sensitivity analysis on the MC results dataframe.

- degradation_matrix: perturb config × param set → median Sharpe (heatmap input)
- delta_sharpe:       per perturbation, median Sharpe vs baseline row
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def _perturb_label(mc_df: pd.DataFrame, perturb_id: int) -> str:
    row = mc_df[mc_df["perturb_id"] == perturb_id].iloc[0]
    pcols = [c for c in mc_df.columns if c.startswith("perturb__")]
    parts = [f"{c.replace('perturb__','')}={row[c]}" for c in pcols if pd.notna(row[c])]
    return "baseline" if not parts else "|".join(parts)


def _param_label(mc_df: pd.DataFrame, param_id: int) -> str:
    row = mc_df[mc_df["param_id"] == param_id].iloc[0]
    pcols = [c for c in mc_df.columns if c.startswith("param__")]
    return "|".join(f"{c.replace('param__','')}={row[c]}" for c in pcols if pd.notna(row[c]))


def degradation_matrix(mc_df: pd.DataFrame, agg: str = "median") -> pd.DataFrame:
    """Rows: perturbation label. Cols: param label. Values: agg(sharpe)."""
    g = mc_df.groupby(["perturb_id", "param_id"])["sharpe"].agg(agg).reset_index()
    pids = sorted(mc_df["perturb_id"].unique())
    qids = sorted(mc_df["param_id"].unique())
    row_labels = [_perturb_label(mc_df, i) for i in pids]
    col_labels = [_param_label(mc_df, i) for i in qids]
    mat = np.full((len(pids), len(qids)), np.nan)
    for _, r in g.iterrows():
        i = pids.index(r["perturb_id"])
        j = qids.index(r["param_id"])
        mat[i, j] = r["sharpe"]
    return pd.DataFrame(mat, index=row_labels, columns=col_labels)


def delta_sharpe(mc_df: pd.DataFrame) -> pd.Series:
    """Per perturbation: median Sharpe across all params, minus the baseline row's value."""
    per_pert = mc_df.groupby("perturb_id")["sharpe"].median().sort_index()
    baseline_id = _find_baseline_perturb_id(mc_df)
    base = per_pert.loc[baseline_id]
    labels = [_perturb_label(mc_df, i) for i in per_pert.index]
    out = pd.Series((per_pert.values - base), index=labels, name="delta_sharpe")
    return out.drop(index=labels[list(per_pert.index).index(baseline_id)])  # drop the zero baseline


def _find_baseline_perturb_id(mc_df: pd.DataFrame) -> int:
    pcols = [c for c in mc_df.columns if c.startswith("perturb__")]
    if not pcols:
        return int(mc_df["perturb_id"].min())
    # baseline = first perturb_id whose cfg dict is empty (all NaN)
    sub = mc_df.groupby("perturb_id")[pcols].first().reset_index()
    empties = sub[pcols].isna().all(axis=1)
    if empties.any():
        return int(sub.loc[empties, "perturb_id"].min())
    return int(sub["perturb_id"].min())