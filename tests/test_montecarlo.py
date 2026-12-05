import numpy as np
import pandas as pd
import pytest

from src.loader import load_synthetic
from src.montecarlo import (
    block_bootstrap_ohlcv, apply_perturbation, run_cell,
    enumerate_cells, _stratify_cap, run_grid,
)
from src.selection import compute_naive_baseline, pick_mc_winner, aggregate_per_param

DF = load_synthetic(n_bars=800, seed=1)
PARAM_GRID = [
    {"lookback": 12, "entry_z": 2.0, "exit_z": 0.5, "vol_target": 0.5},
    {"lookback": 24, "entry_z": 1.5, "exit_z": 0.5, "vol_target": 0.5},
    {"lookback": 24, "entry_z": 2.5, "exit_z": 1.0, "vol_target": 1.0},
]
PERTURB_GRID = [
    {},                                                 # baseline
    {"noise_sigma": 0.002},
    {"cost_bps": 10.0},
]


# ---------- bootstrap ----------

def test_bootstrap_preserves_length_and_index():
    out = block_bootstrap_ohlcv(DF, np.random.default_rng(0), block_size=10, mode="block")
    assert len(out) == len(DF)
    assert out.index.equals(DF.index)
    assert (out["high"] >= out[["open", "close"]].max(axis=1)).all()
    assert (out["low"]  <= out[["open", "close"]].min(axis=1)).all()


def test_bootstrap_iid_runs():
    out = block_bootstrap_ohlcv(DF, np.random.default_rng(0), mode="iid")
    assert len(out) == len(DF)


def test_bootstrap_deterministic_by_rng():
    a = block_bootstrap_ohlcv(DF, np.random.default_rng(42), block_size=10)
    b = block_bootstrap_ohlcv(DF, np.random.default_rng(42), block_size=10)
    pd.testing.assert_frame_equal(a, b)


# ---------- perturbation dispatch ----------

def test_apply_perturbation_empty_is_identity_plus_costs():
    out = apply_perturbation(DF, {}, np.random.default_rng(0))
    assert "cost_bps" in out.columns
    assert np.allclose(out["cost_bps"].values, 0.0)
    pd.testing.assert_series_equal(out["close"], DF["close"])


def test_apply_perturbation_noise():
    out = apply_perturbation(DF, {"noise_sigma": 0.005}, np.random.default_rng(0))
    assert not np.allclose(out["close"].values, DF["close"].values)


# ---------- cell enumeration & cap ----------

def test_enumerate_cells_count():
    cells = enumerate_cells(PARAM_GRID, PERTURB_GRID)
    assert len(cells) == len(PARAM_GRID) * len(PERTURB_GRID)


def test_stratify_cap_respects_max():
    cells = enumerate_cells(PARAM_GRID, PERTURB_GRID)  # 9 cells
    capped = _stratify_cap(cells, max_runs=4)
    assert len(capped) <= 4


def test_stratify_cap_no_op_when_under():
    cells = enumerate_cells(PARAM_GRID, PERTURB_GRID)
    capped = _stratify_cap(cells, max_runs=100)
    assert len(capped) == len(cells)


# ---------- run_cell ----------

def test_run_cell_returns_metrics():
    rng = np.random.default_rng(0)
    m = run_cell(DF, {"cost_bps": 5.0}, PARAM_GRID[0], rng, delay_bars=0)
    assert "sharpe" in m and "n_trades" in m


# ---------- run_grid ----------

def test_run_grid_schema_and_determinism():
    a = run_grid(DF, PARAM_GRID, PERTURB_GRID, n_seeds=2, seed0=0, n_jobs=1, verbose=False)
    b = run_grid(DF, PARAM_GRID, PERTURB_GRID, n_seeds=2, seed0=0, n_jobs=1, verbose=False)
    assert len(a) == 2 * 9
    assert "seed" in a.columns and "param_id" in a.columns and "perturb_id" in a.columns
    pd.testing.assert_frame_equal(a, b)


def test_run_grid_max_runs_cap():
    a = run_grid(DF, PARAM_GRID, PERTURB_GRID, n_seeds=2, max_runs=3, n_jobs=1, verbose=False)
    assert len(a) == 2 * 3


# ---------- selection ----------

def test_naive_baseline_returns_valid_param():
    nb = compute_naive_baseline(DF, PARAM_GRID)
    assert 0 <= nb["param_id"] < len(PARAM_GRID)
    assert nb["n_trades"] >= 0


def test_aggregate_per_param_shape():
    mc = run_grid(DF, PARAM_GRID, PERTURB_GRID, n_seeds=2, verbose=False)
    agg = aggregate_per_param(mc)
    assert len(agg) == len(PARAM_GRID)
    assert "median_sharpe" in agg.columns and "p5_sharpe" in agg.columns


def test_pick_mc_winner_loose_tolerance():
    mc = run_grid(DF, PARAM_GRID, PERTURB_GRID, n_seeds=2, verbose=False)
    nb = compute_naive_baseline(DF, PARAM_GRID)
    # huge tolerance so filter always passes
    w = pick_mc_winner(mc, nb["n_trades"], tol=10.0)
    assert "param_cfg" in w and "median_sharpe" in w