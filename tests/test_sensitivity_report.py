import numpy as np
import pandas as pd
from src.loader import load_synthetic
from src.montecarlo import run_grid
from src.sensitivity import degradation_matrix, delta_sharpe
from src.report import render

DF = load_synthetic(n_bars=600, seed=1)
PARAM_GRID = [
    {"lookback": 12, "entry_z": 2.0, "exit_z": 0.5, "vol_target": 0.5},
    {"lookback": 24, "entry_z": 1.5, "exit_z": 0.5, "vol_target": 0.5},
]
PERTURB_GRID = [{}, {"noise_sigma": 0.002}, {"cost_bps": 10.0}]


def _mc():
    return run_grid(DF, PARAM_GRID, PERTURB_GRID, n_seeds=2, verbose=False)


def test_degradation_matrix_shape():
    mc = _mc()
    mat = degradation_matrix(mc)
    assert mat.shape == (len(PERTURB_GRID), len(PARAM_GRID))


def test_delta_sharpe_drops_baseline():
    mc = _mc()
    ds = delta_sharpe(mc)
    assert len(ds) == len(PERTURB_GRID) - 1
    assert "baseline" not in ds.index


def test_render_creates_files(tmp_path):
    mc = _mc()
    paths = render(mc, tmp_path)
    for k in ["heatmap", "sensitivity", "distribution", "stability", "findings"]:
        assert paths[k].exists(), f"{k} missing"
    assert (tmp_path / "findings.md").read_text().startswith("# Findings")