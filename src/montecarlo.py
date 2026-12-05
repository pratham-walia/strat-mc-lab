"""Monte Carlo harness: seeds × perturbations × param grid → metrics per cell.

Per seed: block-bootstrap the train OHLCV, then for each (perturb, param) cell:
  perturb → strategy → backtest → metrics.
Returns a flat DataFrame, one row per cell, with seed & identifiers.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

from src import perturbations as P
from src.strategy import zscore_mr
from src.backtest import run as run_backtest
from src.metrics import compute as compute_metrics


# ---------- bootstrap ----------

def block_bootstrap_ohlcv(df: pd.DataFrame, rng: np.random.Generator,
                          block_size: int = 20, mode: str = "block") -> pd.DataFrame:
    """Return a df of same length with close path resampled.

    - mode='block': resample contiguous blocks of close-to-close returns
    - mode='iid':   resample individual returns
    Rebases to original first close. Index preserved from input.
    """
    n = len(df)
    if n < 2:
        return df.copy()
    close = df["close"].to_numpy()
    ret = np.zeros(n)
    ret[1:] = close[1:] / close[:-1] - 1.0

    if mode == "iid":
        idx = rng.integers(0, n - 1, size=n - 1)
        boot = ret[1:][idx]
    elif mode == "block":
        bs = max(2, int(block_size))
        n_blocks = int(np.ceil((n - 1) / bs))
        starts = rng.integers(0, max(1, n - 1 - bs), size=n_blocks)
        pieces = []
        for s in starts:
            pieces.append(ret[1 + s: 1 + s + bs])
        boot = np.concatenate(pieces)[: n - 1]
    else:
        raise ValueError(f"Unknown bootstrap mode: {mode}")

    new_close = np.empty(n)
    new_close[0] = close[0]
    new_close[1:] = close[0] * np.cumprod(1.0 + boot)
    scale = new_close / close

    out = df.copy()
    out["close"] = new_close
    out["open"]  = df["open"].to_numpy()  * scale
    out["high"]  = df["high"].to_numpy()  * scale
    out["low"]   = df["low"].to_numpy()   * scale
    out["high"]  = out[["high", "open", "close"]].max(axis=1)
    out["low"]   = out[["low",  "open", "close"]].min(axis=1)
    return out


# ---------- perturbation dispatch ----------

def apply_perturbation(df: pd.DataFrame, cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Apply ONE perturbation described by cfg. Empty cfg = identity + costs.

    Recognized keys (each mutually exclusive, one at a time):
      noise_sigma, vol_multiplier, jump_intensity (+ jump_size),
      missing_p, cost_bps (+ slip_vol_coef), swap_p

    Costs are ALWAYS attached (even with empty cfg) so backtest has a cost_bps column.
    """
    out = df
    if "noise_sigma" in cfg:
        out = P.add_return_noise(out, rng, sigma=cfg["noise_sigma"])
    if "vol_multiplier" in cfg:
        out = P.vol_regime_shift(out, rng, multiplier=cfg["vol_multiplier"])
    if "jump_intensity" in cfg:
        out = P.poisson_jumps(out, rng,
                              intensity=cfg["jump_intensity"],
                              size=cfg.get("jump_size", 0.01))
    if "missing_p" in cfg:
        out = P.drop_bars(out, rng, p_missing=cfg["missing_p"])
    if "swap_p" in cfg:
        out = P.swap_bars(out, rng, p_swap=cfg["swap_p"])
    # ALWAYS attach costs last
    out = P.attach_costs(out, rng,
                         cost_bps=cfg.get("cost_bps", 0.0),
                         slip_vol_coef=cfg.get("slip_vol_coef", 0.0))
    return out


# ---------- one MC cell ----------

def run_cell(df_boot: pd.DataFrame, perturb_cfg: dict, param_cfg: dict,
             rng: np.random.Generator, delay_bars: int = 0) -> dict:
    df_pert = apply_perturbation(df_boot, perturb_cfg, rng)
    positions = zscore_mr(df_pert, **param_cfg)
    res = run_backtest(df_pert, positions, delay_bars=delay_bars)
    m = compute_metrics(res)
    return m


# ---------- run plan ----------

@dataclass
class Cell:
    perturb_id: int
    param_id: int
    perturb_cfg: dict
    param_cfg: dict


def enumerate_cells(param_grid: list[dict], perturb_grid: list[dict]) -> list[Cell]:
    cells = []
    for i, pc in enumerate(perturb_grid):
        for j, mc in enumerate(param_grid):
            cells.append(Cell(perturb_id=i, param_id=j, perturb_cfg=pc, param_cfg=mc))
    return cells


def _stratify_cap(cells: list[Cell], max_runs: int | None) -> list[Cell]:
    """If max_runs < len(cells), round-robin over (perturb_id, param_id) pairs."""
    if max_runs is None or max_runs >= len(cells):
        return cells
    ordered = sorted(cells, key=lambda c: (c.param_id, c.perturb_id))
    step = max(1, len(ordered) // max_runs)
    capped = ordered[::step][:max_runs]
    return capped


def _run_one_seed(seed: int, df: pd.DataFrame, cells: list[Cell],
                  bootstrap_mode: str, block_size: int, delay_bars: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df_boot = block_bootstrap_ohlcv(df, rng, block_size=block_size, mode=bootstrap_mode)
    rows = []
    for c in cells:
        cell_rng = np.random.default_rng([seed, c.perturb_id, c.param_id])
        m = run_cell(df_boot, c.perturb_cfg, c.param_cfg, cell_rng, delay_bars=delay_bars)
        row = {
            "seed": seed,
            "perturb_id": c.perturb_id,
            "param_id": c.param_id,
            **{f"perturb__{k}": v for k, v in c.perturb_cfg.items()},
            **{f"param__{k}": v for k, v in c.param_cfg.items()},
            **m,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _run_one_seed_star(args):
    return _run_one_seed(*args)


def run_grid(df: pd.DataFrame, param_grid: list[dict], perturb_grid: list[dict],
             n_seeds: int = 50, seed0: int = 0,
             bootstrap_mode: str = "block", block_size: int = 20,
             delay_bars: int = 0, max_runs: int | None = 2000,
             n_jobs: int = 1, verbose: bool = True) -> pd.DataFrame:
    """Run the full MC grid. Returns flat DataFrame, one row per (seed, perturb, param)."""
    cells = enumerate_cells(param_grid, perturb_grid)
    cells = _stratify_cap(cells, max_runs)

    seeds = [seed0 + i for i in range(n_seeds)]
    tasks = [(s, df, cells, bootstrap_mode, block_size, delay_bars) for s in seeds]

    if n_jobs == 1:
        chunks = []
        for i, t in enumerate(tasks):
            chunks.append(_run_one_seed(*t))
            if verbose:
                print(f"seed {i+1}/{len(tasks)} done", flush=True)
        return pd.concat(chunks, ignore_index=True)

    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        chunks = list(ex.map(_run_one_seed_star, tasks))
    return pd.concat(chunks, ignore_index=True)