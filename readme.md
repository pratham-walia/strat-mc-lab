# strat-mc-lab — Monte Carlo strategy robustness lab

A framework for stress-testing a trading strategy's parameter choices against
perturbations (noise, jumps, missing bars, vol regimes, costs, swaps) and
bootstrap resampling, then validating the MC-selected parameters on a held-out
period.

**The strategy is a fixture. The deliverable is the harness.**

Domain: long-horizon trading on daily/1h bars. Explicitly NOT tick-level, NOT
order-book, NOT nanosecond latency. Cost and execution delay are modeled at the
bar level.

---

## The finding

On BTCUSDT 1h data (2022-01-01 → 2025-12-31 train, 2026-01-01 → 2026-12-05
holdout, 35,063 train bars / 8,113 holdout bars), we ran a z-score mean-reversion
fixture over a 6-point param grid × 12 perturbation configs × 20 block-bootstrap
seeds (1,440 MC runs total).

**Naive selection** (argmax raw train Sharpe) picked param 1 with train Sharpe
**1.13**. Under MC, param 1's median Sharpe collapsed to **−0.27** (p5 −1.51) —
the *worst* of the six param sets.

**MC-robust selection** (argmax median Sharpe s.t. trade-count parity) picked
param 2, median Sharpe **0.07** (p5 −0.85).

On the untouched 2026 holdout (one-shot evaluation, no re-tuning):

| candidate   | lookback | entry_z | exit_z | vol_target | total_return | sharpe | mdd    | trades |
|:------------|---------:|--------:|-------:|-----------:|-------------:|-------:|-------:|-------:|
| A naive     |       24 |     2.5 |    1.0 |        0.5 |      **−29.8%** | **−1.40** | −40.4% |    405 |
| B MC-robust |       48 |     2.0 |    0.5 |        0.5 |      **+10.7%** | **+0.49** | −36.9% |    345 |

The naive winner lost 30% of capital on the holdout. The MC-robust candidate
returned +11%. The direction is consistent with the MC prediction (param 1 was
the worst under perturbation); the *magnitude* is one year and should not be
over-interpreted — Sharpe standard error over 11 months is ≈ 1.0.

The pipeline's value: it killed a strategy that a single-path backtest
cheerfully labeled "Sharpe 1.13" before that strategy could be traded.

---

## How it works

    load BTCUSDT 1h → split train/holdout → for each seed:
        block-bootstrap returns (size 20) → for each perturb × param:
            apply perturb → zscore_mr → backtest (cost 10bps, delay shift)
            → metrics
    → aggregate per param: median Sharpe, p5 Sharpe, median trades
    → select candidate by pre-registered rule
    → ONE-SHOT holdout eval of A (naive) and B (MC-robust)

Perturbations (all pure `f(df, rng, cfg) → df`):
- Gaussian return noise
- Vol regime shift (random contiguous stretch)
- Poisson jumps (+size on close, propagate to next open)
- Missing bars / gaps (drop with prob p)
- Fixed + vol-proportional cost model (attached as `cost_bps` column)
- Execution delay (integer bar shift, applied in backtest)
- Adjacent-bar close swap (adversarial)

Bootstrap: block (default, size 20) or iid.

---

## Pre-registration log

**Original rule (set before any MC run):**
- Candidate A = argmax raw train Sharpe.
- Candidate B = argmax median Sharpe s.t. `p5 Sharpe > 0` AND
  `n_trades ∈ [0.7·T_naive, 1.3·T_naive]`.

**Deviation logged 2026-12-05, before any holdout evaluation:**
- No param satisfied `p5 > 0` (best median 0.067, its p5 = −0.85).
- Rule was relaxed to: Candidate B = argmax median Sharpe s.t. trade parity only.
- This deviation was recorded in `src/holdout.py` header *before* the holdout
  was read. The holdout was evaluated once, for both candidates, in a single
  process; no re-tuning after.

---

## Running

    python run.py single      # naive baseline on train, print metrics
    python run.py mc          # MC grid on train (~3-6 min single-threaded)
    python run.py report      # re-render figures from saved parquet
    python run.py holdout     # ONE-SHOT A vs B holdout comparison

Config in `configs/mc.yaml`. Data cached to `data/BTCUSDT_1h_*.csv` on first
`load()` call; subsequent runs are offline.

Dependencies: `numpy pandas scipy matplotlib pyyaml requests pyarrow tabulate pytest`.

---

## Design decisions worth defending in an interview

1. **No lookahead.** Position decided at close of bar `t` earns return
   `close[t] → close[t+1]`. First version of this project leaked one bar and
   produced train Sharpe 12.5; fixed + guarded by a test using a sign-changing
   position series.
2. **Block bootstrap, not iid.** Hourly returns are autocorrelated (vol
   clustering). iid resampling overstates independence and understates tail
   fragility. Block size 20 preserves local structure.
3. **Perturbations are pure functions.** Every one is testable in isolation,
   no-op at disabled settings, and composable.
4. **Pre-registered selection.** The rule, including the logged deviation, was
   set before the holdout was touched.
5. **Costs are a perturbation axis, not a fixed param.** Cost drag is measured
   within each MC cell.
6. **Flat results schema.** One row per (seed, perturb, param) — easy to slice
   in `sensitivity.py`, easy to parquet.

---

## Limitations

- No order-book data; cost model is bar-level (fixed bps + optional vol-scaled).
- Daily/1h granularity; no intra-bar fill modelling, no queue position.
- BTC spot only; equities, futures, options not covered.
- Survivorship bias N/A (single asset, continuous from 2022).
- 11-month holdout has Sharpe standard error ≈ 1.0; one year is evidence, not
  proof.

---

## Repo layout

    strat-mc-lab/
      src/
        loader.py         # Binance klines + synthetic GBM/regimes/jumps
        cache.py          # CSV cache I/O (isolated)
        split.py          # train/holdout split with thinness guard
        perturbations.py  # 7 pure perturbations + execution_delay
        strategy.py       # z-score mean reversion (the fixture)
        backtest.py       # no-lookahead PnL + costs + delay
        metrics.py        # ann_ret, Sharpe, MDD, hit, turnover, cost_drag, n_trades
        montecarlo.py     # seeds × perturb × param → flat DataFrame
        selection.py      # naive baseline + MC-robust picker (with deviation log)
        holdout.py        # one-shot A vs B holdout eval (with deviation log)
        sensitivity.py    # degradation matrix + Δ Sharpe
        report.py         # heatmap, bars, distributions, findings.md
      configs/            # base.yaml, mc.yaml
      tests/              # 49 tests
      data/               # cached CSVs (gitignored)
      results/            # parquet, figs, findings.md, winner.json, holdout_comparison.{json,md}
      run.py              # CLI: single | mc | report | holdout

---

## Interview talking points

- **"The strategy is a fixture; the product is the harness."** Everything in
  the repo except `strategy.py` is reusable for any future strategy.
- **"Results are distributions, not point estimates."** Per param set we report
  median [p5, p95] Sharpe across 240 resampled paths, not one number.
- **"Block bootstrap because returns aren't iid."** Hourly BTC vol clusters;
  iid resampling would understate tail risk.
- **"Sensitivity analysis for fragile params/perturbations."** The Δ Sharpe bars
  show which perturbations hurt most; the heatmap shows which param×perturb
  cells are catastrophic.
- **"We caught our own lookahead bug."** First Sharpe was 12.5; we found it,
  fixed the alignment, added a test that would have caught it, and ended at 1.13.
  The 1.13 was still an overfit — the MC found that too.
- **"Pre-registered selection with a logged deviation."** The rule was written
  before the holdout was read. When the rule produced no candidate, we logged
  the relaxation before touching the holdout, not after.
- **"Naive selection destroyed 30% of capital; MC-robust selection made +11%
  on the untouched year."** This is the payoff. It's also one year — the ranking
  generalizes, the level doesn't.
- **"Limitations we acknowledge up front."** No order book, bar-level cost, 11-month
  holdout with Sharpe standard error ≈ 1.0. We say all of this in the README
  before an interviewer asks.