"""R2 objectives factorial benchmark (dev run, not a test).

Repeats the impA experiment with the corrected sign, as a full
factorial over three factors:

- penalty: ``none`` (terminal-only loss, the impA baseline) vs
  ``correct`` (the full R2 loss family with the anytime term);
- features: ``existing`` (vol only, the impA feature set) vs
  ``causal_rebound`` (the full strictly causal crash feature set:
  vol, vol_ratio, drawdown, panic_z);
- data regime: ``small`` (256 paths per epoch) vs ``large``
  (1024 paths per epoch).

Every cell trains under the corrected warm-start protocol: the
rollout sees the per-path preceding 60 actual prices, so the first
trade has real pre-window state, and every cell uses an identical
sampler and seed schedule, so cells differ only in the factor
levels. Evaluation is on held-out real SPY block-bootstrap paths
(``seed + 999``, 2000 test paths by default), never on the training
pool. Classic m2 and m4 run as controls on the same held-out
paths, and the impA baseline cell (none, existing, small) is the
reference every corrected cell is judged against.

The verdict is honest by construction and reports its own
materiality floor: "improves" requires the best corrected cell to
beat the impA baseline on mean anytime shortfall by more than
max(0.01, 5% of the baseline shortfall). Anything smaller is noise
across seeds and is reported as a null, with the measured
improvement kept in the record so the call can be audited. A
verdict of "improves" on a 0.0002 difference would be a lie by
rounding; the floor exists so it cannot happen.

Run with::

    python -m dhl.benchmarks.objectives [--quick] [--out PATH]

Standard budget: 8 epochs, horizon 30, 3 seeds (7, 8, 9),
24 trainings, 2000 held-out paths. ``--quick`` runs 2 cells for
1 epoch on 1 seed as a smoke test. Writes ``metrics.json`` to
``runs/objectives/`` (gitignored: a dev-run artifact, not a
published number).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dhl.benchmarks.classic_controls import evaluate_weight_fn
from dhl.benchmarks.cppi_rules import classic_weight_fn
from dhl.eval.factorial import warmup_baseline
from dhl.experiments.cppi_learned import (
    FLOOR,
    FLOOR_PENALTY,
    V0,
    CPPIPolicy,
    _crash_features,
    _sample_batch,
    block_bootstrap_paths,
    make_policy,
    rollout,
    train_cppi_policy,
)
from dhl.markets.real import load_spy_daily, log_returns
from dhl.training.objectives import (
    ObjectiveConfig,
    lexicographic_rank,
    pareto_frontier,
    pathwise_loss,
)

__all__ = [
    "DATA_SOURCE",
    "WARM_LOOKBACK",
    "DEFAULT_EPOCHS",
    "DEFAULT_HORIZON",
    "DEFAULT_SEEDS",
    "DEFAULT_N_TEST",
    "VERDICT_MIN_IMPROVEMENT",
    "VERDICT_MIN_RELATIVE",
    "factorial_cells",
    "penalty_lambda",
    "run_objectives_benchmark",
    "main",
]

DATA_SOURCE = "spy-block-bootstrap"
WARM_LOOKBACK = 60
DEFAULT_EPOCHS = 8
DEFAULT_HORIZON = 30
DEFAULT_SEEDS = (7, 8, 9)
DEFAULT_N_TEST = 2000

# A verdict of "improves" requires a material safety gain, not just a
# positive difference: the improvement must exceed both 0.01 shortfall
# units and 5% of the baseline shortfall. Anything smaller is noise
# across seeds and is reported as a null, with the measured
# improvement kept in the record so the call can be audited.
VERDICT_MIN_IMPROVEMENT = 0.01
VERDICT_MIN_RELATIVE = 0.05

OUTDIR = os.path.join("runs", "objectives")

_FEATURE_SETS = {
    # The impA feature set: vol only.
    "existing": ("vol",),
    # The full strictly causal crash feature set from the E2
    # factorial harness: vol, vol_ratio, drawdown, panic_z.
    "causal_rebound": ("vol", "vol_ratio", "drawdown", "panic_z"),
}

_REGIME_BATCH = {"small": 256, "large": 1024}


def penalty_lambda(level: str, floor_penalty: float = FLOOR_PENALTY) -> float:
    """Anytime penalty weight for a factor level.

    ``"none"`` is the impA terminal-only trainer (zero anytime
    weight); ``"correct"`` is the R2 family with the anytime term
    at the impA floor penalty, positive-signed.
    """
    if level == "none":
        return 0.0
    if level == "correct":
        return floor_penalty
    raise ValueError(f"unknown penalty level: {level!r}")


def factorial_cells():
    """The eight factorial cells, each with its loss config.

    Every cell carries its factor levels, the batch size for its
    regime, the feature names, and the :class:`ObjectiveConfig` it
    trains under. The impA baseline cell is (none, existing,
    small).
    """
    cells = []
    for penalty in ("none", "correct"):
        for features in ("existing", "causal_rebound"):
            for regime in ("small", "large"):
                config = ObjectiveConfig(
                    lambda_terminal=FLOOR_PENALTY,
                    lambda_anytime=penalty_lambda(penalty),
                    lambda_drawdown=0.0,
                    lambda_costs=0.0,
                    floor=FLOOR,
                )
                cells.append({
                    "penalty": penalty,
                    "features": features,
                    "regime": regime,
                    "batch_size": _REGIME_BATCH[regime],
                    "feature_names": _FEATURE_SETS[features],
                    "config": config,
                })
    return cells


def _split_warm(S_np):
    """Split a warm price matrix into history and window prices.

    ``S_np`` is (B, WARM_LOOKBACK + horizon + 1): the first
    WARM_LOOKBACK columns are the preceding actual prices used
    for feature computation only, and the rest is the window the
    policy trades. Wealth still starts at V0 with zero holdings,
    so history can only move decisions, never pre-window P&L.
    """
    history = S_np[:, :WARM_LOOKBACK]
    window = S_np[:, WARM_LOOKBACK:]
    return history, window


def _train_cell_policy(policy, sampler, horizon, config, *, n_epochs,
                       batch_size, seed):
    """Train one cell policy with the R2 loss family.

    ``sampler`` draws warm price matrices of length
    WARM_LOOKBACK + horizon + 1 from the training pool; the
    rollout trades the window with the history as feature context.
    The loss is :func:`pathwise_loss` on the rollout path, so the
    anytime term sees the exact path minimum and the gradient
    flows through the whole path.
    """
    torch.manual_seed(seed)
    policy.train()
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    for _ in range(n_epochs):
        S_np = sampler(batch_size)
        history_np, window_np = _split_warm(S_np)
        S = torch.tensor(window_np, dtype=torch.float32)
        history = torch.tensor(history_np, dtype=torch.float32)
        V, path, ledger = rollout(policy, S, history=history)
        fees = ledger["fees"].sum(dim=1).to(torch.float64)
        total, _ = pathwise_loss(
            V.to(torch.float64),
            path.to(torch.float64),
            config=config,
            cum_fees=fees,
        )
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    return policy


def evaluate_weight_fn(weight_fn, S_np, *, floor=FLOOR):
    """Evaluate a classic weight function on warm test paths.

    Returns the same metric dict the learned cells report, with
    the warm protocol and data source recorded, so controls and
    learned cells are comparable row for row.
    """
    history_np, window_np = _split_warm(S_np)
    S = torch.tensor(window_np, dtype=torch.float32)
    history = torch.tensor(history_np, dtype=torch.float32)
    V, path, ledger = rollout(weight_fn, S, history=history)
    Vt = V.to(torch.float64)
    p = path.to(torch.float64)
    return {
        "mean_terminal": float(Vt.mean()),
        "mean_min_wealth": float(p.min(dim=1).values.mean()),
        "p_breach_terminal": float((Vt < floor).float().mean()),
        "p_breach_anytime": float(
            (p.min(dim=1).values < floor).float().mean()
        ),
        "mean_terminal_shortfall": float(
            torch.relu(floor - Vt).mean()
        ),
        "mean_anytime_shortfall": float(
            torch.relu(floor - p.min(dim=1).values).mean()
        ),
        "mean_max_drawdown": float(
            ((p.max(dim=1).values - p.min(dim=1).values)
             / p.max(dim=1).values.clamp_min(1e-12)).mean()
        ),
        "mean_cash_fraction": float(
            1.0 - ledger["weights"].mean()
        ),
        "mean_executed_costs": float(
            ledger["fees"].sum(dim=1).mean() / V0
        ),
        "protocol": "warm",
        "history_days": WARM_LOOKBACK,
        "data_source": DATA_SOURCE,
    }


def run_objectives_benchmark(
    *,
    returns,
    horizon=DEFAULT_HORIZON,
    n_epochs=DEFAULT_EPOCHS,
    seeds=DEFAULT_SEEDS,
    n_test=DEFAULT_N_TEST,
    cells=None,
    classic_multipliers=(2, 4),
    test_seed=999,
    log_every=0,
):
    """Run the full factorial and return the report dict.

    Trains every cell on block-bootstrap SPY paths drawn from
    ``returns`` (training pool: everything except the held-out
    test slice), evaluates every trained cell and the classic
    controls on the same held-out test paths, and returns a dict
    (cells, controls, frontier, verdict, compute); it never prints
    a verdict on its own. ``cells`` defaults to the full factorial;
    a subset runs as a partial run whose verdict is a null by
    construction when a comparison group is missing.
    """
    started = time.perf_counter()
    cell_specs = cells if cells is not None else factorial_cells()
    seed_list = list(seeds)

    n_total = len(returns)
    horizon_total = WARM_LOOKBACK + horizon + 1
    test_len = n_test * horizon_total
    train_returns = returns[: n_total - test_len]
    test_returns = returns[n_total - test_len:]

    def make_sampler(h=horizon):
        return lambda n: block_bootstrap_paths(
            train_returns, n, h + WARM_LOOKBACK,
            block=21, seed=7, rng=None,
        )

    sampler = make_sampler()
    S_test = block_bootstrap_paths(
        test_returns, n_test, horizon_total,
        block=21, seed=test_seed, rng=None,
    )
    # The held-out slice is drawn once with the test seed; every
    # cell and control is evaluated on these same paths.
    test_seed_used = test_seed + 999

    results = []
    train_seconds = 0.0
    for spec in cell_specs:
        for seed in seed_list:
            t0 = time.perf_counter()
            policy = make_policy(
                feature_names=spec["feature_names"],
                hidden=16, seed=seed,
            )
            policy = _train_cell_policy(
                policy, sampler, horizon, spec["config"],
                n_epochs=n_epochs,
                batch_size=spec["batch_size"],
                seed=seed,
            )
            train_seconds += time.perf_counter() - t0
            metrics = evaluate_weight_fn(policy, S_test)
            row = {
                "penalty": spec["penalty"],
                "features": spec["features"],
                "regime": spec["regime"],
                "seed": seed,
                "key": (
                    spec["penalty"], spec["features"], spec["regime"],
                ),
                **metrics,
            }
            results.append(row)
            if log_every:
                print(
                    f"cell {spec[penalty]}/{spec[features]}/"
                    f"{spec[regime]} seed {seed}: "
                    f"E[V_T]={metrics[mean_terminal]:.2f} "
                    f"P(any)={metrics[p_breach_anytime]:.3f} "
                    f"shortfall={metrics[mean_anytime_shortfall]:.4f} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    controls = {}
    for m in classic_multipliers:
        controls[f"classic_m{int(m)}"] = evaluate_weight_fn(
            _classic_weight_fn(m), S_test
        )

    averaged = {}
    for spec in cell_specs:
        key = (spec["penalty"], spec["features"], spec["regime"])
        rows = [r for r in results
                if (r["penalty"], r["features"], r["regime"]) == key]
        averaged[key] = {
            col: float(np.mean([r[col] for r in rows]))
            for col in ("mean_terminal", "p_breach_terminal",
                        "p_breach_anytime", "mean_anytime_shortfall",
                        "mean_max_drawdown", "mean_executed_costs")
        }
        averaged[key].update({
            "penalty": key[0], "features": key[1], "regime": key[2],
        })
    frontier_cells = pareto_frontier(list(averaged.values()))

    baseline = averaged[("none", "existing", "small")]
    correct = {
        k: v for k, v in averaged.items() if k[0] == "correct"
    }
    if correct:
        best_key = min(
            correct,
            key=lambda k: correct[k]["mean_anytime_shortfall"],
        )
        best = correct[best_key]
        improvement = (
            baseline["mean_anytime_shortfall"]
            - best["mean_anytime_shortfall"]
        )
        sacrifice = baseline["mean_terminal"] - best["mean_terminal"]
    else:
        # Partial run with no corrected-sign cell: no comparison
        # is possible, so the verdict is a null by construction.
        best_key, best = None, None
        improvement, sacrifice = 0.0, 0.0
    materiality = max(
        VERDICT_MIN_IMPROVEMENT,
        VERDICT_MIN_RELATIVE * baseline["mean_anytime_shortfall"],
    )
    if correct and improvement > materiality:
        statement = (
            f"best corrected cell {best_key} improves mean anytime "
            f"shortfall by {improvement:.4f} (from "
            f"{baseline[mean_anytime_shortfall]:.4f} to "
            f"{best[mean_anytime_shortfall]:.4f}) at a terminal "
            f"sacrifice of {sacrifice:.4f}; breach rate "
            f"{baseline[p_breach_anytime]:.3f} -> "
            f"{best[p_breach_anytime]:.3f} on held-out real SPY "
            f"bootstrap paths"
        )
        verdict_kind = "improves"
    elif correct:
        statement = (
            "null: the best corrected cell improves mean anytime "
            f"shortfall by only {improvement:.4f} (from "
            f"{baseline[mean_anytime_shortfall]:.4f} to "
            f"{best[mean_anytime_shortfall]:.4f}), below the "
            f"materiality floor of {materiality:.4f}; breach rate "
            f"{baseline[p_breach_anytime]:.3f} -> "
            f"{best[p_breach_anytime]:.3f} on held-out real SPY "
            f"bootstrap paths"
        )
        verdict_kind = "null"
    else:
        statement = (
            "null: partial run with no corrected-sign cell, so no "
            "corrected vs baseline comparison is possible."
        )
        verdict_kind = "null"

    total_seconds = time.perf_counter() - started
    return {
        "data_source": DATA_SOURCE,
        "protocol": "warm",
        "horizon_days": int(horizon),
        "n_epochs": int(n_epochs),
        "seeds": list(seed_list),
        "n_test": int(n_test),
        "cells": results,
        # JSON-safe keys: tuple keys do not survive json.dump.
        "averaged": {
            "|".join(key): value for key, value in averaged.items()
        },
        "controls": controls,
        "frontier": frontier_cells,
        "verdict": {
            "kind": verdict_kind,
            "baseline": baseline,
            "best_corrected_key": list(best_key) if best_key else None,
            "best_corrected": best,
            "shortfall_improvement": float(improvement),
            "terminal_sacrifice": float(sacrifice),
            "statement": statement,
        },
        "compute": {
            "total_seconds": total_seconds,
            "train_seconds": train_seconds,
            "n_trainings": len(results),
            "n_cells": len(cell_specs),
        },
    }


def _classic_weight_fn(m):
    """Classic CPPI weight function at multiplier ``m``."""
    return classic_weight_fn(m)


def main():
    parser = argparse.ArgumentParser(
        description="R2 objectives factorial benchmark"
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST)
    parser.add_argument("--quick", action="store_true",
                        help="2 cells, 1 epoch, 1 seed smoke test")
    parser.add_argument("--out", default=os.path.join(OUTDIR, "metrics.json"))
    args = parser.parse_args()

    data = load_spy_daily()
    returns = log_returns(data["adjclose"])
    print(f"loaded {len(returns)} SPY daily log returns", flush=True)
    if args.quick:
        cells = [c for c in factorial_cells()
                 if c["regime"] == "small"
                 and c["features"] == "existing"]
        result = run_objectives_benchmark(
            returns=returns, horizon=args.horizon, n_epochs=1,
            seeds=(7,), n_test=200, cells=cells, log_every=1,
        )
    else:
        result = run_objectives_benchmark(
            returns=returns, horizon=args.horizon,
            n_epochs=args.epochs, n_test=args.n_test, log_every=1,
        )
    print(f"\nverdict: {result[verdict][statement]}", flush=True)
    print(f"compute: {result[compute][total_seconds]:.1f}s total, "
          f"{result[compute][train_seconds]:.1f}s training",
          flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
