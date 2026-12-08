"""R2 benchmark runner: impA with the corrected sign, full factorial.

The contract's experiment, repeated on real SPY paths: the impA
architecture retrained with the corrected-sign objective from
``dhl.training.objectives`` under an identical sampler and seed, with
classic controls and the corrected warm-start protocol.

Factors (2 x 2 x 2, every cell trained and evaluated):

- penalty: ``none`` (anytime weight 0, the terminal-only impA
  objective) vs ``correct`` (the P0-A corrected anytime term, added
  to the minimization loss);
- features: ``existing`` (vol only, the original policy input) vs
  ``causal_rebound`` (the full strictly causal crash feature set:
  vol, vol_ratio, drawdown, panic_z);
- data regime: ``small`` (256 paths per epoch) vs ``large`` (1024
  paths per epoch).

The warm-start protocol is the corrected one: every training and
evaluation path carries its own preceding ``WARM_LOOKBACK`` actual
prices as feature history, drawn from the same bootstrap stream, so
identical seeds give identical paths and histories across cells and
the warm/cold distinction can never leak across cells. The protocol
is recorded on every result; warm and cold runs are separate
benchmark versions and are never mixed under one name. (This runner
only runs the warm protocol: cold features start from zero, which is
the reset semantics for a spliced block, not a training protocol.)

Evaluation is on held-out block-bootstrap paths (test seed 999) from
real SPY daily returns, plus classic m2/m4 controls on the same
paths. Safety comparisons therefore rest on real historical returns,
never on synthetic fixtures; the runner records
``data_source="spy-block-bootstrap"`` on every result so a safety
claim can be traced to its data. The verdict reports the
growth-risk frontier and states plainly whether the corrected
penalty improves pathwise shortfall and at what terminal sacrifice;
a null is reported as a null.

Standard budget (documented, not hidden): 8 epochs, horizon 30
days, 3 seeds, 24 trainings. ``--quick`` runs 2 cells for 1 epoch
as a smoke test. Wall-clock compute per cell and in total is
measured and reported.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from dhl.eval.factorial import FEATURE_SETS, summarize_path
from dhl.experiments.cppi_learned import (
    BLOCK_LEN,
    CPPIPolicy,
    FLOOR,
    FLOOR_PENALTY,
    V0,
    WARM_LOOKBACK,
    _classic_weight_fn,
    _learned_weight_fn,
    describe_protocol,
    rollout,
    seeded_policy,
)
from dhl.markets.real import block_bootstrap_paths, load_spy_daily, log_returns
from dhl.training.objectives import (
    ObjectiveConfig,
    pareto_frontier,
    pathwise_loss,
)

PENALTY_LEVELS = ("none", "correct")
FEATURE_LEVELS = ("existing", "causal_rebound")
REGIME_LEVELS = ("small", "large")

REGIME_BATCH = {"small": 256, "large": 1024}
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
DEFAULT_TEST_SEED = 999
OUTDIR = os.path.join("runs", "objectives")
DATA_SOURCE = "spy-block-bootstrap"


def penalty_lambda(level: str, floor_penalty: float = FLOOR_PENALTY) -> float:
    """Anytime penalty for a level: 0 for none, the floor penalty for correct."""
    if level == "none":
        return 0.0
    if level == "correct":
        return float(floor_penalty)
    raise ValueError(f"unknown penalty level {level!r}")


def factorial_cells():
    """The eight factorial cells with their objective config and features.

    Pure structure, no training: each cell names its penalty level,
    feature level and data regime, the correctly signed
    ``ObjectiveConfig`` it trains under, and the policy feature set.
    The baseline cell (none, existing, small) is the impA objective.
    """
    cells = []
    for penalty, features, regime in itertools.product(
        PENALTY_LEVELS, FEATURE_LEVELS, REGIME_LEVELS
    ):
        config = ObjectiveConfig(
            lambda_terminal=FLOOR_PENALTY,
            lambda_anytime=penalty_lambda(penalty),
        )
        cells.append({
            "penalty": penalty,
            "features": features,
            "regime": regime,
            "config": config,
            "feature_names": FEATURE_SETS[features],
            "batch_size": REGIME_BATCH[regime],
        })
    return cells


def _split_warm(S_np):
    """Split sampled paths into trading window + warm feature history.

    ``S_np`` has shape ``(n, horizon + WARM_LOOKBACK + 1)`` from one
    bootstrap draw. The first ``WARM_LOOKBACK`` prices are the
    feature history (actual preceding prices from the same draw, never
    invented); the remaining ``horizon + 1`` prices are the trading
    window. Wealth still starts at V0 and charges at t0, so history
    can only move policy decisions, never pre-window profit or loss.
    """
    S = np.asarray(S_np, dtype=float)
    history = S[:, :WARM_LOOKBACK]
    window = S[:, WARM_LOOKBACK:]
    return window, history


def _train_cell_policy(policy, sampler, horizon, config, *, n_epochs,
                       batch_size, seed):
    """Train one cell's policy under its objective config.

    Identical sampler and seed across cells: ``sampler(batch, seed +
    epoch)`` draws the same paths for every cell, so training data
    cannot confound the factor effects. Returns wall-clock seconds.
    """
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    started = time.perf_counter()
    for epoch in range(n_epochs):
        S_np = sampler(batch_size, seed + epoch)
        window, history = _split_warm(S_np)
        S = torch.as_tensor(window, dtype=torch.float32)
        hist = torch.as_tensor(history, dtype=torch.float32)
        v_t, path, ledger = rollout(
            S, _learned_weight_fn(policy), return_path=True,
            return_ledger=True, history=hist,
        )
        total, _ = pathwise_loss(
            v_t, path, config=config, cum_fees=ledger["cum_fees"],
        )
        optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
    return time.perf_counter() - started


def evaluate_weight_fn(weight_fn, S_np, *, floor=FLOOR):
    """Outcomes for one weight function on sampled paths (warm protocol).

    ``S_np`` is one bootstrap draw of shape ``(n, horizon +
    WARM_LOOKBACK + 1)``; the split is the same as in training. In
    addition to the path summary, reports mean executed costs as a
    fraction of initial capital, from the rollout ledger.
    """
    window, history = _split_warm(S_np)
    S = torch.as_tensor(window, dtype=torch.float32)
    hist = torch.as_tensor(history, dtype=torch.float32)
    with torch.no_grad():
        v_t, path, ledger = rollout(
            S, weight_fn, floor=floor, return_path=True,
            return_ledger=True, history=hist,
        )
    out = summarize_path(
        v_t.numpy(), path.numpy(), weights=ledger["weight"].numpy(),
        floor=floor,
    )
    out["mean_executed_costs"] = float(
        (ledger["cum_fees"].numpy().mean() / V0)
    )
    out["protocol"] = describe_protocol(hist)
    out["history_days"] = int(hist.shape[-1])
    out["data_source"] = DATA_SOURCE
    return out


def run_objectives_benchmark(
    *,
    returns,
    horizon=DEFAULT_HORIZON,
    n_epochs=DEFAULT_EPOCHS,
    seeds=DEFAULT_SEEDS,
    n_test=DEFAULT_N_TEST,
    test_seed=DEFAULT_TEST_SEED,
    cells=None,
    classic_multipliers=(2.0, 4.0),
    log_every=0,
):
    """Run the R2 factorial on real SPY block-bootstrap paths.

    ``returns`` is the real SPY daily log-return array. Every cell is
    trained for ``n_epochs`` on fresh bootstrap draws (identical
    sampler and seed across cells) and evaluated on one held-out
    draw (``test_seed``) shared by every cell and every classic
    control, so all comparisons are paired. Returns the full result
    dict (cells, controls, frontier, verdict, compute); it never
    selects a winner for publication.
    """
    returns = np.asarray(returns, dtype=float)
    seed_list = tuple(dict.fromkeys(seeds))
    if len(seed_list) < 1:
        raise ValueError("at least one seed is required")
    cell_specs = factorial_cells() if cells is None else list(cells)

    def make_sampler(h=horizon):
        return lambda n, s: block_bootstrap_paths(
            returns, n, h + WARM_LOOKBACK, BLOCK_LEN, S0=V0, seed=s
        )

    sampler = make_sampler()
    S_test = sampler(n_test, test_seed)

    results = []
    train_seconds = 0.0
    started = time.perf_counter()
    for spec in cell_specs:
        for seed in seed_list:
            policy = seeded_policy(
                CPPIPolicy, feature_names=spec["feature_names"], seed=seed
            )
            seconds = _train_cell_policy(
                policy, sampler, horizon, spec["config"],
                n_epochs=n_epochs, batch_size=spec["batch_size"],
                seed=seed,
            )
            train_seconds += seconds
            out = evaluate_weight_fn(
                _learned_weight_fn(policy), S_test
            )
            out.update({
                "penalty": spec["penalty"],
                "features": spec["features"],
                "regime": spec["regime"],
                "seed": seed,
                "train_seconds": seconds,
            })
            results.append(out)
            if log_every:
                print(
                    f"cell {spec['penalty']}/{spec['features']}/"
                    f"{spec['regime']} seed {seed}: "
                    f"E[V_T]={out['mean_terminal']:.2f} "
                    f"P(any)={out['p_breach_anytime']:.3f} "
                    f"shortfall={out['mean_anytime_shortfall']:.4f} "
                    f"({seconds:.1f}s)",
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
            f"{baseline['mean_anytime_shortfall']:.4f} to "
            f"{best['mean_anytime_shortfall']:.4f}) at a terminal "
            f"sacrifice of {sacrifice:.4f}; breach rate "
            f"{baseline['p_breach_anytime']:.3f} -> "
            f"{best['p_breach_anytime']:.3f} on held-out real SPY "
            f"bootstrap paths"
        )
        verdict_kind = "improves"
    elif correct:
        statement = (
            "null: the best corrected cell improves mean anytime "
            f"shortfall by only {improvement:.4f} (from "
            f"{baseline['mean_anytime_shortfall']:.4f} to "
            f"{best['mean_anytime_shortfall']:.4f}), below the "
            f"materiality floor of {materiality:.4f}; breach rate "
            f"{baseline['p_breach_anytime']:.3f} -> "
            f"{best['p_breach_anytime']:.3f} on held-out real SPY "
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
                 if c["regime"] == "small"][:2]
        result = run_objectives_benchmark(
            returns=returns, horizon=args.horizon, n_epochs=1,
            seeds=(7,), n_test=200, cells=cells, log_every=1,
        )
    else:
        result = run_objectives_benchmark(
            returns=returns, horizon=args.horizon,
            n_epochs=args.epochs, n_test=args.n_test, log_every=1,
        )
    print(f"\nverdict: {result['verdict']['statement']}", flush=True)
    print(f"compute: {result['compute']['total_seconds']:.1f}s total, "
          f"{result['compute']['train_seconds']:.1f}s training",
          flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"wrote {args.out}", flush=True)
    return result


if __name__ == "__main__":
    main()
