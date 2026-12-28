"""Transaction-cost frontier: learned controller versus simple rules.

The jointly learned multi-asset controller was trained and first
evaluated at a transaction cost of 20 bps per unit of turnover. At
that cost it finished at mean terminal wealth 100.24 on 2,000
held-out aligned block-bootstrap paths, ahead of the best simple
rule at 100.21. This module measures how that edge moves when the
evaluation cost changes and nothing else does:

- The learned policy is the published one. No checkpoint file is
  committed in this repo, so the policy is rebuilt from its exact
  seeded training fixture (seed 11, 40 epochs, batch 128, horizon
  21 days, asynchronous block-bootstrap training paths, 20 bps
  training cost) and the rebuild is accepted only if the 20 bps
  anchor reproduces 100.24 versus 100.21 to the published
  rounding. If the anchor does not reproduce, the run refuses to
  report a frontier instead of quietly substituting a different
  policy.
- The policy is not retrained at each cost. The frontier is the
  cost robustness of the controller trained at 20 bps, which is
  the question a reader of the 20 bps result actually faces.
- Every arm runs on identical paths at every cost: the same price
  tensor, the same floor of 90, the same multiplier of 4 and the
  same no-leverage cap of 1.0. Only the proportional cost rate
  changes across grid points.
- The simple rules are the deterministic set from the original
  ablation: equal weight, volatility parity, conservative dynamic,
  risk parity and classic CPPI on a fixed equal mix. Equal weight
  through the budget contract and classic CPPI on the equal mix
  execute the same weights, so they tie by construction and the
  tie breaks toward equal weight, declared first. The best simple
  rule is named at each grid point from measured means, never
  assumed to stay the same rule across costs.
- The edge at each cost is the paired per-path difference,
  learned minus best simple, on identical paths. Its interval is
  a paired bootstrap over paths: one shared set of resample
  indices is used at every grid point, so intervals across costs
  are read on the same resampled path sets. The paths are block
  bootstraps of one committed history, so the interval measures
  path-set uncertainty, not independent market draws.
- Crossings are reported as measured. A sign change between
  adjacent grid points is located by linear interpolation in bps
  and labelled interpolated; an exact zero at a grid point is
  reported at that point. Monotonicity of the edge is measured
  and recorded, never assumed, and every crossing is listed if
  the edge crosses more than once.

Fees reported per arm are mean rebalance fees from the rollout
ledger, the same convention as the original ablation table. The
terminal liquidation fee is charged inside terminal wealth but is
not part of that ledger column, so the fee column is a turnover
diagnostic, not a full cost accounting.
"""

import numpy as np
import torch

from dhl.experiments.cppi_learned import FLOOR, V0

#: Evaluation cost grid in basis points per unit of turnover. The
#: published 20 bps point sits inside the grid, with a zero-cost
#: endpoint and a 200 bps high-cost endpoint (ten times the
#: published cost) so both directions are measured, not extrapolated.
COST_GRID_BPS = (0, 2, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200)

#: The deterministic simple rules, in tie-break declaration order.
SIMPLE_RULES = (
    "equal_weight",
    "vol_parity",
    "conservative_dynamic",
    "risk_parity",
    "classic_m4_mix",
)

LEARNED_NAME = "jointly_learned"

#: Published anchor at 20 bps, to the rounding it was published at.
ANCHOR_COST_BPS = 20
ANCHOR_LEARNED_MEAN = 100.24
ANCHOR_BEST_SIMPLE_MEAN = 100.21

#: The exact seeded training fixture behind the published policy.
PUBLISHED_RECIPE = {
    "seed": 11,
    "n_epochs": 40,
    "batch_size": 128,
    "horizon_days": 21,
    "n_test_paths": 2000,
    "training_cost_bps": 20,
    "multiplier": 4.0,
    "floor": FLOOR,
    "cap": 1.0,
}


def paired_bootstrap_ci(diffs, n_boot=2000, seed=20261225,
                        level=0.95, indices=None):
    """Paired bootstrap interval for the mean of per-path differences.

    ``diffs`` is a 1-D array of paired differences on identical
    paths. Resampling is over paths, so the pairing inside each
    difference is preserved. ``indices`` may supply a shared
    (n_boot, n_paths) resample index array so several difference
    vectors are read on the same resampled path sets. Returns
    ``(lo, hi)`` percentile bounds at ``level``.
    """
    d = np.asarray(diffs, dtype=float).reshape(-1)
    if d.size == 0:
        raise ValueError("paired interval needs at least one path")
    if not np.all(np.isfinite(d)):
        raise ValueError("paired differences must be finite")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) \
            or int(n_boot) < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")
    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {level}")
    if indices is None:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, d.size, size=(int(n_boot), d.size))
    else:
        indices = np.asarray(indices)
        if indices.ndim != 2 or indices.shape[1] != d.size \
                or indices.shape[0] < 1:
            raise ValueError(
                "indices must have shape (n_boot, n_paths) matching "
                f"the differences, got {indices.shape} for "
                f"{d.size} paths")
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(
                f"indices must be integers, got dtype {indices.dtype}")
        if indices.min() < 0 or indices.max() >= d.size:
            # Negative indices would silently wrap to the last path
            # and resample a different path set than declared.
            raise ValueError(
                f"indices must lie in [0, {d.size}), got range "
                f"[{indices.min()}, {indices.max()}]")
    means = d[indices].mean(axis=1)
    tail = (1.0 - float(level)) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(lo), float(hi)


def find_crossings(rows):
    """Every zero crossing of the measured edge, in grid order.

    ``rows`` carries ``cost_bps`` and ``edge`` per grid point. A
    sign change between adjacent points is located by linear
    interpolation in bps and marked ``interpolated``; a grid point
    whose edge is exactly zero is reported at that cost and marked
    ``grid_point``. Direction is ``up`` when the edge moves from
    negative to positive as cost rises and ``down`` otherwise.
    Nothing here assumes the edge is monotone: all crossings are
    returned, however many there are.
    """
    pts = [(float(r["cost_bps"]), float(r["edge"])) for r in rows]
    if any(not np.isfinite(b) or not np.isfinite(e) for b, e in pts):
        raise ValueError("crossing rows must carry finite cost_bps and edge")
    costs = [b for b, _ in pts]
    if costs != sorted(costs) or len(set(costs)) != len(costs):
        raise ValueError(
            f"crossing rows must be in strictly increasing cost order, "
            f"got {costs}")
    crossings = []
    for i, (bps, edge) in enumerate(pts):
        if edge == 0.0:
            prev = pts[i - 1][1] if i > 0 else None
            direction = "up" if (prev is not None and prev < 0) \
                else "down" if (prev is not None and prev > 0) \
                else "touch"
            crossings.append({
                "cost_bps": bps,
                "kind": "grid_point",
                "direction": direction,
            })
            continue
        if i == 0:
            continue
        prev_bps, prev_edge = pts[i - 1]
        if prev_edge == 0.0:
            continue  # already reported at the grid point
        if (prev_edge < 0 < edge) or (edge < 0 < prev_edge):
            frac = abs(prev_edge) / (abs(prev_edge) + abs(edge))
            crossings.append({
                "cost_bps": prev_bps + frac * (bps - prev_bps),
                "kind": "interpolated",
                "direction": "up" if edge > prev_edge else "down",
                "bracket_bps": [prev_bps, bps],
            })
    return crossings


def _validate_grid(grid_bps):
    if any(isinstance(g, bool) for g in grid_bps):
        raise ValueError(f"cost grid must hold numbers, got {list(grid_bps)}")
    grid = [float(g) for g in grid_bps]
    if not grid:
        raise ValueError("cost grid must be nonempty")
    if any(not np.isfinite(g) or g < 0 for g in grid):
        raise ValueError(f"cost grid must be finite and nonnegative, "
                         f"got {grid}")
    if grid != sorted(grid) or len(set(grid)) != len(grid):
        raise ValueError(f"cost grid must be strictly increasing, "
                         f"got {grid}")
    return grid


def evaluate_cost_frontier(P, weight_fns, simple_names=SIMPLE_RULES,
                           learned_name=LEARNED_NAME,
                           grid_bps=COST_GRID_BPS, floor=FLOOR,
                           n_boot=2000, bootstrap_seed=20261225):
    """Sweep evaluation cost over identical paths for every arm.

    ``P`` is a price array of shape (n_paths, steps + 1, n_assets);
    ``weight_fns`` maps arm names to ``rollout_multi`` weight
    functions and must contain ``learned_name`` plus every name in
    ``simple_names``. The same price tensor is handed to every arm
    at every cost, so paths are paired by construction. Returns
    the frontier dict described in the module docstring.
    """
    from dhl.experiments.cppi_multi import rollout_multi

    grid = _validate_grid(grid_bps)
    simple_names = tuple(simple_names)
    if not simple_names or len(set(simple_names)) != len(simple_names):
        raise ValueError(
            f"simple_names must be nonempty and unique, got {simple_names}")
    if learned_name in simple_names:
        raise ValueError(
            f"learned arm {learned_name!r} cannot also be a simple rule")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) \
            or int(n_boot) < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")
    if isinstance(floor, bool) or not np.isfinite(float(floor)) \
            or float(floor) < 0:
        raise ValueError(f"floor must be finite and nonnegative, got {floor!r}")
    missing = [n for n in list(simple_names) + [learned_name]
               if n not in weight_fns]
    if missing:
        raise ValueError(f"weight_fns is missing arms {missing}")
    P = np.asarray(P, dtype=float)
    if P.ndim != 3 or P.shape[0] < 1 or P.shape[1] < 2:
        raise ValueError(
            f"prices must have shape (n_paths, steps + 1, n_assets) "
            f"with at least one path and one step, got {P.shape}")
    if not np.all(np.isfinite(P)) or not np.all(P > 0):
        raise ValueError("prices must be finite and positive")
    n_paths, steps_p1, n_assets = P.shape
    Pt = torch.as_tensor(P, dtype=torch.float64)

    rng = np.random.default_rng(bootstrap_seed)
    indices = rng.integers(0, n_paths, size=(int(n_boot), n_paths))

    rows = []
    with torch.no_grad():
        for bps in grid:
            cost_rate = bps / 10000.0
            terminal = {}
            arms = {}
            for name in list(simple_names) + [learned_name]:
                V_T, path, _F, ledger = rollout_multi(
                    Pt, weight_fns[name], floor=floor,
                    cost_rate=cost_rate, return_path=True,
                    return_ledger=True)
                wealth = V_T.numpy()
                terminal[name] = wealth
                arms[name] = {
                    "mean_terminal_wealth": float(wealth.mean()),
                    "std_terminal_wealth": float(wealth.std()),
                    "mean_shortfall": float(
                        np.clip(floor - wealth, 0.0, None).mean()),
                    "breach_count_terminal": int(
                        (wealth < floor).sum()),
                    "breach_count_anytime": int(
                        (path.numpy().min(axis=1) < floor).sum()),
                    "mean_rebalance_fees": float(
                        ledger["fee"].sum(axis=0).mean()),
                    "n_paths": int(n_paths),
                }
            best_simple = max(
                simple_names,
                key=lambda n: arms[n]["mean_terminal_wealth"])
            diffs = terminal[learned_name] - terminal[best_simple]
            lo, hi = paired_bootstrap_ci(
                diffs, n_boot=n_boot, indices=indices)
            rows.append({
                "cost_bps": bps,
                "cost_rate": cost_rate,
                "arms": arms,
                "best_simple": best_simple,
                "best_simple_mean_terminal_wealth":
                    arms[best_simple]["mean_terminal_wealth"],
                "learned_mean_terminal_wealth":
                    arms[learned_name]["mean_terminal_wealth"],
                "edge": float(diffs.mean()),
                "edge_median": float(np.median(diffs)),
                "edge_paired_se": float(
                    diffs.std(ddof=1) / np.sqrt(n_paths))
                if n_paths > 1 else 0.0,
                "edge_ci95": [lo, hi],
                "learned_win_share": float((diffs > 0).mean()),
                "n_paths": int(n_paths),
            })

    edges = [r["edge"] for r in rows]
    anchor = next((r for r in rows
                   if r["cost_bps"] == ANCHOR_COST_BPS), None)
    return {
        "grid_bps": grid,
        "simple_rules": list(simple_names),
        "learned": learned_name,
        "floor": float(floor),
        "n_paths": int(n_paths),
        "n_steps": int(steps_p1 - 1),
        "n_assets": int(n_assets),
        "n_bootstrap": int(n_boot),
        "bootstrap_seed": int(bootstrap_seed),
        "rows": rows,
        "crossings": find_crossings(rows),
        "edge_monotone_nondecreasing": bool(
            all(b >= a for a, b in zip(edges, edges[1:]))),
        "edge_monotone_nonincreasing": bool(
            all(b <= a for a, b in zip(edges, edges[1:]))),
        "anchor_20bps": None if anchor is None else {
            "cost_bps": anchor["cost_bps"],
            "learned_mean_terminal_wealth":
                anchor["learned_mean_terminal_wealth"],
            "best_simple": anchor["best_simple"],
            "best_simple_mean_terminal_wealth":
                anchor["best_simple_mean_terminal_wealth"],
            "edge": anchor["edge"],
            "edge_ci95": anchor["edge_ci95"],
        },
    }


def check_anchor(frontier):
    """Refuse a frontier whose 20 bps point is not the published win.

    The published result is learned 100.24 versus best simple
    100.21 at 20 bps. A rebuild that does not reproduce both means
    to that rounding is a different policy or a different path set,
    and its frontier would not describe the published controller.
    Returns the anchor row summary on success.
    """
    anchor = frontier.get("anchor_20bps")
    if anchor is None:
        raise ValueError(
            "frontier grid has no 20 bps point, so the published "
            "anchor cannot be checked")
    learned = round(anchor["learned_mean_terminal_wealth"], 2)
    best = round(anchor["best_simple_mean_terminal_wealth"], 2)
    if learned != ANCHOR_LEARNED_MEAN or \
            best != ANCHOR_BEST_SIMPLE_MEAN:
        raise RuntimeError(
            f"20 bps anchor does not reproduce the published "
            f"result: learned {learned:.2f} versus best simple "
            f"{best:.2f}, expected {ANCHOR_LEARNED_MEAN:.2f} versus "
            f"{ANCHOR_BEST_SIMPLE_MEAN:.2f}; refusing to report a "
            f"frontier for a policy that is not the published one")
    return anchor


def rebuild_published_evaluation():
    """Rebuild the published policy, held-out paths and every arm.

    Training follows the published fixture exactly: asynchronous
    block-bootstrap paths (each asset from its own committed
    history), seed 11, 40 epochs, batch 128, horizon 21 days, and
    the rollout default training cost of 20 bps. Evaluation uses
    the original held-out set: 2,000 aligned block-bootstrap paths
    at seed 1010 (seed + 999), block length 21, horizon 21 days.

    Returns a dict with ``prices``, ``weight_fns`` and the
    ``recipe`` / ``tickers`` / ``training`` / ``evaluation``
    metadata blocks the frontier and the floor-cost atlas record.
    Both studies share this one rebuild so they can never drift
    onto different policies or path sets.
    """
    from dhl.experiments.cppi_learned import (
        policy_init_hash,
        seeded_policy,
    )
    from dhl.experiments.cppi_multi import (
        BLOCK_LEN,
        TICKERS,
        block_bootstrap_paths_async,
        block_bootstrap_paths_multi,
    )
    from dhl.markets.real import (
        load_aligned_returns,
        load_async_ticker_returns,
    )
    from dhl.policies.multi_asset_budget import (
        JointBudgetAllocationPolicy,
        classic_fixed_mix_weight_fn,
        deterministic_multi_asset_allocators,
        jointly_learned_weight_fn,
        multi_asset_budget_weight_fn,
        price_provenance,
        train_budget_ablation_policy,
    )

    recipe = dict(PUBLISHED_RECIPE)
    seed = recipe["seed"]
    horizon = recipe["horizon_days"]
    dates, rets = load_aligned_returns(TICKERS)
    async_returns = load_async_ticker_returns(TICKERS)

    def train_sampler(n, s):
        paths, _ = block_bootstrap_paths_async(
            async_returns, TICKERS, n, horizon, BLOCK_LEN, S0=V0,
            seed=s)
        return paths

    policy = seeded_policy(JointBudgetAllocationPolicy,
                           len(TICKERS), seed=seed)
    init_hash = policy_init_hash(policy)
    history = train_budget_ablation_policy(
        policy, jointly_learned_weight_fn(policy), train_sampler,
        horizon, n_epochs=recipe["n_epochs"],
        batch_size=recipe["batch_size"], seed=seed, log_every=0)
    trained_hash = policy_init_hash(policy)

    P_test = block_bootstrap_paths_multi(
        rets, TICKERS, recipe["n_test_paths"], horizon, BLOCK_LEN,
        S0=V0, seed=seed + 999)
    lr = np.log(P_test[:, 1:, :] / P_test[:, :-1, :]).reshape(
        -1, len(TICKERS))
    cov = np.cov(lr, rowvar=False)
    weight_fns = {
        name: multi_asset_budget_weight_fn(alloc)
        for name, alloc in
        deterministic_multi_asset_allocators(cov=cov).items()
    }
    mix = tuple(1.0 / len(TICKERS) for _ in TICKERS)
    weight_fns["classic_m4_mix"] = classic_fixed_mix_weight_fn(mix)
    weight_fns[LEARNED_NAME] = jointly_learned_weight_fn(policy)

    return {
        "prices": P_test,
        "weight_fns": weight_fns,
        "recipe": recipe,
        "tickers": list(TICKERS),
        "training": {
            "init_hash": init_hash,
            "trained_hash": trained_hash,
            "first_objective": float(history[0]),
            "last_objective": float(history[-1]),
            "sampler": "asynchronous block bootstrap, each asset "
                       "from its own committed history",
            "async_ranges": {
                t: [async_returns[t]["dates"][0],
                    async_returns[t]["dates"][-1]]
                for t in TICKERS
            },
        },
        "evaluation": {
            "sampler": "aligned block bootstrap of committed "
                       "daily bars (AdjClose)",
            "seed": seed + 999,
            "block_len": BLOCK_LEN,
            "aligned_range": [dates[0], dates[-1]],
            "provenance": price_provenance(
                TICKERS, dates, "genuine",
                "block bootstrap of committed daily bars "
                "(AdjClose)"),
            "paired_paths": "identical price tensor for every arm "
                            "at every cost",
            "policy_retrained_per_cost": False,
        },
    }


def run_cost_frontier(grid_bps=COST_GRID_BPS, n_boot=2000,
                      bootstrap_seed=20261225, check_published=True):
    """Rebuild the published policy and measure its cost frontier.

    The same paths serve every arm at every grid cost, and the
    20 bps anchor must reproduce the published 100.24 versus
    100.21 win before any frontier is reported.
    """
    rebuilt = rebuild_published_evaluation()
    frontier = evaluate_cost_frontier(
        rebuilt["prices"], rebuilt["weight_fns"], grid_bps=grid_bps,
        floor=rebuilt["recipe"]["floor"], n_boot=n_boot,
        bootstrap_seed=bootstrap_seed)
    if check_published:
        check_anchor(frontier)
    frontier.update({k: rebuilt[k] for k in
                     ("recipe", "tickers", "training", "evaluation")})
    return frontier
