"""Floor-cost stress atlas: where the learned controller's edge lives.

The transaction-cost frontier sweeps one axis, evaluation cost, at
the published floor of 90. A reader choosing a different protection
level faces a second axis: does the jointly learned controller,
trained at floor 90 and 20 bps, still finish ahead of the best
simple rule when the floor is looser or tighter and trading is
cheaper or more expensive? This module measures that whole surface
instead of extrapolating from one row and one column.

Design, kept identical to the frontier wherever the two overlap:

- The policy is the published one, rebuilt through
  :func:`dhl.eval.cost_frontier.rebuild_published_evaluation`, and
  the atlas refuses to report unless the (floor 90, 20 bps) cell
  reproduces the published win, learned mean terminal wealth
  100.24 against best simple 100.21. A surface around a different
  policy would not describe the published controller.
- The policy is not retrained per cell. Every cell is the cost and
  floor robustness of the controller trained at floor 90 and
  20 bps. The floor still acts in every cell: the budget contract
  and the classic comparator measure cushion against the cell
  floor, and the learned fraction head reads that cushion, so a
  tighter floor deploys a smaller risk budget for every arm.
- Every arm runs on the identical held-out price tensor in every
  cell, with multiplier 4 and the no-leverage cap of 1.0 fixed.
  Only the floor and the proportional cost rate change.
- The best simple rule is named per cell from measured means, the
  edge is the paired per-path difference on identical paths, and
  its interval is a paired bootstrap over paths. One shared
  resample seed is used for every floor, so intervals across the
  surface are read on the same resampled path sets. The paths are
  block bootstraps of one committed history, so intervals measure
  path-set uncertainty, not independent market draws.
- Crossings are reported per floor as measured, with the same
  interpolation labelling as the frontier. Nothing assumes the
  edge is monotone in either axis; the summary counts the cells
  where the learned controller is ahead, where its interval
  excludes zero in either direction, and where any arm breaches
  the cell floor, exactly as measured.

Allocation stays across the assets and cash only, with no
derivatives, exactly as in the rest of the project.
"""

import numpy as np

from dhl.eval.cost_frontier import (
    ANCHOR_COST_BPS,
    LEARNED_NAME,
    SIMPLE_RULES,
    check_anchor,
    evaluate_cost_frontier,
    find_crossings,
)
from dhl.experiments.cppi_learned import FLOOR, V0

#: Protection levels swept, as wealth floors from initial wealth
#: 100. The published floor of 90 sits inside the grid, with looser
#: floors down to 80 and tighter floors up to 97.5 so both
#: directions are measured, not extrapolated.
FLOOR_GRID = (80.0, 85.0, 90.0, 92.5, 95.0, 97.5)

#: Evaluation costs swept in basis points per unit of turnover.
#: The published 20 bps point sits inside the grid.
ATLAS_COST_GRID_BPS = (0, 5, 10, 20, 50, 100, 200)

ANCHOR_FLOOR = float(FLOOR)


def _validate_floors(floors, v0):
    if any(isinstance(f, bool) for f in floors):
        raise ValueError(f"floor grid must hold numbers, got {list(floors)}")
    grid = [float(f) for f in floors]
    if not grid:
        raise ValueError("floor grid must be nonempty")
    if any(not np.isfinite(f) or f <= 0 or f >= v0 for f in grid):
        raise ValueError(
            f"floors must lie strictly between 0 and initial wealth "
            f"{v0}, got {grid}; a floor at or above initial wealth "
            f"leaves no cushion to allocate")
    if grid != sorted(grid) or len(set(grid)) != len(grid):
        raise ValueError(f"floor grid must be strictly increasing, got {grid}")
    return grid


def _cell_summary(floor, row, learned_name):
    learned = row["arms"][learned_name]
    best = row["arms"][row["best_simple"]]
    return {
        "floor": float(floor),
        "cost_bps": row["cost_bps"],
        "best_simple": row["best_simple"],
        "learned_mean_terminal_wealth":
            row["learned_mean_terminal_wealth"],
        "best_simple_mean_terminal_wealth":
            row["best_simple_mean_terminal_wealth"],
        "edge": row["edge"],
        "edge_ci95": row["edge_ci95"],
        "learned_win_share": row["learned_win_share"],
        "learned_breach_count_anytime":
            learned["breach_count_anytime"],
        "best_simple_breach_count_anytime":
            best["breach_count_anytime"],
        "learned_mean_shortfall": learned["mean_shortfall"],
        "best_simple_mean_shortfall": best["mean_shortfall"],
        "learned_mean_rebalance_fees":
            learned["mean_rebalance_fees"],
        "best_simple_mean_rebalance_fees":
            best["mean_rebalance_fees"],
        "n_paths": row["n_paths"],
    }


def evaluate_floor_cost_atlas(P, weight_fns, simple_names=SIMPLE_RULES,
                              learned_name=LEARNED_NAME,
                              floors=FLOOR_GRID,
                              grid_bps=ATLAS_COST_GRID_BPS,
                              v0=V0, n_boot=2000,
                              bootstrap_seed=20261225):
    """Sweep floor and evaluation cost over identical paths.

    ``P`` and ``weight_fns`` follow
    :func:`dhl.eval.cost_frontier.evaluate_cost_frontier`. Each
    floor is evaluated through that same frontier code, so a cell
    here and the matching frontier point are the same computation,
    not two implementations that can drift. Returns the atlas
    dict: one frontier per floor, a flat cell table, per-floor
    crossings, and a measured summary of the surface.
    """
    floor_grid = _validate_floors(floors, float(v0))
    frontiers = {}
    cells = []
    for floor in floor_grid:
        frontier = evaluate_cost_frontier(
            P, weight_fns, simple_names=simple_names,
            learned_name=learned_name, grid_bps=grid_bps,
            floor=floor, n_boot=n_boot,
            bootstrap_seed=bootstrap_seed)
        frontiers[str(floor)] = frontier
        cells.extend(_cell_summary(floor, row, learned_name)
                     for row in frontier["rows"])

    anchor_frontier = frontiers.get(str(ANCHOR_FLOOR))
    anchor = None
    if anchor_frontier is not None:
        anchor = anchor_frontier["anchor_20bps"]

    edges = [c["edge"] for c in cells]
    best_cell = max(cells, key=lambda c: c["edge"])
    worst_cell = min(cells, key=lambda c: c["edge"])
    summary = {
        "n_cells": len(cells),
        "cells_learned_ahead": int(sum(e > 0 for e in edges)),
        "cells_ci_above_zero": int(
            sum(c["edge_ci95"][0] > 0 for c in cells)),
        "cells_ci_below_zero": int(
            sum(c["edge_ci95"][1] < 0 for c in cells)),
        "cells_ci_spanning_zero": int(
            sum(c["edge_ci95"][0] <= 0 <= c["edge_ci95"][1]
                for c in cells)),
        "largest_edge": {
            "floor": best_cell["floor"],
            "cost_bps": best_cell["cost_bps"],
            "edge": best_cell["edge"],
        },
        "smallest_edge": {
            "floor": worst_cell["floor"],
            "cost_bps": worst_cell["cost_bps"],
            "edge": worst_cell["edge"],
        },
        "cells_with_learned_anytime_breach": int(sum(
            c["learned_breach_count_anytime"] > 0 for c in cells)),
        "cells_with_best_simple_anytime_breach": int(sum(
            c["best_simple_breach_count_anytime"] > 0 for c in cells)),
        "max_learned_anytime_breaches": int(max(
            c["learned_breach_count_anytime"] for c in cells)),
        "max_best_simple_anytime_breaches": int(max(
            c["best_simple_breach_count_anytime"] for c in cells)),
    }
    per_floor = []
    for floor in floor_grid:
        frontier = frontiers[str(floor)]
        at_anchor_cost = next(
            (r for r in frontier["rows"]
             if r["cost_bps"] == ANCHOR_COST_BPS), None)
        per_floor.append({
            "floor": floor,
            "crossings": find_crossings(frontier["rows"]),
            "edge_monotone_nondecreasing":
                frontier["edge_monotone_nondecreasing"],
            "edge_at_20bps": None if at_anchor_cost is None
            else at_anchor_cost["edge"],
            "edge_ci95_at_20bps": None if at_anchor_cost is None
            else at_anchor_cost["edge_ci95"],
            "best_simple_at_20bps": None if at_anchor_cost is None
            else at_anchor_cost["best_simple"],
            "learned_mean_at_20bps": None if at_anchor_cost is None
            else at_anchor_cost["learned_mean_terminal_wealth"],
            "best_simple_mean_at_20bps": None
            if at_anchor_cost is None
            else at_anchor_cost["best_simple_mean_terminal_wealth"],
        })

    first = frontiers[str(floor_grid[0])]
    return {
        "floor_grid": floor_grid,
        "grid_bps": first["grid_bps"],
        "simple_rules": list(simple_names),
        "learned": learned_name,
        "initial_wealth": float(v0),
        "n_paths": first["n_paths"],
        "n_steps": first["n_steps"],
        "n_assets": first["n_assets"],
        "n_bootstrap": int(n_boot),
        "bootstrap_seed": int(bootstrap_seed),
        "cells": cells,
        "per_floor": per_floor,
        "summary": summary,
        "anchor_floor90_cost20bps": anchor,
        "frontiers_by_floor": frontiers,
    }


def check_atlas_anchor(atlas):
    """Refuse an atlas whose published cell is not the published win.

    The (floor 90, 20 bps) cell must reproduce learned 100.24
    versus best simple 100.21 to the published rounding, exactly
    as the cost frontier requires of its 20 bps point.
    """
    frontier = atlas.get("frontiers_by_floor", {}).get(
        str(ANCHOR_FLOOR))
    if frontier is None:
        raise ValueError(
            "atlas floor grid has no published floor "
            f"{ANCHOR_FLOOR}, so the anchor cannot be checked")
    return check_anchor(frontier)


def run_floor_cost_atlas(floors=FLOOR_GRID,
                         grid_bps=ATLAS_COST_GRID_BPS, n_boot=2000,
                         bootstrap_seed=20261225,
                         check_published=True):
    """Rebuild the published policy and measure its stress atlas.

    Shares the frontier's one rebuild of the published policy and
    held-out paths, then sweeps floor and cost over them. The
    policy is not retrained per cell.
    """
    from dhl.eval.cost_frontier import rebuild_published_evaluation

    rebuilt = rebuild_published_evaluation()
    atlas = evaluate_floor_cost_atlas(
        rebuilt["prices"], rebuilt["weight_fns"], floors=floors,
        grid_bps=grid_bps, n_boot=n_boot,
        bootstrap_seed=bootstrap_seed)
    if check_published:
        check_atlas_anchor(atlas)
    atlas.update({k: rebuilt[k] for k in
                  ("recipe", "tickers", "training", "evaluation")})
    atlas["evaluation"] = dict(atlas["evaluation"])
    atlas["evaluation"]["paired_paths"] = (
        "identical price tensor for every arm in every cell")
    atlas["evaluation"]["policy_retrained_per_cell"] = False
    return atlas
