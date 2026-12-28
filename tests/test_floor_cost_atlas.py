"""Floor-cost stress atlas plus fail-closed input regressions.

The atlas tests pin the measurement contract on small synthetic
fixtures, without retraining the published policy: every cell runs
every arm on identical paths, the anchor cell is the published
floor and cost, crossings and summary counts are measured, and a
tighter floor deploys a smaller risk budget. The regression tests
cover silent-coercion defects found in the paths the atlas stands
on: non-finite or misaligned bootstrap inputs, an unknown floor
mode silently becoming a drawdown floor, cost rates at or above
the traded notional, and bootstrap indices wrapping to other paths.
Each raised nothing, or the wrong error, before the fix.
"""

import numpy as np
import pytest
import torch

from dhl.eval.cost_frontier import (
    evaluate_cost_frontier,
    find_crossings,
    paired_bootstrap_ci,
)
from dhl.eval.floor_cost_atlas import (
    ATLAS_COST_GRID_BPS,
    FLOOR_GRID,
    check_atlas_anchor,
    evaluate_floor_cost_atlas,
)
from dhl.experiments.cppi_multi import (
    block_bootstrap_paths_async,
    block_bootstrap_paths_multi,
    rollout_multi,
)
from dhl.markets.real import (
    block_bootstrap_paths,
    load_aligned_returns,
    log_returns,
)
from tests.test_cost_frontier import _paths, _weight_fns


def _atlas(floors=(85.0, 90.0, 95.0), grid_bps=(0, 20, 200)):
    return evaluate_floor_cost_atlas(
        _paths(), _weight_fns(), floors=floors, grid_bps=grid_bps,
        n_boot=200)


def test_grids_contain_the_published_cell():
    assert 90.0 in FLOOR_GRID
    assert FLOOR_GRID[0] < 90.0 < FLOOR_GRID[-1] < 100.0
    assert list(FLOOR_GRID) == sorted(set(FLOOR_GRID))
    assert 20 in ATLAS_COST_GRID_BPS
    assert ATLAS_COST_GRID_BPS[0] == 0
    assert ATLAS_COST_GRID_BPS[-1] == 200


def test_every_cell_is_measured_on_identical_paths():
    atlas = _atlas()
    assert atlas["summary"]["n_cells"] == 9
    assert len(atlas["cells"]) == 9
    assert atlas["n_paths"] == _paths().shape[0]
    for cell in atlas["cells"]:
        assert cell["n_paths"] == atlas["n_paths"]
        assert cell["edge"] == pytest.approx(
            cell["learned_mean_terminal_wealth"]
            - cell["best_simple_mean_terminal_wealth"])
        lo, hi = cell["edge_ci95"]
        assert lo <= cell["edge"] <= hi
    summary = atlas["summary"]
    assert summary["cells_learned_ahead"] == sum(
        c["edge"] > 0 for c in atlas["cells"])
    assert (summary["cells_ci_above_zero"]
            + summary["cells_ci_below_zero"]
            + summary["cells_ci_spanning_zero"]) == 9
    assert summary["largest_edge"]["edge"] == max(
        c["edge"] for c in atlas["cells"])
    assert summary["smallest_edge"]["edge"] == min(
        c["edge"] for c in atlas["cells"])


def test_anchor_cell_matches_the_cost_frontier_exactly():
    # The atlas cell at the published floor is the frontier
    # computation itself, not a second implementation.
    P, fns = _paths(), _weight_fns()
    atlas = evaluate_floor_cost_atlas(
        P, fns, floors=(90.0,), grid_bps=(0, 20, 200), n_boot=200)
    frontier = evaluate_cost_frontier(
        P, fns, grid_bps=(0, 20, 200), floor=90.0, n_boot=200)
    assert atlas["anchor_floor90_cost20bps"] == \
        frontier["anchor_20bps"]
    for cell, row in zip(atlas["cells"], frontier["rows"]):
        assert cell["edge"] == row["edge"]
        assert cell["best_simple"] == row["best_simple"]


def test_tighter_floor_deploys_a_smaller_budget():
    atlas = _atlas()
    at_20 = {c["floor"]: c for c in atlas["cells"]
             if c["cost_bps"] == 20.0}
    # Same paths, same cost: the full-budget simple rule trades a
    # smaller notional and pays smaller fees as the floor tightens,
    # because cushion, and therefore the CPPI budget, shrinks.
    fees = [at_20[f]["best_simple_mean_rebalance_fees"]
            for f in (85.0, 90.0, 95.0)]
    assert fees[0] > fees[1] > fees[2] > 0.0


def test_per_floor_crossings_and_anchor_refusal():
    atlas = _atlas()
    assert [r["floor"] for r in atlas["per_floor"]] == [85.0, 90.0, 95.0]
    for row in atlas["per_floor"]:
        assert row["edge_at_20bps"] is not None
        for crossing in row["crossings"]:
            assert crossing["kind"] in ("interpolated", "grid_point")
    # The synthetic stand-in is not the published policy, so the
    # anchor check must refuse this atlas.
    with pytest.raises(RuntimeError, match="anchor"):
        check_atlas_anchor(atlas)
    no_anchor = evaluate_floor_cost_atlas(
        _paths(), _weight_fns(), floors=(85.0,), grid_bps=(0, 20),
        n_boot=50)
    assert no_anchor["anchor_floor90_cost20bps"] is None
    with pytest.raises(ValueError, match="anchor"):
        check_atlas_anchor(no_anchor)


def test_atlas_rejects_bad_floor_grids():
    for floors in [(), (95.0, 90.0), (90.0, 90.0), (100.0,),
                   (101.0,), (0.0,), (-5.0,), (float("nan"),),
                   (True,)]:
        with pytest.raises(ValueError):
            evaluate_floor_cost_atlas(
                _paths(), _weight_fns(), floors=floors,
                grid_bps=(0, 20), n_boot=10)


# ------------------------------------------------------------------
# Fail-closed regressions in the paths the atlas stands on.
# ------------------------------------------------------------------

def test_single_asset_bootstrap_rejects_silent_coercion():
    good = np.full(30, 0.01)
    with pytest.raises(ValueError, match="finite"):
        block_bootstrap_paths(
            np.append(good, np.nan), 2, 5, block_len=5, seed=1)
    with pytest.raises(ValueError, match="1-D"):
        block_bootstrap_paths(
            np.zeros((30, 2)), 2, 5, block_len=5, seed=1)
    with pytest.raises(ValueError, match="S0"):
        block_bootstrap_paths(good, 2, 5, block_len=5, S0=-100.0)
    with pytest.raises(ValueError, match="block_len"):
        block_bootstrap_paths(good, 2, 5, block_len=0, seed=1)
    with pytest.raises(ValueError, match="n_paths"):
        block_bootstrap_paths(good, True, 5, block_len=5, seed=1)
    with pytest.raises(ValueError, match="n_steps"):
        block_bootstrap_paths(good, 2, 5.5, block_len=5, seed=1)
    paths = block_bootstrap_paths(good, 2, 5, block_len=5, seed=1)
    assert paths.shape == (2, 6) and np.all(paths > 0)


def test_log_returns_rejects_nonpositive_and_2d_prices():
    with pytest.raises(ValueError, match="positive"):
        log_returns([100.0, 0.0, 50.0])
    with pytest.raises(ValueError, match="positive"):
        log_returns([100.0, -1.0, 50.0])
    with pytest.raises(ValueError, match="1-D"):
        log_returns([[100.0, 100.0], [101.0, 99.0]])
    assert log_returns([100.0, 110.0]) == pytest.approx(
        [np.log(1.1)])


def test_aligned_loader_rejects_empty_and_duplicate_tickers():
    with pytest.raises(ValueError, match="at least one"):
        load_aligned_returns([])
    with pytest.raises(ValueError, match="unique"):
        load_aligned_returns(["SPY", "SPY"])


def test_multi_bootstrap_refuses_to_truncate_and_misalign():
    rets = {"A": np.zeros(100), "B": np.zeros(30)}
    with pytest.raises(ValueError, match="misalign"):
        block_bootstrap_paths_multi(
            rets, ["A", "B"], 2, 10, block_len=5, seed=1)
    with pytest.raises(ValueError, match="finite"):
        block_bootstrap_paths_multi(
            {"A": np.full(50, np.nan)}, ["A"], 2, 10,
            block_len=5, seed=1)
    with pytest.raises(ValueError, match="unique"):
        block_bootstrap_paths_multi(
            {"A": np.zeros(50)}, ["A", "A"], 2, 10,
            block_len=5, seed=1)


def test_async_bootstrap_requires_aligned_finite_series():
    dates = [f"2020-01-{i + 1:02d}" for i in range(28)]
    with pytest.raises(ValueError, match="align"):
        block_bootstrap_paths_async(
            {"A": {"dates": dates[:1], "returns": np.zeros(50)}},
            ["A"], 2, 10, block_len=5, seed=1)
    with pytest.raises(ValueError, match="finite"):
        block_bootstrap_paths_async(
            {"A": {"dates": dates,
                   "returns": np.full(28, np.nan)}},
            ["A"], 2, 10, block_len=5, seed=1)
    with pytest.raises(ValueError, match="starts after"):
        block_bootstrap_paths_async(
            {"A": {"dates": dates, "returns": np.zeros(28)}},
            ["A"], 2, 10, block_len=5, seed=1,
            regimes={"A": ("2020-01-20", "2020-01-10")})
    shuffled = list(reversed(dates))
    with pytest.raises(ValueError, match="strictly increasing"):
        block_bootstrap_paths_async(
            {"A": {"dates": shuffled, "returns": np.zeros(28)}},
            ["A"], 2, 10, block_len=5, seed=1)


def _cash_fn(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
    w = torch.zeros(V.shape[0], 2, dtype=V.dtype)
    w[:, -1] = 1.0
    return w


def test_rollout_rejects_unknown_floor_mode_and_bad_inputs():
    P = torch.full((2, 6, 1), 100.0)
    # An unknown mode used to fall into the drawdown branch.
    with pytest.raises(ValueError, match="floor_mode"):
        rollout_multi(P, _cash_fn, floor_mode="banana")
    with pytest.raises(ValueError, match="positive"):
        rollout_multi(torch.full((2, 6, 1), -100.0), _cash_fn)
    with pytest.raises(ValueError, match="cost_rate"):
        rollout_multi(P, _cash_fn, cost_rate=2.0)
    with pytest.raises(ValueError, match="cost_rate"):
        rollout_multi(P, _cash_fn, cost_rate=-0.01)
    with pytest.raises(ValueError, match="max_dd"):
        rollout_multi(P, _cash_fn, floor_mode="drawdown", max_dd=1.0)
    with pytest.raises(ValueError, match="floor"):
        rollout_multi(P, _cash_fn, floor=float("nan"))
    with pytest.raises(ValueError, match="shape"):
        rollout_multi(torch.full((2, 6), 100.0), _cash_fn)
    # All cash at zero cost: wealth is initial wealth plus cash
    # accrual, identical on both paths.
    cash_wealth = rollout_multi(P, _cash_fn, cost_rate=0.0)
    assert cash_wealth[0] == cash_wealth[1] > 100.0


def test_paired_interval_indices_cannot_wrap_or_coerce():
    diffs = np.arange(10, dtype=float)
    with pytest.raises(ValueError, match="indices"):
        paired_bootstrap_ci(
            diffs, indices=np.full((5, 10), -1, dtype=int))
    with pytest.raises(ValueError, match="indices"):
        paired_bootstrap_ci(
            diffs, indices=np.full((5, 10), 10, dtype=int))
    with pytest.raises(ValueError, match="integers"):
        paired_bootstrap_ci(
            diffs, indices=np.zeros((5, 10), dtype=float))
    with pytest.raises(ValueError, match="n_boot"):
        paired_bootstrap_ci(diffs, n_boot=True)


def test_crossings_and_frontier_reject_disordered_inputs():
    with pytest.raises(ValueError, match="increasing"):
        find_crossings([{"cost_bps": 20, "edge": -0.1},
                        {"cost_bps": 0, "edge": 0.1}])
    with pytest.raises(ValueError, match="finite"):
        find_crossings([{"cost_bps": 0, "edge": float("nan")}])
    with pytest.raises(ValueError, match="simple_names"):
        evaluate_cost_frontier(
            _paths(), _weight_fns(),
            simple_names=("equal_weight", "equal_weight"),
            grid_bps=(0, 20), n_boot=10)
    with pytest.raises(ValueError, match="simple rule"):
        evaluate_cost_frontier(
            _paths(), _weight_fns(),
            simple_names=("jointly_learned",),
            grid_bps=(0, 20), n_boot=10)
    with pytest.raises(ValueError, match="floor"):
        evaluate_cost_frontier(
            _paths(), _weight_fns(), grid_bps=(0, 20),
            floor=float("nan"), n_boot=10)
