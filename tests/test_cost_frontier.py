"""Transaction-cost frontier: learned versus simple rules.

These tests pin the measurement contract on small synthetic
fixtures, without retraining the published policy: identical paths
for every arm at every cost, sane zero-cost and high-cost
endpoints, paired intervals on per-path differences, crossings
reported as measured (including more than one crossing when the
edge is not monotone), and the 20 bps anchor refusing a frontier
that is not the published 100.24 versus 100.21 result.
"""

import numpy as np
import pytest
import torch

from dhl.eval.cost_frontier import (
    ANCHOR_BEST_SIMPLE_MEAN,
    ANCHOR_LEARNED_MEAN,
    COST_GRID_BPS,
    check_anchor,
    evaluate_cost_frontier,
    find_crossings,
    paired_bootstrap_ci,
)
from dhl.policies.multi_asset_budget import (
    classic_fixed_mix_weight_fn,
    deterministic_multi_asset_allocators,
    multi_asset_budget_weight_fn,
)


def _paths(n_paths=64, n_steps=21, seed=3):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.01, size=(n_paths, n_steps, 3))
    P = np.empty((n_paths, n_steps + 1, 3))
    P[:, 0, :] = 100.0
    P[:, 1:, :] = 100.0 * np.exp(np.cumsum(rets, axis=1))
    return P


def _weight_fns(learned_fraction=0.5):
    """Simple rules plus a stand-in learned arm.

    The stand-in runs the equal-weight split at a fixed fraction of
    the CPPI budget, so it trades less than the full-budget simple
    rules: its edge should be hurt least as costs rise. It is a
    fixture for the measurement code, not a trained policy.
    """
    fns = {
        name: multi_asset_budget_weight_fn(alloc)
        for name, alloc in
        deterministic_multi_asset_allocators(
            cov=np.eye(3) * 0.0001).items()
    }
    fns["classic_m4_mix"] = classic_fixed_mix_weight_fn(
        (1 / 3, 1 / 3, 1 / 3))

    def learned(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        base = fns["equal_weight"](
            i, V, tau_frac, cushion, vols_i, trail_i, floor_t)
        w = base.clone()
        w[:, :-1] = base[:, :-1] * learned_fraction
        w[:, -1] = 1.0 - w[:, :-1].sum(dim=1)
        return w

    fns["jointly_learned"] = learned
    return fns


def test_grid_contains_published_point_and_endpoints():
    assert COST_GRID_BPS[0] == 0
    assert 20 in COST_GRID_BPS
    assert COST_GRID_BPS[-1] == 200
    assert list(COST_GRID_BPS) == sorted(set(COST_GRID_BPS))


def test_zero_and_high_cost_endpoints_are_sane():
    frontier = evaluate_cost_frontier(
        _paths(), _weight_fns(), grid_bps=(0, 20, 200), n_boot=200)
    rows = {r["cost_bps"]: r for r in frontier["rows"]}
    # Zero cost: no rebalance fees anywhere, wealths finite.
    for arm in rows[0.0]["arms"].values():
        assert arm["mean_rebalance_fees"] == 0.0
        assert np.isfinite(arm["mean_terminal_wealth"])
    # High cost: every arm pays fees and ends below its zero-cost
    # wealth on the identical paths.
    for name, arm in rows[200.0]["arms"].items():
        assert arm["mean_rebalance_fees"] > 0.0
        assert arm["mean_terminal_wealth"] < \
            rows[0.0]["arms"][name]["mean_terminal_wealth"]
    # The lower-turnover stand-in loses less to fees than the
    # full-budget best simple rule at the high-cost endpoint.
    high = rows[200.0]
    assert high["arms"]["jointly_learned"]["mean_rebalance_fees"] < \
        high["arms"][high["best_simple"]]["mean_rebalance_fees"]


def test_paths_are_paired_and_best_simple_is_measured():
    P = _paths()
    seen = []
    fns = _weight_fns()
    base = fns["jointly_learned"]

    def recording(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        seen.append(int(V.shape[0]))
        return base(i, V, tau_frac, cushion, vols_i, trail_i, floor_t)

    fns["jointly_learned"] = recording
    frontier = evaluate_cost_frontier(
        P, fns, grid_bps=(0, 20), n_boot=100)
    # Every arm saw every path at every cost.
    assert seen == [P.shape[0]] * (P.shape[1] - 1) * 2
    for row in frontier["rows"]:
        assert row["n_paths"] == P.shape[0]
        means = {n: row["arms"][n]["mean_terminal_wealth"]
                 for n in frontier["simple_rules"]}
        assert row["best_simple"] == max(means, key=means.get)
        assert row["edge"] == pytest.approx(
            row["learned_mean_terminal_wealth"]
            - row["best_simple_mean_terminal_wealth"])
        lo, hi = row["edge_ci95"]
        assert lo <= row["edge"] <= hi
        assert 0.0 <= row["learned_win_share"] <= 1.0


def test_paired_interval_uses_per_path_differences():
    diffs = np.full(50, 0.25)
    lo, hi = paired_bootstrap_ci(diffs, n_boot=100, seed=1)
    assert lo == hi == 0.25
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.1, 1.0, size=400)
    lo, hi = paired_bootstrap_ci(diffs, n_boot=500, seed=1)
    assert lo < diffs.mean() < hi
    # Shared indices are honoured and validated.
    idx = np.zeros((10, 400), dtype=int)
    lo, hi = paired_bootstrap_ci(diffs, indices=idx)
    assert lo == hi == pytest.approx(diffs[0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci(diffs, indices=np.zeros((10, 3), dtype=int))
    with pytest.raises(ValueError):
        paired_bootstrap_ci([])


def test_crossings_reported_as_measured_not_assumed_monotone():
    rows = [
        {"cost_bps": 0, "edge": -0.10},
        {"cost_bps": 10, "edge": 0.10},
        {"cost_bps": 20, "edge": -0.05},
        {"cost_bps": 30, "edge": 0.0},
        {"cost_bps": 40, "edge": 0.20},
    ]
    crossings = find_crossings(rows)
    assert [c["direction"] for c in crossings] == ["up", "down", "up"]
    assert crossings[0]["kind"] == "interpolated"
    assert crossings[0]["cost_bps"] == pytest.approx(5.0)
    assert crossings[0]["bracket_bps"] == [0.0, 10.0]
    assert crossings[1]["cost_bps"] == pytest.approx(10 + 10 * 2 / 3)
    assert crossings[2]["kind"] == "grid_point"
    assert crossings[2]["cost_bps"] == 30.0
    # No sign change, no crossing invented.
    assert find_crossings(
        [{"cost_bps": 0, "edge": 0.1},
         {"cost_bps": 20, "edge": 0.2}]) == []


def test_anchor_accepts_published_and_refuses_anything_else():
    good = {"anchor_20bps": {
        "cost_bps": 20.0,
        "learned_mean_terminal_wealth": ANCHOR_LEARNED_MEAN + 0.004,
        "best_simple": "equal_weight",
        "best_simple_mean_terminal_wealth":
            ANCHOR_BEST_SIMPLE_MEAN - 0.004,
        "edge": 0.03,
        "edge_ci95": [-0.01, 0.07],
    }}
    assert check_anchor(good)["best_simple"] == "equal_weight"
    bad = {"anchor_20bps": dict(
        good["anchor_20bps"],
        learned_mean_terminal_wealth=ANCHOR_LEARNED_MEAN + 0.02)}
    with pytest.raises(RuntimeError, match="anchor"):
        check_anchor(bad)
    with pytest.raises(ValueError, match="20 bps"):
        check_anchor({"anchor_20bps": None})


def test_frontier_rejects_bad_grid_paths_and_arms():
    with pytest.raises(ValueError):
        evaluate_cost_frontier(_paths(), _weight_fns(),
                               grid_bps=(20, 0))
    with pytest.raises(ValueError):
        evaluate_cost_frontier(_paths(), _weight_fns(),
                               grid_bps=(-5, 20))
    bad = _paths()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        evaluate_cost_frontier(bad, _weight_fns(), grid_bps=(0, 20))
    fns = _weight_fns()
    del fns["jointly_learned"]
    with pytest.raises(ValueError):
        evaluate_cost_frontier(_paths(), fns, grid_bps=(0, 20))
