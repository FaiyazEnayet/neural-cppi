"""Stage 3 R2: correctly signed pathwise downside learning objectives.

The loss family in ``src/dhl/training/objectives.py`` must express
risk in path space with every penalty entering with a positive sign
in a minimization loss. These tests pin that:

- a negative penalty weight is refused outright (the Phase 2 sign
  flaw cannot be reintroduced by configuration);
- more terminal or anytime shortfall raises the loss, by exactly the
  weighted component;
- zero weights reproduce the impA terminal-only loss exactly;
- components are introduced one at a time, each step adding exactly
  its weighted component to the total;
- gradients match finite differences, including the CVaR tail term
  and the executed-costs term;
- CVaR responds only to the tail, and the soft-min diagnostic
  overstates the exact shortfall (a positive smoothed shortfall
  does not prove a breach);
- the lexicographic ranking does not rank candidates solely by mean
  wealth, and the growth-risk frontier drops dominated cells;
- the downside-protected log utility handles nonpositive wealth
  finitely and flags exactly the paths that used the extension;
- the benchmark runner trains on real SPY paths under the warm
  protocol and reports its verdict honestly.
"""

import math

import numpy as np
import pytest
import torch

from dhl.benchmarks.objectives import (
    factorial_cells,
    run_objectives_benchmark,
)
from dhl.experiments.cppi_learned import FLOOR, FLOOR_PENALTY
from dhl.markets.real import load_spy_daily, log_returns
from dhl.training.objectives import (
    ObjectiveConfig,
    ablation_configs,
    cvar_pathwise_shortfall,
    lexicographic_rank,
    pareto_frontier,
    pathwise_loss,
    protected_log_utility,
    softmin_path_min,
    wealth_only_rank,
)


def _paths(dip):
    """Two paths with the same terminal wealth; one dips below the floor."""
    vt = torch.tensor([100.0, 100.0], dtype=torch.float64)
    path = torch.tensor(
        [[100.0, 100.0 - dip, 100.0], [100.0, 100.0, 100.0]],
        dtype=torch.float64,
    )
    return vt, path


def test_stage3_neural_cppi_2_negative_penalty_weight_refused():
    with pytest.raises(ValueError, match="nonnegative"):
        ObjectiveConfig(lambda_anytime=-1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        ObjectiveConfig(lambda_drawdown=-5.0)
    with pytest.raises(ValueError, match="nonnegative"):
        ObjectiveConfig(lambda_costs=-0.5)
    with pytest.raises(ValueError, match="nonnegative"):
        ObjectiveConfig(lambda_terminal=-30.0)


def test_stage3_neural_cppi_2_cvar_alpha_must_be_in_open_unit_interval():
    with pytest.raises(ValueError, match="cvar_alpha"):
        ObjectiveConfig(cvar_alpha=1.0)
    with pytest.raises(ValueError, match="cvar_alpha"):
        ObjectiveConfig(cvar_alpha=0.0)


def test_stage3_neural_cppi_2_terminal_shortfall_raises_loss():
    vt = torch.tensor([95.0, 103.0], dtype=torch.float64)
    cfg = ObjectiveConfig(lambda_terminal=30.0, lambda_anytime=0.0,
                          floor=100.0)
    total, comp = pathwise_loss(vt, config=cfg)
    assert comp["terminal_shortfall"] == 2.5  # mean(relu(100 - [95, 103]))
    expected = -vt.mean() + 30.0 * 2.5
    assert torch.isclose(total, expected)
    # A deeper terminal breach raises the loss by exactly the weight.
    vt2 = torch.tensor([90.0, 103.0], dtype=torch.float64)
    total2, comp2 = pathwise_loss(vt2, config=cfg)
    # Mean wealth falls by (95 - 90) / 2 = 2.5, so -mean rises by 2.5;
    # the shortfall rises from 2.5 to 5.0, weighted by 30.
    assert torch.isclose(
        total2 - total,
        torch.tensor(
            2.5 + 30.0 * (float(comp2["terminal_shortfall"]) - 2.5),
            dtype=torch.float64,
        ),
        atol=1e-9,
    )


def test_stage3_neural_cppi_2_anytime_shortfall_raises_loss():
    vt, path_flat = _paths(0.0)
    _, path_dip = _paths(5.0)  # dips to 95, below the 100 * 0.9 floor zone
    cfg = ObjectiveConfig(
        lambda_terminal=0.0, lambda_anytime=15.0, floor=96.0,
    )
    total_flat, comp_flat = pathwise_loss(vt, path_flat, config=cfg)
    total_dip, comp_dip = pathwise_loss(vt, path_dip, config=cfg)
    assert comp_flat["anytime_shortfall"] == 0.0
    assert comp_dip["anytime_shortfall"] > 0.0
    assert total_dip > total_flat
    assert torch.isclose(
        total_dip - total_flat,
        15.0 * comp_dip["anytime_shortfall"],
        atol=1e-9,
    )


def test_stage3_neural_cppi_2_zero_weights_reproduce_impa_loss():
    vt, path = _paths(40.0)  # deep dip; must be ignored at zero weights
    crash_w = torch.tensor([3.0, 1.0], dtype=torch.float64)
    cfg = ObjectiveConfig(
        lambda_terminal=FLOOR_PENALTY, lambda_anytime=0.0,
        lambda_drawdown=0.0, lambda_costs=0.0,
    )
    total, comp = pathwise_loss(
        vt, path, config=cfg, crash_weights=crash_w,
    )
    terminal_sf = (crash_w * torch.relu(FLOOR - vt)).mean()
    expected = -vt.mean() + FLOOR_PENALTY * terminal_sf
    assert torch.isclose(total, expected, atol=1e-9)
    assert comp["anytime_shortfall"] > 0.0  # measured, just not weighted
    assert comp["drawdown_risk"] > 0.0  # measured, just not weighted


def test_stage3_neural_cppi_2_components_introduced_one_at_a_time():
    vt = torch.tensor([95.0, 103.0], dtype=torch.float64)
    path = torch.tensor([[100.0, 92.0, 95.0], [100.0, 101.0, 103.0]],
                        dtype=torch.float64)
    fees = torch.tensor([2.0, 4.0], dtype=torch.float64)
    steps = ablation_configs(floor=100.0)
    assert [name for name, _ in steps] == [
        "terminal_only", "+anytime", "+drawdown", "full",
    ]
    totals = []
    comps = []
    for _, cfg in steps:
        total, comp = pathwise_loss(
            vt, path, config=cfg, cum_fees=fees,
        )
        totals.append(float(total))
        comps.append({k: float(v) for k, v in comp.items()})
    # Each step adds exactly its newly introduced weighted component.
    assert abs(
        (totals[1] - totals[0])
        - 30.0 * comps[1]["anytime_shortfall"]
    ) < 1e-9
    assert abs(
        (totals[2] - totals[1])
        - 30.0 * comps[2]["drawdown_risk"]
    ) < 1e-9
    assert abs(
        (totals[3] - totals[2]) - 1.0 * comps[3]["executed_costs"]
    ) < 1e-9
    # And the full total equals the sum of all five weighted terms.
    assert abs(
        totals[3] - (
            comps[3]["neg_expected_terminal_wealth"]
            + 30.0 * comps[3]["terminal_shortfall"]
            + 30.0 * comps[3]["anytime_shortfall"]
            + 30.0 * comps[3]["drawdown_risk"]
            + 1.0 * comps[3]["executed_costs"]
        )
    ) < 1e-9


def test_stage3_neural_cppi_2_finite_difference_matches_autograd():
    vt = torch.tensor([95.0, 103.0], dtype=torch.float64,
                      requires_grad=True)
    path = torch.tensor([[100.0, 92.0, 95.0], [100.0, 101.0, 103.0]],
                        dtype=torch.float64, requires_grad=True)
    fees = torch.tensor([2.0, 4.0], dtype=torch.float64)
    cfg = ObjectiveConfig(
        lambda_terminal=30.0, lambda_anytime=15.0,
        lambda_drawdown=10.0, lambda_costs=2.0,
        cvar_alpha=0.5, floor=100.0,
    )
    total, _ = pathwise_loss(vt, path, config=cfg, cum_fees=fees)
    total.backward()

    eps = 1e-6

    def total_at(vt_v, path_v):
        t, _ = pathwise_loss(
            torch.tensor(vt_v, dtype=torch.float64),
            torch.tensor(path_v, dtype=torch.float64),
            config=cfg, cum_fees=fees,
        )
        return float(t)

    fd_vt0 = (total_at([95.0 + eps, 103.0], path.detach().tolist())
              - total_at([95.0 - eps, 103.0], path.detach().tolist())
              ) / (2 * eps)
    assert abs(fd_vt0 - float(vt.grad[0])) < 1e-6
    fd_path = (total_at(vt.detach().tolist(),
                        [[100.0, 92.0 + eps, 95.0], [100.0, 101.0, 103.0]])
               - total_at(vt.detach().tolist(),
                          [[100.0, 92.0 - eps, 95.0], [100.0, 101.0, 103.0]])
               ) / (2 * eps)
    assert abs(fd_path - float(path.grad[0, 1])) < 1e-6


def test_stage3_neural_cppi_2_cvar_responds_only_to_the_tail():
    # Shortfalls [8, 0, 0, 0]; alpha 0.75 -> worst 1 path counts.
    path = torch.tensor([
        [100.0, 92.0, 100.0],
        [100.0, 100.0, 100.0],
        [100.0, 100.0, 100.0],
        [100.0, 100.0, 100.0],
    ], dtype=torch.float64)
    base = float(cvar_pathwise_shortfall(path, floor=100.0, alpha=0.75))
    assert base == 8.0
    # Raising a non-tail shortfall (0 -> 3) leaves CVaR unchanged.
    path2 = path.clone()
    path2[1, 1] = 97.0
    assert float(cvar_pathwise_shortfall(
        path2, floor=100.0, alpha=0.75)) == 8.0
    # Raising the tail shortfall (8 -> 10) moves CVaR one-for-one.
    path3 = path.clone()
    path3[0, 1] = 90.0
    assert float(cvar_pathwise_shortfall(
        path3, floor=100.0, alpha=0.75)) == 10.0


def test_stage3_neural_cppi_2_softmin_recovers_exact_min():
    path = torch.tensor([[100.0, 92.0, 95.0], [100.0, 101.0, 103.0]],
                        dtype=torch.float64)
    exact = path.min(dim=1).values
    for temperature in (1.0, 0.5, 0.1, 0.01):
        soft = softmin_path_min(path, temperature)
        # The surrogate always sits at or below the exact minimum.
        assert bool((soft <= exact).all())
    # At temperatures where the gap is representable, it is strict.
    for temperature in (1.0, 0.5):
        assert bool((softmin_path_min(path, temperature) < exact).all())
    # And the gap closes as the temperature goes to zero.
    gap_big = float((exact - softmin_path_min(path, 1.0)).max())
    gap_small = float((exact - softmin_path_min(path, 0.01)).max())
    assert gap_small < gap_big
    assert gap_small < 0.05


def test_stage3_neural_cppi_2_softmin_is_surrogate_not_guarantee():
    # The smoothed minimum sits below the exact minimum, so the
    # shortfall computed from it OVERSTATES the exact shortfall: a
    # positive smoothed shortfall does not by itself prove a breach.
    # The exact value must stay visible alongside the surrogate, so
    # the gap can be read off and breach claims use the exact value.
    vt, path = _paths(5.0)
    cfg_exact = ObjectiveConfig(
        lambda_terminal=0.0, lambda_anytime=15.0, floor=96.0,
    )
    cfg_soft = ObjectiveConfig(
        lambda_terminal=0.0, lambda_anytime=15.0, floor=96.0,
        softmin_temperature=1.0,
    )
    _, comp_exact = pathwise_loss(vt, path, config=cfg_exact)
    _, comp_soft = pathwise_loss(vt, path, config=cfg_soft)
    assert comp_soft["anytime_shortfall"] > comp_exact["anytime_shortfall"]
    assert comp_soft["anytime_shortfall_exact"] == \
        comp_exact["anytime_shortfall_exact"]


def test_stage3_neural_cppi_2_lexicographic_ranking_not_wealth_only():
    candidates = [
        {"mean_terminal": 105.0, "p_breach_anytime": 0.10,
         "mean_anytime_shortfall": 2.0},   # richest, but breachy
        {"mean_terminal": 101.0, "p_breach_anytime": 0.02,
         "mean_anytime_shortfall": 0.5},   # safer
        {"mean_terminal": 102.0, "p_breach_anytime": 0.02,
         "mean_anytime_shortfall": 0.5},   # same safety, richer
    ]
    assert wealth_only_rank(candidates) == [0, 2, 1]
    assert lexicographic_rank(candidates) == [2, 1, 0]


def test_stage3_neural_cppi_2_lexicographic_ranking_ties_broken_by_wealth():
    candidates = [
        {"mean_terminal": 100.0, "p_breach_anytime": 0.05,
         "mean_anytime_shortfall": 1.0},
        {"mean_terminal": 104.0, "p_breach_anytime": 0.05,
         "mean_anytime_shortfall": 1.0},
    ]
    assert lexicographic_rank(candidates) == [1, 0]


def test_stage3_neural_cppi_2_pareto_frontier_drops_dominated():
    cells = [
        {"mean_terminal": 105.0, "mean_anytime_shortfall": 2.0},
        {"mean_terminal": 101.0, "mean_anytime_shortfall": 0.5},
        {"mean_terminal": 102.0, "mean_anytime_shortfall": 0.5},
        {"mean_terminal": 100.0, "mean_anytime_shortfall": 0.1},
    ]
    frontier = pareto_frontier(cells)
    assert len(frontier) == 3
    assert {"mean_terminal": 101.0, "mean_anytime_shortfall": 0.5} \
        not in frontier  # dominated by (102, 0.5)
    assert {"mean_terminal": 105.0, "mean_anytime_shortfall": 2.0} \
        in frontier
    assert {"mean_terminal": 100.0, "mean_anytime_shortfall": 0.1} \
        in frontier


def test_stage3_neural_cppi_2_protected_log_utility_nonpositive():
    wealth = torch.tensor(
        [100.0, 0.0, -5.0, 1e-9], dtype=torch.float64
    )
    utility, below = protected_log_utility(wealth, eps=1e-8)
    assert bool(torch.isfinite(utility).all())
    assert below.tolist() == [False, True, True, True]
    assert float(utility[0]) == math.log(100.0)
    # Continuous at eps: the extension meets log exactly at the join.
    at_eps, _ = protected_log_utility(
        torch.tensor([1e-8], dtype=torch.float64), eps=1e-8
    )
    assert abs(float(at_eps[0]) - math.log(1e-8)) < 1e-12
    # The loss stays finite and flags the extension in components.
    cfg = ObjectiveConfig(
        lambda_terminal=0.0, utility_mode="log_utility",
        active=("neg_expected_terminal_wealth",),
    )
    total, comp = pathwise_loss(wealth, config=cfg)
    assert torch.isfinite(total)
    assert float(comp["log_utility_below_eps"]) == 3.0


def test_stage3_neural_cppi_2_drawdown_risk_penalizes_drawdown():
    # Same terminal wealth; one path dips 20% and recovers, one is flat.
    # Floor 50 keeps the anytime term at zero for both, isolating
    # the drawdown term.
    vt = torch.tensor([100.0, 100.0], dtype=torch.float64)
    path = torch.tensor(
        [[100.0, 80.0, 100.0], [100.0, 100.0, 100.0]],
        dtype=torch.float64,
    )
    cfg_off = ObjectiveConfig(
        lambda_terminal=0.0, lambda_anytime=0.0, lambda_drawdown=0.0,
        floor=50.0,
    )
    cfg_on = ObjectiveConfig(
        lambda_terminal=0.0, lambda_anytime=0.0, lambda_drawdown=10.0,
        drawdown_mode="drawdown", cvar_alpha=0.5, floor=50.0,
    )
    total_off, _ = pathwise_loss(vt, path, config=cfg_off)
    total_on, comp_on = pathwise_loss(vt, path, config=cfg_on)
    assert comp_on["drawdown_risk"] == 0.2  # worst-path drawdown, alpha .5
    assert float(total_on) > float(total_off)
    assert abs(float(total_on) - float(total_off) - 10.0 * 0.2) < 1e-9


def test_stage3_neural_cppi_2_executed_costs_raise_loss():
    vt = torch.tensor([100.0, 100.0], dtype=torch.float64)
    fees_none = torch.tensor([0.0, 0.0], dtype=torch.float64)
    fees_some = torch.tensor([5.0, 5.0], dtype=torch.float64)
    cfg = ObjectiveConfig(
        lambda_terminal=0.0, lambda_anytime=0.0, lambda_costs=2.0,
    )
    _, comp_none = pathwise_loss(vt, config=cfg, cum_fees=fees_none)
    total_some, comp_some = pathwise_loss(vt, config=cfg, cum_fees=fees_some)
    assert comp_none["executed_costs"] == 0.0
    assert comp_some["executed_costs"] == 0.05  # mean 5 / V0 100
    total_none, _ = pathwise_loss(vt, config=cfg, cum_fees=fees_none)
    assert abs(float(total_some) - float(total_none) - 2.0 * 0.05) < 1e-9
    cfg_zero = ObjectiveConfig(
        lambda_terminal=0.0, lambda_anytime=0.0, lambda_costs=0.0,
    )
    total_z, _ = pathwise_loss(vt, config=cfg_zero, cum_fees=fees_some)
    assert abs(float(total_z) - float(total_none)) < 1e-9


def test_stage3_neural_cppi_2_loss_components_reported_and_grads_finite():
    vt = torch.tensor([80.0, 120.0], dtype=torch.float64,
                      requires_grad=True)
    path = torch.tensor([[100.0, 85.0, 80.0], [100.0, 110.0, 120.0]],
                        dtype=torch.float64, requires_grad=True)
    fees = torch.tensor([1.0, 3.0], dtype=torch.float64)
    cfg = ObjectiveConfig(
        lambda_terminal=30.0, lambda_anytime=15.0,
        lambda_drawdown=10.0, lambda_costs=2.0, floor=100.0,
    )
    total, comp = pathwise_loss(vt, path, config=cfg, cum_fees=fees)
    assert {
        "neg_expected_terminal_wealth", "terminal_shortfall",
        "anytime_shortfall", "drawdown_risk", "executed_costs",
    } <= set(comp)
    assert all(torch.isfinite(v) for v in comp.values())
    assert torch.isfinite(total)
    total.backward()
    assert torch.isfinite(vt.grad).all()
    assert torch.isfinite(path.grad).all()


def test_stage3_neural_cppi_2_factorial_cells_enumerate_all_factors():
    cells = factorial_cells()
    assert len(cells) == 8
    keys = {(c["penalty"], c["features"], c["regime"]) for c in cells}
    assert len(keys) == 8
    baseline = next(
        c for c in cells
        if (c["penalty"], c["features"], c["regime"])
        == ("none", "existing", "small")
    )
    assert baseline["config"].lambda_anytime == 0.0
    assert baseline["feature_names"] == ("vol",)
    assert baseline["batch_size"] == 256
    correct = next(
        c for c in cells
        if (c["penalty"], c["features"], c["regime"])
        == ("correct", "causal_rebound", "large")
    )
    assert correct["config"].lambda_anytime == FLOOR_PENALTY
    assert len(correct["feature_names"]) == 4
    assert correct["batch_size"] == 1024


def test_stage3_neural_cppi_2_benchmark_runner_quick_on_real_spy():
    data = load_spy_daily()
    returns = log_returns(data["adjclose"])
    # One cell per penalty on the same feature set, so the verdict
    # compares corrected vs unpenalized on identical footing.
    cells = [c for c in factorial_cells()
             if c["regime"] == "small" and c["features"] == "existing"]
    result = run_objectives_benchmark(
        returns=returns, horizon=30, n_epochs=1, seeds=(7,),
        n_test=100, cells=cells,
    )
    assert result["data_source"] == "spy-block-bootstrap"
    assert result["protocol"] == "warm"
    assert len(result["cells"]) == 2
    assert result["compute"]["n_trainings"] == 2
    assert set(result["controls"]) == {"classic_m2", "classic_m4"}
    assert result["frontier"]
    assert result["verdict"]["kind"] in ("improves", "null")
    assert result["verdict"]["statement"]
    for row in result["cells"]:
        assert row["protocol"] == "warm"
        assert row["history_days"] == 60
        assert row["data_source"] == "spy-block-bootstrap"
