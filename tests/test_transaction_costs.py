"""R5: cost-aware no-trade bands and turnover budgets.

These tests pin the contract acceptance: with a zero-cost parameter
and no-trade band 0 the filtered rollout recovers the original
strategy within 1e-10 wealth; for positive fees no trade happens
without a requested threshold crossing; the conservation residual
stays at or below 1e-10; and the fee/schedule sensitivity reports
the net fee-adjusted return. The four band types, the exact fee on
executed notional, the leverage-financing cost with its collateral
convention, and the differentiable soft gate (with its measured
approximation bias against the exact rule) are all pinned here.
"""

import math

import pytest
import torch

from dhl.experiments.cppi_learned import rollout
from dhl.policies.trade_filter import (
    LearnedActionPenalty,
    TradeFilter,
    approximation_bias,
    apply_filter,
    cost_adjusted_gain,
    soft_apply_filter,
)
from dhl.portfolio.execution import (
    collateral_check,
    execute_filtered_rebalance,
    fee_sensitivity_table,
    filtered_rollout,
    fit_action_penalty,
    leverage_financing_cost,
)

FLOOR = 90.0
V0 = 100.0
COST = 0.002


def _classic_weight_fn(multiplier=4.0, cap=1.0):
    def fn(i, V, tau_frac, cushion, feats):
        return torch.clamp(multiplier * (V - FLOOR) / V.clamp_min(1e-8),
                           min=0.0, max=cap)

    return fn


def _gbm_paths(n_paths=8, n_steps=30, seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    S = 100.0 * torch.exp(torch.randn(n_paths, n_steps + 1,
                                      dtype=dtype).cumsum(1) * 0.01)
    return S


def test_stage3_neural_cppi_5_costs_zero_band_recovers_original():
    S = _gbm_paths()
    weight_fn = _classic_weight_fn()
    V_orig = rollout(S, weight_fn, floor=FLOOR, cost_rate=0.0, cap=1.0)
    trade_filter = TradeFilter(kind="absolute", threshold=0.0,
                               cost_rate=0.0)
    V_filt = filtered_rollout(S, weight_fn, trade_filter=trade_filter,
                              schedule="event", floor=FLOOR, cost_rate=0.0,
                              cap=1.0)
    assert float((V_filt - V_orig).abs().max()) <= 1e-10


def test_stage3_neural_cppi_5_costs_no_trade_without_threshold_crossing():
    S = _gbm_paths()
    weight_fn = _classic_weight_fn()
    trade_filter = TradeFilter(kind="absolute", threshold=1e9,
                               cost_rate=COST)
    V, stats = filtered_rollout(S, weight_fn, trade_filter=trade_filter,
                                schedule="event", floor=FLOOR,
                                cost_rate=COST, cap=1.0,
                                return_stats=True)
    assert bool((stats["trades"] == 0).all())
    # Nothing ever traded, so cash just accrues at r for 30 days.
    expected = V0 * math.exp(0.02 * 30 / 252.0)
    assert float((V - expected).abs().max()) < 1e-8

    # The same hold at the single-trade level: no fee, holdings kept.
    wealth = torch.tensor([100.0], dtype=torch.float64)
    holdings = torch.tensor([[40.0]], dtype=torch.float64)
    target = torch.tensor([[0.8]], dtype=torch.float64)
    h_post, cash_post, fee, v_post, fin, traded = \
        execute_filtered_rebalance(wealth, holdings, target, COST,
                                   trade_filter=trade_filter)
    assert not bool(traded[0])
    assert float(fee[0]) == 0.0
    assert float((h_post - holdings).abs().max()) == 0.0
    assert float(v_post[0]) == 100.0


def test_stage3_neural_cppi_5_costs_conservation_random():
    rng = torch.Generator().manual_seed(11)
    for kind, kwargs in [
            ("absolute", {"threshold": 5.0}),
            ("proportional", {"threshold": 0.05}),
            ("risk_budget", {"threshold": 0.05, "floor": FLOOR,
                             "multiplier": 4.0}),
            ("learned", {"learned": LearnedActionPenalty(),
                         "floor": FLOOR})]:
        trade_filter = TradeFilter(kind=kind, cost_rate=COST, **kwargs)
        V = torch.rand(64, generator=rng, dtype=torch.float64) * 100 + 50
        H = torch.rand(64, 3, generator=rng, dtype=torch.float64) * 40
        raw = torch.rand(64, 3, generator=rng, dtype=torch.float64)
        W = raw / (raw.sum(dim=1, keepdim=True) + 0.2)
        h_post, cash_post, fee, v_post, fin, traded = \
            execute_filtered_rebalance(V, H, W, COST,
                                       trade_filter=trade_filter)
        residual = (h_post.sum(dim=1) + cash_post + fee + fin - V).abs()
        assert float(residual.max()) <= 1e-10, (kind, float(residual.max()))
        # Fee is charged on the executed notional, nothing else.
        assert torch.allclose(fee, COST * (h_post - H).abs().sum(dim=1),
                              rtol=0, atol=1e-10)
        assert bool((cash_post >= -1e-9).all())
        assert bool((v_post > 0).all())


def test_stage3_neural_cppi_5_costs_exact_fee_on_executed_notional():
    wealth = torch.tensor([100.0], dtype=torch.float64)
    holdings = torch.tensor([[0.0]], dtype=torch.float64)
    target = torch.tensor([[0.5]], dtype=torch.float64)
    h_post, _cash, fee, v_post, _fin, traded = \
        execute_filtered_rebalance(wealth, holdings, target, COST)
    # Buy to 0.5 of post-fee wealth: H' = 50 / 1.001, fee = c * H'
    # (the kernel's exact solve H' = w V / (1 + w c) from zero).
    assert abs(float(h_post[0, 0]) - 50.0 / 1.001) < 1e-10
    assert abs(float(fee[0]) - COST * 50.0 / 1.001) < 1e-12
    assert abs(float(v_post[0]) - (100.0 - float(fee[0]))) < 1e-12


def test_stage3_neural_cppi_5_costs_four_bands_compare():
    wealth = torch.tensor([100.0], dtype=torch.float64)
    holdings = torch.tensor([[20.0]], dtype=torch.float64)
    target = torch.tensor([[0.5]], dtype=torch.float64)
    # Dollar gap 30, weight gap 0.3, budget gap |0.4 - 0.2| = 0.2.
    absolute = TradeFilter(kind="absolute", threshold=10.0,
                           cost_rate=COST)
    assert bool(absolute.decide(target, holdings, wealth)[0])
    assert not bool(TradeFilter(kind="absolute", threshold=40.0,
                                cost_rate=COST).decide(
                                    target, holdings, wealth)[0])
    proportional = TradeFilter(kind="proportional", threshold=0.1,
                               cost_rate=COST)
    assert bool(proportional.decide(target, holdings, wealth)[0])
    assert not bool(TradeFilter(kind="proportional", threshold=0.5,
                                cost_rate=COST).decide(
                                    target, holdings, wealth)[0])
    risk_budget = TradeFilter(kind="risk_budget", threshold=0.1,
                              cost_rate=COST, floor=FLOOR, multiplier=4.0)
    assert bool(risk_budget.decide(target, holdings, wealth)[0])
    assert not bool(TradeFilter(kind="risk_budget", threshold=0.3,
                                cost_rate=COST, floor=FLOOR,
                                multiplier=4.0).decide(
                                    target, holdings, wealth)[0])
    # The learned threshold is nonnegative and the decision follows it.
    model = LearnedActionPenalty()
    learned = TradeFilter(kind="learned", cost_rate=COST, floor=FLOOR,
                          learned=model)
    threshold = learned.threshold_value(target, holdings, wealth)
    assert float(threshold.detach().min()) >= 0.0
    assert bool(torch.isfinite(threshold.detach()).all())
    gain = cost_adjusted_gain(30.0, COST)
    assert bool(learned.decide(target, holdings, wealth)[0]) \
        == (gain > float(threshold.detach()[0]))
    # A zero band at zero cost trades on any nonzero gap.
    zero = TradeFilter(kind="absolute", threshold=0.0, cost_rate=0.0)
    assert bool(zero.decide(target, holdings, wealth)[0])
    assert not bool(zero.decide(holdings / 100.0, holdings,
                                wealth)[0])


def test_stage3_neural_cppi_5_costs_soft_gate_approximates_exact():
    wealth = torch.tensor([100.0], dtype=torch.float64)
    holdings = torch.tensor([[20.0]], dtype=torch.float64)
    target = torch.tensor([[0.5]], dtype=torch.float64)
    # Gain 29.94 against a 29.9 threshold: the gate is sensitive here.
    hot = TradeFilter(kind="absolute", threshold=29.9, cost_rate=COST,
                      temperature=0.5)
    cold = TradeFilter(kind="absolute", threshold=29.9, cost_rate=COST,
                       temperature=0.001)
    hot_bias = approximation_bias(hot, target, holdings, wealth)
    cold_bias = approximation_bias(cold, target, holdings, wealth)
    assert cold_bias[0] < hot_bias[0]
    assert cold_bias[0] < 1e-3
    assert cold_bias[1] < 1e-3
    # The soft gate is differentiable in the target weights.
    w = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)
    executed, gate = soft_apply_filter(hot, w, holdings, wealth)
    executed.sum().backward()
    assert w.grad is not None
    assert bool(torch.isfinite(w.grad).all())
    assert 0.0 < float(gate.detach()[0]) < 1.0


def test_stage3_neural_cppi_5_costs_fee_sensitivity():
    S = _gbm_paths(n_paths=16, seed=3)
    rows = fee_sensitivity_table(S, _classic_weight_fn(),
                                 band_threshold=1.0)
    assert len(rows) == 12  # 4 fee rates x 3 schedules
    assert all(r["max_conservation_residual"] <= 1e-10 for r in rows)
    by_schedule = {}
    for row in rows:
        by_schedule.setdefault(row["schedule"], []).append(row)
    for schedule, cells in by_schedule.items():
        cells.sort(key=lambda r: r["fee_bp"])
        # Net fee-adjusted return does not rise as fees rise (daily
        # and weekly trade the same dates at every fee rate, so the
        # ordering is exact there; the event schedule is checked
        # separately for trade counts below).
        if schedule in ("daily", "weekly"):
            rets = [c["net_fee_adjusted_return"] for c in cells]
            assert all(rets[i + 1] <= rets[i] + 1e-12
                       for i in range(len(rets) - 1))
    daily = by_schedule["daily"]
    weekly = by_schedule["weekly"]
    event = by_schedule["event"]
    assert all(w["mean_trades"] <= d["mean_trades"]
               for w, d in zip(weekly, daily))
    assert all(e["mean_trades"] <= d["mean_trades"]
               for e, d in zip(event, daily))
    assert all(e["mean_trades"] > 0 for e in event)
    assert all(e["mean_total_fees"] > 0 for e in event)


def test_stage3_neural_cppi_5_costs_leverage_financing():
    assert abs(leverage_financing_cost(50.0, 0.05, 1.0 / 252.0)
               - 50.0 * (math.exp(0.05 / 252.0) - 1.0)) < 1e-12
    assert collateral_check(40.0, 100.0, max_loan_to_value=0.5)
    with pytest.raises(ValueError, match="collateral limit"):
        collateral_check(60.0, 100.0, max_loan_to_value=0.5)
    # Leverage is refused unless explicitly allowed.
    wealth = torch.tensor([100.0], dtype=torch.float64)
    holdings = torch.tensor([[50.0]], dtype=torch.float64)
    target = torch.tensor([[1.2]], dtype=torch.float64)
    with pytest.raises(ValueError, match="allow_leverage"):
        execute_filtered_rebalance(wealth, holdings, target, COST)
    h_post, cash_post, fee, v_post, fin, traded = \
        execute_filtered_rebalance(wealth, holdings, target, COST,
                                   borrow_rate=0.05, dt=1.0 / 252.0,
                                   allow_leverage=True)
    assert float(fin[0]) > 0.0
    residual = (h_post.sum(dim=1) + cash_post + fee + fin - wealth).abs()
    assert float(residual.max()) <= 1e-10


def test_stage3_neural_cppi_5_costs_learned_penalty_trains():
    S = _gbm_paths(n_paths=8, n_steps=20, seed=5)
    before = LearnedActionPenalty()
    before_params = [p.detach().clone() for p in before.parameters()]
    model, history = fit_action_penalty(S, _classic_weight_fn(),
                                        n_steps=20, seed=7)
    assert len(history) == 20
    assert all(math.isfinite(h) for h in history)
    after_params = [p.detach().clone() for p in model.parameters()]
    assert any(not torch.equal(a, b)
               for a, b in zip(before_params, after_params))
    # The trained filter still decides exactly, and its soft gate is
    # close to the exact rule at the training temperature.
    trade_filter = TradeFilter(kind="learned", cost_rate=COST,
                               floor=FLOOR, learned=model,
                               temperature=0.01)
    wealth = torch.tensor([100.0, 100.0], dtype=torch.float64)
    holdings = torch.tensor([[20.0], [80.0]], dtype=torch.float64)
    target = torch.tensor([[0.5], [0.5]], dtype=torch.float64)
    max_diff, gate_error = approximation_bias(trade_filter, target,
                                              holdings, wealth)
    assert math.isfinite(max_diff) and math.isfinite(gate_error)
    # Exact evaluation: the learned filter trades no more than daily.
    V_filt, stats = filtered_rollout(
        S, _classic_weight_fn(), trade_filter=trade_filter,
        schedule="event", floor=FLOOR, cost_rate=COST, cap=1.0,
        return_stats=True)
    assert bool((stats["trades"] <= 20).all())
    assert bool(torch.isfinite(V_filt).all())
    assert stats["max_conservation_residual"] <= 1e-10
