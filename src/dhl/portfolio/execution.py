"""Cost-aware execution: filtered rebalances, financing, sensitivity.

The exact trade accounting is the shared kernel in
``dhl.backtest.execution``: a rebalance moves holdings to the target
weights of post-fee wealth and the fee is charged on the actual
traded notional, never on a requested or approximate amount. This
module wraps that kernel with a no-trade band
(:class:`dhl.policies.trade_filter.TradeFilter`): a step whose
cost-adjusted gain does not cross the band executes no trade at all,
pays no fee, and leaves the existing exposure untouched.

Leverage financing is charged only where permitted. A target whose
risky weights sum above one borrows the excess; the borrowing is
checked against a collateral convention (borrowed dollars may not
exceed ``max_loan_to_value`` times the post-trade risky holdings)
and the financing cost for one period is ``borrowed *
(exp(borrow_rate * dt) - 1)``, the same accrual convention the
single-asset rollout uses for cash. Leverage is off by default:
``allow_leverage=False`` refuses a target summing above one.

The fee and schedule sensitivity in :func:`fee_sensitivity_table`
runs the classic CPPI weight rule at 5/20/50/100 bp with daily,
weekly and event-triggered rebalancing and reports the net
fee-adjusted return, total fees and trade counts for each cell. Fee
rates are conventions unless justified with actual era/broker cost
data.
"""

import math

import torch

from dhl.backtest.execution import rebalance_multi, rebalance_single
from dhl.policies.trade_filter import (
    LearnedActionPenalty,
    TradeFilter,
    apply_filter,
    soft_apply_filter,
)

FEE_RATES_BP = (5.0, 20.0, 50.0, 100.0)
SCHEDULES = ("daily", "weekly", "event")


def leverage_financing_cost(borrowed, borrow_rate, dt):
    """Financing cost for borrowing ``borrowed`` dollars for ``dt`` years.

    ``borrowed * (exp(borrow_rate * dt) - 1)``: the same accrual
    convention the single-asset rollout applies to cash balances.
    """
    return float(borrowed) * (math.exp(float(borrow_rate) * float(dt)) - 1.0)


def collateral_check(borrowed, holdings_value, max_loan_to_value=0.5):
    """Fail-closed collateral convention for leverage.

    Raises ValueError when the borrowed dollars exceed
    ``max_loan_to_value`` times the post-trade risky holdings value.
    """
    limit = float(max_loan_to_value) * float(holdings_value)
    if float(borrowed) > limit:
        raise ValueError(
            f"borrowed {float(borrowed):.6g} exceeds collateral limit "
            f"{limit:.6g} (LTV {max_loan_to_value}) on holdings "
            f"{float(holdings_value):.6g}")
    return True


def execute_filtered_rebalance(wealth, holdings, target_weights,
                               cost_rate, trade_filter=None,
                               borrow_rate=None, dt=None,
                               allow_leverage=False,
                               max_loan_to_value=0.5):
    """One filtered rebalance with exact fees and optional financing.

    ``wealth`` has shape ``(...)``; ``holdings`` and
    ``target_weights`` have shape ``(..., n_assets)``. Returns
    ``(holdings_post, cash_post, fee, wealth_post, financing,
    traded)``. When the filter holds the trade, holdings are returned
    unchanged, the fee is exactly zero and wealth is untouched. When
    it trades, the shared kernel charges the exact fee on the executed
    notional. Conservation holds in both cases:
    ``holdings_post.sum() + cash_post + fee + financing == wealth``
    up to floating-point rounding.

    Leverage (``target_weights`` summing above one) is refused unless
    ``allow_leverage`` is set; then the borrowed excess is checked
    against the collateral convention and one period of financing is
    charged from cash when ``borrow_rate`` and ``dt`` are given.
    """
    w = torch.as_tensor(target_weights, dtype=torch.float64)
    h = torch.as_tensor(holdings, dtype=torch.float64)
    v = torch.as_tensor(wealth, dtype=torch.float64)
    if bool((w < 0).any()):
        raise ValueError("target weights must be nonnegative")
    total_w = w.sum(dim=-1)
    if bool((total_w > 1.0).any()) and not allow_leverage:
        raise ValueError(
            "target weights sum above one (leverage) but "
            "allow_leverage is False")

    if trade_filter is not None:
        executed, traded = apply_filter(trade_filter, w, h, v)
    else:
        executed, traded = w, torch.ones_like(v, dtype=torch.bool)
    if not bool(traded.any()):
        cash = v - h.sum(dim=-1)
        zero = torch.zeros_like(v)
        return h, cash, zero, v, zero, traded

    # Held paths keep their holdings; traded paths go through the
    # kernel at their executed weights. The kernel is applied to all
    # paths at the executed weights, which equal the current weights
    # on held paths, so a held path's kernel trade is exactly zero.
    holdings_post, cash_post, fee, wealth_post = rebalance_multi(
        v, h, executed, float(cost_rate))
    financing = torch.zeros_like(v)
    if bool((total_w > 1.0).any()):
        borrowed = (total_w - 1.0) * wealth_post
        for idx in torch.nonzero(total_w > 1.0).flatten().tolist():
            collateral_check(borrowed[idx], holdings_post[idx].sum(),
                             max_loan_to_value)
        if borrow_rate is not None and dt is not None:
            financing = borrowed * (math.exp(float(borrow_rate)
                                             * float(dt)) - 1.0)
            financing = torch.where(total_w > 1.0, financing,
                                    torch.zeros_like(financing))
            wealth_post = wealth_post - financing
            cash_post = cash_post - financing
    return holdings_post, cash_post, fee, wealth_post, financing, traded


def filtered_rollout(S, weight_fn, trade_filter=None, schedule="event",
                     floor=90.0, r=0.02, dt=1.0 / 252.0,
                     cost_rate=0.002, cap=1.5, borrow_rate=None,
                     return_stats=False, v0=100.0):
    """Single-asset rollout with a no-trade band (R5 execution).

    Mirrors ``dhl.experiments.cppi_learned.rollout`` step for step --
    same ledger state (cash, risky units), same exact kernel, same
    cash accrual (``r`` while nonnegative, ``borrow_rate`` while
    negative), same terminal liquidation charged on the true terminal
    value -- with the filter applied at each rebalancing date:

    - ``daily``: trade to the target every step (no filter applied).
    - ``weekly``: trade to the target every fifth step only.
    - ``event``: trade only when ``trade_filter`` crosses its band
      (a filter is required for this schedule).

    With ``cost_rate == 0`` and a zero band, the event schedule
    recovers the unfiltered rollout exactly: every nonzero gap trades
    and a zero gap would trade zero dollars anyway.

    Returns terminal wealth per path; with ``return_stats=True``
    also a dict with per-path trade counts, cumulative fees and the
    maximum per-step conservation residual
    ``|(cash_post + holding_post + fee) - wealth_pre|``.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}; "
                         f"expected one of {SCHEDULES}")
    if schedule == "event" and trade_filter is None:
        raise ValueError("event schedule needs a trade_filter")
    n, steps_p1 = S.shape
    steps = steps_p1 - 1
    device, dtype = S.device, S.dtype
    r_borrow = r if borrow_rate is None else borrow_rate
    cash = torch.full((n,), v0, device=device, dtype=dtype)
    units = torch.zeros(n, device=device, dtype=dtype)
    trades = torch.zeros(n, device=device, dtype=dtype)
    cum_fees = torch.zeros(n, device=device, dtype=dtype)
    max_residual = 0.0

    for i in range(steps):
        price = S[:, i]
        holding = units * price
        V = cash + holding
        if bool((V <= 0).any()):
            raise ValueError(
                f"filtered_rollout step {i}: nonpositive pre-trade "
                f"wealth (min {float(V.min()):.6g})")
        tau_frac = (steps - i) / steps
        cushion = torch.clamp((V - floor) / V.clamp_min(1e-8), -1.0, 1.0)
        w = torch.as_tensor(weight_fn(i, V, tau_frac, cushion, {}),
                            device=device, dtype=dtype)
        w = torch.clamp(w, min=0.0, max=cap)
        if schedule == "daily":
            do_trade = torch.ones(n, dtype=torch.bool, device=device)
        elif schedule == "weekly":
            do_trade = torch.full((n,), i % 5 == 0, device=device)
        else:
            _, do_trade = apply_filter(trade_filter, w.unsqueeze(-1),
                                       holding.unsqueeze(-1), V)
        post = holding.clone()
        fee = torch.zeros(n, device=device, dtype=dtype)
        if bool(do_trade.any()):
            post_t, fee_t = rebalance_single(V, holding, w, cost_rate)
            post = torch.where(do_trade, post_t, holding)
            fee = torch.where(do_trade, fee_t,
                              torch.zeros_like(fee_t))
        notional = (post - holding).abs()
        cash_post = cash - (post - holding) - fee
        residual = (cash_post + post + fee - V).abs().max()
        max_residual = max(max_residual, float(residual))
        units_post = post / price
        trades = trades + do_trade.to(dtype)
        cum_fees = cum_fees + fee
        rate = torch.where(cash_post >= 0,
                           torch.full_like(cash_post, r),
                           torch.full_like(cash_post, r_borrow))
        cash = cash_post * torch.exp(rate * dt)
        units = units_post

    holding_T = units * S[:, steps]
    wealth_pre_liq = cash + holding_T
    liq_fee = cost_rate * holding_T.abs()
    V = wealth_pre_liq - liq_fee
    cum_fees = cum_fees + liq_fee
    if not return_stats:
        return V
    stats = {
        "trades": trades,
        "cum_fees": cum_fees,
        "max_conservation_residual": max_residual,
        "terminal_wealth": V,
    }
    return V, stats


def fee_sensitivity_table(S, weight_fn, band_threshold=1.0, floor=90.0,
                          r=0.02, dt=1.0 / 252.0, cap=1.5, v0=100.0):
    """Net fee-adjusted return across fee rates and schedules.

    ``S`` is a price tensor of shape ``(n_paths, n_steps + 1)`` and
    ``weight_fn`` the target-weight rule under test. For each fee
    rate in 5/20/50/100 bp and each schedule in daily/weekly/event,
    runs :func:`filtered_rollout` (the event schedule uses an
    absolute-dollar band of ``band_threshold``) and reports the mean
    terminal wealth, the net fee-adjusted return
    ``(mean V_T - V0) / V0``, mean total fees and mean trade count,
    plus the worst conservation residual across cells. Returns a list
    of dicts, one per cell, in fee-then-schedule order.
    """
    rows = []
    worst_residual = 0.0
    for bp in FEE_RATES_BP:
        cost_rate = bp / 10000.0
        for schedule in SCHEDULES:
            trade_filter = None
            if schedule == "event":
                trade_filter = TradeFilter(
                    kind="absolute", threshold=band_threshold,
                    cost_rate=cost_rate)
            V, stats = filtered_rollout(
                S, weight_fn, trade_filter=trade_filter,
                schedule=schedule, floor=floor, r=r, dt=dt,
                cost_rate=cost_rate, cap=cap, return_stats=True, v0=v0)
            worst_residual = max(worst_residual,
                                 stats["max_conservation_residual"])
            rows.append({
                "fee_bp": bp,
                "schedule": schedule,
                "mean_terminal_wealth": float(V.mean()),
                "net_fee_adjusted_return": float(
                    (V.mean() - v0) / v0),
                "mean_total_fees": float(stats["cum_fees"].mean()),
                "mean_trades": float(stats["trades"].mean()),
                "max_conservation_residual": float(
                    stats["max_conservation_residual"]),
            })
    for row in rows:
        row["worst_conservation_residual"] = worst_residual
    return rows


def fit_action_penalty(S, weight_fn, cost_rate=0.002, floor=90.0,
                       r=0.02, dt=1.0 / 252.0, cap=1.5, v0=100.0,
                       n_steps=30, lr=0.05, seed=7):
    """Train a learned action penalty end to end through soft gates.

    The :class:`LearnedActionPenalty` threshold is optimized by
    gradient descent on the mean terminal wealth of a differentiable
    rollout: each step blends target and current weights through the
    soft gate (temperature 0.01) and executes through the exact
    kernel, so fees punish churn in the objective itself. The learned
    threshold is a model of when trading is worth its fee, not a
    hand-set band; evaluation must still go through the exact
    nonsmooth execution (see ``approximation_bias``), and the
    returned history records the objective so the training run is
    auditable. Deterministic given ``seed``. Returns
    ``(model, objective_history)``.
    """
    torch.manual_seed(seed)
    model = LearnedActionPenalty()
    trade_filter = TradeFilter(kind="learned", threshold=0.0,
                               cost_rate=cost_rate, floor=floor,
                               learned=model, temperature=0.01)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n, steps_p1 = S.shape
    steps = steps_p1 - 1
    device, dtype = S.device, S.dtype
    history = []
    for _ in range(n_steps):
        cash = torch.full((n,), v0, device=device, dtype=dtype)
        units = torch.zeros(n, device=device, dtype=dtype)
        for i in range(steps):
            price = S[:, i]
            holding = units * price
            V = cash + holding
            tau_frac = (steps - i) / steps
            cushion = torch.clamp((V - floor) / V.clamp_min(1e-8),
                                  -1.0, 1.0)
            w = torch.as_tensor(
                weight_fn(i, V, tau_frac, cushion, {}),
                device=device, dtype=dtype)
            w = torch.clamp(w, min=0.0, max=cap)
            executed, _gate = soft_apply_filter(
                trade_filter, w.unsqueeze(-1), holding.unsqueeze(-1), V)
            post, fee = rebalance_single(V, holding, executed[:, 0],
                                         cost_rate)
            cash_post = cash - (post - holding) - fee
            units = post / price
            cash = cash_post * torch.exp(
                torch.full_like(cash_post, r) * dt)
        holding_T = units * S[:, steps]
        V = cash + holding_T - cost_rate * holding_T.abs()
        loss = -V.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(-loss))
    return model, history
