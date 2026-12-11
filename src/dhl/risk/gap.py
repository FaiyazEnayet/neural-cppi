"""Gap risk envelope for CPPI: the exact floor is an economic
boundary, not a marketing promise.

For a one-step risky loss fraction ``L``, a stylized pre-cost,
zero-cash-interest CPPI allocation ``w = m (V - F) / V`` loses
approximately ``m (V - F) L``. The cushion is exactly consumed when
``L = 1 / m`` and breached whenever ``L > 1 / m``; at ``m = 4`` a
25%+ one-period crash is therefore the boundary case. Caps,
borrowing, costs and market returns modify the exact thresholds,
and continuous-trading diffusion intuition proves nothing about
protection under gaps.

This module is deliberately small and deterministic. It states the
boundary with known-answer arithmetic, quantifies the breach for
any list of jump sizes, refuses to claim a guaranteed floor
whenever a jump gap or the financing terms violate the CPPI
assumptions, and reconciles post-gap wealth by two independent
arithmetic routes (the loss formula and the cash-plus-risky
ledger) so the accounting identity is checked, not assumed.

Nothing here is a claim about real markets: the fixtures are
hand-built numbers, and the envelope is a bound on the stylized
model, not a forecast of what any traded strategy would do.
"""

import math

__all__ = [
    "cppi_weight",
    "critical_loss_fraction",
    "floor_guarantee",
    "gap_envelope",
    "one_step_gap",
]


def cppi_weight(wealth, floor, multiplier, cap=1.5):
    """Stylized CPPI weight ``w = m (V - F) / V``, clipped to [0, cap].

    At or below the floor the weight is zero: the rule never goes
    short to defend a floor it has already lost.
    """
    wealth = float(wealth)
    floor = float(floor)
    multiplier = float(multiplier)
    cap = float(cap)
    if not math.isfinite(wealth) or wealth <= 0.0:
        raise ValueError(f"wealth must be positive, got {wealth}")
    if not math.isfinite(floor) or floor < 0.0:
        raise ValueError(f"floor must be nonnegative, got {floor}")
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError(
            f"multiplier must be positive, got {multiplier}")
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"cap must be positive, got {cap}")
    cushion = wealth - floor
    if cushion <= 0.0:
        return 0.0
    return min(multiplier * cushion / wealth, cap)


def critical_loss_fraction(multiplier):
    """Loss fraction that exactly consumes the cushion: ``1 / m``.

    A one-step loss larger than this breaches the floor in the
    stylized pre-cost, zero-cash-interest model.
    """
    multiplier = float(multiplier)
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError(
            f"multiplier must be positive, got {multiplier}")
    return 1.0 / multiplier


def _validate_rates(cost_rate, cash_rate, borrow_rate):
    cost_rate = float(cost_rate)
    cash_rate = float(cash_rate)
    if not math.isfinite(cost_rate) or cost_rate < 0.0:
        raise ValueError(
            f"cost_rate must be nonnegative, got {cost_rate}")
    if not math.isfinite(cash_rate):
        raise ValueError(f"cash_rate must be finite, got {cash_rate}")
    if borrow_rate is None:
        borrow_rate = cash_rate
    borrow_rate = float(borrow_rate)
    if not math.isfinite(borrow_rate) or borrow_rate < 0.0:
        raise ValueError(
            f"borrow_rate must be finite and nonnegative, got "
            f"{borrow_rate}")
    return cost_rate, cash_rate, borrow_rate


def one_step_gap(wealth, floor, multiplier, loss_fraction, *,
                 cost_rate=0.0, cash_rate=0.0, borrow_rate=None,
                 cap=1.5):
    """One deterministic CPPI gap shock, with a reconciled ledger.

    Starting from zero risky holdings, the rule buys to its CPPI
    weight, pays ``cost_rate`` on the traded notional, then the
    risky leg loses ``loss_fraction`` of its value in one step.
    Cash earns ``cash_rate`` while nonnegative and ``borrow_rate``
    while negative (borrowing); ``borrow_rate=None`` borrows at the
    cash rate, matching the shared rollout convention. The default
    is the stylized case from the source: pre-cost, zero cash
    interest.

    Returns a dict with the weight, the cash and risky legs before
    and after the gap, post-gap wealth, the fraction of the cushion
    consumed, whether the floor was breached and by how much, and
    ``accounting_residual``: the absolute difference between
    post-gap wealth computed by the loss formula and by the
    cash-plus-risky ledger. The two routes are algebraically
    identical, so the residual is floating-point noise only.
    """
    wealth = float(wealth)
    floor = float(floor)
    multiplier = float(multiplier)
    loss_fraction = float(loss_fraction)
    if not math.isfinite(loss_fraction) or not 0.0 <= loss_fraction < 1.0:
        raise ValueError(
            "loss_fraction must lie in [0, 1), got "
            f"{loss_fraction}")
    cost_rate, cash_rate, borrow_rate = _validate_rates(
        cost_rate, cash_rate, borrow_rate)
    weight = cppi_weight(wealth, floor, multiplier, cap=cap)
    risky = weight * wealth
    cash_pre = wealth - risky
    fee = cost_rate * abs(risky)  # initial trade, from zero holdings
    cash_after_trade = cash_pre - fee
    rate = cash_rate if cash_after_trade >= 0.0 else borrow_rate
    cash_final = cash_after_trade * (1.0 + rate)
    risky_final = risky * (1.0 - loss_fraction)
    # Route A: the ledger (cash plus risky after the gap).
    wealth_ledger = cash_final + risky_final
    # Route B: the loss formula (wealth minus the gap loss, the fee,
    # and the financing on post-trade cash).
    wealth_formula = (wealth - risky * loss_fraction - fee
                      + cash_after_trade * rate)
    cushion = wealth - floor
    loss = wealth - wealth_ledger
    return {
        "wealth_pre": wealth,
        "floor": floor,
        "multiplier": multiplier,
        "weight": weight,
        "loss_fraction": loss_fraction,
        "risky_pre": risky,
        "cash_pre": cash_pre,
        "fee": fee,
        "cash_final": cash_final,
        "risky_final": risky_final,
        "wealth_post": wealth_ledger,
        "loss": loss,
        "cushion": cushion,
        "cushion_consumed": (loss / cushion if cushion > 0.0
                             else math.inf if loss > 0.0 else 0.0),
        "breached": wealth_ledger < floor,
        "breach_amount": max(floor - wealth_ledger, 0.0),
        "accounting_residual": abs(wealth_ledger - wealth_formula),
    }


def gap_envelope(wealth, floor, multiplier, loss_fractions, **kwargs):
    """Post-gap wealth and breach for each jump size in order.

    ``loss_fractions`` must be nonempty; the rows carry the same
    fields as :func:`one_step_gap` for their jump size.
    """
    loss_fractions = [float(L) for L in loss_fractions]
    if not loss_fractions:
        raise ValueError("loss_fractions must be nonempty")
    return [one_step_gap(wealth, floor, multiplier, L, **kwargs)
            for L in loss_fractions]


def floor_guarantee(multiplier, max_loss_fraction, *, cost_rate=0.0,
                    cash_rate=0.0, borrow_rate=None):
    """Whether the stylized model can guarantee the floor.

    The floor is guaranteed only when every assumption the
    guarantee rests on holds: the worst-case one-step loss is at
    most ``1 / m``, trading is costless, and borrowing (if any) is
    at or below the cash rate. Any violation returns
    ``guaranteed=False`` with the violated assumption named; no
    partial or qualified guarantee is ever returned.

    The guarantee, when it holds, is a statement about this
    stylized one-step model only. It is not a promise about any
    traded strategy or any real market.
    """
    multiplier = float(multiplier)
    max_loss_fraction = float(max_loss_fraction)
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError(
            f"multiplier must be positive, got {multiplier}")
    if (not math.isfinite(max_loss_fraction)
            or not 0.0 <= max_loss_fraction < 1.0):
        raise ValueError(
            "max_loss_fraction must lie in [0, 1), got "
            f"{max_loss_fraction}")
    cost_rate, cash_rate, borrow_rate = _validate_rates(
        cost_rate, cash_rate, borrow_rate)
    violated = []
    critical = critical_loss_fraction(multiplier)
    if max_loss_fraction > critical:
        violated.append(
            f"worst-case gap {max_loss_fraction} exceeds 1 / m = "
            f"{critical:.4f}: the cushion is consumed and the floor "
            "is breached")
    if cost_rate > 0.0:
        violated.append(
            f"positive trading cost {cost_rate} violates the "
            "pre-cost assumption")
    if borrow_rate > cash_rate:
        violated.append(
            f"borrowing at {borrow_rate} above the cash rate "
            f"{cash_rate} violates the financing assumption")
    return {
        "guaranteed": not violated,
        "multiplier": multiplier,
        "critical_loss_fraction": critical,
        "max_loss_fraction": max_loss_fraction,
        "violated_assumptions": violated,
    }
