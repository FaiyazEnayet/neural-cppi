"""Sequence-level counterfactual attribution and risk-budget regret.

Decompose the terminal wealth difference between two strategies, run on
the same price path with the same initial wealth, into an accounting-exact
sum of contributions:

(a) different dollar exposures during drawdowns,
(b) exposure during recoveries,
(c) fees and churn,
(d) safety-layer clipping,
(e) future wealth / cushion compounding.

Method
------
The decomposition is a sequential intervention decomposition with an
explicitly stated reference, not a causal estimate.  Let ``D_t`` be the
wealth difference (strategy A minus strategy B) just before the trade at
step ``t``, ``fee`` the fee paid at that trade, ``V'`` post-fee wealth,
``w`` the executed risky weight, ``m`` the one-step price ratio and
``G`` the one-step post-trade portfolio growth factor

    G = w * m + (1 - w) * e,

where ``e`` is the one-step cash growth factor (the cash rate while cash
is nonnegative, the borrowing rate while it is negative).  The shared
execution ledger gives, per step, ``V' = V - fee`` and
``V_{t+1} = V'_t * G_t`` exactly, so with reference strategy ``R`` and
the other strategy ``O``,

    D_{t+1} = (D_t - (fee^A_t - fee^B_t)) * G^R_t
              + V'^O_t * (G^A_t - G^B_t).

Unrolling from ``D_0 = 0`` (fixed initial wealth) gives the terminal
difference as a sum of per-step injections, each grown by the reference
strategy's subsequent growth factors, plus the terminal liquidation-fee
difference.  The growth-factor difference splits exactly into an
intended-exposure part, a safety-layer clipping part (executed minus
desired weight), and a cash-financing part:

    G^A - G^B = (w^A - w^B) * (m - e^R)
                + (1 - w^O) * (e^A - e^B),
    w^A - w^B  = (d^A - d^B) + ((w^A - d^A) - (w^B - d^B)),

where ``d`` is the desired (pre-clip) weight and ``e^R`` is the
reference strategy's cash factor.  The intended-exposure injection is
bucketed by market regime (drawdown step: price fell that step;
recovery step: price rose that step, unless the caller supplies an
explicit per-step regime).  Every injection is split into its immediate
value and the growth it earns afterwards; the latter is bucket (e),
compounding.  The sum of all buckets equals the observed terminal
wealth difference up to floating-point error: there is no residual by
construction, and the reported ``residual`` is the measured gap, which
must be tiny (the oracle test requires at most 1e-10).

Two references are computed: with B as reference and with A as
reference.  Each is exact on its own.  The reported headline is the
mean of the two (the Shapley-style two-player average); the two
one-sided decompositions are returned alongside it.  Averaging does
not create a unique causal contribution: where the two references
disagree, the interaction between the strategies' decisions is doing
real work, and the spread between them is the honest measure of that
ambiguity.

What this does not do
---------------------
No causal gain is asserted from unidentifiable historical
counterfactuals.  The components are accounting identities for two
recorded trajectories on one price path: they say how the observed
difference is composed, not what would have happened under a different
policy.  A contribution is not a license to claim the strategy caused
it.  Every attribution carries that statement in ``causal_note``.

Reconciliation
--------------
``attribute_ledgers`` replays each ledger's wealth path from its own
records (wealth, fee, weight, cash, prices) and refuses to attribute
a ledger that does not reproduce itself within tolerance.  The
attribution is therefore reconciled exactly against the shared
execution ledger, never against a re-derived shortcut.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from dhl.experiments.cppi_learned import (
    CAP,
    COST_RATE,
    DT,
    FLOOR,
    R,
    V0,
    rollout,
)

__all__ = [
    "Attribution",
    "StepTable",
    "attribute_ledgers",
    "attribute_steps",
    "reconcile_ledger",
    "record_with_desired",
    "CAUSAL_NOTE",
]

CAUSAL_NOTE = (
    "Accounting identity under the stated reference decomposition, not a "
    "causal effect: the contributions sum exactly to the observed terminal "
    "wealth difference for these two recorded trajectories on this price "
    "path. They describe how the difference is composed, not what would "
    "have happened under a different policy. No causal gain is asserted "
    "from unidentifiable historical counterfactuals."
)


@dataclass(frozen=True)
class StepTable:
    """One strategy's per-step ledger slice for a single path.

    All tensors are 1-D with length ``T`` (one entry per rebalancing
    step).  ``wealth_pre`` is pre-trade wealth, ``fee`` the fee paid at
    the trade, ``weight`` the executed (post-clamp) risky weight,
    ``cash_post`` cash just after the trade (its sign sets the cash
    rate), and ``desired_weight`` the pre-clip desired weight when
    known (defaults to ``weight``, i.e. no clipping is measured).
    ``notional`` is the traded notional per step when known (used for
    the turnover diagnostic; otherwise turnover is recovered from the
    fees).  ``liquidation_fee`` is the fee charged to liquidate the
    risky leg at the horizon; ``liquidation_notional`` the liquidated
    notional; ``terminal_wealth`` is post-liquidation wealth.
    """

    wealth_pre: torch.Tensor
    fee: torch.Tensor
    weight: torch.Tensor
    cash_post: torch.Tensor
    desired_weight: torch.Tensor | None = None
    notional: torch.Tensor | None = None
    liquidation_fee: float = 0.0
    liquidation_notional: float = 0.0
    terminal_wealth: float | None = None

    def __post_init__(self):
        n = self.wealth_pre.shape[0]
        for name in ("fee", "weight", "cash_post"):
            t = getattr(self, name)
            if t.shape != (n,):
                raise ValueError(
                    f"StepTable.{name} must have shape ({n},), got {tuple(t.shape)}"
                )
        for name in ("desired_weight", "notional"):
            t = getattr(self, name)
            if t is not None and t.shape != (n,):
                raise ValueError(
                    f"StepTable.{name} must have shape ({n},), "
                    f"got {tuple(t.shape)}"
                )


@dataclass(frozen=True)
class Attribution:
    """Exact decomposition of ``V_T^A - V_T^B`` for one price path.

    All money fields are in the same units as the ledgers' wealth.
    ``residual`` is the measured gap between the terminal difference
    and the sum of the buckets; it must be tiny (the oracle test
    requires at most 1e-10).  ``reference`` names the decomposition
    used: ``"b"``, ``"a"``, or ``"shapley"`` (the mean of the two).
    """

    terminal_difference: float
    drawdown_exposure: float
    recovery_exposure: float
    fees: float
    clipping: float
    compounding: float
    financing: float
    residual: float
    total_fees_a: float
    total_fees_b: float
    turnover_a: float
    turnover_b: float
    mean_weight_a: float
    mean_weight_b: float
    n_steps: int
    reference: str = "shapley"
    causal_note: str = CAUSAL_NOTE
    # Per-step injections (immediate values, before compounding), keyed
    # by bucket name; each tensor has length n_steps.  The final
    # liquidation-fee injection is not a step injection: it sits in
    # ``fees`` uncompounded.
    per_step: dict = field(default_factory=dict)


def _as_float64(t):
    return torch.as_tensor(t, dtype=torch.float64).reshape(-1)


def _directional(a: StepTable, b: StepTable, m, e_a, e_b, is_drawdown,
                 ref: str):
    """One-sided exact decomposition with the named reference.

    ``ref`` is ``"a"`` or ``"b"``.  Returns a dict of bucket totals
    (each already grown by the reference's subsequent growth factors)
    plus the separate compounding total and the residual check inputs.
    The fee bucket includes the terminal liquidation-fee difference,
    uncompounded.
    """
    v_a = _as_float64(a.wealth_pre)
    v_b = _as_float64(b.wealth_pre)
    fee_a = _as_float64(a.fee)
    fee_b = _as_float64(b.fee)
    w_a = _as_float64(a.weight)
    w_b = _as_float64(b.weight)
    d_a = _as_float64(a.desired_weight if a.desired_weight is not None
                      else a.weight)
    d_b = _as_float64(b.desired_weight if b.desired_weight is not None
                      else b.weight)
    m = _as_float64(m)
    e_a = _as_float64(e_a)
    e_b = _as_float64(e_b)
    is_dd = torch.as_tensor(is_drawdown, dtype=torch.bool).reshape(-1)

    g_a = w_a * m + (1.0 - w_a) * e_a
    g_b = w_b * m + (1.0 - w_b) * e_b
    if bool((g_a <= 0).any()) or bool((g_b <= 0).any()):
        raise ValueError(
            "one-step portfolio growth factors must be positive; "
            "check weights, prices and cash rates")
    if ref == "b":
        g_ref, e_ref = g_b, e_b
        vp_other, w_other = v_a - fee_a, w_a
    else:
        g_ref, e_ref = g_a, e_a
        vp_other, w_other = v_b - fee_b, w_b

    d_fee = fee_a - fee_b
    dw_des = d_a - d_b
    dw_clip = (w_a - d_a) - (w_b - d_b)
    # Exposure factor is always (G^A - G^B), priced at the non-reference
    # strategy's post-fee wealth; the base cash factor is the reference's.
    intended = vp_other * dw_des * (m - e_ref)
    clipping = vp_other * dw_clip * (m - e_ref)
    financing = vp_other * (1.0 - w_other) * (e_a - e_b)
    fee_inj = -d_fee * g_ref

    # Growth of each step's injection under the reference strategy:
    # P_i = prod_{s>i} G^R_s.  Computed backwards in log space for
    # stability; G is positive on every solvent step.
    t = m.shape[0]
    log_g = torch.log(g_ref.clamp_min(1e-300))
    suffix = torch.zeros(t + 1, dtype=torch.float64)
    for i in range(t - 1, -1, -1):
        suffix[i] = suffix[i + 1] + log_g[i]
    # suffix[i] = sum_{s>=i} log G_s; P_i = exp(suffix[i+1]).
    p = torch.exp(suffix[1:])
    grow = p - 1.0

    def grown(x):
        return float((x * p).sum())

    def immediate(x):
        return float(x.sum())

    # The named buckets hold each injection's immediate value; the
    # growth those injections earn afterwards is bucket (e),
    # compounding, reported separately.  Summing the named buckets
    # plus compounding gives the terminal difference exactly.
    dd = is_dd
    buckets = {
        "drawdown_exposure": immediate(torch.where(
            dd, intended, torch.zeros_like(intended))),
        "recovery_exposure": immediate(torch.where(
            ~dd, intended, torch.zeros_like(intended))),
        "fees": immediate(fee_inj) - (a.liquidation_fee - b.liquidation_fee),
        "clipping": immediate(clipping),
        "financing": immediate(financing),
    }
    compounding = float(
        ((intended + clipping + financing + fee_inj) * grow).sum()
    )
    per_step = {
        "intended": intended,
        "clipping": clipping,
        "financing": financing,
        "fee": fee_inj,
        "growth_factor": p,
    }
    return buckets, compounding, per_step


def _cash_factors(cash_post, cash_rate, borrow_rate, dt):
    """One-step cash growth factor per step from post-trade cash sign."""
    rate = torch.where(
        cash_post >= 0,
        torch.full_like(cash_post, cash_rate),
        torch.full_like(cash_post, borrow_rate),
    )
    return torch.exp(rate * dt)


def attribute_steps(table_a: StepTable, table_b: StepTable, prices,
                    cash_rate: float = R, borrow_rate: float | None = None,
                    dt: float = DT, is_drawdown=None,
                    reference: str = "shapley") -> Attribution:
    """Attribute ``V_T^A - V_T^B`` from two single-path step tables.

    ``prices`` is the price path with length ``T + 1``.  Regime defaults
    to direction-based: a step is a drawdown step when the price fell
    that step (``m < 1``) and a recovery step otherwise; pass
    ``is_drawdown`` (bool tensor of length ``T``) to override the
    labeling.  ``reference`` is ``"a"``, ``"b"``, or ``"shapley"``
    (the mean of the two one-sided decompositions, the reported
    headline).  Both strategies must open on the same wealth
    (fixed-initial-wealth counterfactual); a mismatch raises
    ``ValueError``.
    """
    if borrow_rate is None:
        borrow_rate = cash_rate
    if reference not in ("a", "b", "shapley"):
        raise ValueError(
            f"reference must be 'a', 'b' or 'shapley', got {reference!r}")
    t = table_a.wealth_pre.shape[0]
    if table_b.wealth_pre.shape[0] != t:
        raise ValueError("both step tables must have the same length")
    prices = _as_float64(prices)
    if prices.shape[0] != t + 1:
        raise ValueError(
            f"prices must have length T+1={t + 1}, got {prices.shape[0]}")
    if bool((prices <= 0).any()):
        raise ValueError("prices must be positive")
    v0_a = float(table_a.wealth_pre[0])
    v0_b = float(table_b.wealth_pre[0])
    if abs(v0_a - v0_b) > 1e-9 * max(1.0, abs(v0_a), abs(v0_b)):
        raise ValueError(
            "counterfactual requires equal initial wealth: "
            f"got {v0_a} vs {v0_b}")
    m = prices[1:] / prices[:-1]
    e_a = _cash_factors(_as_float64(table_a.cash_post), cash_rate,
                        borrow_rate, dt)
    e_b = _cash_factors(_as_float64(table_b.cash_post), cash_rate,
                        borrow_rate, dt)
    if is_drawdown is None:
        is_dd = m < 1.0
    else:
        is_dd = torch.as_tensor(is_drawdown, dtype=torch.bool).reshape(-1)
        if is_dd.shape[0] != t:
            raise ValueError(
                f"is_drawdown must have length {t}, got {is_dd.shape[0]}")

    sides = {}
    for ref in ("a", "b"):
        buckets, compounding, per_step = _directional(
            table_a, table_b, m, e_a, e_b, is_dd, ref)
        sides[ref] = (buckets, compounding, per_step)

    if reference == "shapley":
        keys = sides["a"][0].keys()
        buckets = {k: 0.5 * (sides["a"][0][k] + sides["b"][0][k])
                   for k in keys}
        compounding = 0.5 * (sides["a"][1] + sides["b"][1])
        per_step = {
            k: 0.5 * (sides["a"][2][k] + sides["b"][2][k])
            for k in sides["a"][2]
        }
    else:
        buckets, compounding, per_step = sides[reference]

    if table_a.terminal_wealth is None or table_b.terminal_wealth is None:
        raise ValueError("both step tables need terminal_wealth")
    d_terminal = float(table_a.terminal_wealth) - float(table_b.terminal_wealth)
    total = (buckets["drawdown_exposure"] + buckets["recovery_exposure"]
             + buckets["fees"] + buckets["clipping"]
             + buckets["financing"] + compounding)
    residual = d_terminal - total

    def _turnover(table):
        if table.notional is not None:
            return (float(_as_float64(table.notional).sum())
                    + float(table.liquidation_notional))
        if COST_RATE:
            return float(_as_float64(table.fee).sum()) / COST_RATE
        return 0.0

    return Attribution(
        terminal_difference=d_terminal,
        drawdown_exposure=buckets["drawdown_exposure"],
        recovery_exposure=buckets["recovery_exposure"],
        fees=buckets["fees"],
        clipping=buckets["clipping"],
        compounding=compounding,
        financing=buckets["financing"],
        residual=residual,
        total_fees_a=float(_as_float64(table_a.fee).sum())
        + float(table_a.liquidation_fee),
        total_fees_b=float(_as_float64(table_b.fee).sum())
        + float(table_b.liquidation_fee),
        turnover_a=float(_turnover(table_a)),
        turnover_b=float(_turnover(table_b)),
        mean_weight_a=float(_as_float64(table_a.weight).mean()),
        mean_weight_b=float(_as_float64(table_b.weight).mean()),
        n_steps=t,
        reference=reference,
        per_step={k: v.clone() for k, v in per_step.items()},
    )


def reconcile_ledger(ledger, prices, cash_rate: float = R,
                     borrow_rate: float | None = None, dt: float = DT):
    """Replay a rollout ledger's wealth path from its own records.

    Returns the maximum absolute error between the ledger's recorded
    wealth and the wealth recomputed step by step from
    (wealth, fee, weight, cash, prices).  A ledger that does not
    reproduce itself is not attributable.
    """
    if borrow_rate is None:
        borrow_rate = cash_rate
    prices = _as_float64(prices)
    wealth_pre = _as_float64(ledger["wealth_pre"])
    fee = _as_float64(ledger["fee"])
    cash_post = _as_float64(ledger["cash_post"])
    units_post = _as_float64(ledger["units_post"])
    t = wealth_pre.shape[0]
    if prices.shape[0] != t + 1:
        raise ValueError(
            f"prices must have length T+1={t + 1}, got {prices.shape[0]}")
    rate = torch.where(
        cash_post >= 0,
        torch.full_like(cash_post, cash_rate),
        torch.full_like(cash_post, borrow_rate),
    )
    cash_next = cash_post * torch.exp(rate * dt)
    replayed = cash_next + units_post * prices[1:]
    recorded = torch.cat([wealth_pre[1:],
                          _as_float64(ledger["wealth_pre_liquidation"])
                          .reshape(1)])
    err = float((replayed - recorded).abs().max())
    v_term = float(ledger["wealth_pre_liquidation"]) - float(
        ledger["liquidation_fee"])
    err = max(err, abs(v_term - float(ledger["terminal_wealth"])))
    return err


def _ledger_to_table(ledger, path_index=0):
    def row(name):
        return _as_float64(ledger[name][path_index])

    return StepTable(
        wealth_pre=row("wealth_pre"),
        fee=row("fee"),
        weight=row("weight"),
        cash_post=row("cash_post"),
        notional=row("notional"),
        liquidation_fee=float(ledger["liquidation_fee"][path_index]),
        liquidation_notional=float(ledger["liquidation_notional"][path_index]),
        terminal_wealth=float(ledger["terminal_wealth"][path_index]),
    )


def attribute_ledgers(ledger_a, ledger_b, prices, cash_rate: float = R,
                      borrow_rate: float | None = None, dt: float = DT,
                      desired_a=None, desired_b=None, is_drawdown=None,
                      reference: str = "shapley",
                      reconcile_tol: float = 1e-6):
    """Attribute the terminal wealth difference between two rollouts.

    ``ledger_a`` and ``ledger_b`` are the ``return_ledger=True`` dicts
    from ``dhl.experiments.cppi_learned.rollout`` on the same price
    path ``prices`` (shape ``(n_paths, T + 1)`` or ``(T + 1,)``).
    Each ledger is first reconciled against itself; a ledger whose
    recorded wealth does not reproduce within ``reconcile_tol`` raises
    ``ValueError``.  ``desired_a`` / ``desired_b`` are optional
    per-step desired-weight arrays (shape ``(n_paths, T)``) used for
    the safety-layer clipping split; without them the clipping bucket
    is zero and all exposure is reported as intended.  Returns one
    ``Attribution`` per path.
    """
    if borrow_rate is None:
        borrow_rate = cash_rate
    prices_t = torch.as_tensor(prices, dtype=torch.float64)
    if prices_t.dim() == 1:
        prices_t = prices_t.unsqueeze(0)
    n_paths = prices_t.shape[0]

    def _desired(arr, idx):
        if arr is None:
            return None
        t = torch.as_tensor(arr, dtype=torch.float64)
        if t.dim() == 1:
            t = t.unsqueeze(0)
        return t[idx]

    out = []
    for i in range(n_paths):
        err_a = reconcile_ledger(
            {k: (v[i] if torch.is_tensor(v) and v.dim() >= 1 else v)
               for k, v in ledger_a.items()},
            prices_t[i], cash_rate, borrow_rate, dt)
        err_b = reconcile_ledger(
            {k: (v[i] if torch.is_tensor(v) and v.dim() >= 1 else v)
               for k, v in ledger_b.items()},
            prices_t[i], cash_rate, borrow_rate, dt)
        if err_a > reconcile_tol or err_b > reconcile_tol:
            raise ValueError(
                "ledger does not reconcile against itself: "
                f"max error A={err_a:.3g}, B={err_b:.3g} "
                f"(tol {reconcile_tol:.3g})")
        table_a = _ledger_to_table(ledger_a, i)
        table_b = _ledger_to_table(ledger_b, i)
        da = _desired(desired_a, i)
        db = _desired(desired_b, i)
        if da is not None:
            table_a = StepTable(
                wealth_pre=table_a.wealth_pre, fee=table_a.fee,
                weight=table_a.weight, cash_post=table_a.cash_post,
                desired_weight=da, notional=table_a.notional,
                liquidation_fee=table_a.liquidation_fee,
                liquidation_notional=table_a.liquidation_notional,
                terminal_wealth=table_a.terminal_wealth)
        if db is not None:
            table_b = StepTable(
                wealth_pre=table_b.wealth_pre, fee=table_b.fee,
                weight=table_b.weight, cash_post=table_b.cash_post,
                desired_weight=db, notional=table_b.notional,
                liquidation_fee=table_b.liquidation_fee,
                liquidation_notional=table_b.liquidation_notional,
                terminal_wealth=table_b.terminal_wealth)
        is_dd = None
        if is_drawdown is not None:
            dd = torch.as_tensor(is_drawdown, dtype=torch.bool)
            is_dd = dd[i] if dd.dim() == 2 else dd
        out.append(attribute_steps(
            table_a, table_b, prices_t[i], cash_rate, borrow_rate, dt,
            is_drawdown=is_dd, reference=reference))
    return out


def record_with_desired(S, weight_fn, desired_fn=None, floor=FLOOR, r=R,
                        dt=DT, cost_rate=COST_RATE, cap=CAP,
                        borrow_rate=None, return_path=False, history=None):
    """Roll out a policy while recording its pre-clip desired weights.

    Runs ``dhl.experiments.cppi_learned.rollout`` with a wrapper that
    records the raw output of ``weight_fn`` at every step (the desired
    weight, before the rollout clamps it to ``[0, cap]``).  Pass
    ``desired_fn`` to record a different function instead, e.g. the
    raw learned allocator when ``weight_fn`` is a safety-layer wrapper
    around it: the gap between the two series is then the safety
    layer's clipping.  Returns ``(terminal_wealth, ledger, desired)``
    with ``desired`` stacked ``(n_paths, T)``.
    """
    recorded = []
    # Attribution needs float64 throughout: the 1e-10 oracle tolerance
    # is unreachable on float32 ledgers (recorded wealth alone rounds
    # to ~1e-6), so coerce here rather than inheriting the caller's
    # dtype.
    S = torch.as_tensor(S, dtype=torch.float64)
    if S.dim() == 1:
        S = S.unsqueeze(0)

    def wrapped(i, V, tau_frac, cushion, feats):
        raw = weight_fn(i, V, tau_frac, cushion, feats)
        if desired_fn is not None:
            raw_desired = desired_fn(i, V, tau_frac, cushion, feats)
        else:
            raw_desired = raw
        recorded.append(torch.as_tensor(raw_desired, dtype=torch.float64))
        return raw

    out = rollout(S, wrapped, floor=floor, r=r, dt=dt, cost_rate=cost_rate,
                  cap=cap, borrow_rate=borrow_rate, return_path=return_path,
                  return_ledger=True, history=history)
    terminal, ledger = out[0], out[-1]
    desired = torch.stack(recorded, dim=1) if recorded else torch.empty(
        (S.shape[0], 0), dtype=torch.float64)
    return terminal, ledger, desired
