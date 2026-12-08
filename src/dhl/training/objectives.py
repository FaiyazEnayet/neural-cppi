"""Correctly signed pathwise downside learning objectives (R2).

The original trainer penalizes terminal breaches; bad interim wealth
may recover before maturity, so a terminal-only objective cannot test
anytime constraints. The flawed Phase 2 penalty sign (a private
round-2 objective subtracted the anytime term from a minimization
loss) is corrected here and pinned by ``tests/test_objectives.py``.

The loss family is::

    L = -mean(V_T)
        + lambda_T * mean([F - V_T]_+)
        + lambda_A * mean([F - min_t V_t]_+)
        + lambda_D * risk_of_drawdown
        + lambda_C * executed_costs

Every lambda multiplying a penalty enters with a POSITIVE sign in a
minimization loss. ``ObjectiveConfig`` refuses a negative weight
outright, so the sign flaw cannot be reintroduced by configuration.
Loss components are introduced one at a time (see
:func:`ablation_configs`): each step adds exactly one component to
the total, isolating causal contributions.

Risk formulations covered:

(a) terminal shortfall penalty, corrected sign;
(b) anytime shortfall penalty, corrected sign;
(c) CVaR_alpha of the pathwise max shortfall (``drawdown_mode=
"max_shortfall"``) or of the pathwise maximum drawdown
(``drawdown_mode="drawdown"``), with an explicit empirical
tail-sample count;
(d) lexicographic / constraint-first evaluation
(:func:`lexicographic_rank`): reject breach worsening first, then
optimize terminal utility -- a candidate is never ranked solely by
mean wealth;
(e) downside-protected log/utility objectives
(``utility_mode="log_utility"``) with exact handling when wealth is
nonpositive or close to zero: wealth at or below ``utility_eps``
uses a tangent-line extension of log and is flagged in the returned
components, never silently clamped or dropped.

The soft-min diagnostic (:func:`softmin_path_min`) compares a
temperature-smoothed path minimum against the exact minimum. The
smoothed minimum always sits BELOW the exact minimum, so the
shortfall computed from it OVERSTATES the exact shortfall: a
positive smoothed shortfall does not by itself prove a breach, and
the gap between the smoothed and exact values is the diagnostic.
Breach claims must use the exact minimum; the surrogate is a
training convenience, never a floor guarantee.

Nothing here claims a safety gain. Any safety comparison built on
these objectives must use real historical events (see
``dhl.benchmarks.objectives``); fixture numbers alone support no
safety claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from dhl.experiments.cppi_learned import FLOOR, FLOOR_PENALTY, V0
from dhl.risk.measures import cvar

COMPONENTS = (
    "neg_expected_terminal_wealth",
    "terminal_shortfall",
    "anytime_shortfall",
    "drawdown_risk",
    "executed_costs",
)

DRAWDOWN_MODES = ("max_shortfall", "drawdown")
UTILITY_MODES = ("mean_wealth", "log_utility")


@dataclass(frozen=True)
class ObjectiveConfig:
    """One correctly signed pathwise objective.

    ``active`` lists the components summed into the total, in the
    order they are introduced; every component is still measured and
    reported even when inactive or zero-weighted, so a zero-weight
    run stays comparable with earlier results. ``lambda_*`` weights
    must be nonnegative. ``cvar_alpha`` is the tail level for the
    drawdown-risk term. ``softmin_temperature`` switches the anytime
    term to the smoothed path minimum (None means the exact minimum).
    ``utility_mode="log_utility"`` replaces the -mean(V_T) wealth term
    with the downside-protected log utility; the wealth term is active
    exactly when ``"neg_expected_terminal_wealth"`` is in ``active``.
    """

    floor: float = FLOOR
    lambda_terminal: float = FLOOR_PENALTY
    lambda_anytime: float = 0.0
    lambda_drawdown: float = 0.0
    lambda_costs: float = 0.0
    cvar_alpha: float = 0.95
    drawdown_mode: str = "max_shortfall"
    softmin_temperature: float | None = None
    utility_mode: str = "mean_wealth"
    utility_eps: float = 1e-8
    active: tuple[str, ...] = COMPONENTS

    def __post_init__(self):
        for name in ("lambda_terminal", "lambda_anytime",
                     "lambda_drawdown", "lambda_costs"):
            value = getattr(self, name)
            if not float(value) >= 0.0:
                raise ValueError(
                    f"{name} must be nonnegative (a negative penalty "
                    f"weight would reintroduce the sign flaw), got {value}"
                )
        if not 0.0 < float(self.cvar_alpha) < 1.0:
            raise ValueError(
                f"cvar_alpha must lie in (0, 1), got {self.cvar_alpha}"
            )
        if self.drawdown_mode not in DRAWDOWN_MODES:
            raise ValueError(
                f"unknown drawdown_mode {self.drawdown_mode!r}"
            )
        if self.utility_mode not in UTILITY_MODES:
            raise ValueError(
                f"unknown utility_mode {self.utility_mode!r}"
            )
        if self.softmin_temperature is not None and not (
            float(self.softmin_temperature) > 0.0
        ):
            raise ValueError(
                "softmin_temperature must be positive, got "
                f"{self.softmin_temperature}"
            )
        if not float(self.utility_eps) > 0.0:
            raise ValueError(
                f"utility_eps must be positive, got {self.utility_eps}"
            )
        unknown = set(self.active) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"unknown components in active: {sorted(unknown)}")


def softmin_path_min(path: torch.Tensor, temperature: float) -> torch.Tensor:
    """Temperature-smoothed path minimum, shape ``(batch,)``.

    ``-T * logsumexp(-path / T)``. As ``temperature -> 0`` this
    recovers the exact minimum; at any positive temperature it sits
    strictly below the exact minimum whenever the path has a unique
    minimum, so the shortfall computed from it overstates the exact
    shortfall. The smoothed value is therefore a conservative
    surrogate: a positive smoothed shortfall does not prove a breach,
    and the gap to the exact minimum is the diagnostic.
    """
    if not float(temperature) > 0.0:
        raise ValueError(
            f"temperature must be positive, got {temperature}"
        )
    return -float(temperature) * torch.logsumexp(
        -path / float(temperature), dim=1
    )


def pathwise_shortfalls(path: torch.Tensor, floor: float = FLOOR) -> torch.Tensor:
    """Per-path max shortfall ``relu(floor - min_t V_t)``, shape ``(batch,)``."""
    return torch.relu(floor - path.min(dim=1).values)


def pathwise_drawdowns(path: torch.Tensor) -> torch.Tensor:
    """Per-path maximum peak-to-trough drawdown as a fraction, ``(batch,)``.

    Drawdown at each step is ``(running_peak - V_t) / running_peak``;
    the per-path value is its maximum. The fraction is scale-free, so
    it is comparable across paths with different wealth levels.
    """
    peak = torch.cummax(path, dim=1).values
    dd = (peak - path) / peak.clamp_min(1e-12)
    return dd.max(dim=1).values


def cvar_pathwise_shortfall(path: torch.Tensor, floor: float = FLOOR,
                            alpha: float = 0.95) -> torch.Tensor:
    """CVaR_alpha of the per-path max shortfall.

    Only the worst ``(1 - alpha)`` fraction of paths contributes, so
    the tail-sample count is ``ceil((1 - alpha) * batch)``; with few
    paths the estimate is noisy and must be reported with its count.
    """
    return cvar(pathwise_shortfalls(path, floor), alpha=alpha)


def protected_log_utility(
    wealth: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Downside-protected log utility with exact nonpositive handling.

    Returns ``(utility, below_eps_mask)``. Where ``wealth > eps`` the
    utility is ``log(wealth)``. Where ``wealth <= eps`` the utility
    continues along the tangent line ``log(eps) + (wealth - eps)/eps``:
    continuous and differentiable at ``eps``, finite everywhere, and
    the mask records exactly which paths used the extension. Wealth
    at or below zero is therefore never silently clamped, dropped, or
    turned into NaN/-inf; it is priced by the extension and flagged.
    """
    if not float(eps) > 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    below = wealth <= eps
    safe = torch.where(below, torch.full_like(wealth, eps), wealth)
    utility = torch.where(
        below,
        math.log(eps) + (wealth - eps) / eps,
        torch.log(safe),
    )
    return utility, below


def _check_finite(*tensors: torch.Tensor, what: str) -> None:
    for t in tensors:
        if t is not None and not bool(torch.isfinite(t).all()):
            raise ValueError(f"non-finite values in {what}; refusing to score")


def pathwise_loss(
    v_terminal: torch.Tensor,
    path: torch.Tensor | None = None,
    *,
    config: ObjectiveConfig | None = None,
    weight_path: torch.Tensor | None = None,
    cum_fees: torch.Tensor | None = None,
    crash_weights: torch.Tensor | None = None,
    v0: float = V0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return ``(total, components)`` for the R2 loss family.

    ``v_terminal`` is per-path terminal wealth, shape ``(batch,)``;
    ``path`` is the full wealth path, shape ``(batch, T)`` (required
    for the anytime and drawdown terms; without a path those terms
    measure 0.0). ``cum_fees`` is per-path cumulative executed fees
    from the rollout ledger, shape ``(batch,)``; the executed-costs
    component is ``mean(cum_fees) / v0``, a fraction of initial
    capital, and measures 0.0 when no fees are supplied.
    ``crash_weights`` are per-path breach-penalty multipliers (ones
    when omitted). ``weight_path`` is accepted for call-site symmetry
    with ``multihorizon_loss`` and is otherwise unused: turnover is
    not a term of this family; executed costs come from the ledger.

    Every component is measured and reported, even when inactive or
    zero-weighted. The total sums only the ``config.active``
    components, each with its (nonnegative) weight. In
    ``utility_mode="log_utility"`` the wealth term is the protected
    log utility instead of ``-mean(V_T)``.
    """
    cfg = config if config is not None else ObjectiveConfig()
    _check_finite(v_terminal, what="v_terminal")
    if path is not None:
        _check_finite(path, what="path")
    if cum_fees is not None:
        _check_finite(cum_fees, what="cum_fees")

    if crash_weights is None:
        crash_weights = torch.ones_like(v_terminal)

    neg_wealth = -v_terminal.mean()
    terminal_shortfall = (
        crash_weights * torch.relu(cfg.floor - v_terminal)
    ).mean()

    if path is not None:
        path_min_exact = path.min(dim=1).values
        anytime_exact = (
            crash_weights * torch.relu(cfg.floor - path_min_exact)
        ).mean()
        if cfg.softmin_temperature is not None:
            path_min_soft = softmin_path_min(
                path, cfg.softmin_temperature
            )
            anytime_shortfall = (
                crash_weights * torch.relu(cfg.floor - path_min_soft)
            ).mean()
        else:
            anytime_shortfall = anytime_exact
        if cfg.drawdown_mode == "max_shortfall":
            drawdown_risk = cvar(
                pathwise_shortfalls(path, cfg.floor),
                alpha=cfg.cvar_alpha,
            )
        else:
            drawdown_risk = cvar(
                pathwise_drawdowns(path), alpha=cfg.cvar_alpha
            )
    else:
        anytime_exact = torch.zeros_like(neg_wealth)
        anytime_shortfall = torch.zeros_like(neg_wealth)
        drawdown_risk = torch.zeros_like(neg_wealth)

    if cum_fees is not None:
        executed_costs = cum_fees.mean() / float(v0)
    else:
        executed_costs = torch.zeros_like(neg_wealth)

    log_utility, below_eps = protected_log_utility(
        v_terminal, eps=cfg.utility_eps
    )
    neg_log_utility = -log_utility.mean()

    components: dict[str, torch.Tensor] = {
        "neg_expected_terminal_wealth": neg_wealth,
        "terminal_shortfall": terminal_shortfall,
        "anytime_shortfall": anytime_shortfall,
        "anytime_shortfall_exact": anytime_exact,
        "drawdown_risk": drawdown_risk,
        "executed_costs": executed_costs,
        "neg_expected_log_utility": neg_log_utility,
        "log_utility_below_eps": torch.tensor(
            float(below_eps.sum()), dtype=torch.float64
        ),
    }

    wealth_term = (
        neg_log_utility if cfg.utility_mode == "log_utility"
        else neg_wealth
    )
    weights = {
        "neg_expected_terminal_wealth": 1.0,
        "terminal_shortfall": cfg.lambda_terminal,
        "anytime_shortfall": cfg.lambda_anytime,
        "drawdown_risk": cfg.lambda_drawdown,
        "executed_costs": cfg.lambda_costs,
    }
    total = torch.zeros_like(neg_wealth)
    for name in cfg.active:
        term = wealth_term if name == "neg_expected_terminal_wealth" \
            else components[name]
        total = total + weights[name] * term
    return total, components


def ablation_configs(
    floor: float = FLOOR, floor_penalty: float = FLOOR_PENALTY,
) -> list[tuple[str, ObjectiveConfig]]:
    """One-at-a-time component introduction, in order.

    Each step adds exactly one component to the total, so the change
    in the loss isolates that component's causal contribution:

    1. ``terminal_only``: -mean(V_T) + lambda_T * terminal shortfall
       (the impA objective, corrected sign);
    2. ``+anytime``: adds the anytime shortfall term;
    3. ``+drawdown``: adds the CVaR drawdown-risk term;
    4. ``full``: adds executed costs, so all five components are active.
    """
    return [
        ("terminal_only", ObjectiveConfig(
            floor=floor, lambda_terminal=floor_penalty,
            active=("neg_expected_terminal_wealth", "terminal_shortfall"),
        )),
        ("+anytime", ObjectiveConfig(
            floor=floor, lambda_terminal=floor_penalty,
            lambda_anytime=floor_penalty,
            active=("neg_expected_terminal_wealth", "terminal_shortfall",
                    "anytime_shortfall"),
        )),
        ("+drawdown", ObjectiveConfig(
            floor=floor, lambda_terminal=floor_penalty,
            lambda_anytime=floor_penalty, lambda_drawdown=floor_penalty,
            active=("neg_expected_terminal_wealth", "terminal_shortfall",
                    "anytime_shortfall", "drawdown_risk"),
        )),
        ("full", ObjectiveConfig(
            floor=floor, lambda_terminal=floor_penalty,
            lambda_anytime=floor_penalty, lambda_drawdown=floor_penalty,
            lambda_costs=1.0,
        )),
    ]


def lexicographic_rank(candidates, *, breach_tol: float = 0.0):
    """Constraint-first ranking of candidate outcomes.

    ``candidates`` is a sequence of dicts with ``mean_terminal``,
    ``p_breach_anytime`` and ``mean_anytime_shortfall``. Returns the
    candidate indices ordered by: (1) anytime breach probability,
    ascending; (2) mean anytime shortfall, ascending; (3) mean
    terminal wealth, descending. A candidate with higher mean wealth
    but a worse breach profile never outranks a safer candidate:
    ranking is not by mean wealth alone. With ``breach_tol > 0`` the
    breach and shortfall values are quantized to that grid before
    comparing, so near-ties on safety are decided by wealth; the
    default ``0.0`` is strict lexicographic order.
    """
    if not float(breach_tol) >= 0.0:
        raise ValueError(f"breach_tol must be nonnegative, got {breach_tol}")

    def bucket(value):
        if breach_tol == 0.0:
            return float(value)
        return math.floor(float(value) / breach_tol)

    def key(i):
        c = candidates[i]
        return (
            bucket(c["p_breach_anytime"]),
            bucket(c["mean_anytime_shortfall"]),
            -float(c["mean_terminal"]),
        )

    return sorted(range(len(candidates)), key=key)


def wealth_only_rank(candidates):
    """Naive comparator: rank by mean terminal wealth alone.

    Provided so tests can show the corrected ranking differs from the
    wealth-only order on adversarial candidates.
    """
    return sorted(
        range(len(candidates)),
        key=lambda i: -float(candidates[i]["mean_terminal"]),
    )


def pareto_frontier(cells):
    """Growth-risk efficient frontier over candidate cells.

    Each cell is a dict with ``mean_terminal`` (higher is better) and
    ``mean_anytime_shortfall`` (lower is better). Returns the
    non-dominated cells in input order: a cell is dropped when another
    cell has at least as much terminal wealth and no more shortfall,
    with at least one strict. A large training penalty that collapses
    a policy to all-cash appears here as a low-wealth, low-shortfall
    point; the frontier reports it, it does not hide it.
    """
    keep = []
    for i, cell in enumerate(cells):
        dominated = False
        for j, other in enumerate(cells):
            if i == j:
                continue
            if (
                other["mean_terminal"] >= cell["mean_terminal"]
                and other["mean_anytime_shortfall"]
                <= cell["mean_anytime_shortfall"]
                and (
                    other["mean_terminal"] > cell["mean_terminal"]
                    or other["mean_anytime_shortfall"]
                    < cell["mean_anytime_shortfall"]
                )
            ):
                dominated = True
                break
        if not dominated:
            keep.append(cell)
    return keep
