"""Correctly signed pathwise downside learning objectives (R2).

The Phase 2 loss family penalized terminal breaches but let bad
interim wealth recover before maturity, and a mis-signed penalty
term corrupted the test of anytime constraints. This module is the
corrected replacement, written so the sign flaw cannot come back:

    L = -mean(V_T)
        + λ_T mean([F - V_T]_+)
        + λ_A mean([F - min_t V_t]_+)
        + λ_D risk_of_drawdown
        + λ_C executed_costs

Every λ multiplying a penalty enters with a POSITIVE sign in a
minimization loss, and every λ is validated nonnegative at
construction: a negative weight raises instead of silently flipping
a penalty into a reward. The components are introduced one at a
time (see :func:`ablation_configs`) so each contribution can be
isolated and attributed, never all at once.

Risk is expressed in path space:

- terminal shortfall: ``mean([F - V_T]_+)``;
- anytime shortfall: ``mean([F - min_t V_t]_+)``, the worst dip
  along each path, not just where the path ends;
- drawdown risk: ``CVaR_alpha`` of the pathwise max shortfall or
  the pathwise max drawdown, so the tail, not the average, is
  what the loss sees;
- executed costs: cumulative fees, normalized by initial wealth,
  so the optimizer cannot buy safety it did not pay for.

Ranking is lexicographic / constraint-first
(:func:`lexicographic_rank`): a candidate that worsens breaches is
rejected before terminal utility is compared, and the wealth-only
ranking (:func:`wealth_only_rank`) is kept alongside as the
comparator that shows what a wealth-only ranking would have
chosen. The growth-risk frontier (:func:`pareto_frontier`) drops
dominated cells.

The soft-min diagnostic (:func:`softmin_path_min`) compares a
temperature-smoothed path minimum against the exact minimum. The
smoothed minimum always sits BELOW the exact minimum, so the
shortfall computed from it OVERSTATES the exact shortfall: a
positive smoothed shortfall does not by itself prove a breach, and
the gap between the smoothed and exact values is the diagnostic.
Breach claims must use the exact minimum; the surrogate is a
training convenience, never a floor guarantee.

The downside-protected log utility (:func:`protected_log_utility`)
handles wealth that is nonpositive or close to zero exactly: below
a threshold ``eps`` it continues with the tangent line to log at
``eps`` (continuous in value and slope at the join) and flags
exactly the paths that used the extension, so no wealth is ever
silently clamped to a positive floor.

Everything here is differentiable where the contract needs a
gradient: the anytime term uses the exact path minimum (a kink
only at ties), the CVaR term is a mean over the tail, and the
protected utility is smooth across the join. Gradient tests pin
finite differences against autograd.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from dhl.experiments.cppi_learned import FLOOR, FLOOR_PENALTY, V0

__all__ = [
    "ObjectiveConfig",
    "ablation_configs",
    "cvar_pathwise_shortfall",
    "lexicographic_rank",
    "pareto_frontier",
    "pathwise_loss",
    "protected_log_utility",
    "softmin_path_min",
    "wealth_only_rank",
]

# Every component of the loss family, in the order the ablation
# introduces them. ``neg_expected_terminal_wealth`` is always on;
# the four penalty terms are switched on one at a time.
COMPONENTS = (
    "neg_expected_terminal_wealth",
    "terminal_shortfall",
    "anytime_shortfall",
    "drawdown_risk",
    "executed_costs",
)

# Penalty weight for the terminal and anytime shortfall terms, and
# for the drawdown-risk term in the standard configuration: the
# impA floor penalty (30.0), so a corrected run is directly
# comparable to the terminal-only trainer it replaces.
STANDARD_PENALTY = FLOOR_PENALTY


@dataclass(frozen=True)
class ObjectiveConfig:
    """Weights and shape of the R2 loss family.

    Every ``lambda_*`` multiplies a penalty term and must be
    nonnegative: a negative weight would turn a penalty into a
    reward, which is exactly the Phase 2 sign flaw. The check is
    here, at construction, so no caller can reintroduce it.
    """

    lambda_terminal: float = STANDARD_PENALTY
    lambda_anytime: float = STANDARD_PENALTY
    lambda_drawdown: float = STANDARD_PENALTY
    lambda_costs: float = 1.0
    floor: float = FLOOR
    cvar_alpha: float = 0.95
    # Which risk the drawdown term measures: the pathwise max
    # shortfall (``"max_shortfall"``) or the pathwise max drawdown
    # as a fraction of the running peak (``"drawdown"``).
    drawdown_mode: str = "max_shortfall"
    # Temperature for the soft-min diagnostic. ``None`` means the
    # anytime term uses the exact path minimum; a positive value
    # substitutes the smoothed minimum and records the exact value
    # alongside it for the gap diagnostic.
    softmin_temperature: float | None = None
    # Terminal utility shape: ``"linear"`` (maximize expected
    # terminal wealth) or ``"log_utility"`` (downside-protected log
    # utility of terminal wealth).
    utility_mode: str = "linear"
    # Log-utility extension threshold; see protected_log_utility.
    log_eps: float = 1e-8
    # Subset of COMPONENTS the loss sums. Defaults to all five;
    # the ablation narrows it step by step.
    active: tuple[str, ...] = COMPONENTS

    def __post_init__(self):
        for name in (
            "lambda_terminal",
            "lambda_anytime",
            "lambda_drawdown",
            "lambda_costs",
        ):
            if getattr(self, name) < 0:
                raise ValueError(
                    f"{name} must be nonnegative, got {getattr(self, name)}: "
                    "a negative penalty weight turns a penalty into a "
                    "reward, which is the Phase 2 sign flaw."
                )
        if not 0.0 < self.cvar_alpha < 1.0:
            raise ValueError(
                f"cvar_alpha must lie in (0, 1), got {self.cvar_alpha}"
            )
        if self.drawdown_mode not in ("max_shortfall", "drawdown"):
            raise ValueError(
                f"unknown drawdown_mode: {self.drawdown_mode!r}"
            )
        if self.utility_mode not in ("linear", "log_utility"):
            raise ValueError(
                f"unknown utility_mode: {self.utility_mode!r}"
            )
        if (
            self.softmin_temperature is not None
            and self.softmin_temperature <= 0
        ):
            raise ValueError(
                "softmin_temperature must be positive or None, got "
                f"{self.softmin_temperature}"
            )
        for component in self.active:
            if component not in COMPONENTS:
                raise ValueError(f"unknown loss component: {component!r}")


def cvar_pathwise_shortfall(path, *, floor=FLOOR, alpha=0.95):
    """CVaR_alpha of the pathwise max shortfall ``[F - min_t V_t]_+``.

    The shortfall of a path is its worst dip below the floor. CVaR
    averages the worst ``(1 - alpha)`` fraction of paths, so only
    the tail moves it: raising a non-tail shortfall leaves the value
    unchanged, and raising a tail shortfall moves it one-for-one.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    shortfall = torch.relu(floor - path.min(dim=1).values)
    k = max(1, math.ceil((1.0 - alpha) * shortfall.numel()))
    return torch.topk(shortfall, k).values.mean()


def pathwise_drawdowns(path):
    """Max drawdown of each path as a fraction of its running peak.

    For each path, the running peak is the maximum wealth seen so
    far; the drawdown at a step is (peak - wealth) / peak, and the
    per-path value is its maximum. The fraction is scale-free, so
    it is comparable across paths with different wealth levels.
    """
    peak = torch.cummax(path, dim=1).values
    dd = (peak - path) / peak.clamp_min(1e-12)
    return dd.max(dim=1).values


def cvar(values, *, alpha=0.95):
    """CVaR_alpha (upper tail mean) of a 1-D tensor of values."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    k = max(1, math.ceil((1.0 - alpha) * values.numel()))
    return torch.topk(values, k).values.mean()


def softmin_path_min(path, temperature):
    """Temperature-smoothed path minimum, a diagnostic, not a floor.

    ``-T * logsumexp(-path / T)``. As ``temperature -> 0`` this
    recovers the exact minimum; at any positive temperature it sits
    strictly below the exact minimum whenever the path has a unique
    minimum, so the shortfall computed from it overstates the exact
    shortfall. The smoothed value is therefore a conservative
    surrogate: a positive smoothed shortfall does not prove a breach,
    and the gap to the exact minimum is the diagnostic.
    """
    if temperature <= 0:
        raise ValueError(
            f"temperature must be positive, got {temperature}"
        )
    return -temperature * torch.logsumexp(-path / temperature, dim=1)


def protected_log_utility(wealth, *, eps=1e-8):
    """Downside-protected log utility with exact nonpositive handling.

    Returns ``(utility, below_eps)`` where ``below_eps`` flags
    exactly the entries that used the extension. Above ``eps`` the
    utility is ``log(wealth)``. At or below ``eps`` it continues
    with the tangent line to log at ``eps``::

        log(eps) + (wealth - eps) / eps

    which meets log exactly at the join in both value and slope, so
    the function is smooth and finite for every real wealth,
    including zero and negative values. Nothing is silently clamped
    to a positive floor: the flag says which paths were extended.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    below = wealth <= eps
    linear = math.log(eps) + (wealth - eps) / eps
    utility = torch.where(below, linear, torch.log(wealth.clamp_min(eps)))
    return utility, below


def pathwise_loss(
    v_terminal,
    path=None,
    *,
    config=None,
    weight_path=None,
    cum_fees=None,
    crash_weights=None,
    v0=V0,
):
    """The R2 loss family on one batch of paths.

    ``v_terminal`` is the (B,) terminal wealth; ``path`` is the
    (B, T+1) wealth path including the initial point, when the
    anytime and drawdown terms are needed. ``weight_path`` is an
    optional per-path, per-step weight on the anytime shortfall
    (default uniform); ``cum_fees`` is the (B,) cumulative executed
    fees; ``crash_weights`` is an optional per-path multiplier on
    the shortfall terms (the impA crash weighting).

    Returns ``(total, components)`` where ``components`` maps every
    component name to its (weighted) value, so each term can be read
    off separately: the total is the sum of the active weighted
    components, never a black box.
    """
    cfg = config if config is not None else ObjectiveConfig()
    floor = cfg.floor
    active = set(cfg.active)

    components = {}
    total = torch.zeros((), dtype=v_terminal.dtype)

    if "neg_expected_terminal_wealth" in active:
        if cfg.utility_mode == "log_utility":
            utility, below = protected_log_utility(
                v_terminal, eps=cfg.log_eps
            )
            term = -utility.mean()
            components["neg_expected_terminal_wealth"] = term
            components["log_utility_below_eps"] = below.sum().to(
                v_terminal.dtype
            )
        else:
            term = -v_terminal.mean()
            components["neg_expected_terminal_wealth"] = term
        total = total + term

    if "terminal_shortfall" in active:
        sf = torch.relu(floor - v_terminal)
        if crash_weights is not None:
            sf = crash_weights * sf
        term = cfg.lambda_terminal * sf.mean()
        components["terminal_shortfall"] = term
        total = total + term

    if path is not None and "anytime_shortfall" in active:
        if cfg.softmin_temperature is None:
            path_min = path.min(dim=1).values
            components["anytime_shortfall_exact"] = torch.relu(
                floor - path_min
            ).mean()
        else:
            path_min = softmin_path_min(path, cfg.softmin_temperature)
            components["anytime_shortfall_exact"] = torch.relu(
                floor - path.min(dim=1).values
            ).mean()
        sf = torch.relu(floor - path_min)
        if weight_path is not None:
            sf = (weight_path * sf.unsqueeze(1)).mean(dim=1)
        if crash_weights is not None:
            sf = crash_weights * sf
        term = cfg.lambda_anytime * sf.mean()
        components["anytime_shortfall"] = term
        total = total + term

    if path is not None and "drawdown_risk" in active:
        if cfg.drawdown_mode == "drawdown":
            risk_values = pathwise_drawdowns(path)
        else:
            risk_values = torch.relu(floor - path.min(dim=1).values)
        term = cfg.lambda_drawdown * cvar(
            risk_values, alpha=cfg.cvar_alpha
        )
        components["drawdown_risk"] = term
        total = total + term

    if "executed_costs" in active:
        if cum_fees is None:
            costs = torch.zeros((), dtype=v_terminal.dtype)
        else:
            costs = cum_fees.mean() / v0
        term = cfg.lambda_costs * costs
        components["executed_costs"] = term
        total = total + term

    return total, components


def ablation_configs(floor=FLOOR, penalty=STANDARD_PENALTY):
    """The loss family introduced one component at a time.

    Four steps, in order: terminal shortfall only (the impA
    baseline, zero anytime/drawdown/cost weight); the anytime term
    added; the drawdown-risk term added; the full family with
    executed costs. Each step adds exactly one weighted component
    to the total, so the contribution of each term is attributable.
    """
    zero = ObjectiveConfig(
        lambda_terminal=penalty,
        lambda_anytime=0.0,
        lambda_drawdown=0.0,
        lambda_costs=0.0,
        floor=floor,
    )
    anytime = ObjectiveConfig(
        lambda_terminal=penalty,
        lambda_anytime=penalty,
        lambda_drawdown=0.0,
        lambda_costs=0.0,
        floor=floor,
    )
    drawdown = ObjectiveConfig(
        lambda_terminal=penalty,
        lambda_anytime=penalty,
        lambda_drawdown=penalty,
        lambda_costs=0.0,
        floor=floor,
    )
    full = ObjectiveConfig(
        lambda_terminal=penalty,
        lambda_anytime=penalty,
        lambda_drawdown=penalty,
        lambda_costs=1.0,
        floor=floor,
    )
    return [
        ("terminal_only", zero),
        ("+anytime", anytime),
        ("+drawdown", drawdown),
        ("full", full),
    ]


def lexicographic_rank(candidates, *, breach_tol=1e-12):
    """Constraint-first ranking of candidate result dicts.

    Each candidate carries ``mean_terminal``,
    ``p_breach_anytime`` and ``mean_anytime_shortfall``. The order
    is lexicographic: first by anytime breach probability (within
    ``breach_tol``), then by mean anytime shortfall (within
    ``breach_tol``), then by mean terminal wealth descending. A
    candidate that is richer but breachier never outranks a safer
    one; wealth decides only among equally safe candidates.

    Returns the indices of ``candidates`` in best-first order.
    """
    def key(item):
        idx, cand = item
        return (
            round(cand["p_breach_anytime"] / breach_tol)
            if breach_tol > 0 else cand["p_breach_anytime"],
            round(cand["mean_anytime_shortfall"] / breach_tol)
            if breach_tol > 0 else cand["mean_anytime_shortfall"],
            -cand["mean_terminal"],
            idx,
        )
    order = sorted(enumerate(candidates), key=key)
    return [idx for idx, _ in order]


def wealth_only_rank(candidates):
    """Ranking by mean terminal wealth alone, the comparator.

    Kept so the lexicographic ranking can be shown to differ from
    a wealth-only ranking whenever safety and wealth disagree. A
    loss family that ranks candidates solely by mean wealth has not
    expressed risk at all.
    """
    order = sorted(
        range(len(candidates)),
        key=lambda i: (-candidates[i]["mean_terminal"], i),
    )
    return order


def pareto_frontier(cells):
    """Growth-risk frontier: cells not dominated on both axes.

    Each cell carries ``mean_terminal`` (higher is better) and
    ``mean_anytime_shortfall`` (lower is better). A cell is kept
    when no other cell is at least as good on both axes and
    strictly better on one. Dominated cells are dropped, so the
    frontier is the set of genuine trade-offs.
    """
    frontier = []
    for cell in cells:
        dominated = any(
            other is not cell
            and other["mean_terminal"] >= cell["mean_terminal"]
            and other["mean_anytime_shortfall"]
            <= cell["mean_anytime_shortfall"]
            and (
                other["mean_terminal"] > cell["mean_terminal"]
                or other["mean_anytime_shortfall"]
                < cell["mean_anytime_shortfall"]
            )
            for other in cells
        )
        if not dominated:
            frontier.append(cell)
    return frontier
