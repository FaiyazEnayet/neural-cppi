"""Worst-group and group-DRO objectives (R6 part 1).

The per-path losses aggregated here are the correctly signed
R2 family from ``dhl.training.objectives``: terminal shortfall
and anytime shortfall enter a minimization loss with positive
weights, and the per-path loss is ``-V_T`` plus those penalties
(plus executed costs when a fee ledger is supplied). The
drawdown-risk term of that family is a batch CVaR statistic, not
a per-path quantity, so it is reported alongside the robust
aggregation rather than folded into it: the robust objective
aggregates per-path losses, and the batch drawdown risk is
carried in the components for the record.

Aggregation modes:

- ``worst_group``: the largest group mean loss. Optimizing it
  prices the worst regime, not the average one.
- ``mean``: the ordinary mean over all paths, for comparison.
- ``dro``: the exponentiated group weighting of group DRO
  (weights ``exp(eta * (loss - mean loss))``, renormalized), so
  worse groups carry more weight next round.

Every input is checked fail-closed: losses must be finite,
group indices must align with the losses, and every named
group must hold at least one path. No mode here claims a safety
gain; a worst-group number on fixture paths is a fixture
number, not evidence about real markets.
"""

from __future__ import annotations

import numpy as np
import torch

from dhl.experiments.cppi_learned import V0
from dhl.training.objectives import (
    ObjectiveConfig,
    pathwise_loss,
    protected_log_utility,
)

MODES = ("worst_group", "mean", "dro")


def _as_float_tensor(values):
    tensor = torch.as_tensor(values, dtype=torch.float64)
    if tensor.ndim != 1:
        raise ValueError("per-path losses must be a 1-d sequence")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("per-path losses must be finite")
    return tensor


def _check_groups(group_index, groups, n_paths):
    groups = tuple(str(g) for g in groups)
    if not groups:
        raise ValueError("groups must not be empty")
    if len(set(groups)) != len(groups):
        raise ValueError(f"group names must be unique: {groups}")
    index = [int(i) for i in group_index]
    if len(index) != n_paths:
        raise ValueError(
            f"group_index ({len(index)}) must align with the "
            f"{n_paths} per-path losses")
    if any(i < 0 or i >= len(groups) for i in index):
        raise ValueError("group_index holds an out-of-range group")
    for g in range(len(groups)):
        if g not in index:
            raise ValueError(
                f"group {groups[g]!r} holds no paths")
    return groups, index


def group_mean_losses(per_path_loss, group_index, groups):
    """Mean per-path loss within each named group."""
    losses = _as_float_tensor(per_path_loss)
    groups, index = _check_groups(
        group_index, groups, len(losses))
    out = {}
    for g, name in enumerate(groups):
        mask = torch.tensor(
            [i == g for i in index], dtype=torch.bool)
        out[name] = float(losses[mask].mean())
    return out


def worst_group_loss(per_path_loss, group_index, groups):
    """The worst group and its mean loss."""
    means = group_mean_losses(per_path_loss, group_index, groups)
    worst = max(means, key=lambda g: means[g])
    return worst, means[worst]


def dro_weights(group_losses, eta=0.1):
    """Exponentiated group weights, renormalized to sum 1.

    Groups with higher loss gain weight; equal losses keep
    uniform weights. ``eta`` is the step size.
    """
    eta = float(eta)
    if not eta >= 0.0:
        raise ValueError(f"eta must be nonnegative, got {eta}")
    names = sorted(group_losses)
    if not names:
        raise ValueError("group_losses must not be empty")
    losses = np.array([float(group_losses[g]) for g in names])
    if not np.all(np.isfinite(losses)):
        raise ValueError("group losses must be finite")
    raw = np.exp(eta * (losses - losses.mean()))
    weights = raw / raw.sum()
    return {g: float(w) for g, w in zip(names, weights)}


def robust_objective(per_path_loss, group_index, groups,
                     mode="worst_group", dro_eta=0.1):
    """Aggregate per-path losses across groups.

    Returns ``(total, components)`` where ``total`` is a float
    and ``components`` carries the per-group means, the worst
    group and its loss, the overall mean, and the group weights
    (a dict only under ``mode="dro"``, else None).
    """
    if mode not in MODES:
        raise ValueError(
            f"unknown mode {mode!r}; expected one of {MODES}")
    means = group_mean_losses(per_path_loss, group_index, groups)
    worst, worst_value = worst_group_loss(
        per_path_loss, group_index, groups)
    losses = _as_float_tensor(per_path_loss)
    mean_value = float(losses.mean())
    weights = None
    if mode == "worst_group":
        total = worst_value
    elif mode == "mean":
        total = mean_value
    else:
        weights = dro_weights(means, eta=dro_eta)
        total = sum(weights[g] * means[g] for g in means)
    components = {
        "per_group": means,
        "worst_group": worst,
        "worst_group_loss": worst_value,
        "mean_loss": mean_value,
        "group_weights": weights,
        "mode": mode,
    }
    return float(total), components


def _per_path_losses(v_terminal, path, config, cum_fees=None):
    """Per-path R2 loss, same terms as ``pathwise_loss``.

    ``-V_T`` (or the protected log utility when configured)
    plus the terminal and anytime shortfall penalties and the
    executed-costs term. The batch CVaR drawdown term is not a
    per-path quantity and is excluded here; it is reported by
    :func:`robust_pathwise_loss` from ``pathwise_loss``.
    """
    v = torch.as_tensor(v_terminal, dtype=torch.float64)
    if v.ndim != 1:
        raise ValueError("v_terminal must be a 1-d sequence")
    if not bool(torch.isfinite(v).all()):
        raise ValueError("v_terminal must be finite")
    if config.utility_mode == "log_utility":
        utility, _below = protected_log_utility(
            v, eps=config.utility_eps)
        wealth_term = -utility
    else:
        wealth_term = -v
    per_path = wealth_term + config.lambda_terminal * torch.relu(
        config.floor - v)
    if path is not None:
        p = torch.as_tensor(path, dtype=torch.float64)
        if p.ndim != 2 or len(p) != len(v):
            raise ValueError(
                "path must be a (batch, T) array aligned with "
                "v_terminal")
        if not bool(torch.isfinite(p).all()):
            raise ValueError("path must be finite")
        per_path = per_path + config.lambda_anytime * torch.relu(
            config.floor - p.min(dim=1).values)
    if cum_fees is not None:
        fees = torch.as_tensor(cum_fees, dtype=torch.float64)
        if fees.ndim != 1 or len(fees) != len(v):
            raise ValueError(
                "cum_fees must be a 1-d array aligned with "
                "v_terminal")
        if not bool(torch.isfinite(fees).all()):
            raise ValueError("cum_fees must be finite")
        per_path = per_path + config.lambda_costs * fees / float(V0)
    return per_path


def robust_pathwise_loss(v_terminal, path, group_index, groups,
                         config=None, mode="worst_group",
                         dro_eta=0.1, cum_fees=None):
    """Worst-group aggregation of the R2 pathwise loss.

    Returns ``(total, components)`` where ``total`` is a tensor
    holding the aggregated loss and ``components`` carries the
    per-group mean losses, the worst group, the group weights,
    and the batch drawdown-risk term from ``pathwise_loss`` for
    the record. Only the per-path terms are aggregated; the
    drawdown term is reported, not optimized per path.
    """
    cfg = config if config is not None else ObjectiveConfig()
    v = torch.as_tensor(v_terminal, dtype=torch.float64)
    per_path = _per_path_losses(v, path, cfg, cum_fees=cum_fees)
    total, comp = robust_objective(
        per_path, group_index, groups, mode=mode, dro_eta=dro_eta)
    _batch_total, batch_comp = pathwise_loss(
        v, path, config=cfg, cum_fees=cum_fees)
    comp["drawdown_risk"] = float(batch_comp["drawdown_risk"])
    comp["batch_terminal_shortfall"] = float(
        batch_comp["terminal_shortfall"])
    comp["batch_anytime_shortfall"] = float(
        batch_comp["anytime_shortfall"])
    return torch.tensor(total, dtype=torch.float64), comp
