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

from dhl.experiments.cppi_learned import (
    V0,
    _learned_weight_fn,
    rollout,
    seeded_policy,
)
from dhl.training.objectives import (
    ObjectiveConfig,
    pathwise_loss,
    protected_log_utility,
)
from dhl.training.regime_groups import (
    per_group_metrics,
    update_dro_weights,
    worst_group_report,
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


def differentiable_robust_loss(per_path_loss, group_index, groups,
                               mode="worst_group", dro_eta=0.1,
                               group_weights=None):
    """Differentiable aggregation of per-path losses across groups.

    The reporting aggregation :func:`robust_objective` returns a
    plain float, which cannot carry a gradient. This twin keeps the
    same values and the same modes but returns a tensor: under
    ``worst_group`` the total is the maximum of the per-group mean
    losses (so the gradient flows only to the worst group's paths),
    under ``mean`` the overall mean, and under ``dro`` the weighted
    sum of group means with the given ``group_weights`` (or weights
    recomputed from the current detached group means when none are
    given). ``components`` carries the per-group means, the worst
    group and its loss, the overall mean, the group weights (a dict
    only under ``mode="dro"``, else None), and the mode.
    """
    if mode not in MODES:
        raise ValueError(
            f"unknown mode {mode!r}; expected one of {MODES}")
    losses = _as_float_tensor(per_path_loss)
    groups, index = _check_groups(
        group_index, groups, len(losses))
    means = {}
    tensors = []
    for g, name in enumerate(groups):
        mask = torch.tensor(
            [i == g for i in index], dtype=torch.bool)
        mean_g = losses[mask].mean()
        means[name] = float(mean_g.detach())
        tensors.append(mean_g)
    stacked = torch.stack(tensors)
    worst = max(means, key=lambda g: means[g])
    worst_value = means[worst]
    mean_value = float(losses.mean().detach())
    weights = None
    if mode == "worst_group":
        total = stacked.max()
    elif mode == "mean":
        total = losses.mean()
    else:
        if group_weights is None:
            weights = dro_weights(means, eta=dro_eta)
        else:
            if set(group_weights) != set(groups):
                raise ValueError(
                    "group_weights must name the same groups")
            weights = {g: float(group_weights[g]) for g in groups}
            if any(w < 0.0 for w in weights.values()):
                raise ValueError("group_weights must be nonnegative")
            if sum(weights.values()) <= 0.0:
                raise ValueError(
                    "group_weights must sum to a positive value")
        total = sum(weights[g] * tensors[i]
                    for i, g in enumerate(groups))
    components = {
        "per_group": means,
        "worst_group": worst,
        "worst_group_loss": worst_value,
        "mean_loss": mean_value,
        "group_weights": weights,
        "mode": mode,
    }
    return total, components


def train_robust_cppi_policy(policy, group_samplers, horizon_days,
                             n_epochs=20, batch_size=64, lr=1e-3,
                             mode="worst_group", dro_eta=0.1,
                             config=None, seed=7, cost_rate=0.0):
    """Train a CPPI policy against a robust group objective.

    ``group_samplers`` maps each regime group to a sampler
    ``sampler(n, seed)`` returning ``(n, horizon_days + 1)`` price
    paths. Every epoch draws exactly ``batch_size`` paths from
    every group, so each adversarial regime variant is compared
    with the same scenario counts under the same deterministic
    controls, and the policy is optimized on the aggregated robust
    loss (:func:`differentiable_robust_loss`) of the correctly
    signed R2 per-path losses. Under ``mode="dro"`` the group
    weights start uniform and are updated after each epoch with
    :func:`update_dro_weights` from the detached group means, so
    worse groups gain weight next round. Returns the per-epoch
    history: total, per-group means, worst group, group weights
    and per-group draw counts. The final holdout is never drawn
    here: only the train groups in ``group_samplers`` are sampled.
    """
    if mode not in MODES:
        raise ValueError(
            f"unknown mode {mode!r}; expected one of {MODES}")
    if not group_samplers:
        raise ValueError("group_samplers must not be empty")
    n_epochs = int(n_epochs)
    batch_size = int(batch_size)
    if n_epochs < 0:
        raise ValueError(f"n_epochs must be nonnegative, got {n_epochs}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    horizon_days = int(horizon_days)
    if horizon_days <= 0:
        raise ValueError(
            f"horizon_days must be positive, got {horizon_days}")
    cfg = config if config is not None else ObjectiveConfig()
    groups = tuple(str(g) for g in group_samplers)
    torch.manual_seed(int(seed))
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(lr))
    weights = {g: 1.0 / len(groups) for g in groups}
    history = []
    for epoch in range(n_epochs):
        parts = []
        group_index = []
        for i, g in enumerate(groups):
            s_np = np.asarray(
                group_samplers[g](batch_size, int(seed) + epoch),
                dtype=np.float32)
            if s_np.ndim != 2 or s_np.shape[1] != horizon_days + 1:
                raise ValueError(
                    f"sampler for group {g!r} must return "
                    f"(n, {horizon_days + 1}) price paths, got "
                    f"{s_np.shape}")
            if len(s_np) != batch_size:
                raise ValueError(
                    f"sampler for group {g!r} returned "
                    f"{len(s_np)} paths, expected {batch_size}")
            parts.append(torch.as_tensor(s_np, dtype=torch.float32))
            group_index += [i] * batch_size
        S = torch.cat(parts, dim=0)
        V_T, path = rollout(
            S, _learned_weight_fn(policy), return_path=True,
            cost_rate=float(cost_rate))
        per_path = _per_path_losses(V_T, path, cfg)
        total, comp = differentiable_robust_loss(
            per_path, group_index, groups, mode=mode,
            dro_eta=dro_eta,
            group_weights=weights if mode == "dro" else None)
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        if mode == "dro":
            weights = update_dro_weights(
                weights, comp["per_group"], eta=dro_eta)
        history.append({
            "epoch": epoch + 1,
            "total": float(total.detach()),
            "per_group": comp["per_group"],
            "worst_group": comp["worst_group"],
            "worst_group_loss": comp["worst_group_loss"],
            "mean_loss": comp["mean_loss"],
            "group_weights": (dict(weights) if mode == "dro"
                              else None),
            "counts": {g: batch_size for g in groups},
        })
    return history


def compare_robust_modes(policy_cls, train_samplers, test_samplers,
                         horizon_days, modes=("mean", "worst_group",
                                               "dro"),
                         n_epochs=20, batch_size=64, lr=1e-3,
                         dro_eta=0.1, config=None, seed=7,
                         n_test=None):
    """Compare robust training modes on one held-out regime group.

    Each mode trains a fresh policy from the same seeded
    initialization on the same train-group draws, then evaluates
    once on the held-out test groups, which are never drawn during
    training and never used for tuning. Training and test draws use
    the same per-group scenario count (``batch_size`` for training,
    ``n_test`` or ``batch_size`` for the test), and every draw is
    seeded, so any difference between modes is the objective, not
    the data or the initialization. Returns ``{mode: result}`` where
    each result carries the train/test group names and counts, the
    training history, the held-out per-group metrics, and the
    worst-group report, labelled synthetic on every call: fixture
    numbers support no synthetic-to-real extrapolation.
    """
    modes = tuple(str(m) for m in modes)
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"unknown robust modes: {unknown}")
    if not train_samplers:
        raise ValueError("train_samplers must not be empty")
    if not test_samplers:
        raise ValueError("test_samplers must not be empty")
    if set(train_samplers) & set(test_samplers):
        raise ValueError(
            "train and test samplers must name disjoint groups")
    n_test = batch_size if n_test is None else int(n_test)
    if int(n_test) <= 0:
        raise ValueError(f"n_test must be positive, got {n_test}")
    cfg = config if config is not None else ObjectiveConfig()
    train_groups = tuple(str(g) for g in train_samplers)
    test_groups = tuple(str(g) for g in test_samplers)
    results = {}
    for mode in modes:
        policy = seeded_policy(policy_cls, seed=int(seed))
        history = train_robust_cppi_policy(
            policy, train_samplers, horizon_days,
            n_epochs=n_epochs, batch_size=batch_size, lr=lr,
            mode=mode, dro_eta=dro_eta, config=cfg, seed=int(seed))
        test_parts = []
        test_index = []
        for i, g in enumerate(test_groups):
            s_np = np.asarray(
                test_samplers[g](n_test, int(seed) + 999),
                dtype=np.float32)
            if s_np.ndim != 2 or s_np.shape[1] != horizon_days + 1:
                raise ValueError(
                    f"sampler for group {g!r} must return "
                    f"(n, {horizon_days + 1}) price paths, got "
                    f"{s_np.shape}")
            test_parts.append(torch.as_tensor(s_np, dtype=torch.float32))
            test_index += [i] * len(s_np)
        S_test = torch.cat(test_parts, dim=0)
        with torch.no_grad():
            V_T, path = rollout(
                S_test, _learned_weight_fn(policy),
                return_path=True, cost_rate=0.0)
        metrics = per_group_metrics(
            V_T.numpy(), path.numpy(), test_index, test_groups,
            floor=cfg.floor)
        report = worst_group_report(metrics)
        results[mode] = {
            "train_groups": train_groups,
            "test_groups": test_groups,
            "train_counts": {g: batch_size for g in train_groups},
            "test_counts": {g: n_test for g in test_groups},
            "history": history,
            "test_per_group": metrics,
            "test_report": report,
            "seed": int(seed),
        }
    return results
