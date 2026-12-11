"""Regime groups and deterministic group-balanced sampling (R6).

Part 1 of R6 builds the grouping machinery that robust
optimization trains against. A regime partition assigns every
scenario id to exactly one named group, fixes the assignment at
construction, and carries a hash of the canonical assignment so
any later change is detectable. Training and final-test splits
are disjoint by construction and refused fail-closed on any
overlap. The group sampler draws round-robin across groups from
a seeded shuffle, so every regime variant is compared on the
same scenario counts with the same deterministic controls.
Adversarial variants are fixed transforms of the same scenarios:
same ids, same lengths, same count, so a variant comparison can
never silently change the population it measures.

Nothing here trains a model and nothing here claims a result
about real markets. Fixture numbers produced through these
helpers are synthetic unless the caller labels real data, and
the worst-group report carries that label on every call.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

#: Adversarial regime variants, fixed transforms of the same
#: scenarios. ``baseline`` is the identity. ``crash`` doubles
#: negative daily returns and leaves positive ones alone.
#: ``calm`` halves every daily return. ``gap`` subtracts a fixed
#: 5-point drop at the middle step and touches nothing else.
VARIANT_NAMES = ("baseline", "crash", "calm", "gap")
GAP_SIZE = 0.05


@dataclass(frozen=True)
class RegimePartition:
    """An immutable assignment of scenario ids to named groups.

    ``groups`` and ``scenario_ids`` are tuples aligned by
    position; ``scenario_ids[i]`` holds the ids of ``groups[i]``.
    ``partition_hash`` is the SHA-256 of the canonical JSON of
    the assignment, recomputed independently by
    :func:`partition_hash`.
    """

    groups: tuple[str, ...]
    scenario_ids: tuple[tuple[int, ...], ...]
    partition_hash: str


def partition_hash(groups, scenario_ids):
    """SHA-256 of the canonical partition assignment."""
    payload = {
        "groups": [str(g) for g in groups],
        "scenario_ids": [sorted(int(i) for i in ids)
                         for ids in scenario_ids],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()


def canonical_partition(groups, scenario_ids):
    """Build and validate an immutable regime partition.

    Every scenario id must appear exactly once, every group must
    hold at least one id, group names must be unique, and the two
    sequences must align. Ids are stored sorted within each group.
    """
    groups = tuple(str(g) for g in groups)
    ids = tuple(tuple(sorted(int(i) for i in grp))
                for grp in scenario_ids)
    if len(groups) != len(ids):
        raise ValueError(
            f"groups ({len(groups)}) and scenario id lists "
            f"({len(ids)}) must align")
    if len(set(groups)) != len(groups):
        raise ValueError(f"group names must be unique: {groups}")
    seen = []
    for grp, members in zip(groups, ids):
        if not members:
            raise ValueError(f"group {grp!r} holds no scenarios")
        seen.extend(members)
    if len(set(seen)) != len(seen):
        raise ValueError(
            "scenario ids must appear exactly once across groups")
    return RegimePartition(
        groups=groups,
        scenario_ids=ids,
        partition_hash=partition_hash(groups, ids),
    )


def all_scenario_ids(partition):
    """Every scenario id in the partition, sorted."""
    return tuple(sorted(
        i for ids in partition.scenario_ids for i in ids))


def intersection_size(ids_a, ids_b):
    """Brute-force size of the overlap between two id lists."""
    return len(set(ids_a) & set(ids_b))


def check_disjoint(ids_a, ids_b):
    """Fail closed unless the two id lists share nothing."""
    overlap = intersection_size(ids_a, ids_b)
    if overlap != 0:
        raise ValueError(
            f"id lists overlap on {overlap} scenario(s); "
            "training and test must be disjoint")
    return True


def train_test_split(partition, test_groups):
    """Split a partition into train and test partitions.

    ``test_groups`` must name a nonempty proper subset of the
    partition's groups. The returned partitions carry fresh
    hashes; their scenario ids are disjoint and together cover
    the original ids exactly once.
    """
    test_groups = tuple(str(g) for g in test_groups)
    if not test_groups:
        raise ValueError("test_groups must name at least one group")
    if len(set(test_groups)) != len(test_groups):
        raise ValueError(
            f"test_groups must be unique: {test_groups}")
    unknown = [g for g in test_groups
               if g not in partition.groups]
    if unknown:
        raise ValueError(f"unknown test groups: {unknown}")
    if set(test_groups) == set(partition.groups):
        raise ValueError(
            "test_groups must be a proper subset: holding out "
            "every group leaves nothing to train on")
    train_groups, train_ids = [], []
    test_g, test_i = [], []
    for g, ids in zip(partition.groups, partition.scenario_ids):
        if g in test_groups:
            test_g.append(g)
            test_i.append(ids)
        else:
            train_groups.append(g)
            train_ids.append(ids)
    train = canonical_partition(train_groups, train_ids)
    test = canonical_partition(test_g, test_i)
    check_disjoint(all_scenario_ids(train),
                   all_scenario_ids(test))
    return train, test


def group_sampler(partition, n_draws, seed=0):
    """Draw scenario ids round-robin across groups, deterministically.

    Each group contributes in turn from a seeded shuffle of its
    ids; when a group's shuffled list is exhausted it is
    reshuffled with the same generator and drawing continues.
    The same seed always returns the same draw order, every
    group is represented once per cycle, and the group counts
    after any number of draws differ by at most one.
    """
    n_draws = int(n_draws)
    if n_draws < 0:
        raise ValueError(f"n_draws must be nonnegative, got {n_draws}")
    if n_draws == 0:
        return []
    rng = np.random.default_rng(int(seed))
    queues = []
    for ids in partition.scenario_ids:
        order = list(ids)
        rng.shuffle(order)
        queues.append(order)
    draws = []
    group = 0
    n_groups = len(partition.groups)
    while len(draws) < n_draws:
        if not queues[group]:
            order = list(partition.scenario_ids[group])
            rng.shuffle(order)
            queues[group] = order
        draws.append(queues[group].pop(0))
        group = (group + 1) % n_groups
    return draws


def sampler_counts(draws, partition):
    """Per-group draw counts for a sampler output."""
    id_to_group = {}
    for g, ids in zip(partition.groups, partition.scenario_ids):
        for i in ids:
            id_to_group[i] = g
    counts = {g: 0 for g in partition.groups}
    for i in draws:
        if i not in id_to_group:
            raise ValueError(
                f"drawn id {i} is not in the partition")
        counts[id_to_group[i]] += 1
    return counts


def adversarial_variants(scenarios, variant_names=VARIANT_NAMES):
    """Fixed deterministic transforms of the same scenarios.

    ``scenarios`` maps scenario id to a 1-d array of daily
    returns. Every variant returns the same ids, the same
    lengths and the same count, so variant comparisons never
    change the measured population. Unknown variant names and
    empty or non-finite inputs are refused.
    """
    names = tuple(str(v) for v in variant_names)
    unknown = [v for v in names if v not in VARIANT_NAMES]
    if unknown:
        raise ValueError(f"unknown adversarial variants: {unknown}")
    if not scenarios:
        raise ValueError("scenarios must not be empty")
    clean = {}
    for sid, rets in scenarios.items():
        arr = np.asarray(rets, dtype=float)
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError(
                f"scenario {sid} must be a nonempty 1-d array")
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"scenario {sid} holds non-finite returns")
        clean[sid] = arr
    out = {}
    for name in names:
        variant = {}
        for sid, rets in clean.items():
            if name == "baseline":
                variant[sid] = rets.copy()
            elif name == "crash":
                variant[sid] = np.where(rets < 0, 2.0 * rets, rets)
            elif name == "calm":
                variant[sid] = 0.5 * rets
            elif name == "gap":
                changed = rets.copy()
                changed[len(changed) // 2] -= GAP_SIZE
                variant[sid] = changed
        out[name] = variant
    return out


def worst_group_report(per_group):
    """Report worst-group outcomes from per-group metrics.

    ``per_group`` maps group name to ``n``, ``mean_terminal_wealth``,
    ``mean_shortfall`` and ``breach_count``. The worst group is the
    one with the largest mean shortfall, ties broken by the higher
    breach rate then the lower mean terminal wealth. The report is
    labelled synthetic on every call: fixture numbers support no
    synthetic-to-real extrapolation.
    """
    if not per_group:
        raise ValueError("per_group must not be empty")
    groups = {}
    n_total = 0
    for name, metrics in per_group.items():
        n = int(metrics["n"])
        wealth = float(metrics["mean_terminal_wealth"])
        shortfall = float(metrics["mean_shortfall"])
        breaches = int(metrics["breach_count"])
        if n <= 0:
            raise ValueError(f"group {name!r} must have n > 0")
        if breaches < 0 or breaches > n:
            raise ValueError(
                f"group {name!r} breach_count {breaches} is "
                f"outside [0, {n}]")
        for value, label in ((wealth, "mean_terminal_wealth"),
                             (shortfall, "mean_shortfall")):
            if not np.isfinite(value):
                raise ValueError(
                    f"group {name!r} {label} is not finite")
        if shortfall < 0.0:
            raise ValueError(
                f"group {name!r} mean_shortfall must be nonnegative")
        groups[str(name)] = {
            "n": n,
            "mean_terminal_wealth": wealth,
            "mean_shortfall": shortfall,
            "breach_count": breaches,
            "breach_rate": breaches / n,
        }
        n_total += n

    def worst_key(item):
        _name, m = item
        return (m["mean_shortfall"], m["breach_rate"],
                -m["mean_terminal_wealth"])

    worst = max(groups.items(), key=worst_key)[0]
    return {
        "worst_group": worst,
        "groups": groups,
        "n_total": n_total,
        "synthetic": True,
        "note": "Fixture numbers only; no synthetic-to-real "
                "extrapolation.",
    }


def per_group_metrics(v_terminal, path, group_index, groups,
                      floor=90.0):
    """Per-group wealth metrics from terminal wealth and paths.

    ``v_terminal`` is one terminal wealth per path and ``path`` the
    matching wealth paths; ``group_index`` aligns each path with a
    group in ``groups``. Returns ``{group: {"n",
    "mean_terminal_wealth", "mean_shortfall", "breach_count"}}``
    in the shape :func:`worst_group_report` consumes, where the
    shortfall is the mean of ``max(floor - path minimum, 0)`` and a
    breach is terminal wealth below the floor. Inputs are refused
    fail-closed on any misalignment, empty group, or non-finite
    value, so a metric can never silently drop a path.
    """
    v = np.asarray(v_terminal, dtype=float)
    p = np.asarray(path, dtype=float)
    if v.ndim != 1:
        raise ValueError("v_terminal must be a 1-d sequence")
    if p.ndim != 2 or len(p) != len(v):
        raise ValueError(
            "path must be a (batch, T) array aligned with "
            "v_terminal")
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(p)):
        raise ValueError("v_terminal and path must be finite")
    groups, index = _check_group_index(group_index, groups, len(v))
    out = {}
    for g, name in enumerate(groups):
        rows = [i for i in range(len(v)) if index[i] == g]
        wealth = v[rows]
        short = np.maximum(float(floor) - p[rows].min(axis=1), 0.0)
        out[name] = {
            "n": len(rows),
            "mean_terminal_wealth": float(wealth.mean()),
            "mean_shortfall": float(short.mean()),
            "breach_count": int((wealth < float(floor)).sum()),
        }
    return out


def _check_group_index(group_index, groups, n_paths):
    """Validate a group index against named groups (shared helper)."""
    groups = tuple(str(g) for g in groups)
    if not groups:
        raise ValueError("groups must not be empty")
    if len(set(groups)) != len(groups):
        raise ValueError(f"group names must be unique: {groups}")
    index = [int(i) for i in group_index]
    if len(index) != n_paths:
        raise ValueError(
            f"group_index ({len(index)}) must align with the "
            f"{n_paths} paths")
    if any(i < 0 or i >= len(groups) for i in index):
        raise ValueError("group_index holds an out-of-range group")
    for g in range(len(groups)):
        if g not in index:
            raise ValueError(
                f"group {groups[g]!r} holds no paths")
    return groups, index


def update_dro_weights(prev_weights, group_losses, eta=0.1):
    """One online DRO weight update across rounds.

    Each group's weight is multiplied by ``exp(eta * (loss - mean
    loss))`` and the weights are renormalized to sum 1, so worse
    groups gain weight next round and better groups lose it. With
    ``eta == 0`` the weights are unchanged. This is the round-by-round
    update; :func:`dhl.training.robust_objectives.dro_weights`
    instead recomputes weights from scratch from one loss snapshot.
    """
    eta = float(eta)
    if not eta >= 0.0:
        raise ValueError(f"eta must be nonnegative, got {eta}")
    if set(prev_weights) != set(group_losses):
        raise ValueError(
            "prev_weights and group_losses must name the same groups")
    if not prev_weights:
        raise ValueError("prev_weights must not be empty")
    losses = {g: float(v) for g, v in group_losses.items()}
    prev = {g: float(v) for g, v in prev_weights.items()}
    if not all(np.isfinite(v) for v in losses.values()):
        raise ValueError("group losses must be finite")
    if any(v < 0.0 for v in prev.values()):
        raise ValueError("prev_weights must be nonnegative")
    if sum(prev.values()) <= 0.0:
        raise ValueError("prev_weights must sum to a positive value")
    mean_loss = sum(losses.values()) / len(losses)
    raw = {g: prev[g] * float(np.exp(eta * (losses[g] - mean_loss)))
           for g in losses}
    total = sum(raw.values())
    return {g: float(w / total) for g, w in raw.items()}
