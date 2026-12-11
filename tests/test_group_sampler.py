"""R6 part 1: regime groups, group sampler and robust objectives.

Part 1 builds the source contract (immutable partitions, a
deterministic group-balanced sampler, adversarial regime variants
and worst-group objectives) plus a baseline capture on a small
deterministic fixture. No performance claim is made: the fixture
numbers are reported as measured and support no claim about real
markets.

Every check below is an independent oracle: hashes are recomputed
in the test from ``hashlib`` and ``json``, intersections are
brute-force set operations, group means and worst-group picks are
recomputed with plain Python loops, variant transforms are
recomputed element by element, and DRO weights are recomputed from
the softmax formula. No test re-runs an implementation helper and
calls the result a check.
"""

import dataclasses
import hashlib
import json

import numpy as np
import pytest
import torch

from dhl.training.objectives import ObjectiveConfig
from dhl.training.regime_groups import (
    RegimePartition,
    adversarial_variants,
    canonical_partition,
    check_disjoint,
    group_sampler,
    partition_hash,
    sampler_counts,
    train_test_split,
    worst_group_report,
)
from dhl.training.robust_objectives import (
    dro_weights,
    group_mean_losses,
    robust_objective,
    robust_pathwise_loss,
    worst_group_loss,
)


def _partition():
    return canonical_partition(
        ("calm", "crash", "gap"),
        ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)),
    )


def _independent_hash(groups, scenario_ids):
    payload = {
        "groups": list(groups),
        "scenario_ids": [sorted(ids) for ids in scenario_ids],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()


# --- partitions ------------------------------------------------------------


def test_stage3_neural_cppi_6_part_1_partition_immutable():
    part = _partition()
    assert isinstance(part, RegimePartition)
    with pytest.raises(dataclasses.FrozenInstanceError):
        part.groups = ("other",)
    with pytest.raises(AttributeError):
        part.scenario_ids[0].append(99)
    with pytest.raises(AttributeError):
        part.groups.append("other")


def test_stage3_neural_cppi_6_part_1_partition_hash_independent():
    part = _partition()
    expect = _independent_hash(part.groups, part.scenario_ids)
    assert part.partition_hash == expect
    assert partition_hash(part.groups, part.scenario_ids) == expect
    tampered = canonical_partition(
        ("calm", "crash", "gap"),
        ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 13)),
    )
    assert tampered.partition_hash != expect


def test_stage3_neural_cppi_6_part_1_partition_refuses_bad_input():
    with pytest.raises(ValueError):
        canonical_partition(("a", "b"), ((1, 2),))
    with pytest.raises(ValueError):
        canonical_partition(("a", "b"), ((1, 2), (2, 3)))
    with pytest.raises(ValueError):
        canonical_partition(("a", "a"), ((1,), (2,)))
    with pytest.raises(ValueError):
        canonical_partition(("a",), ((),))


def test_stage3_neural_cppi_6_part_1_train_test_split_disjoint():
    part = _partition()
    train, test = train_test_split(part, ("crash",))
    train_ids = [i for ids in train.scenario_ids for i in ids]
    test_ids = [i for ids in test.scenario_ids for i in ids]
    assert set(train_ids) & set(test_ids) == set()
    assert sorted(train_ids + test_ids) == list(range(1, 13))
    assert len(train_ids) + len(test_ids) == 12
    assert len(set(train_ids)) == len(train_ids)
    assert len(set(test_ids)) == len(test_ids)
    assert train.groups == ("calm", "gap")
    assert test.groups == ("crash",)
    assert check_disjoint(train_ids, test_ids) is True
    assert train.partition_hash != part.partition_hash
    assert test.partition_hash != part.partition_hash


def test_stage3_neural_cppi_6_part_1_train_test_split_refuses():
    part = _partition()
    with pytest.raises(ValueError):
        train_test_split(part, ())
    with pytest.raises(ValueError):
        train_test_split(part, ("calm", "crash", "gap"))
    with pytest.raises(ValueError):
        train_test_split(part, ("no_such_group",))
    with pytest.raises(ValueError):
        check_disjoint([1, 2], [2, 3])


# --- sampler -----------------------------------------------------------------


def test_stage3_neural_cppi_6_part_1_sampler_balanced_deterministic():
    part = _partition()
    first = group_sampler(part, 10, seed=11)
    second = group_sampler(part, 10, seed=11)
    assert first == second
    counts = sampler_counts(first, part)
    assert sorted(counts) == ["calm", "crash", "gap"]
    assert sum(counts.values()) == 10
    assert max(counts.values()) - min(counts.values()) <= 1
    third = group_sampler(part, 10, seed=12)
    assert third != first


def test_stage3_neural_cppi_6_part_1_sampler_covers_every_group():
    part = _partition()
    draws = group_sampler(part, 3, seed=5)
    counts = sampler_counts(draws, part)
    assert all(v >= 1 for v in counts.values())
    assert group_sampler(part, 0, seed=5) == []
    with pytest.raises(ValueError):
        group_sampler(part, -1, seed=5)


# --- adversarial variants ------------------------------------------------------


def _scenarios():
    rng = np.random.default_rng(4)
    return {
        i: rng.normal(0.001, 0.01, size=21)
        for i in range(1, 7)
    }


def test_stage3_neural_cppi_6_part_1_variants_same_counts_deterministic():
    scenarios = _scenarios()
    variants = adversarial_variants(
        scenarios, ("baseline", "crash", "calm", "gap"))
    assert set(variants) == {"baseline", "crash", "calm", "gap"}
    for name, variant in variants.items():
        assert set(variant) == set(scenarios)
        for sid, rets in variant.items():
            assert len(rets) == 21
            assert np.all(np.isfinite(rets))
    again = adversarial_variants(
        scenarios, ("baseline", "crash", "calm", "gap"))
    for name in variants:
        for sid in scenarios:
            assert np.array_equal(variants[name][sid],
                                  again[name][sid])


def test_stage3_neural_cppi_6_part_1_variants_match_hand_transform():
    scenarios = _scenarios()
    variants = adversarial_variants(
        scenarios, ("baseline", "crash", "calm", "gap"))
    for sid, rets in scenarios.items():
        assert np.array_equal(variants["baseline"][sid], rets)
        expect_crash = np.where(rets < 0, 2.0 * rets, rets)
        assert np.array_equal(variants["crash"][sid], expect_crash)
        assert np.array_equal(variants["calm"][sid], 0.5 * rets)
        expect_gap = rets.copy()
        expect_gap[len(rets) // 2] -= 0.05
        assert np.array_equal(variants["gap"][sid], expect_gap)
    with pytest.raises(ValueError):
        adversarial_variants(scenarios, ("baseline", "unknown"))
    with pytest.raises(ValueError):
        adversarial_variants({}, ("baseline",))


# --- robust objectives ---------------------------------------------------------


def test_stage3_neural_cppi_6_part_1_worst_group_matches_hand_math():
    losses = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 10.0, 12.0], dtype=torch.float64)
    group_index = [0, 0, 1, 1, 2, 2]
    groups = ("calm", "crash", "gap")
    means = group_mean_losses(losses, group_index, groups)
    expect = {}
    for g in range(3):
        vals = [float(losses[i]) for i in range(6)
                if group_index[i] == g]
        expect[groups[g]] = sum(vals) / len(vals)
    assert means == pytest.approx(expect)
    worst, value = worst_group_loss(losses, group_index, groups)
    assert worst == "gap"
    assert value == pytest.approx(11.0)
    total, comp = robust_objective(
        losses, group_index, groups, mode="worst_group")
    assert total == pytest.approx(11.0)
    assert comp["worst_group"] == "gap"
    assert comp["per_group"] == pytest.approx(expect)
    total_mean, _ = robust_objective(
        losses, group_index, groups, mode="mean")
    assert total_mean == pytest.approx(float(losses.mean()))
    assert total_mean < total


def test_stage3_neural_cppi_6_part_1_dro_weights_shift_to_worse_group():
    group_losses = {"calm": 1.0, "crash": 5.0, "gap": 2.0}
    weights = dro_weights(group_losses, eta=0.5)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["crash"] > weights["gap"] > weights["calm"]
    mean_loss = sum(group_losses.values()) / 3.0
    raw = {g: np.exp(0.5 * (v - mean_loss))
           for g, v in group_losses.items()}
    total = sum(raw.values())
    for g in group_losses:
        assert weights[g] == pytest.approx(raw[g] / total)
    total_dro, comp = robust_objective(
        torch.tensor([1.0, 5.0, 2.0], dtype=torch.float64),
        [0, 1, 2], ("calm", "crash", "gap"),
        mode="dro", dro_eta=0.5)
    assert comp["group_weights"] == pytest.approx(weights)
    assert total_dro == pytest.approx(
        sum(weights[g] * group_losses[g] for g in group_losses))


def test_stage3_neural_cppi_6_part_1_robust_objective_refuses():
    losses = torch.tensor([1.0, 2.0], dtype=torch.float64)
    with pytest.raises(ValueError):
        robust_objective(losses, [0, 1], ("a", "b"), mode="nope")
    with pytest.raises(ValueError):
        robust_objective(losses, [0], ("a", "b"))
    bad = torch.tensor([1.0, float("nan")], dtype=torch.float64)
    with pytest.raises(ValueError):
        robust_objective(bad, [0, 1], ("a", "b"))


def test_stage3_neural_cppi_6_part_1_robust_pathwise_loss_hand_check():
    torch.manual_seed(0)
    v_terminal = torch.tensor(
        [101.0, 99.0, 95.0, 90.0, 105.0, 80.0],
        dtype=torch.float64)
    path = torch.tensor([
        [100.0, 101.0, 101.0],
        [100.0, 99.5, 99.0],
        [100.0, 96.0, 95.0],
        [100.0, 91.0, 90.0],
        [100.0, 104.0, 105.0],
        [100.0, 85.0, 80.0],
    ], dtype=torch.float64)
    group_index = [0, 0, 1, 1, 2, 2]
    groups = ("calm", "crash", "gap")
    config = ObjectiveConfig(
        lambda_terminal=30.0, lambda_anytime=30.0,
        lambda_drawdown=0.0, lambda_costs=0.0)
    total, comp = robust_pathwise_loss(
        v_terminal, path, group_index, groups, config=config)
    floor = 90.0
    expect_per_path = []
    for v, row in zip(v_terminal.tolist(), path.tolist()):
        short_t = max(floor - v, 0.0)
        short_a = max(floor - min(row), 0.0)
        expect_per_path.append(-v + 30.0 * short_t + 30.0 * short_a)
    expect_group = {}
    for g in range(3):
        vals = [expect_per_path[i] for i in range(6)
                if group_index[i] == g]
        expect_group[groups[g]] = sum(vals) / len(vals)
    assert comp["per_group"] == pytest.approx(expect_group)
    assert comp["worst_group"] == "gap"
    assert float(total) == pytest.approx(max(expect_group.values()))
    assert comp["drawdown_risk"] >= 0.0


# --- worst-group report --------------------------------------------------------


def test_stage3_neural_cppi_6_part_1_worst_group_report():
    per_group = {
        "calm": {"n": 8, "mean_terminal_wealth": 101.0,
                 "mean_shortfall": 0.0, "breach_count": 0},
        "crash": {"n": 8, "mean_terminal_wealth": 96.0,
                  "mean_shortfall": 1.5, "breach_count": 3},
        "gap": {"n": 8, "mean_terminal_wealth": 98.0,
                "mean_shortfall": 0.4, "breach_count": 1},
    }
    report = worst_group_report(per_group)
    assert report["worst_group"] == "crash"
    assert report["groups"]["crash"]["mean_shortfall"] == 1.5
    assert report["synthetic"] is True
    assert "no synthetic-to-real extrapolation" in report["note"]
    assert report["n_total"] == 24
    with pytest.raises(ValueError):
        worst_group_report({
            "calm": {"n": 0, "mean_terminal_wealth": 101.0,
                     "mean_shortfall": 0.0, "breach_count": 0},
        })
    with pytest.raises(ValueError):
        worst_group_report({
            "calm": {"n": 8, "mean_terminal_wealth": 101.0,
                     "mean_shortfall": 0.0, "breach_count": 9},
        })


# --- baseline capture ----------------------------------------------------------


def _fixture_wealth_paths():
    rng = np.random.default_rng(6)
    groups = {}
    specs = {
        "calm": (0.001, 0.005),
        "crash": (-0.004, 0.02),
        "gap": (0.001, 0.01),
    }
    for name, (mu, sigma) in specs.items():
        rets = rng.normal(mu, sigma, size=(8, 21))
        if name == "gap":
            rets[:, 10] -= 0.08
        wealth = np.empty((8, 22))
        wealth[:, 0] = 100.0
        wealth[:, 1:] = 100.0 * np.exp(np.cumsum(rets, axis=1))
        groups[name] = wealth
    return groups


def test_stage3_neural_cppi_6_part_1_baseline_capture_reports_worst_group():
    groups = _fixture_wealth_paths()
    group_names = ("calm", "crash", "gap")
    v_terminal = torch.tensor(
        np.concatenate([groups[g][:, -1] for g in group_names]),
        dtype=torch.float64)
    path = torch.tensor(
        np.concatenate([groups[g] for g in group_names]),
        dtype=torch.float64)
    group_index = []
    for i, g in enumerate(group_names):
        group_index += [i] * 8
    config = ObjectiveConfig(
        lambda_terminal=30.0, lambda_anytime=30.0)
    total, comp = robust_pathwise_loss(
        v_terminal, path, group_index, group_names, config=config)
    per_group = {}
    for i, g in enumerate(group_names):
        v = v_terminal.numpy()[np.array(group_index) == i]
        short = np.maximum(90.0 - path.numpy()[np.array(group_index) == i].min(axis=1), 0.0)
        per_group[g] = {
            "n": 8,
            "mean_terminal_wealth": float(v.mean()),
            "mean_shortfall": float(short.mean()),
            "breach_count": int((v < 90.0).sum()),
        }
    report = worst_group_report(per_group)
    assert report["worst_group"] == "crash"
    assert comp["worst_group"] == "crash"
    assert per_group["crash"]["mean_shortfall"] > \
        per_group["calm"]["mean_shortfall"]
    assert per_group["crash"]["mean_shortfall"] > \
        per_group["gap"]["mean_shortfall"]
    assert report["n_total"] == 24
    assert float(total) == pytest.approx(
        comp["per_group"]["crash"])
