"""Unit tests for drawdown and floor-breach attribution utilities."""

from __future__ import annotations

import math

import pytest

from dhl.risk.drawdown_attribution import (
    attribute_floor_breaches,
    build_drawdown_report,
    compare_drawdown_reports,
    extract_drawdown_episodes,
    format_drawdown_markdown,
)


def test_monotone_increasing_path_has_no_episodes() -> None:
    report = build_drawdown_report([100.0, 102.0, 105.0, 110.0])
    assert report.n_episodes == 0
    assert report.max_drawdown == 0.0
    assert report.mean_drawdown == 0.0
    assert report.longest_underwater == 0
    assert report.current_underwater == 0
    assert report.median_recovery_steps is None


def test_extracts_recovered_and_unrecovered_episodes() -> None:
    wealth = [100.0, 90.0, 80.0, 95.0, 100.0, 110.0, 99.0, 88.0]
    episodes = extract_drawdown_episodes(wealth)
    assert len(episodes) == 2

    first = episodes[0]
    assert first.peak_index == 0
    assert first.trough_index == 2
    assert first.recovery_index == 4
    assert math.isclose(first.max_drawdown, 0.20)
    assert first.time_to_trough == 2
    assert first.recovery_steps == 2
    assert first.underwater_duration == 4

    second = episodes[1]
    assert second.peak_index == 5
    assert second.trough_index == 7
    assert second.recovery_index is None
    assert math.isclose(second.max_drawdown, 0.20)
    assert second.recovery_steps is None
    assert second.underwater_duration == 2


def test_floor_breach_attribution_sums_components() -> None:
    wealth = [100.0, 92.0, 85.0, 91.0]
    attr = attribute_floor_breaches(
        wealth,
        floor=90.0,
        jump_losses=[0.0, 0.0, 3.0, 0.0],
        drift_losses=[0.0, 0.0, 1.5, 0.0],
        cost_drags=[0.0, 0.0, 0.5, 0.0],
    )
    assert attr.breach_count == 1
    assert attr.first_breach_index == 2
    assert attr.worst_breach_index == 2
    assert math.isclose(attr.worst_shortfall, 5.0)
    assert math.isclose(attr.cumulative_gap_loss, 3.0)
    assert math.isclose(attr.cumulative_drift_loss, 1.5)
    assert math.isclose(attr.cumulative_cost_drag, 0.5)
    assert math.isclose(attr.unattributed_residual, 0.0)


def test_time_varying_floor_and_validation() -> None:
    wealth = [100.0, 95.0, 94.0]
    floors = [90.0, 92.0, 96.0]
    attr = attribute_floor_breaches(wealth, floor=floors)
    assert attr.breach_count == 1
    assert attr.worst_breach_index == 2
    assert math.isclose(attr.worst_shortfall, 2.0)

    with pytest.raises(ValueError, match="must match wealth length"):
        attribute_floor_breaches(wealth, floor=[90.0, 92.0])

    with pytest.raises(TypeError, match="real number"):
        build_drawdown_report([100.0, True])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="strictly positive"):
        build_drawdown_report([100.0, 0.0])


def test_markdown_and_comparison_output() -> None:
    r_a = build_drawdown_report([100.0, 95.0, 100.0], floor=96.0)
    r_b = build_drawdown_report([100.0, 85.0, 90.0], floor=96.0)
    md = format_drawdown_markdown(r_a, title="Strategy A")
    assert "## Strategy A" in md
    assert "Floor breaches" in md

    ranked = compare_drawdown_reports({"B": r_b, "A": r_a})
    assert [row["name"] for row in ranked] == ["A", "B"]
