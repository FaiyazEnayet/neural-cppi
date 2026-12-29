"""Tests for the standardized cross-crisis gap-shock replay bundle."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from dhl.benchmarks.cppi_rules import cash_weight_fn, classic_weight_fn
from dhl.benchmarks.replay_episodes import (
    SOURCE_KIND_SYNTHETIC,
    GapShockEvent,
    ReplayEpisode,
    build_2008_gap_shock_episode,
    build_2020_gap_shock_episode,
    build_2022_gap_shock_episode,
    build_replay_bundle,
    episode_to_dict,
    load_episode_from_json,
)
from dhl.benchmarks.replay_harness import (
    ReplayState,
    classic_cppi_policy,
    constant_weight_policy,
    default_replay_policies,
    format_replay_markdown,
    run_episode_replay,
    run_replay_bundle,
    vol_brake_cppi_policy,
    wrap_dhl_weight_fn,
)
from dhl.risk.drawdown_attribution import DrawdownReport


def _make_custom_episode(
    returns: tuple[float, ...],
    shocks: tuple[GapShockEvent, ...] = (),
    *,
    episode_id: str = "custom",
    rf: float = 0.0,
) -> ReplayEpisode:
    return ReplayEpisode(
        episode_id=episode_id,
        title="Custom test episode",
        profile_year=None,
        source_kind=SOURCE_KIND_SYNTHETIC,
        description="Synthetic fixture for unit tests.",
        returns=returns,
        shock_events=shocks,
        seed=0,
        base_annual_vol=0.0,
        risk_free_rate_daily=rf,
    )


def test_bundle_determinism_and_synthetic_labeling() -> None:
    b1 = build_replay_bundle()
    b2 = build_replay_bundle()
    assert list(b1.keys()) == ["2008_gap_shock", "2020_gap_shock", "2022_gap_shock"]
    for ep_id in b1:
        assert b1[ep_id].source_kind == SOURCE_KIND_SYNTHETIC
        assert b1[ep_id].returns == b2[ep_id].returns
        assert b1[ep_id].shock_events == b2[ep_id].shock_events
        assert "synthetic" in b1[ep_id].description.lower()

    b_shifted = build_replay_bundle(seed_offset=17)
    for ep_id in b1:
        assert b1[ep_id].returns != b_shifted[ep_id].returns
        # Explicit gap-shock events remain intact across seed offsets.
        for ev in b1[ep_id].shock_events:
            assert b_shifted[ep_id].returns[ev.step] == pytest.approx(ev.shock_return)


def test_episode_json_roundtrip(tmp_path: Path) -> None:
    ep = build_2020_gap_shock_episode()
    out = tmp_path / "ep_2020.json"
    out.write_text(json.dumps(episode_to_dict(ep)), encoding="utf-8")
    loaded = load_episode_from_json(out)
    assert loaded == ep


def test_episode_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _make_custom_episode(())

    with pytest.raises(ValueError, match="> -1.0"):
        _make_custom_episode((-1.0,))

    with pytest.raises(ValueError, match="finite"):
        _make_custom_episode((float("nan"),))

    with pytest.raises(ValueError, match="out of range"):
        _make_custom_episode(
            (0.01, -0.02),
            (GapShockEvent(step=5, shock_return=-0.05, label="late"),),
        )

    with pytest.raises(ValueError, match="duplicate shock event"):
        _make_custom_episode(
            (0.01, -0.05),
            (
                GapShockEvent(step=1, shock_return=-0.05, label="a"),
                GapShockEvent(step=1, shock_return=-0.05, label="b"),
            ),
        )


def test_exact_scoring_metrics_hand_calculated() -> None:
    # Step 0: buy 100% risky at 0 bps cost, return -20% -> V = 80.0 (floor 85.0, shortfall 5.0)
    # Step 1: hold 100% risky, return +25% -> V = 100.0 (recovers peak, no breach)
    ep = _make_custom_episode(
        (-0.20, 0.25),
        (GapShockEvent(step=0, shock_return=-0.20, label="day0_gap"),),
    )
    res = run_episode_replay(
        ep,
        constant_weight_policy(1.0),
        policy_name="buy_and_hold",
        initial_wealth=100.0,
        floor_fraction=0.85,
        tx_cost_bps=0.0,
    )
    assert res.terminal_wealth == pytest.approx(100.0)
    assert res.total_return == pytest.approx(0.0)
    assert res.max_drawdown == pytest.approx(0.20)
    assert res.longest_underwater == 2
    assert res.floor_breach_count == 1
    assert res.floor_breach_cost == pytest.approx(5.0)
    assert res.floor_breach_cost_pct == pytest.approx(0.05)
    assert res.worst_shortfall == pytest.approx(5.0)
    # Entry trade of 100 notional on V0=100 -> 1.0x turnover; zero trade on step 1.
    assert res.turnover == pytest.approx(1.0)
    assert res.total_tx_costs == pytest.approx(0.0)
    assert isinstance(res.drawdown_report, DrawdownReport)
    assert res.drawdown_report.floor_attribution is not None
    assert res.drawdown_report.floor_attribution.cumulative_gap_loss == pytest.approx(20.0)


def test_zero_vol_flat_episode_edge_case() -> None:
    ep = _make_custom_episode((0.0,) * 25, episode_id="flat")
    summary = run_replay_bundle(
        {"flat": ep},
        default_replay_policies(),
        initial_wealth=100.0,
        floor_fraction=0.85,
        tx_cost_bps=10.0,
    )
    by_name = {r.policy_name: r for r in summary.results}
    assert by_name["cash"].terminal_wealth == pytest.approx(100.0)
    assert by_name["cash"].turnover == pytest.approx(0.0)
    assert by_name["cash"].max_drawdown == pytest.approx(0.0)
    assert by_name["cash"].floor_breach_count == 0

    # Buy-and-hold pays entry fee once: 10 bps of 100 = 0.10.
    assert by_name["buy_and_hold"].total_tx_costs == pytest.approx(0.10)
    assert by_name["buy_and_hold"].terminal_wealth == pytest.approx(99.90)
    assert by_name["buy_and_hold"].turnover == pytest.approx(1.0)
    assert by_name["buy_and_hold"].floor_breach_count == 0


def test_instant_gap_breach_step_zero() -> None:
    ep = _make_custom_episode(
        (-0.30, 0.0, 0.0),
        (GapShockEvent(step=0, shock_return=-0.30, label="instant_gap"),),
        episode_id="instant_breach",
    )
    res = run_episode_replay(
        ep,
        constant_weight_policy(1.0),
        policy_name="full",
        initial_wealth=100.0,
        floor_fraction=0.85,
        tx_cost_bps=0.0,
    )
    assert res.wealth_path[1] == pytest.approx(70.0)
    assert res.floor_breach_count == 3
    assert res.floor_breach_cost == pytest.approx(45.0)
    assert res.worst_shortfall == pytest.approx(15.0)
    assert res.drawdown_report.floor_attribution is not None
    assert res.drawdown_report.floor_attribution.first_breach_index == 1


def test_constant_allocation_turnover_semantics() -> None:
    ep = _make_custom_episode((0.20, -0.10, 0.05), episode_id="drift")
    cash_res = run_episode_replay(ep, constant_weight_policy(0.0), policy_name="cash", tx_cost_bps=10.0)
    half_res = run_episode_replay(ep, constant_weight_policy(0.5), policy_name="half", tx_cost_bps=10.0)
    full_res = run_episode_replay(ep, constant_weight_policy(1.0), policy_name="full", tx_cost_bps=10.0)

    assert cash_res.turnover == pytest.approx(0.0)
    assert full_res.turnover == pytest.approx(1.0)
    # Fixed 50% must rebalance back after each price move, so turnover exceeds initial 0.5x.
    assert half_res.turnover > 0.5
    assert half_res.total_tx_costs > 0.05


def test_pluggable_policy_contract_and_strict_causality() -> None:
    ep = _make_custom_episode((-0.10, 0.15, -0.05), episode_id="causal")
    observed_states: list[ReplayState] = []

    def custom_policy(state: ReplayState) -> float:
        observed_states.append(state)
        return 0.25 if state.last_return < 0.0 else 0.75

    res = run_episode_replay(ep, custom_policy, policy_name="custom", tx_cost_bps=0.0)
    assert len(observed_states) == 3
    assert observed_states[0].last_return == pytest.approx(0.0)
    assert observed_states[1].last_return == pytest.approx(-0.10)
    assert observed_states[2].last_return == pytest.approx(0.15)
    assert res.weights_path == (0.75, 0.25, 0.75)

    # Reject bool and out-of-range outputs.
    with pytest.raises(TypeError, match="real number"):
        run_episode_replay(ep, lambda _s: True, policy_name="bool_bad")  # type: ignore[arg-type,return-value]

    with pytest.raises(ValueError, match="outside"):
        run_episode_replay(ep, lambda _s: 1.5, policy_name="overweight")


def test_wrap_dhl_weight_fn_adapter_parity() -> None:
    ep = build_2022_gap_shock_episode()
    wrapped_cash = wrap_dhl_weight_fn(cash_weight_fn())
    wrapped_classic = wrap_dhl_weight_fn(classic_weight_fn(multiplier=4.0, floor=85.0, cap=1.0))

    r_cash_native = run_episode_replay(ep, constant_weight_policy(0.0), policy_name="cash")
    r_cash_wrapped = run_episode_replay(ep, wrapped_cash, policy_name="wrapped_cash")
    assert math.isclose(r_cash_native.terminal_wealth, r_cash_wrapped.terminal_wealth, rel_tol=1e-9)

    r_classic_native = run_episode_replay(ep, classic_cppi_policy(4.0), policy_name="classic_m4")
    r_classic_wrapped = run_episode_replay(ep, wrapped_classic, policy_name="wrapped_classic_m4")
    assert math.isclose(
        r_classic_native.terminal_wealth,
        r_classic_wrapped.terminal_wealth,
        rel_tol=1e-5,
        abs_tol=1e-4,
    )
    assert math.isclose(r_classic_native.turnover, r_classic_wrapped.turnover, rel_tol=1e-5, abs_tol=1e-4)


def test_bundle_runner_markdown_and_vol_brake() -> None:
    episodes = {
        "2008_gap_shock": build_2008_gap_shock_episode(),
        "2020_gap_shock": build_2020_gap_shock_episode(),
    }
    policies = {
        "cash": constant_weight_policy(0.0),
        "classic_m4": classic_cppi_policy(4.0),
        "vol_brake_m4": vol_brake_cppi_policy(4.0, vol_threshold=0.35),
    }
    summary = run_replay_bundle(episodes, policies, floor_fraction=0.85, tx_cost_bps=10.0)
    assert len(summary.results) == 6
    assert len(summary.aggregate_by_policy) == 3
    md = format_replay_markdown(summary)
    assert "synthetic-stylized" in md
    assert "2008_gap_shock" in md
    assert "vol_brake_m4" in md


def test_cli_runner_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_cross_crisis_replay.py"
    spec = importlib.util.spec_from_file_location("run_cross_crisis_replay", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    json_out = tmp_path / "replay_summary.json"
    code = mod.main(
        [
            "--episodes",
            "2008_gap_shock,2020_gap_shock,2022_gap_shock",
            "--policies",
            "cash,classic_m4,vol_brake_m4,buy_and_hold",
            "--json-out",
            str(json_out),
        ]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "synthetic-stylized" in stdout
    assert json_out.exists()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(data["results"]) == 12
    assert len(data["aggregate_by_policy"]) == 4
