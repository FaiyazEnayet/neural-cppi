"""Stage 3 neural-cppi R4: re-risking as a sequential decision.

Fixture-first tests for the regime-state machine
(``dhl.policies.regime_state``) and the hysteresis CPPI benchmark
(``dhl.benchmarks.hysteresis_cppi``). All fixtures are hand-built
price shapes; no future label is used anywhere: the causality test
proves that perturbing prices after a step cannot change any
decision at or before that step. Outcome labels are attribution
only and are never fed back into a decision.
"""

import numpy as np
import pytest
import torch

from dhl.benchmarks.hysteresis_cppi import (
    FIXTURES,
    attribute_rerisk_events,
    classic_cppi_fn,
    compare_rerisking,
    false_recovery_prices,
    hysteresis_cppi_weight_fn,
    january_1932_shape_prices,
    label_reentry_outcome,
    level_trigger_weight_fn,
    rebound_prices,
    renewed_crash_prices,
    run_r4,
)
from dhl.experiments.cppi_learned import V0, rollout
from dhl.policies.regime_state import (
    CRISIS,
    RECOVERY,
    TRANSITION,
    RegimeStateMachine,
    WarmStartContext,
    regime_features,
)


def _run_machine(prices, **kwargs):
    machine = RegimeStateMachine(**kwargs)
    states = []
    for i in range(len(prices) - 1):
        st, _feats, _ev = machine.step(i, np.asarray(prices))
        states.append(list(st))
    return machine, states


def test_stage3_neural_cppi_4_rerisking_rebound_visits_all_states():
    machine, states = _run_machine(rebound_prices())
    flat = [s for row in states for s in row]
    assert CRISIS in flat
    assert TRANSITION in flat
    assert RECOVERY in flat
    # Sequential: crisis first, then transition, then recovery again
    # (the machine starts in recovery, so the recovery that counts
    # is the one after the crisis).
    first_crisis = flat.index(CRISIS)
    first_transition = flat.index(TRANSITION)
    first_recovery_after = flat.index(RECOVERY, first_crisis)
    assert first_crisis < first_transition < first_recovery_after


def test_stage3_neural_cppi_4_rerisking_false_recovery_exits_again():
    machine, states = _run_machine(false_recovery_prices())
    flat = [s for row in states for s in row]
    assert flat.count(CRISIS) > 0
    # The machine enters crisis, and after the rally fails it must
    # enter crisis again (the gap down is a renewed trigger).
    exits = machine.exit_steps()
    assert len(exits) >= 2


def test_stage3_neural_cppi_4_rerisking_renewed_crash_returns_to_crisis():
    machine, _states = _run_machine(renewed_crash_prices())
    assert len(machine.exit_steps()) >= 1
    # No re-entry before the renewed low (price 55): the rally to 90
    # never retraces the drawdown below the exit threshold, so the
    # machine sits the renewed crash out, then re-enters on the
    # final recovery.
    low_idx = int(np.argmin(renewed_crash_prices()))
    reentries = machine.reentry_steps()
    assert reentries
    assert all(step > low_idx for step in reentries)


def test_stage3_neural_cppi_4_rerisking_1932_shape_is_a_trap():
    machine, states = _run_machine(january_1932_shape_prices())
    flat = [s for row in states for s in row]
    assert CRISIS in flat
    assert len(machine.exit_steps()) >= 2


def test_stage3_neural_cppi_4_rerisking_causal_no_future_labels():
    prices = false_recovery_prices()
    machine_a, states_a = _run_machine(prices)
    # Perturb only prices after step 20; decisions at or before 20
    # must be identical.
    perturbed = prices.copy()
    perturbed[25:] = perturbed[25:] * 1.5 + 10.0
    machine_b, states_b = _run_machine(perturbed)
    assert states_a[:21] == states_b[:21]
    assert [e for e in machine_a.log if e["step"] <= 20] == \
        [e for e in machine_b.log if e["step"] <= 20]


def test_stage3_neural_cppi_4_rerisking_hysteresis_no_chatter():
    # Vol/drawdown hovering between the exit and entry thresholds
    # must not flip the state every step.
    prices = np.concatenate([
        [100.0],
        np.linspace(100.0, 92.0, 10),   # 8% drawdown: between 5 and 10
        np.full(20, 92.0),              # flat, no vol
        np.linspace(92.0, 100.0, 10),
    ])
    machine, states = _run_machine(prices)
    flat = [s for row in states for s in row]
    assert CRISIS not in flat
    assert all(s == RECOVERY for s in flat)


def test_stage3_neural_cppi_4_rerisking_thresholds_must_nest():
    with pytest.raises(ValueError):
        RegimeStateMachine(crisis_exit_drawdown=0.10,
                           crisis_enter_drawdown=0.10)
    with pytest.raises(ValueError):
        RegimeStateMachine(crisis_exit_vol=0.35,
                           crisis_enter_vol=0.35)
    with pytest.raises(ValueError):
        RegimeStateMachine(cooldown_steps=-1)
    with pytest.raises(ValueError):
        RegimeStateMachine(utilization={CRISIS: 1.5})


def test_stage3_neural_cppi_4_rerisking_cooldown_blocks_reentry():
    # A one-step crash and an instant recovery past the break-even:
    # with vol thresholds set wide open, only the cooldown can delay
    # re-entry, so the transition step must move with it.
    prices = np.concatenate([
        [100.0, 85.0, 101.0],
        np.full(20, 101.0),
    ])
    kwargs = dict(crisis_enter_vol=10.0, crisis_exit_vol=9.0,
                  min_history=1)
    machine_fast, states_fast = _run_machine(
        prices, cooldown_steps=0, **kwargs)
    machine_slow, states_slow = _run_machine(
        prices, cooldown_steps=5, **kwargs)
    flat_fast = [s for row in states_fast for s in row]
    flat_slow = [s for row in states_slow for s in row]
    assert CRISIS in flat_fast and CRISIS in flat_slow
    first_fast = flat_fast.index(TRANSITION)
    first_slow = flat_slow.index(TRANSITION)
    first_crisis = flat_slow.index(CRISIS)
    assert first_slow > first_fast
    assert first_slow - first_crisis >= 5


def test_stage3_neural_cppi_4_rerisking_min_history_blocks_reentry():
    # With min_history longer than the whole fixture, the machine
    # can enter crisis but never leave it.
    machine, states = _run_machine(
        rebound_prices(), min_history=10 ** 6)
    flat = [s for row in states for s in row]
    assert CRISIS in flat
    assert TRANSITION not in flat
    assert machine.reentry_steps() == []


def test_stage3_neural_cppi_4_rerisking_warm_start_crash_starts_crisis():
    warm = np.linspace(100.0, 70.0, 30)  # pre-window crash
    machine = RegimeStateMachine(
        warm_start=WarmStartContext(warm), min_history=1)
    st, _f, _e = machine.step(0, np.array([70.0, 70.0, 70.0]))
    assert list(st) == [CRISIS]
    # Cold start on the same prices stays in recovery.
    cold = RegimeStateMachine(min_history=1)
    st, _f, _e = cold.step(0, np.array([70.0, 70.0, 70.0]))
    assert list(st) == [RECOVERY]


def test_stage3_neural_cppi_4_rerisking_log_has_decision_timestamps():
    machine, _states = _run_machine(false_recovery_prices())
    assert machine.log
    for entry in machine.log:
        assert entry["step"] == entry["decision_timestamp"]
        assert entry["from"] in (None, CRISIS, TRANSITION, RECOVERY)
        assert entry["to"] in (CRISIS, TRANSITION, RECOVERY)
        assert entry["from"] != entry["to"]
        assert "drawdown" in entry["features"]
        assert "persist_21" in entry["features"]
        assert "vol_21" in entry["features"]
        assert "breakeven" in entry["features"]


def test_stage3_neural_cppi_4_rerisking_features_are_causal():
    prices = rebound_prices()
    f_early = regime_features(prices, 10)
    f_late = regime_features(prices, 40)
    # Features at step 10 cannot depend on prices after step 10.
    changed = prices.copy()
    changed[20:] = 999.0
    f_early_changed = regime_features(changed, 10)
    for key in ("persist_5", "persist_21", "drawdown", "vol_21",
                "vol_5", "vol_60", "trough_distance"):
        assert f_early[key] == pytest.approx(f_early_changed[key])
    # And later features do move once the future arrives.
    assert f_late["drawdown"] != pytest.approx(f_early["drawdown"]) \
        or f_late["persist_21"] != pytest.approx(f_early["persist_21"])


def test_stage3_neural_cppi_4_rerisking_level_trigger_buys_the_rally():
    prices = false_recovery_prices()
    fn = level_trigger_weight_fn(prices)
    S = torch.as_tensor(prices, dtype=torch.float64).unsqueeze(0)
    V_T, _path, _ledger = rollout(S, fn, return_path=True,
                                  return_ledger=True)
    assert fn.reentry_steps, "level trigger must re-enter on the rally"
    # The 30% rebound fires while the rally is still running, i.e.
    # before the secondary low.
    assert min(fn.reentry_steps) < 32


def test_stage3_neural_cppi_4_rerisking_compare_matched_baselines():
    result = compare_rerisking(
        false_recovery_prices(), fixture_kind="false_recovery")
    assert {"hysteresis", "classic", "level_trigger"} <= \
        set(result["arms"])
    for arm in result["arms"].values():
        for key in ("mean_terminal_wealth",
                    "mean_terminal_shortfall", "mean_turnover",
                    "mean_max_drawdown", "mean_fees"):
            assert key in arm
    assert "turnover_vs_classic" in result
    assert "shortfall_vs_classic" in result
    assert "turnover_vs_level_trigger" in result
    assert "shortfall_vs_level_trigger" in result
    # The hysteresis arm must buy less before the secondary low than
    # the single-flag arm does: a smaller premature re-risk cost on
    # the same path, and no more false-positive re-entries.
    assert result["premature_rerisk_cost"] is not None
    assert result["level_trigger_premature_cost"] is not None
    assert result["premature_rerisk_cost"] < \
        result["level_trigger_premature_cost"]
    assert result["n_false_positive_reentries"] <= \
        len(result["level_trigger_reentries"])


def test_stage3_neural_cppi_4_rerisking_attribution_cost_is_positive():
    result = compare_rerisking(
        false_recovery_prices(), fixture_kind="false_recovery")
    assert result["events"]
    assert result["premature_rerisk_cost"] is not None
    # The hysteresis arm did re-enter and hold exposure into the
    # secondary low, so the premature cost is a real positive number.
    assert result["premature_rerisk_cost"] > 0.0
    labelled = [e for e in result["events"]
                if e["outcome"] is not None]
    assert labelled
    assert any(e["outcome"] in ("false_recovery", "renewed_crash")
               for e in labelled)


def test_stage3_neural_cppi_4_rerisking_rebound_missed_upside_small():
    result = compare_rerisking(
        rebound_prices(), fixture_kind="true_recovery")
    assert result["missed_upside_cost"] is not None
    # On a true recovery the gated arm must not give up much versus
    # classic CPPI: at most 5% of initial wealth.
    assert result["missed_upside_cost"] < 5.0
    assert result["n_false_positive_reentries"] == 0


def test_stage3_neural_cppi_4_rerisking_label_outcomes():
    prices = false_recovery_prices()
    # Re-entering mid-rally (step 25) ends in a secondary low.
    assert label_reentry_outcome(prices, 25) in (
        "false_recovery", "renewed_crash")
    # Re-entering after the secondary low (step 45) is a true recovery.
    assert label_reentry_outcome(prices, 45) == "true_recovery"
    assert label_reentry_outcome(prices, len(prices) - 1) is None


def test_stage3_neural_cppi_4_rerisking_run_r4_report():
    report = run_r4()
    assert set(report["cells"]) == set(FIXTURES)
    for name, cell in report["cells"].items():
        assert cell["fixture_kind"] == FIXTURES[name][1]
        assert cell["arms"]["hysteresis"]["n_paths"] == 1
        assert cell["machine_log"] or name == "rebound"
    # The false-recovery cell must show the hysteresis arm paying a
    # smaller premature re-risk cost into the secondary low than the
    # level-trigger arm on the same path.
    false_cell = report["cells"]["false_recovery"]
    assert false_cell["premature_rerisk_cost"] is not None
    assert false_cell["level_trigger_premature_cost"] is not None
    assert false_cell["premature_rerisk_cost"] < \
        false_cell["level_trigger_premature_cost"]


def test_rerisking_metrics_measured_against_caller_floor():
    # compare_rerisking(floor=...) trades every arm against the
    # caller's floor, so shortfall and breaches must be measured
    # against that same floor, not the module-global default. At
    # floor 80 the classic arm ends near 81.5, above the floor in
    # force: zero shortfall and no breach, where measuring against
    # the default 90 reported an 8.54 shortfall and a breach.
    for floor in (80.0, 90.0, 95.0):
        result = compare_rerisking(
            false_recovery_prices(), floor=floor,
            fixture_kind="false_recovery")
        for arm in result["arms"].values():
            term = arm["mean_terminal_wealth"]
            assert arm["mean_terminal_shortfall"] == pytest.approx(
                max(floor - term, 0.0), abs=1e-9), floor
            assert arm["breach_count_terminal"] == int(term < floor), floor
    low = compare_rerisking(false_recovery_prices(), floor=80.0,
                            fixture_kind="false_recovery")
    assert low["arms"]["classic"]["mean_terminal_wealth"] > 80.0
    assert low["arms"]["classic"]["mean_terminal_shortfall"] == 0.0
    assert low["arms"]["classic"]["breach_count_terminal"] == 0


def test_rerisking_drawdown_fraction_and_turnover_normalized():
    # Same units as the sibling benchmark tables: max drawdown as a
    # peak-relative fraction (dynamic_cppi/comparators convention)
    # and turnover as traded notional per unit of initial wealth,
    # not raw dollars that scale with the wealth level.
    prices = false_recovery_prices()
    result = compare_rerisking(prices, fixture_kind="false_recovery")
    for arm in result["arms"].values():
        assert 0.0 <= arm["mean_max_drawdown"] < 1.0
    S = torch.as_tensor(prices, dtype=torch.float64).unsqueeze(0)
    _V_T, path, ledger = rollout(
        S, classic_cppi_fn(), return_path=True, return_ledger=True)
    row = path[0].detach().cpu().numpy()
    peak = np.maximum.accumulate(row)
    expected_dd = float(((peak - row) / np.maximum(peak, 1e-12)).max())
    classic = result["arms"]["classic"]
    assert classic["mean_max_drawdown"] == pytest.approx(
        expected_dd, rel=1e-9)
    traded = float(ledger["notional"].sum()
                   + ledger["liquidation_notional"].sum())
    assert classic["mean_turnover"] == pytest.approx(
        traded / V0, rel=1e-9)
