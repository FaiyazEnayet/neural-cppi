"""R4: hysteresis CPPI benchmark and event-attribution reporter.

The benchmark runs a CPPI portfolio whose budget utilization comes
from the regime-state machine (``dhl.policies.regime_state``) against
matched baselines on the *same* price paths, so every difference is
the re-risking rule, never the path, the floor, the cap or the fee:

- ``classic``: plain classic CPPI at the same multiplier.
- ``level_trigger``: the single rebound flag this unit replaces --
  the portfolio de-risks when the trailing drawdown exceeds 0.10 and
  buys back in full only once the price is 30% above its running low.
- ``hysteresis``: the state machine (crisis 0%, transition 50%,
  recovery 100% of the CPPI budget).

Fixtures are hand-built price shapes, not loaded prices: a true
rebound, a false recovery (rally into a secondary low), a renewed
crash (rally into a new low below the first), and a sharp-rally
shape echoing the 1932 bear-rally pattern. The in-repo series starts
in 2007, so no 1932 or 1990 prices are loaded or fabricated; the
1932 shape is a deterministic fixture shape, not history.

Attribution labels (true recovery / false recovery / renewed crash)
are assigned after the fact from realized prices, for reporting
only: they are never fed back into a decision. The comparison
decomposes into true recovery gains, bear-rally false positives,
premature re-risk dollar cost, missed-upside cost, turnover and max
drawdown, all on matched paths.
"""

import numpy as np
import torch

from dhl.experiments.cppi_learned import (
    CAP,
    COST_RATE,
    FLOOR,
    V0,
    classic_cppi_weight,
    rollout,
)
from dhl.policies.regime_state import (
    CRISIS,
    RECOVERY,
    TRANSITION,
    RegimeStateMachine,
    WarmStartContext,
)

LEVEL_TRIGGER_DRAWDOWN = 0.10
LEVEL_TRIGGER_REBOUND = 0.30


# --- fixtures -----------------------------------------------------------------


def _ramp(start, end, n_steps):
    if n_steps <= 0:
        return np.array([])
    return np.linspace(start, end, n_steps + 1)[1:]


def rebound_prices():
    """True recovery (V-bottom): falls 100 to 70, recovers to 105."""
    return np.concatenate([
        [100.0],
        _ramp(100.0, 70.0, 15),
        _ramp(70.0, 105.0, 30),
    ])


def false_recovery_prices():
    """Bear rally then secondary low, then recovery.

    Falls 100 to 70, rallies 40% to 98, gaps down to a 60 secondary
    low, then recovers to 100. The rally is the trap: a single
    rebound flag buys it and rides the gap down.
    """
    return np.concatenate([
        [100.0],
        _ramp(100.0, 70.0, 15),
        _ramp(70.0, 98.0, 15),
        np.array([78.0, 60.0]),
        _ramp(60.0, 100.0, 25),
    ])


def renewed_crash_prices():
    """Rally into a renewed crash below the first low.

    Falls 100 to 75, rallies to 90, then crashes to 55 -- below the
    first low -- before recovering to 100.
    """
    return np.concatenate([
        [100.0],
        _ramp(100.0, 75.0, 15),
        _ramp(75.0, 90.0, 10),
        _ramp(90.0, 55.0, 10),
        _ramp(55.0, 100.0, 25),
    ])


def january_1932_shape_prices():
    """Deterministic shape echoing the 1932 bear-rally pattern.

    A violent multi-week rally off the low that fails into a still
    lower low. This is a fixture *shape*, not 1932 prices: no
    historical series is loaded or asserted here.
    """
    return np.concatenate([
        [100.0],
        _ramp(100.0, 60.0, 20),
        _ramp(60.0, 97.0, 8),
        _ramp(97.0, 50.0, 12),
        _ramp(50.0, 55.0, 20),
    ])


FIXTURES = {
    "rebound": (rebound_prices, "true_recovery"),
    "false_recovery": (false_recovery_prices, "false_recovery"),
    "renewed_crash": (renewed_crash_prices, "renewed_crash"),
    "january_1932_shape": (january_1932_shape_prices, "false_recovery"),
}


# --- weight functions -----------------------------------------------------------


def hysteresis_cppi_weight_fn(machine, prices, multiplier=4.0,
                              floor=FLOOR, cap=CAP,
                              cost_rate=COST_RATE):
    """Rollout weight function driven by a regime-state machine.

    ``prices`` is the (n_paths, n_steps + 1) price array the rollout
    trades on; the machine reads only columns ``:i + 1`` at step
    ``i``, so every decision is causal. The machine's warm-start
    context supplies pre-window feature context. The returned weight
    is the machine's utilization times the classic CPPI budget, so
    the floor, multiplier and cap are identical to the baselines.
    """
    S = torch.as_tensor(prices, dtype=torch.float64)
    S_np = S.detach().cpu().numpy().astype(float)
    if S_np.ndim == 1:
        S_np = S_np[np.newaxis, :]
    prev_w = {"w": None}

    def fn(i, V, tau_frac, cushion, feats):
        V_np = V.detach().cpu().numpy().astype(float)
        pw = prev_w["w"]
        if pw is None or pw.shape != V_np.shape:
            pw = np.zeros_like(V_np)
        states, _feats, _events = machine.step(
            i, S_np, wealth=V_np, prev_weight=pw,
            floor=floor, cost_rate=cost_rate)
        u = np.array([machine.utilization[s] for s in states],
                     dtype=float)
        w = classic_cppi_weight(V, floor=floor, multiplier=multiplier,
                                cap=cap)
        out = torch.as_tensor(u, dtype=w.dtype, device=w.device) * w
        prev_w["w"] = out.detach().cpu().numpy().astype(float)
        return out

    return fn


def level_trigger_weight_fn(prices, threshold=LEVEL_TRIGGER_REBOUND,
                            exit_drawdown=LEVEL_TRIGGER_DRAWDOWN,
                            multiplier=4.0, floor=FLOOR, cap=CAP):
    """The single rebound flag: the baseline this unit replaces.

    De-risks to zero when the trailing 60d drawdown exceeds
    ``exit_drawdown`` and buys back in full only once the price is
    ``threshold`` (30%) above its running low. Per-path state, causal
    by construction. ``reentry_steps`` records the re-entry decisions
    for the false-positive count.
    """
    S_np = np.asarray(prices, dtype=float)
    if S_np.ndim == 1:
        S_np = S_np[np.newaxis, :]
    state = {"invested": None, "running_low": None}
    reentry_steps = []

    def fn(i, V, tau_frac, cushion, feats):
        n = len(V)
        if i == 0 or state["invested"] is None \
                or len(state["invested"]) != n:
            state["invested"] = np.ones(n, dtype=bool)
            state["running_low"] = S_np[:, 0].copy()
        seen = S_np[:, :i + 1]
        state["running_low"] = np.minimum(state["running_low"],
                                          seen[:, -1])
        peak60 = seen[:, max(0, i + 1 - 60):].max(axis=1)
        drawdown = (peak60 - seen[:, -1]) / np.maximum(peak60, 1e-12)
        was_out = ~state["invested"]
        trigger = drawdown > exit_drawdown
        state["invested"][trigger] = False
        reenter = was_out & (seen[:, -1]
                             >= (1.0 + threshold)
                             * state["running_low"])
        if np.any(reenter):
            reentry_steps.extend(
                int(i) for _ in np.where(reenter)[0])
            state["invested"][reenter] = True
        w = classic_cppi_weight(V, floor=floor, multiplier=multiplier,
                                cap=cap)
        factor = torch.as_tensor(
            np.where(state["invested"], 1.0, 0.0),
            dtype=w.dtype, device=w.device)
        return factor * w

    fn.reentry_steps = reentry_steps
    return fn


def classic_cppi_fn(multiplier=4.0, floor=FLOOR, cap=CAP):
    """Plain classic CPPI at the same multiplier, floor and cap."""

    def fn(i, V, tau_frac, cushion, feats):
        return classic_cppi_weight(V, floor=floor,
                                   multiplier=multiplier, cap=cap)

    return fn


# --- metrics and attribution ------------------------------------------------------


def _arm_metrics(V_T, path, ledger, floor=FLOOR):
    """One arm's metrics, measured against the floor in force.

    ``floor`` is the caller's floor, the same one the rollout
    traded against: shortfall and breaches are read against it,
    never against the module default when a caller overrode it.
    Units match the sibling benchmark tables (``dynamic_cppi`` and
    the comparator ladder): max drawdown is the peak-relative
    fraction, and turnover is traded notional per unit of initial
    wealth, so neither scales with the wealth level.
    """
    V_T = V_T.detach()
    path = path.detach()
    shortfall = torch.clamp(floor - V_T, min=0.0)
    max_dd = []
    for row in path.detach().cpu().numpy():
        peak = row[0]
        worst = 0.0
        for v in row:
            peak = max(peak, v)
            worst = max(worst, (peak - v) / max(peak, 1e-12))
        max_dd.append(worst)
    notional = ledger["notional"].detach()
    turnover = float(
        ((notional.sum(dim=1) + ledger["liquidation_notional"])
         / V0).mean())
    return {
        "mean_terminal_wealth": float(V_T.mean()),
        "mean_terminal_shortfall": float(shortfall.mean()),
        "breach_count_terminal": int((V_T < floor).sum()),
        "mean_max_drawdown": float(np.mean(max_dd)),
        "mean_turnover": turnover,
        "mean_fees": float(ledger["cum_fees"].mean()),
        "n_paths": int(len(V_T)),
    }


def _secondary_low_index(prices):
    """Index of the minimum price after the first rebound peak.

    Same definition as the false-recovery gate: the first interior
    local maximum at least 5% above the episode minimum. None when
    no qualifying rebound exists. Attribution only, never a decision
    input.
    """
    p = np.asarray(prices, dtype=float)
    if len(p) < 4:
        return None
    trough = None
    for i in range(1, len(p) - 1):
        if p[i] <= p[i - 1] and p[i] <= p[i + 1]:
            trough = i
            break
    if trough is None:
        return None
    peak = None
    for i in range(trough + 1, len(p) - 1):
        if p[i] >= 1.05 * p[trough] and p[i] >= p[i - 1] \
                and p[i] >= p[i + 1]:
            peak = i
            break
    if peak is None:
        return None
    return int(peak + 1 + np.argmin(p[peak + 1:]))


def label_reentry_outcome(prices, reentry_step, horizon=30):
    """Label one re-entry decision by what prices did afterwards.

    Attribution only: the label uses prices after the decision and
    is never fed back into the machine. A re-entry is a false
    positive when the price makes a new low below the pre-re-entry
    trough within ``horizon`` steps; a renewed crash when that new
    low is also below the episode's first low; otherwise a true
    recovery.
    """
    p = np.asarray(prices, dtype=float)
    if reentry_step is None or reentry_step >= len(p) - 1:
        return None
    trough_before = float(p[:reentry_step + 1].min())
    entry_price = float(p[reentry_step])
    after = p[reentry_step + 1: reentry_step + 1 + horizon]
    if len(after) == 0:
        return None
    low_after = float(after.min())
    if low_after < trough_before:
        # Broke the low the rally bounced from: a renewed crash.
        return "renewed_crash"
    rally = max(entry_price - trough_before, 1e-9)
    retracement = (entry_price - low_after) / rally
    if retracement > 0.5:
        # Gave back more than half the rally without breaking the
        # low: a false recovery.
        return "false_recovery"
    return "true_recovery"


def attribute_rerisk_events(prices, machine, hysteresis_ledger,
                            derisked_ledger):
    """Event-attribution report for one realized path.

    For every re-entry the machine logged, records the causal
    decision timestamp, the feature values seen at that moment, the
    outcome label from realized prices, and the premature re-risk
    dollar cost: the extra exposure the hysteresis arm held over the
    stay-derisked arm between the re-entry and the secondary low.
    When the machine never re-entered or no secondary low exists,
    the cost fields are None, never zero-filled.
    """
    p = np.asarray(prices, dtype=float)
    secondary = _secondary_low_index(p)
    events = []
    hyst_hold = hysteresis_ledger["holding_post"][0].detach() \
        .cpu().numpy().astype(float)
    derisk_hold = derisked_ledger["holding_post"][0].detach() \
        .cpu().numpy().astype(float)
    for e in machine.log:
        if e["from"] != CRISIS:
            continue
        step = e["step"]
        entry = {
            "step": step,
            "decision_timestamp": e["decision_timestamp"],
            "from": e["from"],
            "to": e["to"],
            "reason": e["reason"],
            "features": dict(e["features"]),
            "outcome": label_reentry_outcome(p, step),
            "secondary_low_index": secondary,
            "premature_rerisk_cost": None,
        }
        if secondary is not None:
            lo = max(0, step)
            hi = min(secondary, len(hyst_hold) - 1,
                     len(derisk_hold) - 1)
            if hi >= lo:
                diff = hyst_hold[lo:hi + 1] - derisk_hold[lo:hi + 1]
                entry["premature_rerisk_cost"] = float(diff.sum())
        events.append(entry)
    return events


# --- comparison ---------------------------------------------------------------------


def compare_rerisking(price_paths, machine_kwargs=None,
                      multiplier=4.0, floor=FLOOR, cap=CAP,
                      cost_rate=COST_RATE, warm_history=None,
                      fixture_kind=None):
    """Run hysteresis CPPI against matched baselines on one path set.

    ``price_paths`` is (n_paths, n_steps + 1). Every arm trades the
    same paths under the same floor, cap and fee; the hysteresis arm
    additionally runs a stay-derisked counterfactual (crisis made
    absorbing) for the attribution cost. Returns arm metrics, the
    machine log, per-event attribution, and the decomposition:
    false-positive re-entries, premature re-risk cost, missed-upside
    cost (only meaningful on a true-recovery fixture, else None) and
    the turnover/shortfall comparison against both baselines.
    """
    S = torch.as_tensor(np.asarray(price_paths, dtype=float),
                        dtype=torch.float64)
    if S.dim() == 1:
        S = S.unsqueeze(0)
    machine_kwargs = dict(machine_kwargs or {})
    machine = RegimeStateMachine(
        warm_start=WarmStartContext(warm_history), **machine_kwargs)
    machine_derisked = RegimeStateMachine(
        warm_start=WarmStartContext(warm_history), allow_reentry=False,
        **machine_kwargs)
    level_fn = level_trigger_weight_fn(
        S, multiplier=multiplier, floor=floor, cap=cap)

    def run(fn):
        V_T, path, ledger = rollout(
            S, fn, floor=floor, cost_rate=cost_rate, cap=cap,
            return_path=True, return_ledger=True)
        return V_T, path, ledger

    arms = {}
    V_h, path_h, led_h = run(hysteresis_cppi_weight_fn(
        machine, S, multiplier=multiplier, floor=floor, cap=cap,
        cost_rate=cost_rate))
    arms["hysteresis"] = _arm_metrics(V_h, path_h, led_h, floor=floor)
    V_c, path_c, led_c = run(classic_cppi_fn(
        multiplier=multiplier, floor=floor, cap=cap))
    arms["classic"] = _arm_metrics(V_c, path_c, led_c, floor=floor)
    V_l, path_l, led_l = run(level_fn)
    arms["level_trigger"] = _arm_metrics(V_l, path_l, led_l, floor=floor)
    _V_d, _path_d, led_d = run(hysteresis_cppi_weight_fn(
        machine_derisked, S, multiplier=multiplier, floor=floor,
        cap=cap, cost_rate=cost_rate))

    single = S.shape[0] == 1
    events = attribute_rerisk_events(
        S[0].detach().cpu().numpy(), machine, led_h, led_d) \
        if single else []
    false_positives = sum(
        1 for e in events if e["outcome"] in ("false_recovery",
                                              "renewed_crash"))
    premature_cost = sum(
        e["premature_rerisk_cost"] for e in events
        if e["premature_rerisk_cost"] is not None)
    # The same premature-cost window for the level-trigger arm, so
    # the two re-risking rules are compared on identical terms.
    level_premature_cost = None
    if single and level_fn.reentry_steps:
        secondary = _secondary_low_index(
            S[0].detach().cpu().numpy())
        if secondary is not None:
            l_hold = led_l["holding_post"][0].detach() \
                .cpu().numpy().astype(float)
            d_hold = led_d["holding_post"][0].detach() \
                .cpu().numpy().astype(float)
            lo = max(0, level_fn.reentry_steps[0])
            hi = min(secondary, len(l_hold) - 1, len(d_hold) - 1)
            if hi >= lo:
                level_premature_cost = float(
                    (l_hold[lo:hi + 1] - d_hold[lo:hi + 1]).sum())
    missed_upside = None
    if fixture_kind == "true_recovery" and single:
        missed_upside = max(
            0.0, float(V_c[0]) - float(V_h[0]))
    return {
        "arms": arms,
        "turnover_vs_classic": (
            arms["hysteresis"]["mean_turnover"]
            - arms["classic"]["mean_turnover"]),
        "turnover_vs_level_trigger": (
            arms["hysteresis"]["mean_turnover"]
            - arms["level_trigger"]["mean_turnover"]),
        "shortfall_vs_classic": (
            arms["hysteresis"]["mean_terminal_shortfall"]
            - arms["classic"]["mean_terminal_shortfall"]),
        "shortfall_vs_level_trigger": (
            arms["hysteresis"]["mean_terminal_shortfall"]
            - arms["level_trigger"]["mean_terminal_shortfall"]),
        "machine_log": list(machine.log),
        "machine_params": machine.params(),
        "level_trigger_reentries": list(level_fn.reentry_steps),
        "events": events,
        "n_false_positive_reentries": false_positives,
        "n_reentries": len(machine.reentry_steps()),
        "premature_rerisk_cost": (
            premature_cost if events else None),
        "level_trigger_premature_cost": level_premature_cost,
        "missed_upside_cost": missed_upside,
        "warm_start": WarmStartContext(warm_history).describe(),
    }


def run_r4(machine_kwargs=None, multiplier=4.0, floor=FLOOR,
           cap=CAP, cost_rate=COST_RATE):
    """End-to-end R4 report: all four fixtures, matched baselines.

    Deterministic and training-free: the fixtures are fixed shapes
    and the machine parameters are the predeclared defaults. Each
    cell carries the arm metrics, the decomposition and the event
    attribution for its fixture.
    """
    cells = {}
    for name, (fn, kind) in FIXTURES.items():
        prices = fn()
        cells[name] = compare_rerisking(
            prices, machine_kwargs=machine_kwargs,
            multiplier=multiplier, floor=floor, cap=cap,
            cost_rate=cost_rate, fixture_kind=kind)
        cells[name]["fixture_kind"] = kind
    return {
        "machine_defaults": RegimeStateMachine().params(),
        "level_trigger": {
            "exit_drawdown": LEVEL_TRIGGER_DRAWDOWN,
            "rebound_threshold": LEVEL_TRIGGER_REBOUND,
        },
        "cells": cells,
    }
