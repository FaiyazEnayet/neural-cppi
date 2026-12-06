"""R4: re-risking as a sequential decision.

A single rebound flag (price 30% above its running low) fires on
bear-market rallies as well as true recoveries. This module replaces
it with a finite-state machine over three regimes -- crisis,
transition, recovery -- driven only by causal, trailing features:

- multi-timescale return persistence (5/21/63d cumulative log
  returns, z-scored against the trailing 252d return distribution,
  so standardization uses training or trailing data only);
- current-to-trailing-peak drawdown and trough-to-current distance;
- 5d/21d/60d vol term structure, recent reversal count and jump
  frequency over the trailing 21d;
- estimated trend reliability (the 21d move as a t-statistic);
- previous allocation, cushion, and a cost-adjusted break-even
  threshold (the round-trip fee the re-entry must earn back).

Hysteresis is structural: every exit threshold sits strictly inside
its entry threshold, so a signal hovering near one level cannot
chatter the allocation. A cooldown after a crisis exit blocks
immediate re-entry, and a missing-history rule blocks leaving crisis
until ``min_history`` bars of history exist (warm-start history
counts). Warm-start context is separate from the trading interval:
pre-window prices feed features only, never profit or loss, mirroring
``rollout``'s ``history`` protocol.

Every transition is logged with its causal decision timestamp (the
step index at which the decision was taken) and the feature values
seen at that moment. Outcome labels (true recovery / false recovery /
renewed crash) are assigned afterwards, in the attribution reporter
in ``dhl.benchmarks.hysteresis_cppi``, and are never fed back into a
decision.
"""

import numpy as np

CRISIS = "crisis"
TRANSITION = "transition"
RECOVERY = "recovery"
REGIME_STATES = (CRISIS, TRANSITION, RECOVERY)

#: Utilization of the CPPI budget per regime. Crisis holds nothing,
#: transition holds half while confirmation builds, recovery holds
#: the full budget.
DEFAULT_UTILIZATION = {CRISIS: 0.0, TRANSITION: 0.5, RECOVERY: 1.0}

#: Shipped thresholds this machine aligns with: the 0.35 emergency
#: brake vol and the 0.10 / 0.05 drawdown hysteresis pair from the
#: false-recovery gate.
DEFAULT_CRISIS_ENTER_DRAWDOWN = 0.10
DEFAULT_CRISIS_ENTER_VOL = 0.35
DEFAULT_CRISIS_EXIT_DRAWDOWN = 0.05
DEFAULT_CRISIS_EXIT_VOL = 0.20

FEATURE_NAMES = (
    "persist_5", "persist_21", "persist_63",
    "persist_5_z", "persist_21_z", "persist_63_z",
    "drawdown", "trough_distance",
    "vol_5", "vol_21", "vol_60", "vol_ratio_5_60",
    "reversals_21", "jump_freq_21", "trend_reliability",
    "prev_weight", "cushion", "breakeven",
)


def _trailing_vol(logrets, end, window):
    """Annualized vol of ``logrets[:, start:end]`` (population std)."""
    start = max(0, end - window)
    w = logrets[:, start:end]
    if w.shape[1] < 2:
        return np.zeros(logrets.shape[0])
    return w.std(axis=1, ddof=0) * np.sqrt(252.0)


def regime_features(prices, step, warm_history=None):
    """Causal regime features at ``step`` for every path.

    ``prices`` is (n_paths, n_steps + 1); only columns ``:step + 1``
    are read, so no future bar can influence the features. When
    ``warm_history`` (n_paths, n_hist) is given it is prepended for
    feature context only. Every returned array has length n_paths.
    Before enough history exists, windows shrink to what is available
    and the short-window features are 0.0 rather than invented.
    """
    prices = np.asarray(prices, dtype=float)
    if prices.ndim == 1:
        prices = prices[np.newaxis, :]
    n = prices.shape[0]
    if warm_history is not None:
        warm = np.asarray(warm_history, dtype=float)
        if warm.ndim == 1:
            warm = np.broadcast_to(warm, (n, warm.shape[0])).copy()
        seen = np.concatenate([warm, prices[:, :step + 1]], axis=1)
    else:
        seen = prices[:, :step + 1]
    t = seen.shape[1]  # bars seen including the current one
    cur = seen[:, -1]
    logp = np.log(np.clip(seen, 1e-12, None))
    lr = np.diff(logp, axis=1) if t > 1 else np.zeros((n, 0))

    def cumret(h):
        if t <= 1:
            return np.zeros(n)
        return logp[:, -1] - logp[:, max(0, t - 1 - h)]

    def zscore(h):
        # Standardize the h-day move against the trailing 252d daily
        # return distribution: trailing data only, never future bars.
        if lr.shape[1] < 2:
            return np.zeros(n)
        trail = lr[:, max(0, lr.shape[1] - 252):]
        mu = trail.mean(axis=1)
        sd = trail.std(axis=1, ddof=0)
        daily = cumret(h) / max(h, 1)
        return (daily - mu) / np.maximum(sd, 1e-8)

    # Trailing peak over 252d and the trough since that peak.
    k0 = max(0, t - 252)
    window = seen[:, k0:]
    peak = window.max(axis=1)
    peak_idx = k0 + np.argmax(window, axis=1)
    trough = np.array([
        window[i, peak_idx[i] - k0:].min() if peak_idx[i] >= k0 else cur[i]
        for i in range(n)])
    drawdown = (peak - cur) / np.maximum(peak, 1e-12)
    trough_distance = (cur - trough) / np.maximum(trough, 1e-12)

    vol_5 = _trailing_vol(lr, lr.shape[1], 5)
    vol_21 = _trailing_vol(lr, lr.shape[1], 21)
    vol_60 = _trailing_vol(lr, lr.shape[1], 60)
    vol_ratio = vol_5 / np.maximum(vol_60, 1e-8)

    if lr.shape[1] >= 2:
        recent = lr[:, max(0, lr.shape[1] - 21):]
        signs = np.sign(recent)
        reversals = np.sum(signs[:, 1:] * signs[:, :-1] < 0, axis=1)
        sigma60_daily = vol_60 / np.sqrt(252.0)
        jumps = np.abs(recent) > 3.0 * sigma60_daily[:, np.newaxis]
        jump_freq = jumps.mean(axis=1)
    else:
        reversals = np.zeros(n)
        jump_freq = np.zeros(n)

    sigma21_daily = vol_21 / np.sqrt(252.0)
    trend_reliability = np.abs(cumret(21)) / np.maximum(
        sigma21_daily * np.sqrt(21.0), 1e-8)

    return {
        "persist_5": cumret(5),
        "persist_21": cumret(21),
        "persist_63": cumret(63),
        "persist_5_z": zscore(5),
        "persist_21_z": zscore(21),
        "persist_63_z": zscore(63),
        "drawdown": drawdown,
        "trough_distance": trough_distance,
        "vol_5": vol_5,
        "vol_21": vol_21,
        "vol_60": vol_60,
        "vol_ratio_5_60": vol_ratio,
        "reversals_21": reversals.astype(float),
        "jump_freq_21": jump_freq,
        "trend_reliability": trend_reliability,
        "prev_weight": np.zeros(n),
        "cushion": np.zeros(n),
        "breakeven": np.zeros(n),
        "history_bars": np.full(n, t),
    }


class WarmStartContext:
    """Pre-window prices for feature context, separate from trading.

    ``prices`` is a shared 1-D path or a per-path 2-D array, or None
    for a cold start. It never enters profit or loss: it only extends
    the trailing windows the machine reads. ``describe`` names the
    protocol so warm and cold runs are never mixed up in a report.
    """

    def __init__(self, prices=None):
        if prices is None:
            self.prices = None
            return
        p = np.asarray(prices, dtype=float)
        if p.ndim not in (1, 2) or p.size == 0:
            raise ValueError(
                "warm-start prices must be a non-empty 1-D or 2-D array")
        self.prices = p

    def describe(self):
        return "warm" if self.prices is not None else "cold"

    def for_paths(self, n_paths):
        if self.prices is None:
            return None
        if self.prices.ndim == 1:
            return np.broadcast_to(
                self.prices, (n_paths, self.prices.shape[0])).copy()
        if self.prices.shape[0] != n_paths:
            raise ValueError(
                f"warm-start rows {self.prices.shape[0]} do not match "
                f"{n_paths} paths")
        return self.prices.copy()


class RegimeStateMachine:
    """Finite-state re-risking machine: crisis -> transition -> recovery.

    Transitions (all thresholds validated so exits sit strictly
    inside entries -- the hysteresis):

    - recovery -> crisis when the trailing drawdown exceeds
      ``crisis_enter_drawdown`` or 21d vol exceeds
      ``crisis_enter_vol``. The trigger step sets the cooldown.
    - crisis -> transition only after the cooldown has run out, the
      drawdown is back below ``crisis_exit_drawdown``, 5d vol is
      below ``crisis_exit_vol`` (the last week has calmed; the entry
      trigger instead watches 21d vol, so the term structure is what
      separates the two), at least ``min_history`` bars of
      history exist, and the 21d persistence covers the cost-adjusted
      break-even (round-trip fee). No re-entry on one up day.
    - transition -> recovery when confirmation holds across
      independent horizons: 5d persistence positive, 21d persistence
      above ``recovery_enter_persist``, and the 5d/60d vol ratio at
      or below 1 (vol falling relative to its own history).
    - transition -> crisis on the same entry trigger as recovery
      (a renewed crash while confirmation is still building).
    - recovery -> crisis on the entry trigger; recovery has no
      separate exit to transition, so a recovery that fails goes
      straight back to crisis and the cooldown restarts.

    With ``allow_reentry=False`` crisis is absorbing: the machine
    never leaves it, which is the stay-derisked counterfactual the
    attribution reporter compares against.
    """

    def __init__(self,
                 crisis_enter_drawdown=DEFAULT_CRISIS_ENTER_DRAWDOWN,
                 crisis_enter_vol=DEFAULT_CRISIS_ENTER_VOL,
                 crisis_exit_drawdown=DEFAULT_CRISIS_EXIT_DRAWDOWN,
                 crisis_exit_vol=DEFAULT_CRISIS_EXIT_VOL,
                 recovery_enter_persist=0.03,
                 cooldown_steps=5,
                 min_history=21,
                 max_reversals_21=8,
                 min_trend_reliability=0.5,
                 utilization=None,
                 allow_reentry=True,
                 warm_start=None):
        if not 0.0 <= crisis_exit_drawdown < crisis_enter_drawdown:
            raise ValueError(
                "hysteresis needs 0 <= crisis_exit_drawdown < "
                f"crisis_enter_drawdown, got {crisis_exit_drawdown} vs "
                f"{crisis_enter_drawdown}")
        if not 0.0 < crisis_exit_vol < crisis_enter_vol:
            raise ValueError(
                "hysteresis needs 0 < crisis_exit_vol < "
                f"crisis_enter_vol, got {crisis_exit_vol} vs "
                f"{crisis_enter_vol}")
        if cooldown_steps < 0:
            raise ValueError("cooldown_steps must be >= 0")
        if min_history < 1:
            raise ValueError("min_history must be >= 1")
        self.crisis_enter_drawdown = float(crisis_enter_drawdown)
        self.crisis_enter_vol = float(crisis_enter_vol)
        self.crisis_exit_drawdown = float(crisis_exit_drawdown)
        self.crisis_exit_vol = float(crisis_exit_vol)
        self.recovery_enter_persist = float(recovery_enter_persist)
        self.cooldown_steps = int(cooldown_steps)
        self.min_history = int(min_history)
        self.max_reversals_21 = int(max_reversals_21)
        self.min_trend_reliability = float(min_trend_reliability)
        self.utilization = dict(DEFAULT_UTILIZATION)
        if utilization is not None:
            self.utilization.update(utilization)
        for state in REGIME_STATES:
            u = self.utilization[state]
            if not 0.0 <= u <= 1.0:
                raise ValueError(
                    f"utilization for {state} must lie in [0, 1], "
                    f"got {u}")
        self.allow_reentry = bool(allow_reentry)
        self.warm_start = warm_start \
            if isinstance(warm_start, WarmStartContext) \
            else WarmStartContext(warm_start)
        self._state = None
        self.log = []
        self.history_states = []

    def params(self):
        return {
            "crisis_enter_drawdown": self.crisis_enter_drawdown,
            "crisis_enter_vol": self.crisis_enter_vol,
            "crisis_exit_drawdown": self.crisis_exit_drawdown,
            "crisis_exit_vol": self.crisis_exit_vol,
            "recovery_enter_persist": self.recovery_enter_persist,
            "cooldown_steps": self.cooldown_steps,
            "min_history": self.min_history,
            "max_reversals_21": self.max_reversals_21,
            "min_trend_reliability": self.min_trend_reliability,
            "utilization": dict(self.utilization),
            "allow_reentry": self.allow_reentry,
            "warm_start": self.warm_start.describe(),
        }

    def _reset(self, n, feats):
        # Initial state reflects the history already visible: a
        # warm start that opens mid-crash starts in crisis, a calm
        # open starts in recovery. A cold start with no history has
        # zero drawdown and zero vol, so it starts in recovery.
        triggered = (feats["drawdown"] > self.crisis_enter_drawdown) \
            | (feats["vol_21"] > self.crisis_enter_vol)
        states = np.where(triggered, CRISIS, RECOVERY).astype(object)
        self._state = {
            "states": states,
            "cooldown": np.where(
                triggered, self.cooldown_steps, 0).astype(int),
            "prev_weight": np.zeros(n),
        }
        self.log = []
        self.history_states = []
        if np.any(triggered):
            for j in np.where(triggered)[0]:
                self._record(0, int(j), None, CRISIS, feats,
                             "warm-start opens in crisis")

    def _record(self, step, path, from_state, to_state, feats, reason):
        self.log.append({
            "step": int(step),
            "decision_timestamp": int(step),
            "path": int(path),
            "from": from_state,
            "to": to_state,
            "reason": reason,
            "features": {k: float(v[path]) for k, v in feats.items()
                         if k != "history_bars"},
            "history_bars": int(feats["history_bars"][path]),
        })

    def step(self, i, prices, wealth=None, prev_weight=None,
             floor=None, cost_rate=0.002):
        """Advance one bar; return (states, features, step events).

        ``prices`` is (n_paths, n_steps + 1) and only columns
        ``:i + 1`` are read. ``wealth`` is the current portfolio
        mark; the cushion feature is derived from it and ``floor``.
        ``prev_weight`` is the weight held into this step. The
        cost-adjusted break-even is the round-trip fee,
        ``2 * cost_rate``, in return terms.
        """
        prices = np.asarray(prices, dtype=float)
        if prices.ndim == 1:
            prices = prices[np.newaxis, :]
        n = prices.shape[0]
        warm = self.warm_start.for_paths(n)
        feats = regime_features(prices, i, warm_history=warm)
        if wealth is not None:
            feats["cushion"] = np.asarray(
                np.clip((np.asarray(wealth, dtype=float)
                         - (floor if floor is not None else 0.0))
                        / np.maximum(np.asarray(wealth, dtype=float),
                                     1e-12), -1.0, 1.0))
        if prev_weight is not None:
            feats["prev_weight"] = np.asarray(prev_weight, dtype=float)
        feats["breakeven"] = np.full(n, 2.0 * float(cost_rate))
        if i == 0 or self._state is None \
                or len(self._state["states"]) != n:
            self._reset(n, feats)
            # _reset consumed the step-0 features; record the states.
            self.history_states.append(self._state["states"].copy())
            return self._state["states"].copy(), feats, []
        st = self._state
        states = st["states"]
        events = []
        # Cooldown ticks down one full step at a time while in crisis.
        in_crisis = states == CRISIS
        st["cooldown"][in_crisis] = np.maximum(
            st["cooldown"][in_crisis] - 1, 0)
        trigger = (feats["drawdown"] > self.crisis_enter_drawdown) \
            | (feats["vol_21"] > self.crisis_enter_vol)
        # --- exits to crisis (renewed crash or first crash) ---
        to_crisis = ((states == RECOVERY) | (states == TRANSITION)) \
            & trigger
        for j in np.where(to_crisis)[0]:
            self._record(i, int(j), states[j], CRISIS, feats,
                         "drawdown or vol above crisis entry threshold")
            events.append(self.log[-1])
        states[to_crisis] = CRISIS
        st["cooldown"][to_crisis] = self.cooldown_steps
        # --- crisis -> transition (hysteresis exit + cooldown +
        # --- enough history + break-even covered) ---
        ready = np.zeros(n, dtype=bool)
        if self.allow_reentry:
            ready = (states == CRISIS) \
                & (st["cooldown"] == 0) \
                & (feats["drawdown"] < self.crisis_exit_drawdown) \
                & (feats["vol_5"] < self.crisis_exit_vol) \
                & (feats["history_bars"] >= self.min_history) \
                & (feats["persist_21"] > feats["breakeven"])
            for j in np.where(ready)[0]:
                self._record(i, int(j), CRISIS, TRANSITION, feats,
                             "cooldown done, drawdown/vol below exit "
                             "thresholds, history and break-even met")
                events.append(self.log[-1])
            states[ready] = TRANSITION
        # --- transition -> recovery (confirmation across horizons).
        # Only paths already in transition at the start of this step
        # can confirm: a path must spend at least one step in
        # transition, so crisis -> transition -> recovery is a real
        # sequence, not a same-step jump.
        was_transition = (states == TRANSITION) & ~ready
        confirm = was_transition \
            & (feats["persist_5"] > 0.0) \
            & (feats["persist_21"] > self.recovery_enter_persist) \
            & (feats["vol_ratio_5_60"] <= 1.0) \
            & (feats["reversals_21"] <= self.max_reversals_21) \
            & (feats["trend_reliability"] >= self.min_trend_reliability)
        for j in np.where(confirm)[0]:
            self._record(i, int(j), TRANSITION, RECOVERY, feats,
                         "5d/21d persistence confirmed, vol ratio "
                         "falling, reversals and trend reliability ok")
            events.append(self.log[-1])
        states[confirm] = RECOVERY
        if prev_weight is not None:
            st["prev_weight"] = np.asarray(prev_weight, dtype=float)
        self.history_states.append(states.copy())
        return states.copy(), feats, events

    def utilizations(self):
        """Current per-path budget utilization from the state."""
        if self._state is None:
            raise ValueError("machine has not stepped yet")
        return np.array([self.utilization[s]
                         for s in self._state["states"]], dtype=float)

    def states(self):
        if self._state is None:
            raise ValueError("machine has not stepped yet")
        return self._state["states"].copy()

    def reentry_steps(self, path=0):
        """Steps where this path left crisis (re-entry decisions)."""
        return [e["step"] for e in self.log
                if e["path"] == path and e["from"] == CRISIS]

    def exit_steps(self, path=0):
        """Steps where this path entered crisis (exit decisions)."""
        return [e["step"] for e in self.log
                if e["path"] == path and e["to"] == CRISIS
                and e["from"] is not None]
