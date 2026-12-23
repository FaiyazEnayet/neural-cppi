"""Dynamic risk multiplier and jump-aware cushion (R3).

The fixed CPPI multiplier is replaced by a state-dependent one driven
by a causal downside-loss bound ``q_t`` (see
``dhl.risk.downside_quantiles``):

``m_t = min(m_max, c / (q_t + cost_buffer + epsilon))`` and the risky
budget is ``B_t = min(cap, m_t * cushion / V)``.

The economics: if ``q_t`` were an admissible worst-case one-step
relative loss bound and costs were zero, the one-step wealth loss
from a gap of size ``q_t`` would be ``B_t * q_t <= c`` as a fraction
of the cushion, so one gap could consume at most ``c`` of the
cushion. With ``q_t`` estimated from trailing data that is only a
MODEL-BASED risk heuristic, not a guarantee: the first jump out of a
calm window exceeds any trailing quantile, and the coverage report
in ``dhl.risk.downside_quantiles`` is how that failure is measured.
``cost_buffer`` (default the 20 bps rebalance fee) prices the
round-trip cost of moving into the position into the bound.

Every weight function here takes the price paths ``S`` at build time
because ``q_t`` is a function of each path's own return history; the
built function then only indexes the precomputed multiplier by step,
so no future return can leak into an earlier decision. The
comparators are the contract's ladder: constant m = 2/3/4,
volatility-scaled m, exponentially weighted volatility plus downside
semivol, quantile-tail-scaled m, the shipped emergency brake, and the
matched learned multiplier (a trained policy under the same CPPI
budget, cap, floor and fee).

Hyperparameters are selected on tuning paths only
(``select_dynamic_params``); the comparison runner
(``compare_dynamic_multiplier``) never tunes on the paths it scores.
"""

import math

import numpy as np
import torch

from dhl.benchmarks import cppi_rules as rules
from dhl.experiments.cppi_learned import (
    CAP,
    COST_RATE,
    FLOOR,
    classic_cppi_weight,
    rollout,
)
from dhl.risk.downside_quantiles import (
    causal_loss_quantile,
    downside_semideviation,
)

DEFAULT_WINDOW = 60
DEFAULT_ALPHA = 0.95
DEFAULT_C = 0.50
DEFAULT_M_MAX = 4.0
DEFAULT_EPSILON = 1e-6
DEFAULT_MIN_LOSS = 0.005
DEFAULT_SAFETY = 1.0
DEFAULT_Q_REF = 0.02
DEFAULT_HALFLIFE = 21
DEFAULT_REF_VOL = 0.15
DEFAULT_REF_SEMI = 0.01


def dynamic_multiplier(q, c=DEFAULT_C, m_max=DEFAULT_M_MAX,
                       epsilon=DEFAULT_EPSILON):
    """Dynamic multiplier ``min(m_max, c / (q + epsilon))``.

    ``q`` is a one-step relative loss bound (nonnegative), ``c`` the
    fraction of the cushion one gap may consume, ``m_max`` the
    multiplier cap. Works on floats or torch tensors. A zero bound
    maps to ``m_max`` (no measured downside, no reason to cut), never
    to infinity.
    """
    if not float(c) > 0.0:
        raise ValueError(f"c must be positive, got {c}")
    if not float(m_max) > 0.0:
        raise ValueError(f"m_max must be positive, got {m_max}")
    if not float(epsilon) > 0.0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    if torch.is_tensor(q):
        if bool((q < 0).any()):
            raise ValueError("q must be nonnegative")
        return torch.clamp(float(c) / (q + float(epsilon)), max=float(m_max))
    q_f = float(q)
    if q_f < 0.0:
        raise ValueError(f"q must be nonnegative, got {q}")
    return min(float(m_max), float(c) / (q_f + float(epsilon)))


def _returns_with_history(S, history=None):
    """Log returns per path, with optional shared pre-window history.

    ``S`` is (n_paths, n_steps + 1) prices. ``history`` is 1-D shared
    pre-window prices (or None). Returns ``(lr, n_hist)`` where ``lr``
    is (n_paths, n_hist + n_steps) and ``n_hist`` counts history
    returns. The weight at step ``i`` is set before return
    ``lr[:, n_hist + i]`` realizes, so ``q`` for step ``i`` uses
    returns strictly before that column.
    """
    S_t = S if torch.is_tensor(S) else torch.as_tensor(
        np.asarray(S, dtype=float), dtype=torch.float64)
    if S_t.dim() == 1:
        S_t = S_t.unsqueeze(0)
    if S_t.dim() != 2 or S_t.shape[1] < 2:
        raise ValueError(
            f"S must be (n_paths, n_steps + 1) with n_steps >= 1, got "
            f"{tuple(S_t.shape)}")
    lr = torch.log(S_t[:, 1:] / S_t[:, :-1])
    n_hist = 0
    if history is not None:
        h = torch.as_tensor(np.asarray(history, dtype=float),
                            dtype=torch.float64)
        if h.dim() != 1 or h.shape[0] < 2:
            raise ValueError(
                "history must be 1-D prices with at least 2 points")
        if bool((h <= 0).any()):
            raise ValueError("history prices must be positive")
        hist_lr = torch.log(h[1:] / h[:-1])
        n_hist = int(hist_lr.shape[0])
        lr = torch.cat([hist_lr.unsqueeze(0).expand(lr.shape[0], -1), lr],
                       dim=1)
    return lr, n_hist


def _loss_quantile_tensor(lr, window, alpha, min_loss, safety):
    """Batched causal loss bound, one row per path.

    ``lr`` is (n_paths, L) log returns; output ``q`` is the same
    shape with ``q[:, i]`` bounding ``lr[:, i]`` from returns
    strictly before ``i`` (expanding while ``i < window``, rolling
    after). Same math as ``causal_loss_quantile`` applied per row.
    """
    losses = -lr.numpy()
    n_paths, L = losses.shape
    q = np.empty((n_paths, L), dtype=float)
    prefix = min(window, L)
    for i in range(prefix):
        if i == 0:
            q[:, i] = float(min_loss)
        else:
            q[:, i] = np.maximum(
                float(min_loss),
                float(safety) * np.quantile(
                    losses[:, :i], alpha, axis=1, method="linear"))
    if L > window:
        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(losses, window, axis=1)
        # windows[:, k] == losses[:, k:k+window] for q[:, window+k];
        # drop the last window (it would belong to q[:, L]).
        rolled = np.quantile(windows[:, :L - window, :], alpha, axis=2,
                             method="linear")
        q[:, window:] = np.maximum(float(min_loss),
                                   float(safety) * rolled)
    return torch.as_tensor(q, dtype=torch.float64)


def multiplier_series(S, window=DEFAULT_WINDOW, alpha=DEFAULT_ALPHA,
                      c=DEFAULT_C, m_max=DEFAULT_M_MAX,
                      epsilon=DEFAULT_EPSILON, min_loss=DEFAULT_MIN_LOSS,
                      safety=DEFAULT_SAFETY, cost_buffer=COST_RATE,
                      history=None):
    """Multiplier in force at every step: (n_paths, n_steps) tensor.

    ``m[:, i] = min(m_max, c / (q[:, i] + cost_buffer + epsilon))``
    where ``q[:, i]`` is the causal loss bound for the return that
    realizes after the weight at step ``i``. ``cost_buffer`` prices
    the rebalance fee into the bound; set it to 0 only to state the
    zero-cost invariant, never to trade.
    """
    if not float(cost_buffer) >= 0.0:
        raise ValueError(
            f"cost_buffer must be nonnegative, got {cost_buffer}")
    lr, n_hist = _returns_with_history(S, history=history)
    q = _loss_quantile_tensor(lr, window, alpha, min_loss, safety)
    q_step = q[:, n_hist:]
    return dynamic_multiplier(q_step + float(cost_buffer), c=c,
                              m_max=m_max, epsilon=epsilon)


def dynamic_quantile_weight_fn(S, window=DEFAULT_WINDOW,
                               alpha=DEFAULT_ALPHA, c=DEFAULT_C,
                               m_max=DEFAULT_M_MAX, epsilon=DEFAULT_EPSILON,
                               min_loss=DEFAULT_MIN_LOSS,
                               safety=DEFAULT_SAFETY,
                               cost_buffer=COST_RATE, floor=FLOOR, cap=CAP,
                               history=None):
    """R3 rule: CPPI budget at the dynamic jump-aware multiplier.

    The weight at step ``i`` is the classic CPPI budget
    ``min(cap, m_t * cushion / V)`` with ``m_t`` from
    ``multiplier_series``. The built function exposes its multiplier
    series as ``fn.multiplier_series`` for inspection and tests.
    """
    m = multiplier_series(
        S, window=window, alpha=alpha, c=c, m_max=m_max, epsilon=epsilon,
        min_loss=min_loss, safety=safety, cost_buffer=cost_buffer,
        history=history)

    def fn(i, V, tau_frac, cushion, feats):
        return classic_cppi_weight(
            V, floor=floor, multiplier=m[:, i], cap=cap)

    fn.multiplier_series = m
    return fn


def _ew_vol_tensor(lr, halflife, ref_vol):
    """Exponentially weighted trailing RMS vol, same alignment as ``q``.

    ``ew[:, i]`` uses returns strictly before ``i`` with halflife
    decay; with no history yet (``i == 0``) it is ``ref_vol``, the
    neutral value that leaves the base multiplier unchanged. The
    estimate is annualized (daily RMS times ``sqrt(252)``), the same
    scale as ``ref_vol`` and as the realized-vol feature the other
    vol-scaled rules consume: comparing a daily RMS near 0.01
    against an annualized reference of 0.15 inflated the ratio
    roughly sixteenfold and pinned the multiplier at its cap on
    almost every real market day, so the comparator never actually
    de-risked.
    """
    n_paths, L = lr.shape
    ew = np.empty((n_paths, L), dtype=float)
    decay = 0.5 ** (1.0 / float(halflife))
    r2 = lr.numpy() ** 2
    for i in range(L):
        if i == 0:
            ew[:, i] = float(ref_vol)
        else:
            w = decay ** np.arange(i - 1, -1, -1)
            ew[:, i] = math.sqrt(252.0) * np.sqrt(
                (r2[:, :i] * w).sum(axis=1) / w.sum())
    return torch.as_tensor(ew, dtype=torch.float64)


def ew_semivol_weight_fn(S, m_base=4.0, halflife=DEFAULT_HALFLIFE,
                         ref_vol=DEFAULT_REF_VOL,
                         ref_semi=DEFAULT_REF_SEMI, m_min=1.0, m_max=8.0,
                         window=DEFAULT_WINDOW, floor=FLOOR, cap=CAP,
                         history=None):
    """Comparator: EW volatility plus downside semivol multiplier.

    ``m_t = clip(m_base * (ref_vol / ew_vol_t)
    * (ref_semi / (semi_t + eps)), m_min, m_max)``. ``ew_vol_t`` and
    ``ref_vol`` are annualized volatilities; ``semi_t`` and
    ``ref_semi`` are daily downside semideviations. Both ratios are 1
    at their reference levels, so the rule equals the base multiplier
    in a reference regime, de-risks when either trailing vol or
    trailing downside semideviation runs hot, and levers up (to
    ``m_max``) when both run cold. A zero semideviation (no down
    moves in the window) maps to ``m_max`` through the clip, never to
    infinity.
    """
    if not float(halflife) > 0.0:
        raise ValueError(f"halflife must be positive, got {halflife}")
    if not float(ref_vol) > 0.0:
        raise ValueError(f"ref_vol must be positive, got {ref_vol}")
    if not float(ref_semi) > 0.0:
        raise ValueError(f"ref_semi must be positive, got {ref_semi}")
    lr, n_hist = _returns_with_history(S, history=history)
    ew = _ew_vol_tensor(lr, halflife, ref_vol)
    semi_np = np.stack([
        downside_semideviation(lr[p].numpy(), window=window)
        for p in range(lr.shape[0])
    ])
    semi = torch.as_tensor(semi_np, dtype=torch.float64)
    ratio = (float(ref_vol) / ew.clamp_min(1e-8)) * (
        float(ref_semi) / (semi + 1e-8))
    m_full = torch.clamp(float(m_base) * ratio,
                         min=float(m_min), max=float(m_max))
    m = m_full[:, n_hist:]

    def fn(i, V, tau_frac, cushion, feats):
        return classic_cppi_weight(
            V, floor=floor, multiplier=m[:, i], cap=cap)

    fn.multiplier_series = m
    return fn


def tail_scaled_weight_fn(S, window=DEFAULT_WINDOW, alpha=DEFAULT_ALPHA,
                          m_base=4.0, q_ref=DEFAULT_Q_REF, m_min=1.0,
                          m_max=8.0, min_loss=DEFAULT_MIN_LOSS,
                          safety=DEFAULT_SAFETY, cost_buffer=COST_RATE,
                          floor=FLOOR, cap=CAP, history=None):
    """Comparator: quantile-tail-scaled multiplier.

    ``m_t = clip(m_base * q_ref / (q_t + cost_buffer + eps),
    m_min, m_max)`` using the same causal ``q_t`` as the R3 rule.
    Unlike the R3 rule, which budgets a fixed cushion fraction
    ``c`` against the bound, this rung anchors at a base multiplier
    and scales it by the ratio of a reference tail loss to the
    current one. ``q_ref`` is a calibration constant, fixed on
    tuning data (the median ``q`` on the tuning paths).
    """
    lr, n_hist = _returns_with_history(S, history=history)
    q = _loss_quantile_tensor(lr, window, alpha, min_loss, safety)
    q_step = q[:, n_hist:]
    m_full = torch.clamp(
        float(m_base) * float(q_ref)
        / (q_step + float(cost_buffer) + 1e-8),
        min=float(m_min), max=float(m_max))
    m = m_full

    def fn(i, V, tau_frac, cushion, feats):
        return classic_cppi_weight(
            V, floor=floor, multiplier=m[:, i], cap=cap)

    fn.multiplier_series = m
    return fn


def select_dynamic_params(candidates, tuning_S, window=DEFAULT_WINDOW,
                          alpha=DEFAULT_ALPHA, min_loss=DEFAULT_MIN_LOSS,
                          safety=DEFAULT_SAFETY, cost_buffer=COST_RATE,
                          floor=FLOOR, cap=CAP, cost_rate=COST_RATE):
    """Pick (c, m_max) on tuning paths only.

    Each candidate runs the dynamic rule on ``tuning_S``. The winner
    minimizes terminal breaches, then maximizes mean terminal
    wealth; ties go to the earliest candidate. This is the same
    criterion ``dhl.eval.comparators.select_multiplier`` uses, so
    the dynamic rule and the fixed-multiplier rule are selected on
    identical terms. ``tuning_S`` must be disjoint from every
    evaluation path set: tuning on the eval paths would leak the
    answer into the comparison. Returns ``(best, provenance)``.
    """
    S = tuning_S if torch.is_tensor(tuning_S) else torch.as_tensor(
        np.asarray(tuning_S, dtype=float), dtype=torch.float64)
    best = None
    tried = []
    for cand in candidates:
        c = float(cand["c"])
        m_max = float(cand["m_max"])
        fn = dynamic_quantile_weight_fn(
            S, window=window, alpha=alpha, c=c, m_max=m_max,
            min_loss=min_loss, safety=safety, cost_buffer=cost_buffer,
            floor=floor, cap=cap)
        with torch.no_grad():
            V_T = rollout(S, fn, floor=floor, cost_rate=cost_rate, cap=cap)
        breaches = int((V_T < floor).sum())
        mean_wealth = float(V_T.mean())
        tried.append({"c": c, "m_max": m_max, "breaches": breaches,
                      "mean_wealth": mean_wealth})
        key = (breaches, -mean_wealth)
        if best is None or key < best[0]:
            best = (key, {"c": c, "m_max": m_max}, breaches, mean_wealth)
    _, best_params, breaches, mean_wealth = best
    provenance = {
        "selection_kind": "tuned",
        "criterion": "min terminal breaches, then max mean wealth",
        "candidates": tried,
        "n_tuning_paths": int(S.shape[0]),
        "n_steps": int(S.shape[1] - 1),
        "best_breach_count": breaches,
        "best_mean_wealth": mean_wealth,
    }
    return best_params, provenance


def _arm_metrics(V_T, path, ledger, floor):
    """One comparison row from a rollout's path and ledger."""
    return {
        "mean_wealth": float(V_T.mean()),
        "std_wealth": float(V_T.std()),
        "min_wealth": float(path.min()),
        "mean_min_wealth": float(path.min(dim=1).values.mean()),
        "breach_count_terminal": int((V_T < floor).sum()),
        "breach_count_anytime": int(
            (path.min(dim=1).values < floor).sum()),
        "mean_shortfall": float(
            torch.relu(torch.full_like(V_T, floor) - V_T).mean()),
        "turnover": float(
            ((ledger["notional"].sum(dim=1)
              + ledger["liquidation_notional"]) / 100.0).mean()),
        "fees": float(ledger["cum_fees"].mean()),
        "avg_weight": float(ledger["weight"].mean()),
        "max_weight": float(ledger["weight"].max()),
        "n_paths": int(V_T.shape[0]),
        "n_steps": int(path.shape[1] - 1),
    }


def compare_dynamic_multiplier(S, dynamic_params, policy=None,
                               window=DEFAULT_WINDOW, alpha=DEFAULT_ALPHA,
                               min_loss=DEFAULT_MIN_LOSS,
                               safety=DEFAULT_SAFETY,
                               cost_buffer=COST_RATE, floor=FLOOR, cap=CAP,
                               cost_rate=COST_RATE, history=None,
                               q_ref=DEFAULT_Q_REF):
    """Run the R3 ladder on one path set; return the table.

    Every arm trades the same paths under the same floor, cap and
    fee, so cross-arm differences are strategy differences. The
    dynamic arm runs at the tuned ``dynamic_params`` (``c``,
    ``m_max``); its selection provenance is the caller's
    responsibility and must come from tuning data disjoint from
    ``S``. The learned arm, when a policy is given, is the matched
    constrained rung: the network proposes, the classic CPPI budget
    disposes, under the same cap and brake as the rules.

    ``outperforms`` states the contract's headline test exactly: the
    learned method outperforms the strongest rule when it has no
    more terminal breaches AND higher mean terminal wealth. Both
    numbers are reported alongside the boolean, so the verdict is
    checkable, not asserted.
    """
    S_t = S if torch.is_tensor(S) else torch.as_tensor(
        np.asarray(S, dtype=float), dtype=torch.float64)
    if S_t.dim() == 1:
        S_t = S_t.unsqueeze(0)

    def run(fn):
        with torch.no_grad():
            V_T, path, ledger = rollout(
                S_t, fn, floor=floor, cost_rate=cost_rate, cap=cap,
                return_path=True, return_ledger=True)
        return _arm_metrics(V_T, path, ledger, floor)

    arms = {}
    arms["dynamic"] = run(dynamic_quantile_weight_fn(
        S_t, window=window, alpha=alpha, c=float(dynamic_params["c"]),
        m_max=float(dynamic_params["m_max"]), min_loss=min_loss,
        safety=safety, cost_buffer=cost_buffer, floor=floor, cap=cap,
        history=history))
    for m in (2.0, 3.0, 4.0):
        arms[f"classic_m{int(m)}"] = run(rules.classic_weight_fn(
            multiplier=m, floor=floor, cap=cap))
    arms["classic_m4_brake"] = run(rules.brake_weight_fn(
        multiplier=4.0, floor=floor, cap=cap))
    arms["dynamic_vol"] = run(rules.dynamic_vol_weight_fn(
        multiplier=4.0, floor=floor, cap=cap))
    arms["ew_semivol"] = run(ew_semivol_weight_fn(
        S_t, window=window, floor=floor, cap=cap, history=history))
    arms["tail_scaled"] = run(tail_scaled_weight_fn(
        S_t, window=window, alpha=alpha, q_ref=q_ref, min_loss=min_loss,
        safety=safety, cost_buffer=cost_buffer, floor=floor, cap=cap,
        history=history))
    if policy is not None:
        fns = rules.learned_weight_fns(
            policy, multiplier=4.0, floor=floor, cap=cap)
        # The policy is float32 (the repo convention: evaluate()
        # casts paths to float32); run its arm on a float32 copy of
        # the same paths so the comparison stays apples to apples.
        S32 = S_t.to(torch.float32)
        with torch.no_grad():
            V_T, path, ledger = rollout(
                S32, fns["learned_constrained"], floor=floor,
                cost_rate=cost_rate, cap=cap, return_path=True,
                return_ledger=True)
        arms["learned_constrained"] = _arm_metrics(V_T, path, ledger,
                                                   floor)

    rule_names = [n for n in arms if n != "learned_constrained"]
    best_rule = min(
        rule_names,
        key=lambda n: (arms[n]["breach_count_terminal"],
                       -arms[n]["mean_wealth"]))
    best_overall = min(
        arms,
        key=lambda n: (arms[n]["breach_count_terminal"],
                       -arms[n]["mean_wealth"]))
    verdict = {"learned_present": "learned_constrained" in arms,
               "best_rule": best_rule,
               "best_overall": best_overall,
               "outperforms": None}
    if "learned_constrained" in arms:
        learned = arms["learned_constrained"]
        best = arms[best_rule]
        verdict["outperforms"] = bool(
            learned["breach_count_terminal"]
            <= best["breach_count_terminal"]
            and learned["mean_wealth"] > best["mean_wealth"])
        verdict["learned_mean_wealth"] = learned["mean_wealth"]
        verdict["best_rule_mean_wealth"] = best["mean_wealth"]
        verdict["learned_breaches"] = learned["breach_count_terminal"]
        verdict["best_rule_breaches"] = best["breach_count_terminal"]
    return {"arms": arms, "verdict": verdict}


# --- sensitivity fixtures -------------------------------------------------

def gap_prices(gap=-0.20, gap_step=30, n_steps=60, start=100.0):
    """Flat prices with one overnight gap.

    Prices sit at ``start`` until ``gap_step``, then sit at
    ``start * (1 + gap)``. The weight set at step ``gap_step`` is
    the one exposed to the gap: the return after that rebalance is
    the gap itself. A negative ``gap`` is a down-jump.
    """
    if not -1.0 < float(gap) < 0.0:
        raise ValueError(f"gap must be a down-jump in (-1, 0), got {gap}")
    if not 0 <= int(gap_step) < int(n_steps):
        raise ValueError(
            f"gap_step must lie in [0, n_steps), got {gap_step}")
    prices = np.full(int(n_steps) + 1, float(start))
    prices[int(gap_step) + 1:] = float(start) * (1.0 + float(gap))
    return prices


def delayed_weight_fn(fn):
    """Delay a weight function by one step.

    The weight decided at step ``i`` is applied at step ``i + 1``;
    step 0 applies its own decision (no earlier decision exists).
    The delay breaks the ``q_t`` bound by construction: the bound
    assumes the weight and the loss it budgets for are simultaneous,
    and a one-day execution lag voids that simultaneity. The fixture
    measures how much, it does not repair it.
    """
    state = {"prev": None}

    def delayed(i, V, tau_frac, cushion, feats):
        w = fn(i, V, tau_frac, cushion, feats)
        if i == 0 or state["prev"] is None:
            state["prev"] = w
            return w
        out, state["prev"] = state["prev"], w
        return out

    return delayed


def run_sensitivity(gap_sizes=(0.05, 0.10, 0.20, 0.30),
                    cost_rates=(COST_RATE, 0.01),
                    dynamic_params=None, floor=FLOOR, cap=CAP):
    """Gap-size, cost and delay sensitivity of the dynamic rule.

    For each gap size a flat path gaps once at step 30; the dynamic
    rule (at ``dynamic_params``, default ``c=0.50, m_max=4.0``) and
    classic m4 trade it. Each row reports the cushion fraction the
    gap consumed (weight times gap over cushion per wealth), the
    terminal wealth and whether the floor was breached. The same gap
    is then run with the dynamic rule delayed one day and with a
    100 bps fee, so the cost of the delay and of the fee is a number,
    not a claim. Deterministic and training-free.
    """
    params = dict(dynamic_params or {"c": DEFAULT_C,
                                     "m_max": DEFAULT_M_MAX})
    rows = []
    for gap in gap_sizes:
        S = torch.as_tensor(gap_prices(gap=-float(gap))[None, :],
                            dtype=torch.float64)
        for cost_rate in cost_rates:
            for delayed in (False, True):
                fn = dynamic_quantile_weight_fn(
                    S, c=float(params["c"]), m_max=float(params["m_max"]),
                    floor=floor, cap=cap)
                if delayed:
                    fn = delayed_weight_fn(fn)
                with torch.no_grad():
                    V_T, path, ledger = rollout(
                        S, fn, floor=floor, cost_rate=float(cost_rate),
                        cap=cap, return_path=True, return_ledger=True)
                # Wealth across the gap step: path[:, 30] pre-gap,
                # path[:, 31] post-gap.
                v_pre = float(path[0, 30])
                v_post = float(path[0, 31])
                cushion_pre = max(v_pre - floor, 0.0)
                consumed = ((v_pre - v_post) / cushion_pre
                            if cushion_pre > 0 else 0.0)
                rows.append({
                    "gap": float(gap),
                    "cost_rate": float(cost_rate),
                    "delayed": bool(delayed),
                    "arm": "dynamic",
                    "cushion_consumed": consumed,
                    "terminal_wealth": float(V_T[0]),
                    "breached": bool(float(V_T[0]) < floor),
                    "fees": float(ledger["cum_fees"][0]),
                })
        # Classic m4 on the same gap at the base fee, for reference.
        fn_c = rules.classic_weight_fn(multiplier=4.0, floor=floor,
                                       cap=cap)
        with torch.no_grad():
            V_T, path = rollout(
                S, fn_c, floor=floor, cost_rate=COST_RATE, cap=cap,
                return_path=True)
        rows.append({
            "gap": float(gap),
            "cost_rate": COST_RATE,
            "delayed": False,
            "arm": "classic_m4",
            "cushion_consumed": (
                (float(path[0, 30]) - float(path[0, 31]))
                / max(float(path[0, 30]) - floor, 0.0)),
            "terminal_wealth": float(V_T[0]),
            "breached": bool(float(V_T[0]) < floor),
            "fees": None,
        })
    return rows


def run_r3(tuning_S, eval_S, policy=None, candidates=None,
           window=DEFAULT_WINDOW, alpha=DEFAULT_ALPHA,
           min_loss=DEFAULT_MIN_LOSS, safety=DEFAULT_SAFETY,
           cost_buffer=COST_RATE, floor=FLOOR, cap=CAP,
           cost_rate=COST_RATE, history=None):
    """End-to-end R3 report: tune, compare, stress.

    ``candidates`` are (c, m_max) pairs tried on ``tuning_S`` only;
    the winner runs the dynamic arm on ``eval_S`` against the full
    ladder, with the learned arm added when a policy is given. The
    sensitivity fixtures run training-free alongside. Everything in
    the report is deterministic given the inputs: no hidden state,
    no fresh randomness. Returns selection provenance, the arms
    table, the learned-vs-best-rule verdict, and the sensitivity
    rows.
    """
    cands = candidates or [
        {"c": 0.25, "m_max": 4.0},
        {"c": 0.50, "m_max": 4.0},
        {"c": 0.50, "m_max": 6.0},
        {"c": 0.75, "m_max": 4.0},
        {"c": 1.00, "m_max": 4.0},
    ]
    best, provenance = select_dynamic_params(
        cands, tuning_S, window=window, alpha=alpha, min_loss=min_loss,
        safety=safety, cost_buffer=cost_buffer, floor=floor, cap=cap,
        cost_rate=cost_rate)
    comparison = compare_dynamic_multiplier(
        eval_S, best, policy=policy, window=window, alpha=alpha,
        min_loss=min_loss, safety=safety, cost_buffer=cost_buffer,
        floor=floor, cap=cap, cost_rate=cost_rate, history=history)
    return {
        "selection": provenance,
        "selected_params": best,
        "comparison": comparison,
        "sensitivity": run_sensitivity(dynamic_params=best, floor=floor,
                                       cap=cap),
    }
