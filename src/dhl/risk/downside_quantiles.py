"""Causal one-step downside-loss estimates for jump-aware CPPI (R3).

The dynamic multiplier of R3 needs a loss bound ``q_t`` for the next
rebalancing step: an admissible worst-case one-step relative loss,
estimated only from returns that already happened. Every function
here is strictly causal: the estimate for period ``i`` uses returns
strictly before ``i`` and nothing else. The alignment matches
``dhl.risk.forecast.rolling_quantile_forecast`` (output ``k`` is the
forecast for period ``window + k``); this module adds the expanding
prefix so a series is defined from the first step, a conservative
floor and safety multiplier, and the coverage-failure report the R3
contract requires for historical jumps.

A ``q_t`` from past data is a MODEL-BASED risk heuristic, not a
guarantee: a jump larger than anything in the trailing window breaks
the bound, and the coverage report below is how that failure is
measured, not hidden.
"""

import numpy as np


def _validate_returns(log_returns, name="log_returns"):
    arr = np.asarray(log_returns, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def one_step_losses(log_returns):
    """Signed one-step losses: ``-log return``.

    Gains are negative losses, so the upper quantile of this series
    is the tail loss level the multiplier rule budgets against.
    """
    return -_validate_returns(log_returns)


def causal_loss_quantile(log_returns, window=60, alpha=0.95,
                         min_loss=0.005, safety=1.0):
    """Causal downside-loss bound ``q`` for every step.

    ``q[i]`` bounds the return at index ``i`` and is computed from
    losses strictly before ``i``: while ``i < window`` the window
    expands over ``losses[:i]``; from ``i >= window`` it rolls over
    ``losses[i - window:i]``. The bound is
    ``safety * quantile(losses, alpha)``, floored at ``min_loss``,
    where the quantile is the linear-interpolation rule (the same
    rule ``dhl.risk.forecast.empirical_quantile`` uses). With no
    history yet (``i == 0``) the bound is ``min_loss``: a rule with
    no data must fall back to its floor, not to zero.

    ``alpha`` is the target coverage level in (0, 1). ``safety``
    multiplies the quantile (``safety > 1`` is more conservative).
    ``min_loss`` is the smallest loss the rule ever budgets for; it
    stops the multiplier exploding in a dead-calm window where the
    trailing quantile would otherwise be ~0.
    """
    losses = one_step_losses(log_returns)
    if not isinstance(window, (int, np.integer)) or int(window) < 1:
        raise ValueError(f"window must be a positive integer, got {window}")
    window = int(window)
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not float(min_loss) >= 0.0:
        raise ValueError(f"min_loss must be nonnegative, got {min_loss}")
    if not float(safety) > 0.0:
        raise ValueError(f"safety must be positive, got {safety}")
    n = losses.size
    q = np.empty(n, dtype=float)
    # Expanding prefix: q[i] from losses[:i]; q[0] has no data.
    prefix = min(window, n)
    for i in range(prefix):
        if i == 0:
            q[i] = float(min_loss)
        else:
            q[i] = max(float(min_loss),
                       float(safety) * float(
                           np.quantile(losses[:i], alpha, method="linear")))
    # Rolling part: q[i] from losses[i - window:i].
    if n > window:
        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(losses, window)  # (n-window+1, window)
        # windows[k] == losses[k:k+window] == the window for q[window+k];
        # the last window would belong to q[n], out of range, so drop it.
        rolled = np.quantile(windows[:n - window], alpha, axis=1,
                             method="linear")
        q[window:] = np.maximum(float(min_loss), float(safety) * rolled)
    return q


def coverage_failures(q, realized_losses):
    """Coverage failures of a bound against realized losses.

    ``q[i]`` bounds ``realized_losses[i]``; a period fails when the
    realized loss exceeds the bound. Returns ``n``, ``n_fail``,
    ``fail_rate`` and the failing indices. This is a descriptive
    statistic, not a guarantee: a bound fitted on calm history fails
    exactly when the regime changes, which is the event it exists to
    measure.
    """
    q_arr = np.asarray(q, dtype=float)
    r_arr = np.asarray(realized_losses, dtype=float)
    if q_arr.ndim != 1 or r_arr.ndim != 1:
        raise ValueError("q and realized_losses must both be 1-D")
    if q_arr.size != r_arr.size:
        raise ValueError(
            f"q ({q_arr.size}) and realized_losses ({r_arr.size}) "
            "must match")
    if q_arr.size == 0:
        raise ValueError("q and realized_losses must not be empty")
    if not np.all(np.isfinite(q_arr)) or not np.all(np.isfinite(r_arr)):
        raise ValueError("q and realized_losses must contain only finite values")
    fails = r_arr > q_arr
    return {
        "n": int(q_arr.size),
        "n_fail": int(fails.sum()),
        "fail_rate": float(fails.mean()),
        "fail_idx": [int(i) for i in np.nonzero(fails)[0]],
    }


def jump_failures(q, realized_losses, jump_threshold=0.03):
    """Coverage failures restricted to jump periods.

    A jump period is one whose realized loss exceeds
    ``jump_threshold`` (a 3% one-day loss by default). Returns the
    number of jump periods, how many of them the bound failed to
    cover, and the jump failure rate (``None`` when the series has
    no jumps). This is the R3 coverage report for historical jumps:
    the bound is judged where it matters, on the days that can
    breach a floor, not on the calm days it trivially covers.
    """
    q_arr = np.asarray(q, dtype=float)
    r_arr = np.asarray(realized_losses, dtype=float)
    if q_arr.ndim != 1 or r_arr.ndim != 1:
        raise ValueError("q and realized_losses must both be 1-D")
    if q_arr.size != r_arr.size:
        raise ValueError(
            f"q ({q_arr.size}) and realized_losses ({r_arr.size}) "
            "must match")
    if not float(jump_threshold) > 0.0:
        raise ValueError(
            f"jump_threshold must be positive, got {jump_threshold}")
    jumps = r_arr > float(jump_threshold)
    n_jumps = int(jumps.sum())
    if n_jumps == 0:
        return {"n_jumps": 0, "n_jump_fail": 0, "jump_fail_rate": None,
                "jump_idx": []}
    jump_fails = jumps & (r_arr > q_arr)
    return {
        "n_jumps": n_jumps,
        "n_jump_fail": int(jump_fails.sum()),
        "jump_fail_rate": float(jump_fails.sum() / n_jumps),
        "jump_idx": [int(i) for i in np.nonzero(jumps)[0]],
    }


def downside_semideviation(log_returns, window=60):
    """Trailing downside semideviation, same alignment as ``q``.

    ``semi[i]`` is ``sqrt(mean(min(r, 0) ** 2))`` over returns
    strictly before ``i`` (expanding while ``i < window``, rolling
    after). ``semi[0]`` is 0.0: no history, no measured downside.
    Used by the exponentially weighted volatility plus downside
    semivol comparator in ``dhl.benchmarks.dynamic_cppi``.
    """
    r = _validate_returns(log_returns)
    if not isinstance(window, (int, np.integer)) or int(window) < 1:
        raise ValueError(f"window must be a positive integer, got {window}")
    window = int(window)
    n = r.size
    down = np.minimum(r, 0.0) ** 2
    semi = np.empty(n, dtype=float)
    prefix = min(window, n)
    for i in range(prefix):
        semi[i] = float(np.sqrt(down[:i].mean())) if i > 0 else 0.0
    if n > window:
        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(down, window)
        semi[window:] = np.sqrt(windows[:n - window].mean(axis=1))
    return semi
