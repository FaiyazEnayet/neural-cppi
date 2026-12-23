"""Multi-asset budget contract: the source contract (R7), part 1.

The single-risky-index model has no asset-selection degree of freedom.
This module states the multi-asset replacement contract, with the
same structure as the single-asset budget contract in
``dhl.policies.budget_allocator``:

    B_t = min(cap, m_t * max(V_t - F, 0) / V_t)   (total risky budget)
    p_t in [0, 1]^N, sum(p_t) = 1                  (allocation vector)
    w_t = B_t * u_t * p_t                          (executed risky weights)
    cash weight = 1 - sum(w_t)

``B_t`` comes from the floor and a conservative portfolio-tail
estimate: the CPPI multiplier is scaled down when the tail estimate
exceeds its limit, so a riskier book deploys a smaller budget. The
allocation vector ``p_t`` splits the budget across the tradable
risky assets; cash is separate from risky exposures by construction,
and every weight function here is validated fail-closed (long-only,
summing to one), so no allocation can silently short or borrow.

Part 1 scope: this contract, the deterministic allocation rules
(equal-weight, volatility parity, static risk parity, conservative
dynamic allocation), the matched traditional comparator (classic
CPPI on a fixed mix), an independent scalar oracle, data
provenance, and baseline capture over seeded scenarios. No training
run, no policy promotion, no performance claim; the learned
allocation, the ablations (budget-only, allocation-only, jointly
learned) and the research question itself are part 2. The softmax
multi-asset policy is included in the baseline only as its seeded,
untrained contract object, never as a trained result.

Part 2 scope: the learned allocation, budget and joint policies
below, trained through this same budget contract on asynchronous
multi-regime bootstraps (see ``block_bootstrap_paths_async`` in
``dhl.experiments.cppi_multi``), and the ablation report answering
the research question: does neural asset selection add value once
deterministic total-risk insurance is fair? The learned policies
never bypass the contract: the allocation split still sums to one
and stays long-only, the budget fraction still lies in [0, 1], and
the executed weights are still ``B_t * u_t * p_t`` with the
remainder in cash, so every accounting identity part 1 pinned
still applies to them.

Execution goes through the existing multi-asset ``rollout_multi``
in ``dhl.experiments.cppi_multi``, which accounts every trade with
the shared kernel in ``dhl.backtest.execution``. The oracle below
shares no code with that kernel: it solves the self-financing
rebalance equation for post-fee wealth by bisection in plain
float64 Python, so agreement between the two is an independent
check, not the same formula twice.

Data provenance: a price series is either genuine committed market
data or explicitly labelled simulated. Pre-inception instrument
prices are never invented: a genuine series covers only the dates
the committed files actually hold, and a simulated series carries
its generator's name in its provenance record.
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn

from dhl.experiments.cppi_learned import (
    CAP,
    COST_RATE,
    DT,
    FLOOR,
    R,
    V0,
    classic_cppi_weight,
)

ALLOCATION_TOL = 1e-9
# Multi-asset comparisons use the no-leverage cap (the original
# single-asset README numbers used a 1.5 cap and are kept separate).
MULTI_CAP = 1.0


# --- data provenance ---------------------------------------------------------


def validate_price_calendar(tickers, dates, prices):
    """Fail closed on a price series whose calendar cannot be trusted.

    ``dates`` must be strictly increasing ISO date strings, one per
    price row, with no duplicates; ``prices`` must be finite and
    strictly positive with one column per ticker. Returns the
    (dates, prices) pair unchanged. A series that fails any of these
    is not a price series: it raises instead of being silently used.
    """
    if len(tickers) < 1:
        raise ValueError("at least one ticker is required")
    if len(dates) < 2:
        raise ValueError("need at least two dates")
    if len(set(dates)) != len(dates):
        raise ValueError("price calendar has duplicate dates")
    if list(dates) != sorted(dates):
        raise ValueError("price calendar is not in increasing order")
    P = np.asarray(prices, dtype=float)
    if P.ndim != 2 or P.shape != (len(dates), len(tickers)):
        raise ValueError(
            f"prices shape {P.shape} must be "
            f"({len(dates)}, {len(tickers)})")
    if not np.isfinite(P).all():
        raise ValueError("prices must be finite")
    if bool((P <= 0.0).any()):
        raise ValueError("prices must be strictly positive")
    return list(dates), P


def price_provenance(tickers, dates, source, origin):
    """Provenance record for one multi-asset price series.

    ``source`` is ``"genuine"`` for committed market data or
    ``"simulated"`` for a labelled generator; anything else raises.
    ``origin`` names the files or the generator, so a reader can tell
    exactly where every price came from. The calendar is validated
    before the record is built.
    """
    if source not in ("genuine", "simulated"):
        raise ValueError(
            f"price source must be 'genuine' or 'simulated', got "
            f"{source!r}")
    dates, _ = validate_price_calendar(
        tickers, dates,
        np.ones((len(dates), len(tickers))))
    return {
        "source": source,
        "origin": origin,
        "tickers": list(tickers),
        "n_dates": len(dates),
        "start": dates[0],
        "end": dates[-1],
    }


def genuine_aligned_prices(tickers, data_dir=None):
    """Genuine aligned prices from the committed daily CSVs.

    Returns ``(dates, prices, provenance)`` where ``prices`` has
    shape ``(len(dates), len(tickers))`` and starts at 100.0 per
    asset, built from the committed adjusted closes on their common
    trading dates. The provenance source is ``"genuine"`` and names
    the CSV parts, so the series is traceable to the files. Raises
    when a ticker has no committed file: a missing genuine series is
    never silently replaced by a simulated one.
    """
    from dhl.markets.real import committed_ticker_files, load_aligned_returns

    kwargs = {} if data_dir is None else {"data_dir": data_dir}
    dates, rets = load_aligned_returns(tickers, **kwargs)
    P = np.empty((len(dates), len(tickers)))
    for j, t in enumerate(tickers):
        P[:, j] = 100.0 * np.exp(
            np.concatenate([[0.0], np.cumsum(rets[t])]))
    files = []
    for t in tickers:
        files += [os.path.basename(f)
                  for f in committed_ticker_files(t, **kwargs)]
    provenance = price_provenance(
        tickers, dates, "genuine",
        "committed daily bars (AdjClose): " + ", ".join(files))
    return dates, P, provenance


def simulated_prices(tickers, n_dates, sigmas, drift=R, seed=0,
                     start="2015-01-02"):
    """Explicitly simulated prices, labelled as such in provenance.

    One GBM path per ticker with its own volatility, on a synthetic
    business-day calendar starting at ``start``. The provenance
    source is ``"simulated"`` and names the generator, so a simulated
    series can never be mistaken for market data.
    """
    import datetime

    from dhl.markets.gbm import simulate_gbm

    if len(sigmas) != len(tickers):
        raise ValueError(
            f"{len(sigmas)} sigmas for {len(tickers)} tickers")
    day = datetime.date.fromisoformat(start)
    dates = []
    while len(dates) < n_dates:
        if day.weekday() < 5:
            dates.append(day.isoformat())
        day += datetime.timedelta(days=1)
    P = np.empty((n_dates, len(tickers)))
    for j, sigma in enumerate(sigmas):
        P[:, j] = simulate_gbm(1, n_dates - 1, (n_dates - 1) * DT,
                               100.0, drift, float(sigma),
                               seed=int(seed) + j)[0]
    provenance = price_provenance(
        tickers, dates, "simulated",
        "dhl.markets.gbm.simulate_gbm (explicitly simulated)")
    return dates, P, provenance


# --- the budget ------------------------------------------------------------


def tail_adjusted_multiplier(multiplier, tail_risk, tail_limit):
    """Scale the CPPI multiplier down when the tail estimate is high.

    ``tail_risk`` is a conservative portfolio-tail estimate (for
    example a one-day expected shortfall of the risky leg) and
    ``tail_limit`` the largest tail the budget tolerates at full
    multiplier. The effective multiplier is
    ``multiplier * min(1, tail_limit / tail_risk)``: a book whose
    tail estimate is at or below the limit keeps the full
    multiplier, and a riskier book is scaled down in proportion.
    Both inputs must be positive; a nonpositive tail estimate is
    not a tail estimate and raises.
    """
    if multiplier <= 0.0:
        raise ValueError(f"multiplier must be positive, got {multiplier}")
    if tail_risk <= 0.0:
        raise ValueError(f"tail_risk must be positive, got {tail_risk}")
    if tail_limit <= 0.0:
        raise ValueError(f"tail_limit must be positive, got {tail_limit}")
    return float(multiplier) * min(1.0, tail_limit / tail_risk)


def multi_asset_budget(V, floor=FLOOR, multiplier=4.0, cap=MULTI_CAP,
                       tail_risk=None, tail_limit=None):
    """Total allowable risky budget B_t.

    ``B_t = min(cap, m_t * max(V - F, 0) / V)`` with ``m_t`` the
    tail-adjusted multiplier when ``tail_risk`` and ``tail_limit``
    are both given, else the plain multiplier. With a constant
    multiplier this is exactly ``classic_cppi_weight`` at the same
    multiplier, computed with the same operations, so the budget
    with fraction 1 and a fixed mix reproduces classical CPPI bit
    for bit. Works on floats or torch tensors.
    """
    m = multiplier
    if tail_risk is not None or tail_limit is not None:
        if tail_risk is None or tail_limit is None:
            raise ValueError(
                "tail_risk and tail_limit must be given together")
        m = tail_adjusted_multiplier(multiplier, tail_risk, tail_limit)
    if torch.is_tensor(V):
        cushion = torch.clamp(V - floor, min=0.0)
        w = m * cushion / V.clamp_min(1e-8)
        return torch.clamp(w, max=cap)
    cushion = max(float(V) - floor, 0.0)
    return min(float(m) * cushion / max(float(V), 1e-8), cap)


def validate_allocation(p, tol=ALLOCATION_TOL):
    """Fail closed on an allocation vector that is not one.

    ``p`` must be nonnegative and sum to one (within ``tol``). A
    vector outside those bounds is a different strategy, not an
    allocation, so it raises instead of being renormalized into
    one. Values within ``tol`` of the bounds are clamped. The
    effective tolerance is dtype-aware: a float32 vector cannot
    sum to one more precisely than float32 rounding allows
    (~1e-7), so a float32 input is judged at 10 * eps of its
    dtype, while a float64 input keeps the 1e-9 bound.
    """
    if torch.is_tensor(p):
        eff_tol = max(tol, 10.0 * torch.finfo(p.dtype).eps) \
            if p.is_floating_point() else tol
        if p.ndim != 2:
            raise ValueError(
                f"allocation must be 2-D (n_paths, n_assets), got "
                f"shape {tuple(p.shape)}")
        if bool((p < -eff_tol).any()):
            raise ValueError(
                "allocation weights must be nonnegative, got min "
                f"{float(p.min()):.6g}")
        dev = (p.sum(dim=1) - 1.0).abs()
        if bool((dev > eff_tol).any()):
            raise ValueError(
                "allocation weights must sum to one, got max "
                f"deviation {float(dev.max()):.6g}")
        return torch.clamp(p, min=0.0, max=1.0)
    a = np.asarray(p, dtype=float)
    if a.ndim != 1:
        raise ValueError(
            f"allocation must be 1-D, got shape {a.shape}")
    if bool((a < -tol).any()):
        raise ValueError(
            "allocation weights must be nonnegative, got min "
            f"{float(a.min()):.6g}")
    if abs(float(a.sum()) - 1.0) > tol:
        raise ValueError(
            "allocation weights must sum to one, got "
            f"{float(a.sum()):.6g}")
    return np.clip(a, 0.0, 1.0)


# --- deterministic allocation rules ------------------------------------------
#
# An allocation function has the signature
# ``fn(i, V, vols_i, trail_i, floor_t)`` and returns the allocation
# vector ``p`` of shape ``(n_paths, n_assets)``: nonnegative rows
# summing to one. ``vols_i`` is the trailing annualized volatility
# per asset at step ``i``; ``trail_i`` the trailing mean log return.
# All four rules are deterministic: the same state always gives the
# same allocation, so the baseline is exactly reproducible.


def equal_weight_allocation(n_assets):
    """Constant equal split: p_j = 1 / N for every asset."""
    if n_assets < 1:
        raise ValueError(f"need at least one asset, got {n_assets}")
    return np.full(n_assets, 1.0 / n_assets)


def fixed_mix_allocation(mix):
    """Constant split at the given mix (validated: p >= 0, sum 1)."""
    return validate_allocation(np.asarray(mix, dtype=float))


def vol_parity_allocation(vols):
    """Inverse-volatility shares: p_j proportional to 1 / vol_j.

    The riskier asset gets the smaller slice. Volatilities are
    floored at 1e-6 (a zero-vol asset still gets a finite share);
    a row with a non-finite vol falls back to the equal mix, because
    an inverse-vol share with no vol reading is not a rule. Works
    on torch tensors, matching the rollout's dtype.
    """
    v = torch.as_tensor(vols, dtype=torch.float32) \
        if not torch.is_tensor(vols) else vols
    na = v.shape[1]
    vols_c = v.clamp_min(1e-6)
    inv = 1.0 / vols_c
    shares = inv / inv.sum(dim=1, keepdim=True)
    finite = torch.isfinite(v).all(dim=1)
    equal = torch.full_like(shares, 1.0 / na)
    return torch.where(finite.unsqueeze(1), shares, equal)


def risk_contributions_np(weights, cov):
    """Per-asset share of portfolio volatility (numpy twin).

    RC_i = w_i * (Sigma w)_i / sigma_p**2, so the shares sum to one
    whenever portfolio volatility is positive. Raises ValueError on
    non-finite inputs, shape mismatch, or zero portfolio variance.
    """
    w = np.asarray(weights, dtype=float)
    S = np.asarray(cov, dtype=float)
    if w.ndim != 1 or S.ndim != 2 or S.shape != (len(w), len(w)):
        raise ValueError(
            f"weights shape {w.shape} and cov shape {S.shape} must agree")
    if not (np.isfinite(w).all() and np.isfinite(S).all()):
        raise ValueError("weights and cov must be finite")
    var = float(w @ S @ w)
    if var <= 0.0:
        raise ValueError("portfolio variance must be positive")
    return w * (S @ w) / var


def risk_parity_allocation(cov, tol=1e-12, max_iter=1000):
    """Static risk parity: every asset contributes equally to risk.

    The covariance matrix is fixed for the run (static risk parity:
    the same allocation every step, driven by the historical
    covariance, not by the step's realized vols). Solved by cyclic
    coordinate descent (Griveau-Billion, Richard and Roncalli,
    2013): deterministic, with a fixed iteration cap, and validated
    afterwards by checking the risk contributions are equal within
    ``tol``. Raises on a non-symmetric covariance, a nonpositive
    diagonal, or failure to converge.
    """
    S = np.asarray(cov, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1] or S.shape[0] < 1:
        raise ValueError(f"cov must be a square matrix, got {S.shape}")
    if not np.allclose(S, S.T, atol=1e-12):
        raise ValueError("cov must be symmetric")
    if bool((np.diag(S) <= 0.0).any()):
        raise ValueError("cov diagonal must be positive")
    n = S.shape[0]
    target = np.full(n, 1.0 / n)
    w = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        var = float(w @ S @ w)
        if var <= 0.0:
            raise ValueError("portfolio variance must be positive")
        Sw = S @ w
        w_new = w.copy()
        for i in range(n):
            # Cyclic coordinate descent update for asset i.
            a = Sw[i] - w[i] * S[i, i]
            b = 4.0 * S[i, i] * target[i] * var
            w_new[i] = (-a + math.sqrt(a * a + b)) / (2.0 * S[i, i])
            Sw = Sw + S[:, i] * (w_new[i] - w[i])
        w_new /= w_new.sum()
        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w = w_new
    else:
        raise ValueError(
            f"risk parity did not converge in {max_iter} iterations")
    rc = risk_contributions_np(w, S)
    if float(np.max(np.abs(rc - target))) > 1e-6:
        raise ValueError(
            "risk parity solution does not equalize risk "
            f"contributions: max deviation "
            f"{float(np.max(np.abs(rc - target))):.3g}")
    return validate_allocation(w)


def conservative_dynamic_allocation(vols, vol_limit=0.30):
    """Inverse-vol shares blended toward the equal mix as vol rises.

    The portfolio-volatility estimate is the diagonal
    approximation ``sqrt(sum_j (p_j * vol_j)^2)`` at the inverse-vol
    shares ``p``. The blend weight is
    ``a = clamp(portfolio_vol / vol_limit, 0, 1)``: calm books keep
    the inverse-vol split, and as the estimated volatility
    approaches the limit the allocation falls back toward the
    diversified equal mix. ``vol_limit`` must be positive.
    """
    if vol_limit <= 0.0:
        raise ValueError(f"vol_limit must be positive, got {vol_limit}")
    v = torch.as_tensor(vols, dtype=torch.float32) \
        if not torch.is_tensor(vols) else vols
    inv = vol_parity_allocation(v)
    port_vol = torch.sqrt(((inv * v.clamp_min(0.0)) ** 2).sum(dim=1))
    a = torch.clamp(port_vol / float(vol_limit), min=0.0, max=1.0)
    na = v.shape[1]
    equal = torch.full_like(inv, 1.0 / na)
    return (1.0 - a).unsqueeze(1) * inv + a.unsqueeze(1) * equal


# --- allocation-function factories (rollout shape) ---------------------------


def equal_weight_allocator(n_assets):
    """Allocation function returning the constant equal split."""
    p = torch.as_tensor(equal_weight_allocation(n_assets),
                        dtype=torch.float32)

    def fn(i, V, vols_i, trail_i, floor_t):
        return p.expand(V.shape[0], -1)

    return fn


def fixed_mix_allocator(mix):
    """Allocation function returning a constant fixed mix."""
    p = torch.as_tensor(fixed_mix_allocation(mix), dtype=torch.float32)

    def fn(i, V, vols_i, trail_i, floor_t):
        return p.expand(V.shape[0], -1)

    return fn


def vol_parity_allocator():
    """Allocation function returning inverse-vol shares each step."""

    def fn(i, V, vols_i, trail_i, floor_t):
        return vol_parity_allocation(vols_i)

    return fn


def risk_parity_allocator(cov):
    """Allocation function returning the static risk-parity split."""
    p = torch.as_tensor(risk_parity_allocation(cov), dtype=torch.float32)

    def fn(i, V, vols_i, trail_i, floor_t):
        return p.expand(V.shape[0], -1)

    return fn


def conservative_dynamic_allocator(vol_limit=0.30):
    """Allocation function returning the conservative dynamic split."""

    def fn(i, V, vols_i, trail_i, floor_t):
        return conservative_dynamic_allocation(vols_i,
                                               vol_limit=vol_limit)

    return fn


# --- the executed weight -----------------------------------------------------


def multi_asset_budget_weight_fn(allocation_fn, multiplier=4.0,
                                 floor=FLOOR, cap=MULTI_CAP,
                                 fraction_fn=None, tail_limit=None):
    """Rollout weight function executing w_t = B_t * u_t * p_t.

    ``allocation_fn`` supplies the split ``p_t`` (validated
    fail-closed into nonnegative rows summing to one).
    ``fraction_fn``, when given, supplies the budget fraction
    ``u_t`` in [0, 1] (validated fail-closed; default 1, the full
    budget). ``tail_limit``, when given, turns the budget's
    multiplier down as the estimated portfolio volatility (the
    diagonal approximation at the current split) approaches the
    limit, so a riskier book deploys a smaller budget. Cash takes
    the remainder: the last column is ``1 - sum(w_risky)``.
    Returns a function with the ``rollout_multi`` weight-function
    signature ``fn(i, V, tau_frac, cushion, vols_i, trail_i,
    floor_t)``.

    The budget is set from the floor in force at the step,
    ``floor_t``, exactly as the classic fixed-mix comparator does:
    under a ratcheting drawdown floor the cushion is measured
    against the ratcheted floor, not the fixed starting floor.
    Measuring it against the fixed floor instead deployed up to
    ten times the intended budget after a rally (wealth 110, floor
    ratcheted to 108: a 0.727 risky budget where the cushion
    allows 0.073), so the allocation could breach the very floor
    the rollout was scoring it against. ``floor`` remains the
    fallback for direct calls that pass no ``floor_t``; in fixed
    mode ``rollout_multi`` passes ``floor_t`` equal to its floor,
    so fixed-floor results are unchanged.
    """

    def fn(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        eff_floor = floor if floor_t is None else floor_t
        p = validate_allocation(
            allocation_fn(i, V, vols_i, trail_i, floor_t))
        if fraction_fn is not None:
            u = fraction_fn(i, V, tau_frac, cushion, vols_i, trail_i,
                            floor_t)
            u = torch.as_tensor(u, dtype=V.dtype) \
                if not torch.is_tensor(u) else u.to(dtype=V.dtype)
            if bool((u < 0.0).any()) or bool((u > 1.0).any()):
                raise ValueError(
                    "budget fraction must lie in [0, 1], got range "
                    f"[{float(u.min()):.6g}, {float(u.max()):.6g}]")
            u = torch.clamp(u, min=0.0, max=1.0)
        else:
            u = torch.ones_like(V)
        if tail_limit is not None:
            tail_risk = torch.sqrt(
                ((p * vols_i.clamp_min(0.0)) ** 2).sum(dim=1))
            m_t = torch.as_tensor(
                [tail_adjusted_multiplier(
                    multiplier, float(tr), tail_limit)
                 for tr in tail_risk], dtype=V.dtype, device=V.device)
            # Per-path multiplier: the budget is
            # min(cap, m_t * cushion / V) with m_t per path.
            cushion = torch.clamp(V - eff_floor, min=0.0)
            B = torch.clamp(m_t * cushion / V.clamp_min(1e-8),
                            max=cap)
        else:
            B = multi_asset_budget(V, floor=eff_floor,
                                   multiplier=multiplier, cap=cap)
        w = torch.zeros(V.shape[0], p.shape[1] + 1,
                        device=V.device, dtype=V.dtype)
        w[:, : p.shape[1]] = (B * u).unsqueeze(1) * p
        w[:, -1] = 1.0 - (B * u)
        return w

    return fn


def classic_fixed_mix_weight_fn(mix=(1 / 3, 1 / 3, 1 / 3), multiplier=4.0,
                                cap=MULTI_CAP, floor=FLOOR):
    """Matched traditional comparator: classic CPPI on a fixed mix.

    The cushion is invested at ``multiplier * cushion / V`` (capped
    at ``cap``: no leverage) and split across assets by ``mix``; the
    rest is cash. This is the traditional rule the learned
    allocation is judged against, on precisely the same return
    dates, floor and costs.
    """
    mix_t = torch.as_tensor(fixed_mix_allocation(mix),
                            dtype=torch.float32)

    def fn(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        w_risky = classic_cppi_weight(
            V, floor=floor_t, multiplier=multiplier, cap=cap)
        if not torch.is_tensor(w_risky):
            w_risky = torch.full_like(V, w_risky)
        w = torch.zeros(V.shape[0], len(mix) + 1,
                        device=V.device, dtype=V.dtype)
        w[:, : len(mix)] = w_risky.unsqueeze(1) * mix_t.to(V.device)
        w[:, -1] = 1.0 - w_risky
        return w

    return fn


def buy_and_hold_wealth(P, mix=(1 / 3, 1 / 3, 1 / 3), r=R, dt=DT,
                        cost_rate=COST_RATE, v0=V0):
    """Buy-and-hold comparator on the same prices, floor and costs.

    The equal (or given) mix is bought once at the first prices and
    never rebalanced: cash accrues at ``r`` and holdings ride the
    price moves. Only the initial trade pays a fee. Returns
    ``(terminal_wealth, marks)`` with ``marks`` the per-date wealth
    marks (the last one post-liquidation, charged on the true
    terminal holding). A matched comparator, not a strategy: it
    isolates what rebalancing itself adds.
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 3:
        raise ValueError(f"prices must be 3-D, got shape {P.shape}")
    mix = fixed_mix_allocation(mix)
    n_paths, steps_p1, na = P.shape
    if len(mix) != na:
        raise ValueError(
            f"mix has {len(mix)} weights for {na} assets")
    steps = steps_p1 - 1
    growth = math.exp(r * dt)
    # Target weights apply to post-fee wealth, the rollout
    # convention: the initial trade buys the mix out of post-fee
    # wealth, so holdings sum to v0 / (1 + c) and cash starts at 0.
    post = v0 / (1.0 + cost_rate)
    holdings = mix[None, :] * post  # dollar holdings at t = 0 prices
    cash = np.zeros(n_paths)
    marks = [np.full(n_paths, post)]
    units = holdings / P[:, 0, :]
    for i in range(steps):
        cash = cash * growth
        marks.append(cash + (units * P[:, i + 1, :]).sum(axis=1))
    holdings_T = units * P[:, -1, :]
    liq_fee = cost_rate * np.abs(holdings_T).sum(axis=1)
    terminal = cash + holdings_T.sum(axis=1) - liq_fee
    marks[-1] = terminal
    return terminal, np.stack(marks, axis=1)


# --- independent scalar oracle -----------------------------------------------


def _solve_post_fee_wealth_bisect(wealth, holdings, weights, cost_rate):
    """Solve V' = V - c * sum_j |w_j V' - H_j| for V' by bisection.

    The function f(V') = V' + c * sum_j |w_j V' - H_j| - V is
    strictly increasing in V' (its slope is at least 1 - c * sum w
    > 0), negative at V' = 0 and nonnegative at V' = V, so 200
    bisection steps pin the root far below float64 resolution. This
    shares no code with the execution kernel's interval scan, by
    design.
    """
    if float(weights.sum()) == 0.0:
        return float(wealth)
    lo, hi = 0.0, float(wealth)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = mid + cost_rate * float(
            np.abs(weights * mid - holdings).sum()) - float(wealth)
        if f < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def oracle_multi_asset_rollout(prices, shares_fn, multiplier=4.0,
                               floor=FLOOR, cap=MULTI_CAP, r=R, dt=DT,
                               cost_rate=COST_RATE, v0=V0, fraction=1.0):
    """Independent float64 reference for one path under w = B * u * p.

    ``prices`` is a 2-D array of shape ``(steps + 1, n_assets)`` for
    a single path. ``shares_fn(i, wealth)`` returns the allocation
    vector for step ``i``. ``fraction`` is a constant in [0, 1] or a
    callable ``fraction(i, wealth)``. The accounting mirrors the
    rollout conventions exactly (target weights on post-fee wealth,
    fee on the actual trade, cash accrues at exp(r dt), terminal
    liquidation charged on the true terminal holding) but is computed
    step by step in plain Python floats with a bisection rebalance
    solve, independently of the torch kernel.

    Returns a dict with terminal wealth, total fees, the minimum
    wealth mark (post-move marks, the last one post-liquidation), an
    anytime-breach flag, and per-step cash_post / holdings_post /
    fee arrays.
    """
    P = np.asarray(prices, dtype=float)
    if P.ndim != 2 or P.shape[0] < 2:
        raise ValueError("oracle needs a 2-D price array with >= 2 rows")
    if bool((P <= 0.0).any()) or not np.isfinite(P).all():
        raise ValueError("oracle prices must be finite and positive")
    steps, na = P.shape[0] - 1, P.shape[1]
    cash = float(v0)
    units = np.zeros(na)
    cash_post, holdings_post, fees = [], [], []
    marks = [float(v0)]
    total_fees = 0.0
    growth = math.exp(r * dt)
    for i in range(steps):
        holding = units * P[i]
        wealth = cash + float(holding.sum())
        if wealth <= 0.0:
            raise ValueError(
                f"oracle step {i}: nonpositive pre-trade wealth "
                f"{wealth:.6g}")
        p = validate_allocation(np.asarray(shares_fn(i, wealth),
                                           dtype=float))
        u = fraction(i, wealth) if callable(fraction) else float(fraction)
        if not 0.0 <= u <= 1.0:
            raise ValueError(f"budget fraction must lie in [0, 1], got {u}")
        w = multi_asset_budget(wealth, floor=floor,
                               multiplier=multiplier, cap=cap) * u * p
        post_wealth = _solve_post_fee_wealth_bisect(
            wealth, holding, w, cost_rate)
        post_holdings = w * post_wealth
        fee = cost_rate * float(np.abs(post_holdings - holding).sum())
        cash = post_wealth - float(post_holdings.sum())
        units = post_holdings / P[i]
        cash_post.append(cash)
        holdings_post.append(post_holdings.copy())
        fees.append(fee)
        total_fees += fee
        cash *= growth
        marks.append(cash + float((units * P[i + 1]).sum()))
    holdings_T = units * P[steps]
    liq_fee = cost_rate * float(np.abs(holdings_T).sum())
    total_fees += liq_fee
    terminal = cash + float(holdings_T.sum()) - liq_fee
    marks[-1] = terminal
    return {
        "terminal_wealth": terminal,
        "total_fees": total_fees,
        "min_wealth": min(marks),
        "breach_anytime": min(marks) < floor,
        "cash_post": np.array(cash_post),
        "holdings_post": np.array(holdings_post),
        "fee": np.array(fees),
    }


# --- ledger accounting audit ---------------------------------------------------


def ledger_multi_asset_violations(ledger, P, V_T, r=R, dt=DT,
                                  cost_rate=COST_RATE, tol=1e-9):
    """Count self-financing identity violations in a rollout ledger.

    ``ledger`` is the ``return_ledger=True`` output of
    ``rollout_multi`` (arrays stacked as ``(steps, n_paths, ...)``),
    ``P`` the price tensor of shape ``(n_paths, steps + 1,
    n_assets)``, ``V_T`` the terminal wealth per path. Three
    identities, checked on every path and step: (1) the fee identity
    cash_post + holdings_post + fee == wealth_before; (2) the
    inter-step growth identity wealth_before[i + 1] == cash_post[i]
    grown at exp(r dt) plus holdings_post[i] marked at the next
    prices; (3) the liquidation identity terminal_wealth +
    liquidation_fee == pre-liquidation wealth. Returns the total
    violation count; a correct rollout scores 0.
    """
    P = np.asarray(P, dtype=float)
    if torch.is_tensor(V_T):
        V_T = np.asarray(V_T.detach().numpy(), dtype=float)
    else:
        V_T = np.asarray(V_T, dtype=float)
    cash_post = np.asarray(ledger["cash_post"], dtype=float)
    holdings_post = np.asarray(ledger["holdings_post"], dtype=float)
    fee = np.asarray(ledger["fee"], dtype=float)
    wealth_before = np.asarray(ledger["wealth_before"], dtype=float)
    if fee.shape[0] == 0:
        return 0
    violations = 0
    ident = np.abs(cash_post + holdings_post.sum(axis=-1) + fee
                   - wealth_before)
    violations += int((ident > tol).sum())
    growth = math.exp(r * dt)
    rets = P[:, 1:, :] / P[:, :-1, :]  # (n_paths, steps, n_assets)
    # Step i's holdings are marked at the next prices by the return
    # from price[i] to price[i + 1]: rets[:, :-1, :] transposed to
    # (steps - 1, n_paths, n_assets).
    nxt = (cash_post[:-1] * growth
           + (holdings_post[:-1]
              * rets[:, :-1, :].transpose(1, 0, 2)).sum(axis=-1))
    violations += int((np.abs(nxt - wealth_before[1:]) > tol).sum())
    holdings_T = holdings_post[-1] * rets[:, -1, :]
    liq_fee = cost_rate * np.abs(holdings_T).sum(axis=-1)
    pre_liq = cash_post[-1] * growth + holdings_T.sum(axis=-1)
    violations += int((np.abs(V_T + liq_fee - pre_liq) > tol).sum())
    return violations


# --- baseline capture -----------------------------------------------------------


def deterministic_multi_asset_allocators(cov=None):
    """The deterministic allocation rules of the baseline."""
    allocators = {
        "equal_weight": equal_weight_allocator(3),
        "vol_parity": vol_parity_allocator(),
        "conservative_dynamic": conservative_dynamic_allocator(),
    }
    if cov is not None:
        allocators["risk_parity"] = risk_parity_allocator(cov)
    return allocators


def multi_asset_baseline_report(scenarios, multiplier=4.0, floor=FLOOR,
                                cap=MULTI_CAP, cost_rate=COST_RATE,
                                extra_weight_fns=None):
    """Baseline capture: deterministic allocators on seeded scenarios.

    ``scenarios`` is a list of ``(seed, P, provenance)`` with ``P`` a
    float64 price tensor of shape ``(n_paths, steps + 1, n_assets)``
    and ``provenance`` the record from ``price_provenance`` (source
    ``"genuine"`` or ``"simulated"``). Every allocator runs through
    the shared rollout at the same multiplier, floor, cap and costs;
    the report gives, per allocator, mean terminal wealth, mean
    return (terminal / V0 - 1), mean terminal shortfall below the
    floor, terminal and anytime breach counts, mean fees, the
    observed gross-exposure range, and the number of paths. The
    matched traditional comparator (classic CPPI on the fixed mix)
    and buy-and-hold run on the same scenarios and appear as rows
    alongside the allocators. ``extra_weight_fns`` maps names to
    additional rollout weight functions (for example the seeded,
    untrained softmax policy); they are reported as measured, never
    promoted. The report also carries the independent-oracle
    agreement for the equal-weight allocator on the first scenario's
    first path and the total self-financing violation count across
    every run. Numbers are reported as measured; no allocator is
    promoted over another here.
    """
    from dhl.experiments.cppi_multi import rollout_multi

    if not scenarios:
        raise ValueError("baseline needs at least one scenario")
    n_assets = scenarios[0][1].shape[2]
    for _, P, _ in scenarios:
        if P.shape[2] != n_assets:
            raise ValueError("scenarios must share an asset count")
    # Static risk parity needs one covariance: pooled log returns of
    # the first scenario's paths.
    P0 = np.asarray(scenarios[0][1], dtype=float)
    lr = np.log(P0[:, 1:, :] / P0[:, :-1, :]).reshape(-1, n_assets)
    cov = np.cov(lr, rowvar=False)
    allocators = deterministic_multi_asset_allocators(cov=cov)
    weight_fns = {
        name: multi_asset_budget_weight_fn(
            alloc, multiplier=multiplier, floor=floor, cap=cap)
        for name, alloc in allocators.items()
    }
    mix = tuple(1.0 / n_assets for _ in range(n_assets))
    weight_fns["classic_m4_mix"] = classic_fixed_mix_weight_fn(
        mix, multiplier=multiplier, cap=cap, floor=floor)
    if extra_weight_fns:
        weight_fns.update(extra_weight_fns)

    agg = {name: {"wealth": [], "shortfall": [], "fees": [],
                  "breach_terminal": 0, "breach_anytime": 0,
                  "gross_min": float("inf"), "gross_max": 0.0}
           for name in weight_fns}
    violations = 0
    with torch.no_grad():
        for seed, P, provenance in scenarios:
            Pt = torch.as_tensor(np.asarray(P, dtype=float),
                                 dtype=torch.float64)
            for name, wfn in weight_fns.items():
                seen = []

                def recording(i, V, tau_frac, cushion, vols_i, trail_i,
                              floor_t, _fn=wfn, _seen=seen):
                    w = _fn(i, V, tau_frac, cushion, vols_i, trail_i,
                            floor_t)
                    _seen.append(float(w[:, :-1].sum(dim=1).max()))
                    return w

                V_T, path, _, ledger = rollout_multi(
                    Pt, recording, floor=floor, cost_rate=cost_rate,
                    return_path=True, return_ledger=True)
                a = agg[name]
                a["wealth"].append(V_T.numpy())
                a["shortfall"].append(
                    np.clip(floor - V_T.numpy(), 0.0, None))
                a["fees"].append(ledger["fee"].sum(axis=0))
                a["breach_terminal"] += int((V_T.numpy() < floor).sum())
                a["breach_anytime"] += int(
                    (path.numpy().min(axis=1) < floor).sum())
                a["gross_min"] = min(a["gross_min"], min(seen))
                a["gross_max"] = max(a["gross_max"], max(seen))
                violations += ledger_multi_asset_violations(
                    ledger, np.asarray(P, dtype=float), V_T.numpy())

    rows = []
    for name in weight_fns:
        a = agg[name]
        wealth = np.concatenate(a["wealth"])
        shortfall = np.concatenate(a["shortfall"])
        fees = np.concatenate(a["fees"])
        rows.append({
            "controller": name,
            "mean_terminal_wealth": float(wealth.mean()),
            "mean_return": float(wealth.mean()) / V0 - 1.0,
            "mean_shortfall": float(shortfall.mean()),
            "breach_count_terminal": a["breach_terminal"],
            "breach_count_anytime": a["breach_anytime"],
            "mean_fees": float(fees.mean()),
            "gross_exposure_min": a["gross_min"],
            "gross_exposure_max": a["gross_max"],
            "n_paths": int(wealth.shape[0]),
        })

    # Buy-and-hold on the same scenarios, same mix and costs.
    bh_wealth, bh_short, bh_breach_t, bh_breach_a, bh_fees = [], [], 0, 0, []
    for _, P, _ in scenarios:
        terminal, marks = buy_and_hold_wealth(
            np.asarray(P, dtype=float), mix=mix, cost_rate=cost_rate)
        bh_wealth.append(terminal)
        bh_short.append(np.clip(floor - terminal, 0.0, None))
        bh_breach_t += int((terminal < floor).sum())
        bh_breach_a += int((marks.min(axis=1) < floor).sum())
        # Only the initial trade pays a fee: the mix bought out of
        # post-fee wealth v0 / (1 + c).
        bh_fees.append(np.full(terminal.shape,
                               cost_rate * float(V0) / (1.0 + cost_rate)))
    bh_wealth = np.concatenate(bh_wealth)
    bh_short = np.concatenate(bh_short)
    rows.append({
        "controller": "buy_and_hold",
        "mean_terminal_wealth": float(bh_wealth.mean()),
        "mean_return": float(bh_wealth.mean()) / V0 - 1.0,
        "mean_shortfall": float(bh_short.mean()),
        "breach_count_terminal": bh_breach_t,
        "breach_count_anytime": bh_breach_a,
        "mean_fees": float(np.concatenate(bh_fees).mean()),
        "gross_exposure_min": float(sum(mix)),
        "gross_exposure_max": float(sum(mix)),
        "n_paths": int(bh_wealth.shape[0]),
    })

    # Oracle agreement: equal-weight allocator, first scenario,
    # first path.
    seed0, P0s, _ = scenarios[0]
    P0t = torch.as_tensor(np.asarray(P0s, dtype=float),
                          dtype=torch.float64)
    V_T = rollout_multi(
        P0t[:1], multi_asset_budget_weight_fn(
            equal_weight_allocator(n_assets), multiplier=multiplier,
            floor=floor, cap=cap),
        floor=floor, cost_rate=cost_rate)
    oracle = oracle_multi_asset_rollout(
        np.asarray(P0s[0], dtype=float),
        lambda i, wealth: equal_weight_allocation(n_assets),
        multiplier=multiplier, floor=floor, cap=cap,
        cost_rate=cost_rate)
    return {
        "n_scenarios": len(scenarios),
        "seeds": [int(seed) for seed, _, _ in scenarios],
        "provenance": [prov for _, _, prov in scenarios],
        "multiplier": multiplier,
        "floor": floor,
        "cap": cap,
        "cost_rate": cost_rate,
        "controllers": rows,
        "oracle": {"max_terminal_diff": abs(
            oracle["terminal_wealth"] - float(V_T[0]))},
        "self_financing_violations": violations,
    }


# --- part 2: learned allocation, budget and joint policies ----------------------
#
# The three ablations of the research question. Each one learns
# exactly one degree of freedom (or both) through the same budget
# contract above, so the accounting identities part 1 pinned still
# apply: the allocation split sums to one and stays long-only, the
# budget fraction stays in [0, 1], and the executed weights are
# still B_t * u_t * p_t with the remainder in cash.
#
# A design constraint worth stating: the allocation split sees the
# market state only (trailing vols and trailing mean returns), not
# the insurance state, because the rollout's allocation-function
# signature carries no tau or cushion; the budget fraction sees
# the insurance state too (tau_frac, cushion) because the
# fraction-function signature does. The joint policy shares one
# trunk on the market state and adds the insurance state only at
# its fraction head.


class AllocationPolicy(nn.Module):
    """MLP: (vols[N], trail_rets[N]) -> softmax(N) allocation split.

    Allocation-only ablation: the budget stays the CPPI budget
    (fraction 1) and only the split ``p_t`` is learned. Softmax
    keeps the split long-only and summing to one by construction.
    """

    def __init__(self, n_assets, hidden_dims=(32, 32)):
        super().__init__()
        self.n_assets = n_assets
        dim = 2 * n_assets
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(dim, h), nn.Tanh()]
            dim = h
        layers.append(nn.Linear(dim, n_assets))
        self.net = nn.Sequential(*layers)

    def allocation(self, vols, trail):
        x = torch.cat(
            [
                torch.as_tensor(vols, dtype=torch.float32),
                torch.as_tensor(trail, dtype=torch.float32),
            ],
            dim=1,
        )
        return torch.softmax(self.net(x), dim=1)

    def forward(self, vols, trail):
        return self.allocation(vols, trail)


class BudgetFractionPolicy(nn.Module):
    """MLP: (tau_frac, cushion, vols[N], trail_rets[N]) -> u_t in [0, 1].

    Budget-only ablation: the split stays a deterministic rule
    (equal-weight by default) and only the budget fraction ``u_t``
    is learned. A sigmoid keeps the fraction inside [0, 1] by
    construction, so the learned budget can only shrink the CPPI
    budget, never exceed it.
    """

    def __init__(self, n_assets, hidden_dims=(32, 32)):
        super().__init__()
        self.n_assets = n_assets
        dim = 2 + 2 * n_assets
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(dim, h), nn.Tanh()]
            dim = h
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

    def fraction(self, tau_frac, cushion, vols, trail):
        x = torch.cat(
            [
                torch.as_tensor(tau_frac, dtype=torch.float32)
                .reshape(-1, 1),
                torch.as_tensor(cushion, dtype=torch.float32)
                .reshape(-1, 1),
                torch.as_tensor(vols, dtype=torch.float32),
                torch.as_tensor(trail, dtype=torch.float32),
            ],
            dim=1,
        )
        return torch.sigmoid(self.net(x)).squeeze(1)

    def forward(self, tau_frac, cushion, vols, trail):
        return self.fraction(tau_frac, cushion, vols, trail)


class JointBudgetAllocationPolicy(nn.Module):
    """One network, two heads: a shared trunk on the market state.

    Jointly-learned ablation: the trunk reads (vols[N], trail[N])
    into a hidden state ``h``; the allocation head maps ``h`` to
    the softmax split ``p_t``, and the fraction head maps
    ``(h, tau_frac, cushion)`` to the sigmoid budget fraction
    ``u_t``. Both degrees of freedom are learned together, sharing
    the market-state representation.
    """

    def __init__(self, n_assets, hidden_dims=(32, 32)):
        super().__init__()
        self.n_assets = n_assets
        dim = 2 * n_assets
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(dim, h), nn.Tanh()]
            dim = h
        self.trunk = nn.Sequential(*layers)
        self.alloc_head = nn.Linear(dim, n_assets)
        self.frac_head = nn.Linear(dim + 2, 1)

    def _trunk(self, vols, trail):
        x = torch.cat(
            [
                torch.as_tensor(vols, dtype=torch.float32),
                torch.as_tensor(trail, dtype=torch.float32),
            ],
            dim=1,
        )
        return self.trunk(x)

    def allocation(self, vols, trail):
        return torch.softmax(self.alloc_head(self._trunk(vols, trail)),
                             dim=1)

    def fraction(self, tau_frac, cushion, vols, trail):
        h = self._trunk(vols, trail)
        x = torch.cat(
            [
                h,
                torch.as_tensor(tau_frac, dtype=torch.float32)
                .reshape(-1, 1),
                torch.as_tensor(cushion, dtype=torch.float32)
                .reshape(-1, 1),
            ],
            dim=1,
        )
        return torch.sigmoid(self.frac_head(x)).squeeze(1)

    def forward(self, tau_frac, cushion, vols, trail):
        return (self.allocation(vols, trail),
                self.fraction(tau_frac, cushion, vols, trail))


# --- learned weight-function adapters -----------------------------------------
#
# Each adapter is a rollout weight function built from a learned
# policy through ``multi_asset_budget_weight_fn``, so the learned
# controllers run through exactly the same budget, validation and
# accounting as the deterministic ones. Policies are float32; the
# adapters cast the rollout's features down and the weights back
# up to the rollout's dtype, so a float64 property rollout and a
# float32 training rollout both work.


def _allocation_fn_from_policy(policy):
    """Rollout allocation function closing over a learned policy."""

    def fn(i, V, vols_i, trail_i, floor_t):
        p = policy.allocation(vols_i.to(torch.float32),
                              trail_i.to(torch.float32))
        # Judge the sum at the policy's own precision before
        # renormalizing: a genuinely non-summing allocation must
        # still raise here instead of being silently repaired by
        # the division below. Softmax in float32 leaves ~1e-7
        # rounding, which the renormalization then removes in the
        # rollout's dtype (differentiably, so training grads
        # still flow through it).
        dev = (p.sum(dim=1) - 1.0).abs()
        if bool((dev > 10.0 * torch.finfo(torch.float32).eps).any()):
            raise ValueError(
                "learned allocation weights must sum to one, got max "
                f"deviation {float(dev.max()):.6g}")
        p = p.to(dtype=V.dtype)
        p = p / p.sum(dim=1, keepdim=True)
        return p

    return fn


def _fraction_fn_from_policy(policy):
    """Rollout budget-fraction function closing over a learned policy."""

    def fn(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        t = torch.full((V.shape[0],), float(tau_frac),
                       dtype=torch.float32, device=V.device)
        if torch.is_tensor(cushion):
            c = cushion.to(torch.float32)
        else:
            c = torch.full_like(t, float(cushion))
        u = policy.fraction(t, c, vols_i.to(torch.float32),
                            trail_i.to(torch.float32))
        return u.to(dtype=V.dtype)

    return fn


def learned_allocation_weight_fn(policy, multiplier=4.0, floor=FLOOR,
                                 cap=MULTI_CAP):
    """Allocation-only ablation: learned split, full CPPI budget.

    ``policy`` is an ``AllocationPolicy``; the budget fraction is
    1, so the executed weights are ``B_t * p_t`` with the remainder
    in cash.
    """
    return multi_asset_budget_weight_fn(
        _allocation_fn_from_policy(policy), multiplier=multiplier,
        floor=floor, cap=cap)


def learned_budget_weight_fn(policy, allocation_fn, multiplier=4.0,
                             floor=FLOOR, cap=MULTI_CAP):
    """Budget-only ablation: learned fraction, deterministic split.

    ``policy`` is a ``BudgetFractionPolicy`` and ``allocation_fn``
    a deterministic allocator (for example the equal-weight
    allocator); the executed weights are ``B_t * u_t * p_t``.
    """
    return multi_asset_budget_weight_fn(
        allocation_fn, multiplier=multiplier, floor=floor, cap=cap,
        fraction_fn=_fraction_fn_from_policy(policy))


def jointly_learned_weight_fn(policy, multiplier=4.0, floor=FLOOR,
                              cap=MULTI_CAP):
    """Jointly-learned ablation: one policy learns split and fraction.

    ``policy`` is a ``JointBudgetAllocationPolicy``; both heads run
    through the same budget contract, so the executed weights are
    still ``B_t * u_t * p_t`` with the remainder in cash.
    """
    return multi_asset_budget_weight_fn(
        _allocation_fn_from_policy(policy), multiplier=multiplier,
        floor=floor, cap=cap,
        fraction_fn=_fraction_fn_from_policy(policy))


# --- training -------------------------------------------------------------------


def train_budget_ablation_policy(policy, weight_fn, sampler, horizon_days,
                                 n_epochs=100, batch_size=1024, lr=1e-3,
                                 floor_penalty=30.0, seed=11, log_every=25):
    """Train one ablation policy on fresh sampled paths every epoch.

    The objective mirrors ``train_multi_policy`` in
    ``dhl.experiments.cppi_multi``: maximize ``E[V_T] -
    floor_penalty * E[worst shortfall vs the floor along the
    path]``. ``sampler(n, seed)`` returns price paths of shape
    ``(n, horizon_days + 1, n_assets)``; ``weight_fn`` is the
    ablation's rollout weight function. The torch stream is seeded
    at train start, so the init stream (via ``seeded_policy``) and
    the training stream stay independent, and sampler draws keep
    their separate ``seed + epoch`` numpy seeds. Returns the
    per-epoch objective history.
    """
    from dhl.experiments.cppi_multi import rollout_multi

    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    history = []
    for epoch in range(n_epochs):
        P_np = sampler(batch_size, seed + epoch)
        P = torch.as_tensor(P_np, dtype=torch.float32)
        V_T, W, F = rollout_multi(
            P, weight_fn, return_path=True)
        shortfall = torch.relu(F - W).amax(dim=1)
        objective = -(V_T.mean() - floor_penalty * shortfall.mean())
        optimizer.zero_grad()
        objective.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        history.append(float(objective.detach()))
        if log_every and (epoch + 1) % log_every == 0:
            with torch.no_grad():
                ev = float(V_T.mean())
                pb = float((shortfall > 0).float().mean())
            print(
                f"epoch {epoch + 1:4d}/{n_epochs}  objective={history[-1]:.4f}  "
                f"E[V_T]={ev:.2f}  P(breach)={pb:.3f}",
                flush=True,
            )
    return history


# --- ablation report --------------------------------------------------------------


def multi_asset_ablation_report(train_sampler, test_scenarios, n_epochs=50,
                                batch_size=256, multiplier=4.0, floor=FLOOR,
                                cap=MULTI_CAP, cost_rate=COST_RATE, seed=11,
                                log_every=0):
    """Ablation report: the research question, measured on held-out data.

    Trains the three ablations (allocation-only, budget-only,
    jointly learned) on fresh paths from ``train_sampler`` every
    epoch, then evaluates them on ``test_scenarios`` — the same
    ``(seed, P, provenance)`` shape as
    :func:`multi_asset_baseline_report` — alongside the
    deterministic allocators, the classic fixed-mix comparator and
    buy-and-hold, all on precisely the same return dates, floor
    and costs. ``train_sampler(n, s)`` returns price paths of shape
    ``(n, steps + 1, n_assets)``; the training horizon is the test
    scenarios' step count. Every run goes through the shared
    rollout with a per-trade ledger, so the report carries the
    total self-financing violation count and the independent-oracle
    agreement for the equal-weight allocator, exactly as the
    baseline report does.

    Returns the rows per controller plus the training histories
    and the measured gap between the jointly-learned controller
    and the best deterministic allocator on the held-out
    scenarios. Numbers are reported as measured; no controller is
    promoted over another here.
    """
    from dhl.experiments.cppi_learned import policy_init_hash, seeded_policy
    from dhl.experiments.cppi_multi import rollout_multi

    if not test_scenarios:
        raise ValueError("ablation needs at least one test scenario")
    n_assets = test_scenarios[0][1].shape[2]
    steps = test_scenarios[0][1].shape[1] - 1
    for _, P, _ in test_scenarios:
        if P.shape[2] != n_assets or P.shape[1] - 1 != steps:
            raise ValueError(
                "test scenarios must share an asset count and horizon")
    mix = tuple(1.0 / n_assets for _ in range(n_assets))

    # Train the three ablations on fresh sampled paths every epoch.
    alloc_policy = seeded_policy(AllocationPolicy, n_assets, seed=seed)
    budget_policy = seeded_policy(BudgetFractionPolicy, n_assets, seed=seed)
    joint_policy = seeded_policy(JointBudgetAllocationPolicy, n_assets,
                                 seed=seed)
    training = {}
    for name, policy, wfn in (
            ("allocation_only", alloc_policy,
             learned_allocation_weight_fn(
                 alloc_policy, multiplier=multiplier, floor=floor,
                 cap=cap)),
            ("budget_only", budget_policy,
             learned_budget_weight_fn(
                 budget_policy, equal_weight_allocator(n_assets),
                 multiplier=multiplier, floor=floor, cap=cap)),
            ("jointly_learned", joint_policy,
             jointly_learned_weight_fn(
                 joint_policy, multiplier=multiplier, floor=floor,
                 cap=cap))):
        init_hash = policy_init_hash(policy)
        history = train_budget_ablation_policy(
            policy, wfn, train_sampler, steps, n_epochs=n_epochs,
            batch_size=batch_size, seed=seed, log_every=log_every)
        training[name] = {
            "init_hash": init_hash,
            "trained_hash": policy_init_hash(policy),
            "first_objective": history[0],
            "last_objective": history[-1],
            "n_epochs": len(history),
        }

    # Evaluate every controller on the same held-out scenarios.
    P0 = np.asarray(test_scenarios[0][1], dtype=float)
    lr = np.log(P0[:, 1:, :] / P0[:, :-1, :]).reshape(-1, n_assets)
    cov = np.cov(lr, rowvar=False)
    allocators = deterministic_multi_asset_allocators(cov=cov)
    weight_fns = {
        name: multi_asset_budget_weight_fn(
            alloc, multiplier=multiplier, floor=floor, cap=cap)
        for name, alloc in allocators.items()
    }
    weight_fns["allocation_only"] = learned_allocation_weight_fn(
        alloc_policy, multiplier=multiplier, floor=floor, cap=cap)
    weight_fns["budget_only"] = learned_budget_weight_fn(
        budget_policy, equal_weight_allocator(n_assets),
        multiplier=multiplier, floor=floor, cap=cap)
    weight_fns["jointly_learned"] = jointly_learned_weight_fn(
        joint_policy, multiplier=multiplier, floor=floor, cap=cap)
    weight_fns["classic_m4_mix"] = classic_fixed_mix_weight_fn(
        mix, multiplier=multiplier, cap=cap, floor=floor)

    agg = {name: {"wealth": [], "shortfall": [], "fees": [],
                  "breach_terminal": 0, "breach_anytime": 0,
                  "gross_min": float("inf"), "gross_max": 0.0}
           for name in weight_fns}
    violations = 0
    with torch.no_grad():
        for seed_s, P, provenance in test_scenarios:
            Pt = torch.as_tensor(np.asarray(P, dtype=float),
                                 dtype=torch.float64)
            for name, wfn in weight_fns.items():
                seen = []

                def recording(i, V, tau_frac, cushion, vols_i, trail_i,
                              floor_t, _fn=wfn, _seen=seen):
                    w = _fn(i, V, tau_frac, cushion, vols_i, trail_i,
                            floor_t)
                    _seen.append(float(w[:, :-1].sum(dim=1).max()))
                    return w

                V_T, path, _, ledger = rollout_multi(
                    Pt, recording, floor=floor, cost_rate=cost_rate,
                    return_path=True, return_ledger=True)
                a = agg[name]
                a["wealth"].append(V_T.numpy())
                a["shortfall"].append(
                    np.clip(floor - V_T.numpy(), 0.0, None))
                a["fees"].append(ledger["fee"].sum(axis=0))
                a["breach_terminal"] += int((V_T.numpy() < floor).sum())
                a["breach_anytime"] += int(
                    (path.numpy().min(axis=1) < floor).sum())
                a["gross_min"] = min(a["gross_min"], min(seen))
                a["gross_max"] = max(a["gross_max"], max(seen))
                violations += ledger_multi_asset_violations(
                    ledger, np.asarray(P, dtype=float), V_T.numpy())

    rows = []
    for name in weight_fns:
        a = agg[name]
        wealth = np.concatenate(a["wealth"])
        shortfall = np.concatenate(a["shortfall"])
        fees = np.concatenate(a["fees"])
        rows.append({
            "controller": name,
            "mean_terminal_wealth": float(wealth.mean()),
            "mean_return": float(wealth.mean()) / V0 - 1.0,
            "mean_shortfall": float(shortfall.mean()),
            "breach_count_terminal": a["breach_terminal"],
            "breach_count_anytime": a["breach_anytime"],
            "mean_fees": float(fees.mean()),
            "gross_exposure_min": a["gross_min"],
            "gross_exposure_max": a["gross_max"],
            "n_paths": int(wealth.shape[0]),
        })

    bh_wealth, bh_short, bh_breach_t, bh_breach_a, bh_fees = [], [], 0, 0, []
    for _, P, _ in test_scenarios:
        terminal, marks = buy_and_hold_wealth(
            np.asarray(P, dtype=float), mix=mix, cost_rate=cost_rate)
        bh_wealth.append(terminal)
        bh_short.append(np.clip(floor - terminal, 0.0, None))
        bh_breach_t += int((terminal < floor).sum())
        bh_breach_a += int((marks.min(axis=1) < floor).sum())
        bh_fees.append(np.full(terminal.shape,
                               cost_rate * float(V0) / (1.0 + cost_rate)))
    bh_wealth = np.concatenate(bh_wealth)
    bh_short = np.concatenate(bh_short)
    rows.append({
        "controller": "buy_and_hold",
        "mean_terminal_wealth": float(bh_wealth.mean()),
        "mean_return": float(bh_wealth.mean()) / V0 - 1.0,
        "mean_shortfall": float(bh_short.mean()),
        "breach_count_terminal": bh_breach_t,
        "breach_count_anytime": bh_breach_a,
        "mean_fees": float(np.concatenate(bh_fees).mean()),
        "gross_exposure_min": float(sum(mix)),
        "gross_exposure_max": float(sum(mix)),
        "n_paths": int(bh_wealth.shape[0]),
    })

    # Oracle agreement: equal-weight allocator, first scenario,
    # first path (same check as the baseline report).
    seed0, P0s, _ = test_scenarios[0]
    P0t = torch.as_tensor(np.asarray(P0s, dtype=float),
                          dtype=torch.float64)
    V_T = rollout_multi(
        P0t[:1], multi_asset_budget_weight_fn(
            equal_weight_allocator(n_assets), multiplier=multiplier,
            floor=floor, cap=cap),
        floor=floor, cost_rate=cost_rate)
    oracle = oracle_multi_asset_rollout(
        np.asarray(P0s[0], dtype=float),
        lambda i, wealth: equal_weight_allocation(n_assets),
        multiplier=multiplier, floor=floor, cap=cap,
        cost_rate=cost_rate)

    # The research question, as measured on these held-out scenarios:
    # the jointly-learned controller against the best deterministic
    # allocator (equal-weight, vol parity, conservative dynamic,
    # risk parity, classic fixed-mix).
    by_name = {row["controller"]: row for row in rows}
    deterministic = ["equal_weight", "vol_parity",
                     "conservative_dynamic", "risk_parity",
                     "classic_m4_mix"]
    best_det = max(deterministic,
                   key=lambda n: by_name[n]["mean_terminal_wealth"])
    return {
        "n_scenarios": len(test_scenarios),
        "seeds": [int(s) for s, _, _ in test_scenarios],
        "provenance": [prov for _, _, prov in test_scenarios],
        "multiplier": multiplier,
        "floor": floor,
        "cap": cap,
        "cost_rate": cost_rate,
        "n_epochs": n_epochs,
        "batch_size": batch_size,
        "controllers": rows,
        "training": training,
        "oracle": {"max_terminal_diff": abs(
            oracle["terminal_wealth"] - float(V_T[0]))},
        "self_financing_violations": violations,
        "research_question": {
            "best_deterministic": best_det,
            "best_deterministic_mean_terminal_wealth":
                by_name[best_det]["mean_terminal_wealth"],
            "jointly_learned_mean_terminal_wealth":
                by_name["jointly_learned"]["mean_terminal_wealth"],
            "allocation_only_mean_terminal_wealth":
                by_name["allocation_only"]["mean_terminal_wealth"],
            "budget_only_mean_terminal_wealth":
                by_name["budget_only"]["mean_terminal_wealth"],
            "joint_minus_best_deterministic":
                by_name["jointly_learned"]["mean_terminal_wealth"]
                - by_name[best_det]["mean_terminal_wealth"],
        },
    }
