"""Multi-asset learned portfolio insurance.

Three extensions over the single-asset CPPI experiment in
``cppi_learned.py``:

1. Multi-asset allocation. The policy outputs softmax weights over N
   risky assets plus cash. Softmax means long-only and at most fully
   invested: no leverage, no shorting, by construction.
2. Drawdown floors. Instead of a fixed floor, the floor ratchets with
   the running wealth peak: floor_t = (1 - max_dd) * peak_t. Stricter
   and more realistic than a fixed floor.
3. Cross-decade stress test. Train on pre-2020 bootstrapped paths,
   evaluate on 2020+ paths that include the COVID crash: an honest
   out-of-distribution test.

P1-D pins the economics: per-trade ledger reconciliation against an
independent scalar reference, explicit floor_t timestamps, minimum
data availability on the multi-asset path, a shared cap of 1.0
across candidates, independent portfolio risk contributions, a
dynamic CPPI total-risk-budget candidate, and a multi-asset
cross-decade comparison with the classic baseline.

Stocks and cash only. No derivatives, no shorting, no leverage
anywhere. The new comparisons below all use a max risky allocation
of 1.0 (no leverage); the original single-asset README numbers used
a 1.5 cap and are kept separately.

Run: ``python -m dhl.experiments.cppi_multi [--epochs 100]``

Writes ``runs/cppi_multi/metrics.json`` and prints comparison tables.
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn

from dhl.backtest.execution import rebalance_multi, validate_portfolio_weights
from dhl.experiments.cppi_learned import (
    CAP,
    COST_RATE,
    DT,
    FLOOR,
    R,
    V0,
    _vol_features,
    classic_cppi_weight,
    policy_init_hash,
    seeded_policy,
)
from dhl.markets._validate import (
    check_finite,
    check_nonnegative,
    check_positive,
    validate_counts,
    validate_positive_int,
)
from dhl.markets.real import block_bootstrap_paths, load_aligned_returns

TICKERS = ("SPY", "TLT", "GLD")
MIX = (1 / 3, 1 / 3, 1 / 3)  # fixed-mix risky leg for the classic baseline
BLOCK_LEN = 21
N_EPOCHS = 100
BATCH_SIZE = 1024
N_TEST = 10000
FLOOR_PENALTY = 30.0
MAX_DD = 0.10  # drawdown floor: floor_t = 0.90 * running peak
SEED = 11

OUTDIR = os.path.join("runs", "cppi_multi")


def block_bootstrap_paths_multi(rets, tickers, n_paths, path_len,
                                block_len=BLOCK_LEN, S0=V0, seed=None):
    """Joint block bootstrap of several assets' log returns.

    The same block start indices are used for every asset, so the
    cross-asset correlation structure of each block is preserved.
    Returns prices of shape ``(n_paths, path_len + 1, n_assets)``,
    each asset normalized to ``S0``.
    """
    tickers = list(tickers)
    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError(f"tickers must be nonempty and unique, got {tickers}")
    n_paths, path_len = validate_counts(n_paths, path_len)
    block_len = validate_positive_int("block_len", block_len)
    check_positive("S0", S0)
    rs = [np.asarray(rets[t], dtype=float) for t in tickers]
    for t, r in zip(tickers, rs):
        if r.ndim != 1 or not np.all(np.isfinite(r)):
            raise ValueError(
                f"returns for {t} must be a finite 1-D series, "
                f"got shape {r.shape}")
    lengths = {t: len(r) for t, r in zip(tickers, rs)}
    if len(set(lengths.values())) != 1:
        # Truncating to the shortest series would pair returns from
        # different dates and call them joint. Aligned input is the
        # contract; unequal lengths are a caller bug.
        raise ValueError(
            f"aligned returns must share one length, got {lengths}; "
            f"refusing to truncate and misalign dates")
    n = len(rs[0])
    R = np.stack(rs, axis=1)  # (n, n_assets)
    if n < block_len:
        raise ValueError(f"need at least block_len={block_len} returns")
    if path_len > n:
        # A path longer than the aligned history would repeat history
        # end to end: fail closed instead of silently wrapping.
        raise ValueError(
            f"need at least path_len={path_len} aligned returns to draw "
            f"a path without repeating history, got {n}")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(path_len / block_len))
    starts = rng.integers(0, n, size=(n_paths, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    blocks = R[idx]  # (n_paths, n_blocks, block_len, n_assets)
    sampled = blocks.reshape(n_paths, n_blocks * block_len, -1)[:, :path_len, :]
    P = np.empty((n_paths, path_len + 1, len(tickers)))
    P[:, 0, :] = S0
    P[:, 1:, :] = S0 * np.exp(np.cumsum(sampled, axis=1))
    return P


def block_bootstrap_paths_async(async_returns, tickers, n_paths, path_len,
                                block_len=BLOCK_LEN, S0=V0, seed=None,
                                regimes=None):
    """Joint paths with each asset bootstrapped from its own history.

    The aligned sampler above forces every asset onto the common
    post-2015 calendar. Here each asset draws its blocks
    independently from its own committed returns (see
    ``load_async_ticker_returns``), so a path can mix a 2008 SPY
    block with a 2020 TLT block: multiple asynchronous real-market
    regimes, not only post-2015 aligned snapshots. No pre-inception
    price is invented: an asset's blocks come only from dates its
    own files hold.

    ``async_returns`` maps ticker -> ``{"dates": [...], "returns": ...}``
    with ``dates[i]`` the end date of ``returns[i]``. ``regimes``, when
    given, maps ticker -> ``(start_date, end_date)`` restricting the
    block starts for that ticker to returns ending inside the window;
    a window with no return in it raises instead of sampling outside
    the ticker's history.

    Returns ``(P, provenance)`` with ``P`` of shape ``(n_paths,
    path_len + 1, n_assets)`` starting at ``S0`` and ``provenance``
    recording, per asset, the underlying series' date range, the
    number of returns available, and the sorted source dates of the
    blocks actually drawn (so a reader can check every block came
    from a date the files hold).
    """
    tickers = list(tickers)
    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError(f"tickers must be nonempty and unique, got {tickers}")
    n_paths, path_len = validate_counts(n_paths, path_len)
    block_len = validate_positive_int("block_len", block_len)
    check_positive("S0", S0)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(path_len / block_len))
    offsets = np.arange(block_len)[None, None, :]
    P = np.empty((n_paths, path_len + 1, len(tickers)))
    P[:, 0, :] = S0
    provenance = {}
    for j, t in enumerate(tickers):
        entry = async_returns[t]
        dates = list(entry["dates"])
        r = np.asarray(entry["returns"], dtype=float)
        if r.ndim != 1 or not np.all(np.isfinite(r)):
            raise ValueError(
                f"returns for {t} must be a finite 1-D series, "
                f"got shape {r.shape}")
        if len(dates) != len(r):
            raise ValueError(
                f"dates and returns for {t} must align: "
                f"{len(dates)} dates for {len(r)} returns")
        if dates != sorted(dates) or len(set(dates)) != len(dates):
            raise ValueError(
                f"dates for {t} must be strictly increasing and unique")
        if len(r) < block_len:
            raise ValueError(
                f"need at least block_len={block_len} returns for "
                f"{t}, got {len(r)}")
        if regimes is not None and t in regimes:
            start, end = regimes[t]
            if start > end:
                raise ValueError(
                    f"regime for {t} starts after it ends: "
                    f"{start}..{end}")
            allowed = np.array(
                [start <= d <= end for d in dates], dtype=bool)
            if not allowed.any():
                raise ValueError(
                    f"regime {start}..{end} holds no {t} returns: "
                    f"the ticker's committed history starts "
                    f"{dates[0]}")
            # A block start is usable only when the whole block
            # ends inside the window: no wrapping across the
            # window's edge, so a regime-restricted block never
            # borrows a return from outside its regime.
            last_allowed = int(np.flatnonzero(allowed)[-1])
            usable = np.array([
                bool(allowed[i]) and i + block_len - 1 <= last_allowed
                for i in range(len(r))
            ])
            starts = np.flatnonzero(usable)
        else:
            # No wrapping here either: a block is a real consecutive
            # run from the series, so its provenance is exact.
            starts = np.arange(len(r) - block_len + 1)
        if len(starts) == 0:
            raise ValueError(
                f"no usable block starts for {t} with "
                f"block_len={block_len}")
        draw = rng.choice(starts, size=(n_paths, n_blocks))
        idx = draw[:, :, None] + offsets
        sampled = r[idx].reshape(n_paths, n_blocks * block_len)[:, :path_len]
        P[:, 1:, j] = S0 * np.exp(np.cumsum(sampled, axis=1))
        src_dates = sorted({dates[int(s)] for s in np.unique(draw)})
        provenance[t] = {
            "series_start": dates[0],
            "series_end": dates[-1],
            "n_returns": len(r),
            "block_source_dates": src_dates,
        }
    return P, provenance


def _trail_features(P, window=21):
    """Trailing mean log return per asset, shape (n_paths, steps, n_assets).

    Strictly causal: the feature at time ``i`` uses only returns
    ``lr[:, :i, :]``. The first step has no history yet, so its
    feature is 0.0.
    """
    n, steps_p1, na = P.shape
    steps = steps_p1 - 1
    lr = torch.log(P[:, 1:, :] / P[:, :-1, :])
    out = torch.empty_like(lr)
    for i in range(steps):
        j = max(0, i - window)
        w = lr[:, j:i, :]
        if w.shape[1] == 0:
            out[:, i, :] = 0.0
        else:
            out[:, i, :] = w.mean(dim=1)
    return out


class MultiAssetPolicy(nn.Module):
    """MLP: (tau_frac, cushion_ratio, vols[N], trail_rets[N]) -> softmax(N+1).

    The last output is the cash weight. Softmax keeps every weight in
    [0, 1] and summing to one: long-only, no leverage, by construction.
    """

    def __init__(self, n_assets, hidden_dims=(32, 32)):
        super().__init__()
        self.n_assets = n_assets
        dim = 2 + 2 * n_assets
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(dim, h), nn.Tanh()]
            dim = h
        layers.append(nn.Linear(dim, n_assets + 1))
        self.net = nn.Sequential(*layers)

    def forward(self, tau_frac, cushion_ratio, vols, trail):
        x = torch.cat(
            [
                torch.as_tensor(tau_frac, dtype=torch.float32).reshape(-1, 1),
                cushion_ratio.reshape(-1, 1),
                vols,
                trail,
            ],
            dim=1,
        )
        return torch.softmax(self.net(x), dim=1)


def floor_timestamps(dates, steps):
    """Calendar dates governing each entry of the floor series F.

    ``rollout_multi(..., return_path=True)`` returns F with ``steps+1``
    entries aligned to the ``steps+1`` price dates of a path: F[0] is
    the floor at the start date ``dates[0]`` (the date-0 floor), and
    F[j] for j >= 1 is the floor governing date-j wealth, set by the
    wealth peak through date j-1. Raises ValueError unless ``dates``
    lists exactly ``steps+1`` dates.
    """
    if len(dates) != steps + 1:
        raise ValueError(
            f"floor series of {steps + 1} entries needs {steps + 1} "
            f"dates, got {len(dates)}")
    return list(dates)


def risk_contributions(weights, cov):
    """Per-asset share of portfolio volatility.

    RC_i = w_i * (Sigma w)_i / sigma_p**2, so the shares sum to one
    whenever portfolio volatility is positive. ``weights`` and ``cov``
    cover the risky assets only. Raises ValueError on non-finite
    inputs, shape mismatch, or zero portfolio variance.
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


def _floor_series(V_path, floor_mode, floor, max_dd):
    """Floor value at each date given the wealth path so far.

    ``fixed``: constant floor. ``drawdown``: (1 - max_dd) times the
    running peak, ratcheting up and never down.
    """
    if floor_mode == "fixed":
        return torch.full_like(V_path, floor)
    peak = torch.cummax(V_path, dim=1).values
    return (1.0 - max_dd) * peak


def rollout_multi(P, weight_fn, floor_mode="fixed", floor=FLOOR,
                  max_dd=MAX_DD, r=R, dt=DT, cost_rate=COST_RATE,
                  return_path=False, return_ledger=False):
    """Self-financing multi-asset portfolio under a dynamic allocation.

    P has shape (n_paths, n_steps + 1, n_assets), each asset starting
    at the same price. weight_fn(i, V, tau_frac, cushion, vols_i,
    trail_i, floor_t) returns (n_paths, n_assets + 1) weights, last
    column cash, nonnegative and summing to one. Returns terminal
    wealth per path; with return_path=True also the wealth and floor
    paths. The final wealth path point is post-liquidation wealth,
    so W[:, -1] == V_T exactly. With return_ledger=True also returns
    a per-rebalance ledger (wealth_before, fee, wealth_post,
    cash_post, holdings_post, one row per step per path) so every
    trade's financing reconciles: wealth_post + fee == wealth_before.

    Accounting is an explicit (cash, holdings) ledger, not a wealth
    shortcut. Each rebalance goes through the shared kernel
    ``dhl.backtest.execution.rebalance_multi``: holdings move to the
    target weights of post-fee wealth and the fee is charged on the
    actual traded notional, so a fully invested path never ends a
    date with negative cash from fees alone. Weights are validated
    fail-closed every step (nonnegative, summing to one): the
    long-only contract is enforced, not assumed, so no weight
    function can silently short or borrow here; there is deliberately
    no borrow-rate parameter, because an enforced long-only rollout
    never borrows. Between dates cash earns ``r`` (cash is always
    nonnegative for validated long-only weights) and holdings ride
    the price moves. At the horizon the risky leg is liquidated at
    the terminal prices and charged on its true terminal value.

    Floor series indexing (return_path=True): ``F[j]`` is the floor
    governing date-``j`` wealth, i.e. the floor set by the peak
    through date ``j - 1``; ``F[0]`` is the date-0 floor itself
    (the fixed floor in fixed mode, ``(1 - max_dd) * V0`` in
    drawdown mode). The terminal comparison uses ``F[steps]``, the
    floor at the last trade date: it agrees with the horizon floor
    in every case, because a final move to a new peak leaves
    post-liquidation wealth above 0.9 times that peak whenever the
    fee is below 10% of wealth, and otherwise the peak is unchanged.
    """
    if floor_mode not in ("fixed", "drawdown"):
        raise ValueError(
            f"floor_mode must be 'fixed' or 'drawdown', got {floor_mode!r}")
    check_nonnegative("floor", floor)
    check_finite("max_dd", max_dd)
    if not 0.0 <= float(max_dd) < 1.0:
        raise ValueError(f"max_dd must lie in [0, 1), got {max_dd!r}")
    check_finite("r", r)
    check_positive("dt", dt)
    check_finite("cost_rate", cost_rate)
    if not 0.0 <= float(cost_rate) < 1.0:
        raise ValueError(
            f"cost_rate must lie in [0, 1), got {cost_rate!r}; a rate "
            f"at or above 1 charges more than the traded notional")
    if not torch.is_tensor(P) or P.ndim != 3 or P.shape[0] < 1 \
            or P.shape[1] < 2 or P.shape[2] < 1:
        raise ValueError(
            "prices must be a tensor of shape "
            "(n_paths, steps + 1, n_assets) with at least one path, "
            f"one step and one asset, got {getattr(P, 'shape', type(P))}")
    if not torch.all(torch.isfinite(P)) or not torch.all(P > 0):
        raise ValueError("prices must be finite and positive")
    n, steps_p1, na = P.shape
    steps = steps_p1 - 1
    T = steps * dt
    device, dtype = P.device, P.dtype
    cash = torch.full((n,), V0, device=device, dtype=dtype)
    D = torch.zeros((n, na), device=device, dtype=dtype)
    growth = math.exp(r * dt)
    rets = P[:, 1:, :] / P[:, :-1, :]
    vols = torch.stack(
        [_vol_features(P[:, :, k]) for k in range(na)], dim=2
    )
    trail = _trail_features(P)
    V = cash.clone()
    wealth_path = [V.clone()] if return_path else None
    floor_vals = []
    ledger = {"wealth_before": [], "fee": [], "wealth_post": [],
              "cash_post": [], "holdings_post": []} if return_ledger else None

    for i in range(steps):
        peak = V.clone() if i == 0 else torch.maximum(peak, V)
        if floor_mode == "fixed":
            floor_t = torch.full_like(V, floor)
        else:
            floor_t = (1.0 - max_dd) * peak
        floor_vals.append(floor_t.clone())
        tau_frac = (T - i * dt) / T
        cushion = torch.clamp((V - floor_t) / V.clamp_min(1e-8), -1.0, 1.0)
        w = weight_fn(i, V, tau_frac, cushion, vols[:, i, :],
                      trail[:, i, :], floor_t)
        validate_portfolio_weights(w)
        w_risky = w[:, :na]
        holdings = D if i == 0 else D * rets[:, i - 1, :]
        V = cash + holdings.sum(dim=1)
        D, cash_post, _fee, _Vp = rebalance_multi(V, holdings, w_risky,
                                                  cost_rate)
        if return_ledger:
            ledger["wealth_before"].append(V.detach().clone())
            ledger["fee"].append(_fee.detach().clone())
            ledger["wealth_post"].append(_Vp.detach().clone())
            ledger["cash_post"].append(cash_post.detach().clone())
            ledger["holdings_post"].append(D.detach().clone())
        cash = cash_post * growth
        V = cash + (D * rets[:, i, :]).sum(dim=1)
        if return_path:
            wealth_path.append(V.clone())

    holdings_T = D * rets[:, steps - 1, :]
    V = cash + holdings_T.sum(dim=1) - cost_rate * holdings_T.abs().sum(dim=1)
    if return_path:
        # Same terminal convention as rollout: the final path point is
        # post-liquidation wealth, so W[:, -1] == V_T exactly.
        wealth_path[-1] = V.clone()
        W = torch.stack(wealth_path, dim=1)
        # F[0] is the date-0 floor itself (floor_vals[0]), not the
        # fixed-floor parameter: in drawdown mode those differ
        # whenever floor != (1 - max_dd) * V0.
        F = torch.stack([floor_vals[0]] + floor_vals, dim=1)
        if return_ledger:
            return V, W, F, _stack_ledger(ledger)
        return V, W, F
    if return_ledger:
        return V, _stack_ledger(ledger)
    return V


def _stack_ledger(ledger):
    """Ledger lists of per-step tensors -> stacked numpy arrays."""
    return {k: torch.stack(v).numpy() for k, v in ledger.items()}


def _learned_multi_weight_fn(policy):
    def fn(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        t = torch.full_like(V, tau_frac)
        return policy(t, cushion, vols_i, trail_i)

    return fn


def _classic_multi_weight_fn(mix=MIX, multiplier=4.0, cap=1.0):
    """Classic CPPI where the risky leg is a fixed-mix portfolio.

    Cushion is invested at ``multiplier * cushion / V`` (capped at 1.0:
    no leverage) and split across assets by ``mix``; the rest is cash.
    Delegates to the matched traditional comparator in
    ``dhl.policies.multi_asset_budget``.
    """
    from dhl.policies.multi_asset_budget import classic_fixed_mix_weight_fn

    return classic_fixed_mix_weight_fn(
        mix, multiplier=multiplier, cap=cap)


def _risk_budget_multi_weight_fn(multiplier=4.0, cap=1.0):
    """Dynamic CPPI total-risk budget.

    The CPPI cushion sets the total risky budget (``multiplier *
    cushion``, capped at ``cap``), and the budget is split across
    assets in inverse proportion to realized volatility, so the
    riskier asset gets the smaller slice. Falls back to the equal
    mix when vols are zero or non-finite. Cash takes the remainder.
    The split delegates to ``vol_parity_allocation`` in
    ``dhl.policies.multi_asset_budget``.
    """
    from dhl.policies.multi_asset_budget import vol_parity_allocation

    def fn(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        w_risky = classic_cppi_weight(
            V, floor=floor_t, multiplier=multiplier, cap=cap)
        if not torch.is_tensor(w_risky):
            w_risky = torch.full_like(V, w_risky)
        shares = vol_parity_allocation(vols_i)
        na = vols_i.shape[1]
        w = torch.zeros(V.shape[0], na + 1,
                        device=V.device, dtype=V.dtype)
        w[:, :na] = w_risky.unsqueeze(1) * shares
        w[:, -1] = 1.0 - w_risky
        return w

    return fn


def _learned_single_weight_fn(policy, cap=1.0):
    """Single-asset learned policy wrapped for the multi-asset rollout.

    The policy sees only the first asset (SPY); everything goes to
    asset 0 or cash. Lets the single-asset learner compete on the
    same joint test paths.
    """
    from dhl.experiments.cppi_learned import _learned_weight_fn as _single

    inner = _single(policy)

    def fn(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        # Single-asset policy sees only SPY (asset 0). The feats dict
        # carries vol; crash-feature policies need the multi rollout
        # to supply the full feature set (not yet wired here).
        feats = {"vol": vols_i[:, 0]}
        w0 = torch.clamp(inner(i, V, tau_frac, cushion, feats), max=cap)
        na = vols_i.shape[1]
        w = torch.zeros(V.shape[0], na + 1, device=V.device, dtype=V.dtype)
        w[:, 0] = w0
        w[:, -1] = 1.0 - w0
        return w

    return fn


def train_multi_policy(policy, sampler, horizon_days, floor_mode="fixed",
                       n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=1e-3,
                       floor_penalty=FLOOR_PENALTY, seed=SEED, log_every=25):
    """Train on fresh joint-bootstrapped paths every epoch.

    Objective: maximize E[V_T] - penalty * E[worst shortfall vs the
    (possibly ratcheting) floor along the path].
    """
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    history = []
    for epoch in range(n_epochs):
        P_np = sampler(batch_size, seed + epoch)
        P = torch.as_tensor(P_np, dtype=torch.float32)
        V_T, W, F = rollout_multi(
            P, _learned_multi_weight_fn(policy),
            floor_mode=floor_mode, return_path=True)
        shortfall = torch.relu(F - W).amax(dim=1)
        objective = -(V_T.mean() - floor_penalty * shortfall.mean())
        optimizer.zero_grad()
        objective.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        history.append(float(objective.detach()))
        if log_every and (epoch + 1) % log_every == 0:
            with torch.no_grad():
                pb = float((shortfall > 0).float().mean())
            print(
                f"epoch {epoch + 1:4d}/{n_epochs}  objective={history[-1]:.4f}  "
                f"E[V_T]={float(V_T.mean()):.2f}  P(breach)={pb:.3f}",
                flush=True,
            )
    return history


def evaluate_multi(weight_fn, P_np, floor_mode="fixed", floor=FLOOR,
                   max_dd=MAX_DD):
    """Metrics on held-out paths: wealth stats and breach rates.

    Breach is measured against the (possibly ratcheting) floor, both
    at the terminal date and at any point along the path.
    """
    P = torch.as_tensor(np.asarray(P_np), dtype=torch.float32)
    with torch.no_grad():
        V_T, W, F = rollout_multi(
            P, weight_fn, floor_mode=floor_mode, floor=floor,
            max_dd=max_dd, return_path=True)
    V_T = V_T.numpy()
    W, F = W.numpy(), F.numpy()
    breached_any = (W < F).any(axis=1)
    return {
        "mean_wealth": float(V_T.mean()),
        "std_wealth": float(V_T.std()),
        "p_breach_terminal": float((V_T < F[:, -1]).mean()),
        "p_breach_anytime": float(breached_any.mean()),
        "mean_min_wealth": float(W.min(axis=1).mean()),
    }


def _print_row(name, m):
    print(
        f"{name:22s}  E[V_T]={m['mean_wealth']:7.2f}  "
        f"sd={m['std_wealth']:6.2f}  "
        f"P(breach)={m['p_breach_terminal']:.3f}  "
        f"P(any)={m['p_breach_anytime']:.3f}",
        flush=True,
    )


def experiment_multi_asset(dates, rets, horizons=(30, 63),
                           n_epochs=N_EPOCHS, batch_size=BATCH_SIZE,
                           n_test=N_TEST, seed=SEED):
    """Learned 3-asset vs learned single-asset vs classic CPPI, fixed floor.

    The classic baseline holds the cushion in an equal-weight
    SPY/TLT/GLD mix. The single-asset learner only sees SPY.
    """
    from dhl.experiments.cppi_learned import (
        CPPIPolicy,
        _learned_weight_fn,
        block_bootstrap_paths as _bb1,
        policy_init_hash,
        seeded_policy,
        train_cppi_policy,
    )

    out = {}
    for horizon in horizons:
        print(f"\n=== multi-asset, horizon {horizon}d, fixed floor ===",
              flush=True)

        def sampler(n, s, h=horizon):
            return block_bootstrap_paths_multi(
                rets, TICKERS, n, h, BLOCK_LEN, S0=V0, seed=s)

        P_test = sampler(n_test, seed + 999)

        # Learned multi-asset.
        policy_m = seeded_policy(MultiAssetPolicy, len(TICKERS), seed=seed)
        train_multi_policy(policy_m, sampler, horizon, n_epochs=n_epochs,
                           batch_size=batch_size, seed=seed, log_every=50)
        m_multi = evaluate_multi(_learned_multi_weight_fn(policy_m), P_test)

        # Learned single-asset (SPY only), no-leverage cap for fairness.
        policy_s = seeded_policy(CPPIPolicy, seed=seed)
        train_cppi_policy(
            policy_s,
            lambda n, s: _bb1(rets["SPY"], n, horizon, BLOCK_LEN,
                              S0=V0, seed=s),
            horizon, n_epochs=n_epochs, batch_size=batch_size,
            seed=seed, log_every=0)
        m_single = evaluate_multi(
            _learned_single_weight_fn(policy_s), P_test)

        # Classic CPPI on the equal-weight mix.
        m_classic = evaluate_multi(_classic_multi_weight_fn(), P_test)

        # Dynamic CPPI total-risk budget: the cushion sets the total
        # risky budget, realized vol splits it across assets.
        m_risk_budget = evaluate_multi(_risk_budget_multi_weight_fn(),
                                       P_test)

        _print_row("learned multi (3 assets)", m_multi)
        _print_row("learned single (SPY)", m_single)
        _print_row("classic m=4 (mix)", m_classic)
        _print_row("risk budget m=4", m_risk_budget)
        out[f"{horizon}d"] = {
            "learned_multi": m_multi,
            "learned_single": m_single,
            "classic_m4_mix": m_classic,
            "risk_budget_m4": m_risk_budget,
        }
    return out


def experiment_drawdown(dates, rets, horizon=30, n_epochs=N_EPOCHS,
                        batch_size=BATCH_SIZE, n_test=N_TEST, seed=SEED):
    """Fixed floor vs 10% drawdown floor, learned multi vs classic."""
    out = {}

    def sampler(n, s):
        return block_bootstrap_paths_multi(
            rets, TICKERS, n, horizon, BLOCK_LEN, S0=V0, seed=s)

    P_test = sampler(n_test, seed + 999)
    for floor_mode in ("fixed", "drawdown"):
        print(f"\n=== drawdown experiment, {horizon}d, floor={floor_mode} ===",
              flush=True)
        policy = seeded_policy(MultiAssetPolicy, len(TICKERS), seed=seed)
        train_multi_policy(policy, sampler, horizon, floor_mode=floor_mode,
                           n_epochs=n_epochs, batch_size=batch_size,
                           seed=seed, log_every=50)
        m_learned = evaluate_multi(
            _learned_multi_weight_fn(policy), P_test,
            floor_mode=floor_mode)
        m_classic = evaluate_multi(
            _classic_multi_weight_fn(), P_test, floor_mode=floor_mode)
        _print_row("learned multi", m_learned)
        _print_row("classic m=4 (mix)", m_classic)
        out[floor_mode] = {"learned_multi": m_learned,
                           "classic_m4_mix": m_classic}
    return out


def experiment_cross_decade(dates, rets, horizon=30, n_epochs=N_EPOCHS,
                            batch_size=BATCH_SIZE, n_test=N_TEST, seed=SEED):
    """Train before 2020, evaluate on 2020+ paths (includes COVID crash).

    The honest out-of-distribution test: the learned policy meets a
    regime it never trained on. A same-data policy (trained on all
    years) is included to show the gap.
    """
    from dhl.experiments.cppi_learned import (
        CPPIPolicy,
        _learned_weight_fn,
        block_bootstrap_paths as _bb1,
        policy_init_hash,
        seeded_policy,
        train_cppi_policy,
    )

    d = np.array(dates[1:])  # dates[i] is the end date of rets[i]
    pre = rets["SPY"][d < "2020-01-01"]
    post = rets["SPY"][d >= "2020-01-01"]
    print(f"\ncross-decade: {len(pre)} pre-2020 returns, "
          f"{len(post)} 2020+ returns", flush=True)

    def pre_sampler(n, s):
        return _bb1(pre, n, horizon, BLOCK_LEN, S0=V0, seed=s)

    def post_sampler(n, s):
        return _bb1(post, n, horizon, BLOCK_LEN, S0=V0, seed=s)

    S_test = post_sampler(n_test, seed + 999)

    # Learned policy trained only on pre-2020 data.
    policy_pre = seeded_policy(CPPIPolicy, seed=seed)
    train_cppi_policy(policy_pre, pre_sampler, horizon, n_epochs=n_epochs,
                      batch_size=batch_size, seed=seed, log_every=0)

    # Same architecture trained on all data (upper reference).
    policy_all = seeded_policy(CPPIPolicy, seed=seed)
    train_cppi_policy(
        policy_all,
        lambda n, s: _bb1(rets["SPY"], n, horizon, BLOCK_LEN, S0=V0, seed=s),
        horizon, n_epochs=n_epochs, batch_size=batch_size,
        seed=seed, log_every=0)

    from dhl.experiments.cppi_learned import evaluate as evaluate_1d
    print(f"\n=== cross-decade, horizon {horizon}d, test on 2020+ ===",
          flush=True)
    out = {}
    for name, pol in (("learned (train pre-2020)", policy_pre),
                      ("learned (train all years)", policy_all)):
        m = evaluate_1d(_learned_weight_fn(pol), S_test)
        _print_row(name, m)
        out[name] = m
    m_classic = evaluate_1d(
        lambda i, V, t, c, v: classic_cppi_weight(V, multiplier=4.0, cap=1.0),
        S_test)
    _print_row("classic m=4", m_classic)
    out["classic m=4"] = m_classic
    return out


def _split_joint_by_date(dates, rets, cut="2020-01-01"):
    """Split aligned joint returns into pre/post slices at a date cut.

    ``dates[i]`` is the end date of ``rets[i]`` (the same convention
    as ``experiment_cross_decade``). Returns ``(pre, post)`` dicts of
    ticker -> returns. Raises ValueError if either side is shorter
    than BLOCK_LEN: a cross-decade comparison may not run on a slice
    too short to bootstrap.
    """
    d = np.array(dates[1:])
    pre_mask = d < cut
    post_mask = ~pre_mask
    if int(pre_mask.sum()) < BLOCK_LEN or int(post_mask.sum()) < BLOCK_LEN:
        raise ValueError(
            f"need at least {BLOCK_LEN} returns on each side of {cut}, "
            f"got {int(pre_mask.sum())} pre and "
            f"{int(post_mask.sum())} post")
    pre = {t: np.asarray(r)[pre_mask] for t, r in rets.items()}
    post = {t: np.asarray(r)[post_mask] for t, r in rets.items()}
    return pre, post


def experiment_cross_decade_multi(dates, rets, horizon=30,
                                  n_epochs=N_EPOCHS, batch_size=BATCH_SIZE,
                                  n_test=N_TEST, seed=SEED):
    """Multi-asset cross-decade: train before 2020, test on 2020+.

    The joint three-asset version of ``experiment_cross_decade``:
    the learned multi-asset policy meets a regime it never trained
    on, with a same-data policy as the upper reference and classic
    CPPI on the equal-weight mix as the independent baseline.
    """
    pre, post = _split_joint_by_date(dates, rets)
    print(f"\ncross-decade multi: {len(pre['SPY'])} pre-2020 returns, "
          f"{len(post['SPY'])} 2020+ returns", flush=True)

    def pre_sampler(n, s):
        return block_bootstrap_paths_multi(
            pre, TICKERS, n, horizon, BLOCK_LEN, S0=V0, seed=s)

    def post_sampler(n, s):
        return block_bootstrap_paths_multi(
            post, TICKERS, n, horizon, BLOCK_LEN, S0=V0, seed=s)

    P_test = post_sampler(n_test, seed + 999)

    policy_pre = seeded_policy(MultiAssetPolicy, len(TICKERS), seed=seed)
    train_multi_policy(policy_pre, pre_sampler, horizon,
                       n_epochs=n_epochs, batch_size=batch_size,
                       seed=seed, log_every=0)
    policy_all = seeded_policy(MultiAssetPolicy, len(TICKERS), seed=seed)
    train_multi_policy(
        policy_all,
        lambda n, s: block_bootstrap_paths_multi(
            rets, TICKERS, n, horizon, BLOCK_LEN, S0=V0, seed=s),
        horizon, n_epochs=n_epochs, batch_size=batch_size,
        seed=seed, log_every=0)

    print(f"\n=== cross-decade multi, horizon {horizon}d, test on 2020+ ===",
          flush=True)
    out = {}
    for name, pol in (("learned_multi (train pre-2020)", policy_pre),
                      ("learned_multi (train all years)", policy_all)):
        m = evaluate_multi(_learned_multi_weight_fn(pol), P_test)
        _print_row(name, m)
        out[name] = m
    m_classic = evaluate_multi(_classic_multi_weight_fn(), P_test)
    _print_row("classic m=4 (mix)", m_classic)
    out["classic m=4 (mix)"] = m_classic
    return out


def experiment_budget_allocation_ablations(dates, rets, horizon=30,
                                           n_epochs=N_EPOCHS,
                                           batch_size=BATCH_SIZE,
                                           n_test=N_TEST, seed=SEED):
    """R7 part 2: budget-only, allocation-only, jointly learned.

    The three ablations of the research question, trained on
    asynchronous multi-regime bootstraps (each asset draws blocks
    from its own committed history, so SPY contributes pre-2015
    regimes including the 2008 crisis while TLT/GLD contribute
    their 2015+ histories) and evaluated on held-out aligned
    bootstrap paths. The deterministic allocators, the classic
    fixed-mix comparator and buy-and-hold run on the same held-out
    paths, floor and costs. Prints one row per controller and
    returns the ablation report.
    """
    from dhl.markets.real import load_async_ticker_returns
    from dhl.policies.multi_asset_budget import (
        multi_asset_ablation_report,
        price_provenance,
    )

    async_returns = load_async_ticker_returns(TICKERS)
    print(
        f"\nasync regimes: SPY {async_returns['SPY']['dates'][0]}.."
        f"{async_returns['SPY']['dates'][-1]}, TLT "
        f"{async_returns['TLT']['dates'][0]}.."
        f"{async_returns['TLT']['dates'][-1]}, GLD "
        f"{async_returns['GLD']['dates'][0]}.."
        f"{async_returns['GLD']['dates'][-1]}",
        flush=True)

    def train_sampler(n, s):
        P, _ = block_bootstrap_paths_async(
            async_returns, TICKERS, n, horizon, BLOCK_LEN, S0=V0,
            seed=s)
        return P

    P_test = block_bootstrap_paths_multi(
        rets, TICKERS, n_test, horizon, BLOCK_LEN, S0=V0, seed=seed + 999)
    provenance = price_provenance(
        TICKERS, dates, "genuine",
        "block bootstrap of committed daily bars (AdjClose)")
    scenarios = [(seed + 999, P_test, provenance)]
    print(f"\n=== budget/allocation ablations, horizon {horizon}d ===",
          flush=True)
    report = multi_asset_ablation_report(
        train_sampler, scenarios, n_epochs=n_epochs,
        batch_size=batch_size, seed=seed, log_every=0)
    for row in report["controllers"]:
        print(
            f"{row['controller']:22s}  E[V_T]={row['mean_terminal_wealth']:7.2f}  "
            f"shortfall={row['mean_shortfall']:.3f}  "
            f"P(breach)={row['breach_count_terminal'] / row['n_paths']:.3f}  "
            f"P(any)={row['breach_count_anytime'] / row['n_paths']:.3f}",
            flush=True,
        )
    rq = report["research_question"]
    print(
        f"research question: jointly learned "
        f"{rq['jointly_learned_mean_terminal_wealth']:.2f} vs best "
        f"deterministic ({rq['best_deterministic']}) "
        f"{rq['best_deterministic_mean_terminal_wealth']:.2f}; gap "
        f"{rq['joint_minus_best_deterministic']:+.2f}",
        flush=True,
    )
    return report


def run_all(n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, n_test=N_TEST,
            seed=SEED):
    dates, rets = load_aligned_returns(TICKERS)
    print(f"loaded {len(dates)} common trading days for {TICKERS}", flush=True)
    results = {
        "multi_asset": experiment_multi_asset(
            dates, rets, n_epochs=n_epochs, batch_size=batch_size,
            n_test=n_test, seed=seed),
        "drawdown_floor": experiment_drawdown(
            dates, rets, n_epochs=n_epochs, batch_size=batch_size,
            n_test=n_test, seed=seed),
        "cross_decade": experiment_cross_decade(
            dates, rets, n_epochs=n_epochs, batch_size=batch_size,
            n_test=n_test, seed=seed),
        "cross_decade_multi": experiment_cross_decade_multi(
            dates, rets, n_epochs=n_epochs, batch_size=batch_size,
            n_test=n_test, seed=seed),
        "budget_allocation_ablations":
            experiment_budget_allocation_ablations(
                dates, rets, n_epochs=n_epochs, batch_size=batch_size,
                n_test=n_test, seed=seed),
    }
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {OUTDIR}/metrics.json", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Multi-asset / drawdown / cross-decade CPPI experiments")
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--n-test", type=int, default=N_TEST)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_all(n_epochs=args.epochs, batch_size=args.batch_size,
            n_test=args.n_test, seed=args.seed)


if __name__ == "__main__":
    main()
