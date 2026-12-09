"""Property-based multi-asset accounting tests (R7 part 1).

Fifty seeded cases cover the contract's accounting invariants: in
every case cash plus marked holdings reconciles to wealth within
1e-9, gross exposure obeys the selected cap, and each asset price
series and calendar is genuine committed market data or explicitly
labelled simulated. A matched traditional comparator (classic CPPI
on a fixed mix) runs on the same prices, dates, floor and costs in
every case. An independent float64 oracle (plain-Python bisection,
sharing no code with the execution kernel) agrees with the rollout
on the first path of every case.

Price sources alternate by case: even cases bootstrap the committed
SPY / TLT / GLD aligned returns (genuine), odd cases simulate GBM
paths per asset (explicitly simulated). No pre-inception instrument
price is ever invented: the genuine leg covers only the dates the
committed files hold.

All arithmetic here is float64: the 1e-9 reconciliation bound is a
property of the accounting, and float32 rounding would mask it.
"""

import numpy as np
import pytest
import torch

from dhl.experiments.cppi_learned import COST_RATE, FLOOR, V0
from dhl.experiments.cppi_multi import (
    TICKERS,
    _learned_multi_weight_fn,
    block_bootstrap_paths_multi,
    rollout_multi,
    seeded_policy,
    MultiAssetPolicy,
)
from dhl.markets.gbm import simulate_gbm
from dhl.markets.real import load_aligned_returns
from dhl.policies.multi_asset_budget import (
    MULTI_CAP,
    buy_and_hold_wealth,
    classic_fixed_mix_weight_fn,
    conservative_dynamic_allocation,
    conservative_dynamic_allocator,
    equal_weight_allocation,
    equal_weight_allocator,
    fixed_mix_allocation,
    genuine_aligned_prices,
    ledger_multi_asset_violations,
    multi_asset_baseline_report,
    multi_asset_budget,
    multi_asset_budget_weight_fn,
    oracle_multi_asset_rollout,
    price_provenance,
    risk_contributions_np,
    risk_parity_allocation,
    risk_parity_allocator,
    simulated_prices,
    tail_adjusted_multiplier,
    validate_allocation,
    validate_price_calendar,
    vol_parity_allocation,
    vol_parity_allocator,
)
from dhl.experiments.cppi_learned import classic_cppi_weight

TOL = 1e-9
N_CASES = 50
ALLOCATOR_NAMES = ("equal_weight", "vol_parity", "risk_parity",
                   "conservative_dynamic")


_ALIGNED_CACHE = None


def _aligned():
    global _ALIGNED_CACHE
    if _ALIGNED_CACHE is None:
        _ALIGNED_CACHE = load_aligned_returns(TICKERS)
    return _ALIGNED_CACHE


def _property_cases():
    """The 50 seeded cases: (seed, source, n_assets, steps, cap,
    multiplier, allocator). Deterministic in the case index."""
    cases = []
    for k in range(N_CASES):
        rng = np.random.default_rng(7000 + k)
        source = "genuine" if k % 2 == 0 else "simulated"
        if source == "genuine":
            n_assets = 2 + (k % 2)
        else:
            n_assets = 2 + (k % 3)
        steps = int(rng.choice([10, 21, 30]))
        cap = float([0.5, 1.0, 1.5][k % 3])
        multiplier = float([2.0, 4.0, 6.0][k % 3])
        allocator = ALLOCATOR_NAMES[k % len(ALLOCATOR_NAMES)]
        cases.append({
            "k": k,
            "seed": 7000 + k,
            "source": source,
            "n_assets": n_assets,
            "steps": steps,
            "cap": cap,
            "multiplier": multiplier,
            "allocator": allocator,
        })
    return cases


def _trailing_vols(path_prices, window=21):
    """Causal trailing annualized vol per step, shape (steps, n_assets).

    Same convention as the rollout's vol feature: the feature at
    step ``i`` uses only returns before ``i``; the first step is 0.
    """
    lr = np.log(path_prices[1:] / path_prices[:-1])
    steps, na = lr.shape
    out = np.zeros((steps, na))
    for i in range(steps):
        j = max(0, i - window)
        w = lr[j:i]
        if w.shape[0] > 0:
            # Population std, matching dhl.experiments.cppi_learned
            #._vol_features (unbiased=False).
            out[i] = w.std(axis=0, ddof=0) * np.sqrt(252.0)
    return out


def _build_case(case, aligned):
    """Build (P float64 tensor, provenance, allocator fn, mix) for a case."""
    dates, rets = aligned
    n_paths = 3
    if case["source"] == "genuine":
        tickers = TICKERS[: case["n_assets"]]
    else:
        tickers = tuple(f"SIM{j}" for j in range(case["n_assets"]))
    if case["source"] == "genuine":
        P_np = block_bootstrap_paths_multi(
            rets, tickers, n_paths, case["steps"], 21, S0=V0,
            seed=case["seed"])
        provenance = price_provenance(
            tickers, dates, "genuine",
            "block bootstrap of committed daily bars (AdjClose): "
            + ", ".join(f"{t.lower()}_daily_*.csv" for t in tickers))
    else:
        sigmas = [0.15 + 0.10 * j for j in range(case["n_assets"])]
        sim_dates, _, provenance = simulated_prices(
            tickers, case["steps"] + 1, sigmas, seed=case["seed"])
        assert sim_dates[0] == "2015-01-02"
        P_np = np.empty((n_paths, case["steps"] + 1, case["n_assets"]))
        for j, sigma in enumerate(sigmas):
            P_np[:, :, j] = simulate_gbm(
                n_paths, case["steps"], case["steps"] / 252.0, V0,
                0.02, sigma, seed=case["seed"] + 100 + j)
    P = torch.as_tensor(P_np, dtype=torch.float64)
    mix = tuple(1.0 / case["n_assets"] for _ in range(case["n_assets"]))
    name = case["allocator"]
    if name == "equal_weight":
        alloc = equal_weight_allocator(case["n_assets"])
    elif name == "vol_parity":
        alloc = vol_parity_allocator()
    elif name == "risk_parity":
        lr = np.log(P_np[:, 1:, :] / P_np[:, :-1, :]).reshape(
            -1, case["n_assets"])
        alloc = risk_parity_allocator(np.cov(lr, rowvar=False))
    else:
        alloc = conservative_dynamic_allocator()
    return P, provenance, alloc, mix


def _oracle_shares_fn(case, alloc_name, P_path, cov):
    """Shares callable for the oracle on one path, mirroring the case."""
    vols = _trailing_vols(P_path)
    n_assets = P_path.shape[1]
    if alloc_name == "equal_weight":
        return lambda i, wealth: equal_weight_allocation(n_assets)
    if alloc_name == "vol_parity":
        def fn(i, wealth):
            v = torch.as_tensor(vols[i], dtype=torch.float64).unsqueeze(0)
            return vol_parity_allocation(v)[0].numpy()
        return fn
    if alloc_name == "risk_parity":
        p = risk_parity_allocation(cov)
        return lambda i, wealth: p
    def fn(i, wealth):
        v = torch.as_tensor(vols[i], dtype=torch.float64).unsqueeze(0)
        return conservative_dynamic_allocation(v)[0].numpy()
    return fn


@pytest.mark.parametrize("case", _property_cases(),
                         ids=[f"case-{c['k']}" for c in _property_cases()])
def test_stage3_neural_cppi_7_part_1_accounting(case):
    aligned = _aligned()
    P, provenance, alloc, mix = _build_case(case, aligned)
    P_np = P.numpy()
    n_assets = case["n_assets"]

    # Provenance: every price series is genuine or explicitly simulated.
    assert provenance["source"] in ("genuine", "simulated")
    assert provenance["tickers"] == list(
        TICKERS[:n_assets] if case["source"] == "genuine"
        else [f"SIM{j}" for j in range(n_assets)])
    if case["source"] == "genuine":
        assert provenance["source"] == "genuine"
        assert provenance["start"] == aligned[0][0]
        assert provenance["end"] == aligned[0][-1]
    else:
        assert provenance["source"] == "simulated"
        assert "simulate_gbm" in provenance["origin"]

    wfn = multi_asset_budget_weight_fn(
        alloc, multiplier=case["multiplier"], floor=FLOOR,
        cap=case["cap"])
    gross_seen = []

    def recording(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        w = wfn(i, V, tau_frac, cushion, vols_i, trail_i, floor_t)
        gross_seen.append(float(w[:, :-1].sum(dim=1).max()))
        return w

    with torch.no_grad():
        V_T, path, _, ledger = rollout_multi(
            P, recording, floor=FLOOR, cost_rate=COST_RATE,
            return_path=True, return_ledger=True)

    # Gross exposure obeys the selected cap, every step, every path.
    assert max(gross_seen) <= case["cap"] + TOL
    assert min(gross_seen) >= 0.0

    # Cash plus marked holdings reconciles to wealth within 1e-9:
    # fee identity, inter-step growth identity, liquidation identity.
    assert ledger_multi_asset_violations(
        ledger, P_np, V_T.numpy(), tol=TOL) == 0

    # Independent oracle agrees with the rollout on the first path.
    lr = np.log(P_np[:, 1:, :] / P_np[:, :-1, :]).reshape(-1, n_assets)
    cov = np.cov(lr, rowvar=False)
    oracle = oracle_multi_asset_rollout(
        P_np[0], _oracle_shares_fn(case, case["allocator"], P_np[0], cov),
        multiplier=case["multiplier"], floor=FLOOR, cap=case["cap"],
        cost_rate=COST_RATE)
    assert abs(oracle["terminal_wealth"] - float(V_T[0])) <= 1e-6

    # Matched traditional comparator on the same prices, dates,
    # floor and costs: classic CPPI on the fixed mix, accounting
    # reconciling to the same tolerance.
    with torch.no_grad():
        Vc, _, _, ledger_c = rollout_multi(
            P, classic_fixed_mix_weight_fn(
                mix, multiplier=case["multiplier"], cap=case["cap"]),
            floor=FLOOR, cost_rate=COST_RATE,
            return_path=True, return_ledger=True)
    assert bool(np.isfinite(Vc.numpy()).all())
    assert ledger_multi_asset_violations(
        ledger_c, P_np, Vc.numpy(), tol=TOL) == 0


# --- allocation rules ---------------------------------------------------------


def test_stage3_neural_cppi_7_part_1_equal_weight_sums_to_one():
    p = equal_weight_allocation(3)
    assert p.shape == (3,)
    assert bool((p >= 0).all())
    assert abs(float(p.sum()) - 1.0) <= TOL
    assert bool((p == 1.0 / 3.0).all())


def test_stage3_neural_cppi_7_part_1_vol_parity_is_inverse_vol():
    vols = torch.tensor([[0.10, 0.20, 0.40]], dtype=torch.float64)
    p = vol_parity_allocation(vols)[0].numpy()
    expected = (1.0 / np.array([0.10, 0.20, 0.40]))
    expected /= expected.sum()
    assert np.max(np.abs(p - expected)) <= 1e-12
    # A non-finite vol falls back to the equal mix, not a NaN share.
    bad = torch.tensor([[0.10, float("nan"), 0.40]], dtype=torch.float64)
    assert np.max(np.abs(
        vol_parity_allocation(bad)[0].numpy() - 1.0 / 3.0)) <= 1e-12


def test_stage3_neural_cppi_7_part_1_risk_parity_equalizes_risk():
    cov = np.array([[0.04, 0.01, 0.005],
                    [0.01, 0.09, 0.02],
                    [0.005, 0.02, 0.16]])
    p = risk_parity_allocation(cov)
    assert bool((p >= 0).all())
    assert abs(float(p.sum()) - 1.0) <= TOL
    rc = risk_contributions_np(p, cov)
    assert float(np.max(np.abs(rc - 1.0 / 3.0))) <= 1e-6
    # The riskiest asset gets the smallest weight.
    assert p[2] < p[0] and p[2] < p[1]
    with pytest.raises(ValueError):
        risk_parity_allocation(np.array([[0.04, 0.01],
                                         [0.02, 0.09]]))  # asymmetric


def test_stage3_neural_cppi_7_part_1_conservative_blends_to_equal():
    calm = torch.tensor([[0.10, 0.12, 0.11]], dtype=torch.float64)
    mid = torch.tensor([[0.30, 0.35, 0.32]], dtype=torch.float64)
    storm = torch.tensor([[0.60, 0.70, 0.65]], dtype=torch.float64)
    p_calm = conservative_dynamic_allocation(calm)[0].numpy()
    p_mid = conservative_dynamic_allocation(mid)[0].numpy()
    p_storm = conservative_dynamic_allocation(storm)[0].numpy()
    # Each split is the documented convex blend of the inverse-vol
    # shares and the equal mix, with blend weight
    # a = clamp(portfolio_vol / 0.30, 0, 1).
    for vols, p in ((calm, p_calm), (mid, p_mid), (storm, p_storm)):
        shares = vol_parity_allocation(vols)[0].numpy()
        port_vol = float(np.sqrt(
            ((shares * vols[0].numpy()) ** 2).sum()))
        a = min(1.0, port_vol / 0.30)
        expected = (1.0 - a) * shares + a * (1.0 / 3.0)
        assert np.max(np.abs(p - expected)) <= 1e-12
    # Storm sits at the vol limit: the allocation is the equal mix.
    assert np.max(np.abs(p_storm - 1.0 / 3.0)) <= 1e-12
    # The deviation from equal shrinks monotonically as vol rises.
    assert float(np.max(np.abs(p_mid - 1.0 / 3.0))) < float(
        np.max(np.abs(p_calm - 1.0 / 3.0)))


def test_stage3_neural_cppi_7_part_1_validate_allocation_fails_closed():
    with pytest.raises(ValueError):
        validate_allocation(np.array([0.5, 0.6]))
    with pytest.raises(ValueError):
        validate_allocation(np.array([0.5, -0.1, 0.6]))
    with pytest.raises(ValueError):
        validate_allocation(np.array([0.5, 0.5, 0.5]))
    assert validate_allocation(np.array([0.25, 0.75])).sum() == 1.0


# --- budget and tail adjustment ------------------------------------------------


def test_stage3_neural_cppi_7_part_1_budget_matches_classic_at_full():
    # With a constant multiplier the budget is exactly the classic
    # CPPI weight, so fraction 1 with a fixed mix reproduces it.
    V = torch.tensor([100.0, 95.0, 120.0, 85.0], dtype=torch.float64)
    B = multi_asset_budget(V, floor=FLOOR, multiplier=4.0, cap=1.0)
    classic = classic_cppi_weight(V, floor=FLOOR, multiplier=4.0,
                                  cap=1.0)
    assert torch.max(torch.abs(B - classic)) <= 1e-12
    # Below the floor the budget is zero: no risky exposure.
    assert float(multi_asset_budget(80.0, floor=FLOOR, multiplier=4.0,
                                    cap=1.0)) == 0.0


def test_stage3_neural_cppi_7_part_1_tail_adjustment_scales_down():
    assert tail_adjusted_multiplier(4.0, 0.10, 0.20) == 4.0
    assert tail_adjusted_multiplier(4.0, 0.20, 0.20) == 4.0
    assert tail_adjusted_multiplier(4.0, 0.40, 0.20) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        tail_adjusted_multiplier(4.0, 0.0, 0.20)
    with pytest.raises(ValueError):
        tail_adjusted_multiplier(4.0, 0.10, 0.0)
    with pytest.raises(ValueError):
        multi_asset_budget(100.0, tail_risk=0.10)  # limit missing


# --- provenance -----------------------------------------------------------------


def test_stage3_neural_cppi_7_part_1_genuine_prices_are_committed():
    dates, P, provenance = genuine_aligned_prices(TICKERS)
    assert provenance["source"] == "genuine"
    assert provenance["tickers"] == list(TICKERS)
    assert P.shape == (len(dates), 3)
    assert bool((P > 0).all())
    aligned_dates, _ = load_aligned_returns(TICKERS)
    assert dates == aligned_dates
    with pytest.raises(FileNotFoundError):
        genuine_aligned_prices(("SPY", "NOPE"))


def test_stage3_neural_cppi_7_part_1_provenance_fails_closed():
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    with pytest.raises(ValueError):
        price_provenance(("A",), dates, "market", "nowhere")
    with pytest.raises(ValueError):
        validate_price_calendar(("A",),
                                ["2020-01-03", "2020-01-03"],
                                [[100.0], [101.0]])
    with pytest.raises(ValueError):
        validate_price_calendar(("A",),
                                ["2020-01-03", "2020-01-02"],
                                [[100.0], [101.0]])
    with pytest.raises(ValueError):
        validate_price_calendar(("A", "B"),
                                ["2020-01-02", "2020-01-03"],
                                [[100.0], [101.0]])  # wrong shape
    with pytest.raises(ValueError):
        validate_price_calendar(("A",),
                                ["2020-01-02", "2020-01-03"],
                                [[100.0], [-5.0]])
    _, P, provenance = simulated_prices(("A", "B"), 10, (0.20, 0.30),
                                        seed=3)
    assert provenance["source"] == "simulated"
    assert "simulate_gbm" in provenance["origin"]
    assert P.shape == (10, 2)


# --- oracle ----------------------------------------------------------------------


def test_stage3_neural_cppi_7_part_1_oracle_agrees_with_kernel():
    rng = np.random.default_rng(42)
    P_np = np.empty((4, 31, 3))
    for j, sigma in enumerate((0.15, 0.25, 0.35)):
        P_np[:, :, j] = simulate_gbm(4, 30, 30 / 252.0, V0, 0.02,
                                     sigma, seed=42 + j)
    P = torch.as_tensor(P_np, dtype=torch.float64)
    with torch.no_grad():
        V_T = rollout_multi(
            P, multi_asset_budget_weight_fn(
                equal_weight_allocator(3), multiplier=4.0, floor=FLOOR,
                cap=1.0),
            floor=FLOOR, cost_rate=COST_RATE)
    for path in range(4):
        oracle = oracle_multi_asset_rollout(
            P_np[path], lambda i, wealth: equal_weight_allocation(3),
            multiplier=4.0, floor=FLOOR, cap=1.0, cost_rate=COST_RATE)
        assert abs(oracle["terminal_wealth"] - float(V_T[path])) <= 1e-6
        assert oracle["min_wealth"] > 0.0
        assert oracle["total_fees"] >= 0.0


def test_stage3_neural_cppi_7_part_1_buy_and_hold_is_matched():
    P_np = np.empty((2, 11, 3))
    for j, sigma in enumerate((0.15, 0.25, 0.35)):
        P_np[:, :, j] = simulate_gbm(2, 10, 10 / 252.0, V0, 0.02,
                                     sigma, seed=7 + j)
    terminal, marks = buy_and_hold_wealth(P_np)
    assert terminal.shape == (2,)
    assert marks.shape == (2, 11)
    assert bool(np.isfinite(terminal).all())
    # Flat prices: terminal wealth is the post-fee holding less the
    # liquidation fee, with no cash accrual (cash starts at zero).
    flat = np.full((1, 11, 3), 100.0)
    term_flat, _ = buy_and_hold_wealth(flat, cost_rate=COST_RATE)
    expected = V0 * (1.0 - COST_RATE) / (1.0 + COST_RATE)
    assert abs(float(term_flat[0]) - expected) < 1e-9


# --- baseline capture --------------------------------------------------------------


def test_stage3_neural_cppi_7_part_1_baseline_capture():
    aligned = _aligned()
    scenarios = []
    for k, seed in enumerate((7101, 7102)):
        P_np = block_bootstrap_paths_multi(
            aligned[1], TICKERS, 4, 21, 21, S0=V0, seed=seed)
        provenance = price_provenance(
            TICKERS, aligned[0], "genuine",
            "block bootstrap of committed daily bars (AdjClose)")
        scenarios.append((seed, P_np, provenance))
    sigmas = (0.15, 0.25, 0.35)
    _, _, provenance_sim = simulated_prices(
        TICKERS, 22, sigmas, seed=7103)
    P_np = np.empty((4, 22, 3))
    for j, sigma in enumerate(sigmas):
        P_np[:, :, j] = simulate_gbm(4, 21, 21 / 252.0, V0, 0.02,
                                     sigma, seed=7103 + j)
    scenarios.append((7103, P_np, provenance_sim))

    policy = seeded_policy(MultiAssetPolicy, len(TICKERS), seed=11)
    # The seeded policy is float32; the baseline runs in float64, so
    # the wrapper casts the features down and the weights back up.
    inner_softmax = _learned_multi_weight_fn(policy)

    def softmax_f64(i, V, tau_frac, cushion, vols_i, trail_i, floor_t):
        w = inner_softmax(i, V.float(), tau_frac, cushion.float(),
                          vols_i.float(), trail_i.float(),
                          floor_t.float())
        return w.to(dtype=V.dtype)

    report = multi_asset_baseline_report(
        scenarios,
        extra_weight_fns={"softmax_untrained": softmax_f64})
    assert report["n_scenarios"] == 3
    assert report["self_financing_violations"] == 0
    assert report["oracle"]["max_terminal_diff"] <= 1e-6
    names = [row["controller"] for row in report["controllers"]]
    assert names == ["equal_weight", "vol_parity",
                     "conservative_dynamic", "risk_parity",
                     "classic_m4_mix", "softmax_untrained",
                     "buy_and_hold"]
    assert [p["source"] for p in report["provenance"]] == [
        "genuine", "genuine", "simulated"]
    for row in report["controllers"]:
        assert row["n_paths"] == 12
        assert row["gross_exposure_max"] <= MULTI_CAP + TOL
        assert np.isfinite(row["mean_terminal_wealth"])
        assert row["mean_fees"] >= 0.0
