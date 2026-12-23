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

from dhl.experiments.cppi_learned import (
    COST_RATE,
    DT,
    FLOOR,
    V0,
    policy_init_hash,
)
from dhl.experiments.cppi_multi import (
    TICKERS,
    _learned_multi_weight_fn,
    block_bootstrap_paths_async,
    block_bootstrap_paths_multi,
    rollout_multi,
    seeded_policy,
    MultiAssetPolicy,
)
from dhl.markets.gbm import simulate_gbm
from dhl.markets.real import load_aligned_returns
from dhl.policies.multi_asset_budget import (
    MULTI_CAP,
    AllocationPolicy,
    BudgetFractionPolicy,
    JointBudgetAllocationPolicy,
    _allocation_fn_from_policy,
    _fraction_fn_from_policy,
    buy_and_hold_wealth,
    classic_fixed_mix_weight_fn,
    conservative_dynamic_allocation,
    conservative_dynamic_allocator,
    equal_weight_allocation,
    equal_weight_allocator,
    fixed_mix_allocation,
    genuine_aligned_prices,
    jointly_learned_weight_fn,
    learned_allocation_weight_fn,
    learned_budget_weight_fn,
    ledger_multi_asset_violations,
    multi_asset_ablation_report,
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
    train_budget_ablation_policy,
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


def test_budget_weight_fn_uses_ratcheting_floor_in_force():
    # Wealth 110 with the drawdown floor ratcheted to 108 (peak
    # 120): the cushion is 2, so the m=4 budget is 4*2/110 = 0.0727
    # of wealth in risky assets. Measuring the cushion against the
    # fixed starting floor of 90 deployed 4*20/110 = 0.727 instead,
    # ten times the budget the floor in force allows, while the
    # classic fixed-mix comparator on the same state deployed
    # 0.0727. The budget weight function must agree with the
    # comparator on total risky exposure.
    V = torch.tensor([110.0])
    vols = torch.full((1, 3), 0.15)
    trail = torch.zeros(1, 3)
    floor_t = torch.tensor([108.0])
    cushion = torch.tensor([2.0 / 110.0])
    w = multi_asset_budget_weight_fn(
        equal_weight_allocator(3), multiplier=4.0, floor=FLOOR,
        cap=1.0)(0, V, 1.0, cushion, vols, trail, floor_t)
    w_classic = classic_fixed_mix_weight_fn(
        multiplier=4.0, cap=1.0)(0, V, 1.0, cushion, vols, trail,
                                 floor_t)
    assert float(w[:, :-1].sum()) == pytest.approx(4.0 * 2.0 / 110.0)
    assert float(w[:, :-1].sum()) == pytest.approx(
        float(w_classic[:, :-1].sum()))
    # The tail-limited branch measures the same cushion.
    w_tail = multi_asset_budget_weight_fn(
        equal_weight_allocator(3), multiplier=4.0, floor=FLOOR,
        cap=1.0, tail_limit=1.0)(0, V, 1.0, cushion, vols, trail,
                                 floor_t)
    assert float(w_tail[:, :-1].sum()) == pytest.approx(
        4.0 * 2.0 / 110.0)
    # Fixed mode is unchanged: floor_t equal to the fixed floor
    # reproduces the fixed-floor budget exactly.
    w_fixed = multi_asset_budget_weight_fn(
        equal_weight_allocator(3), multiplier=4.0, floor=FLOOR,
        cap=1.0)(0, V, 1.0, cushion, vols, trail,
                 torch.tensor([FLOOR]))
    assert float(w_fixed[:, :-1].sum()) == pytest.approx(
        float(multi_asset_budget(V, floor=FLOOR, multiplier=4.0,
                                 cap=1.0)))


def test_budget_rollout_respects_drawdown_floor_after_rally():
    # End to end: prices rally 30% then fall 20% in one step. Under
    # the ratcheting floor the budget de-risks as wealth approaches
    # the ratcheted floor, so the fall stays above it; the
    # fixed-floor budget held roughly double the risky exposure at
    # the peak and finished below the ratcheted floor.
    steps = 12
    P = np.full((1, steps + 1, 3), 100.0)
    P[0, 1:11, :] = np.linspace(103.0, 130.0, 10)[:, None]
    P[0, 11, :] = 130.0 * 0.80
    P[0, 12, :] = 130.0 * 0.80
    fn = multi_asset_budget_weight_fn(
        equal_weight_allocator(3), multiplier=4.0, floor=FLOOR,
        cap=1.0)
    V_T, W, F = rollout_multi(
        torch.as_tensor(P, dtype=torch.float32), fn,
        floor_mode="drawdown", return_path=True)
    assert float(W[0, -1]) >= float(F[0, -1]) - 1e-4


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


# --- part 2: learned allocation / budget / joint ablations -----------------------
#
# The same 50 property-based accounting cases as part 1, now run
# through the three learned ablations (allocation-only, budget-only,
# jointly learned) with seeded untrained policies: in every case cash
# plus marked holdings reconciles to wealth within 1e-9, gross
# exposure obeys the selected cap, provenance is genuine or
# explicitly simulated, the matched traditional comparator runs on
# the same prices with the same tolerance, and the independent
# oracle agrees with the rollout on the first path. The learned
# policies never bypass the budget contract, so the same identities
# must hold for them.


def _trailing_means(path_prices, window=21):
    """Causal trailing mean log return per step, shape (steps, n_assets).

    Same convention as the rollout's trail feature: the feature at
    step ``i`` uses only returns before ``i``; the first step is 0.
    """
    lr = np.log(path_prices[1:] / path_prices[:-1])
    steps, na = lr.shape
    out = np.zeros((steps, na))
    for i in range(steps):
        j = max(0, i - window)
        w = lr[j:i]
        if w.shape[0] > 0:
            out[i] = w.mean(axis=0)
    return out


def _learned_weight_fns_for_case(case):
    """Seeded untrained learned weight functions for one case."""
    n_assets = case["n_assets"]
    seed = case["seed"]
    alloc_policy = seeded_policy(AllocationPolicy, n_assets, seed=seed)
    budget_policy = seeded_policy(BudgetFractionPolicy, n_assets, seed=seed)
    joint_policy = seeded_policy(JointBudgetAllocationPolicy, n_assets,
                                 seed=seed)
    return {
        "allocation_only": (
            alloc_policy,
            learned_allocation_weight_fn(
                alloc_policy, multiplier=case["multiplier"],
                floor=FLOOR, cap=case["cap"])),
        "budget_only": (
            budget_policy,
            learned_budget_weight_fn(
                budget_policy, equal_weight_allocator(n_assets),
                multiplier=case["multiplier"], floor=FLOOR,
                cap=case["cap"])),
        "jointly_learned": (
            joint_policy,
            jointly_learned_weight_fn(
                joint_policy, multiplier=case["multiplier"],
                floor=FLOOR, cap=case["cap"])),
    }


def _oracle_mirrors_for_case(case, P_path, policy, kind):
    """Oracle shares/fraction callables mirroring a learned rollout.

    The oracle recomputes the rollout's own features from the path
    (trailing vols and trailing mean returns, window 21) and calls
    the same adapter functions the rollout used, so the mirror is
    the same computation, not a second implementation.
    """
    from dhl.experiments.cppi_learned import DT

    steps, n_assets = P_path.shape[0] - 1, P_path.shape[1]
    vols = _trailing_vols(P_path)
    trail = _trailing_means(P_path)
    total = steps * DT

    def _tensors(i):
        v = torch.as_tensor(vols[i], dtype=torch.float64).unsqueeze(0)
        t = torch.as_tensor(trail[i], dtype=torch.float64).unsqueeze(0)
        return v, t

    def shares(i, wealth):
        v, t = _tensors(i)
        alloc_fn = _allocation_fn_from_policy(policy)
        with torch.no_grad():
            return alloc_fn(
                i, torch.tensor([wealth], dtype=torch.float64),
                v, t, torch.tensor([FLOOR], dtype=torch.float64)
            )[0].numpy()

    def fraction(i, wealth):
        tau = (total - i * DT) / total
        cushion = max(min((wealth - FLOOR) / wealth, 1.0), -1.0)
        v, t = _tensors(i)
        frac_fn = _fraction_fn_from_policy(policy)
        with torch.no_grad():
            return float(frac_fn(
                i, torch.tensor([wealth], dtype=torch.float64), tau,
                torch.tensor([cushion], dtype=torch.float64), v, t,
                torch.tensor([FLOOR], dtype=torch.float64))[0])

    if kind == "allocation_only":
        return shares, 1.0
    if kind == "budget_only":
        return (lambda i, wealth: equal_weight_allocation(n_assets),
                fraction)
    return shares, fraction


@pytest.mark.parametrize("case", _property_cases(),
                         ids=[f"case-{c['k']}" for c in _property_cases()])
def test_stage3_neural_cppi_7_part_2_accounting(case):
    aligned = _aligned()
    P, provenance, _alloc, mix = _build_case(case, aligned)
    P_np = P.numpy()
    n_assets = case["n_assets"]

    # Provenance: every price series is genuine or explicitly simulated.
    assert provenance["source"] in ("genuine", "simulated")
    if case["source"] == "genuine":
        assert provenance["source"] == "genuine"
        assert provenance["start"] == aligned[0][0]
        assert provenance["end"] == aligned[0][-1]
    else:
        assert provenance["source"] == "simulated"
        assert "simulate_gbm" in provenance["origin"]

    for kind, (policy, wfn) in _learned_weight_fns_for_case(case).items():
        gross_seen = []

        def recording(i, V, tau_frac, cushion, vols_i, trail_i, floor_t,
                      _fn=wfn, _seen=gross_seen):
            w = _fn(i, V, tau_frac, cushion, vols_i, trail_i, floor_t)
            _seen.append(float(w[:, :-1].sum(dim=1).max()))
            return w

        with torch.no_grad():
            V_T, path, _, ledger = rollout_multi(
                P, recording, floor=FLOOR, cost_rate=COST_RATE,
                return_path=True, return_ledger=True)

        # Gross exposure obeys the selected cap, every step, every path.
        assert max(gross_seen) <= case["cap"] + TOL
        assert min(gross_seen) >= 0.0

        # Cash plus marked holdings reconciles to wealth within 1e-9.
        assert ledger_multi_asset_violations(
            ledger, P_np, V_T.numpy(), tol=TOL) == 0

        # Independent oracle agrees with the rollout on the first path.
        shares_fn, fraction = _oracle_mirrors_for_case(
            case, P_np[0], policy, kind)
        oracle = oracle_multi_asset_rollout(
            P_np[0], shares_fn, multiplier=case["multiplier"],
            floor=FLOOR, cap=case["cap"], cost_rate=COST_RATE,
            fraction=fraction)
        assert abs(oracle["terminal_wealth"] - float(V_T[0])) <= 1e-6

    # Matched traditional comparator on the same prices, dates,
    # floor and costs, accounting reconciling to the same tolerance.
    with torch.no_grad():
        Vc, _, _, ledger_c = rollout_multi(
            P, classic_fixed_mix_weight_fn(
                mix, multiplier=case["multiplier"], cap=case["cap"]),
            floor=FLOOR, cost_rate=COST_RATE,
            return_path=True, return_ledger=True)
    assert bool(np.isfinite(Vc.numpy()).all())
    assert ledger_multi_asset_violations(
        ledger_c, P_np, Vc.numpy(), tol=TOL) == 0


# --- learned policy outputs ------------------------------------------------------


def test_stage3_neural_cppi_7_part_2_policy_outputs_are_valid():
    vols = torch.rand(5, 3)
    trail = torch.randn(5, 3) * 0.01
    tau = torch.full((5,), 0.5)
    cushion = torch.full((5,), 0.1)
    alloc = seeded_policy(AllocationPolicy, 3, seed=11)
    p = alloc.allocation(vols, trail)
    assert p.shape == (5, 3)
    assert bool((p >= 0).all())
    assert torch.max(torch.abs(p.sum(dim=1) - 1.0)) <= 1e-6
    budget = seeded_policy(BudgetFractionPolicy, 3, seed=11)
    u = budget.fraction(tau, cushion, vols, trail)
    assert u.shape == (5,)
    assert bool((u >= 0).all()) and bool((u <= 1).all())
    joint = seeded_policy(JointBudgetAllocationPolicy, 3, seed=11)
    pj = joint.allocation(vols, trail)
    uj = joint.fraction(tau, cushion, vols, trail)
    assert pj.shape == (5, 3)
    assert torch.max(torch.abs(pj.sum(dim=1) - 1.0)) <= 1e-6
    assert bool((uj >= 0).all()) and bool((uj <= 1).all())
    # Same seed gives the same initialization regardless of order.
    alloc2 = seeded_policy(AllocationPolicy, 3, seed=11)
    assert torch.equal(
        alloc.net[0].weight, alloc2.net[0].weight)


def test_stage3_neural_cppi_7_part_2_learned_weight_fn_fails_closed():
    import torch.nn as nn

    class RogueAllocation(nn.Module):
        def allocation(self, vols, trail):
            return torch.full((vols.shape[0], 2), 0.6)

    class RogueFraction(nn.Module):
        def fraction(self, tau, cushion, vols, trail):
            return torch.full((vols.shape[0],), 1.5)

    P = torch.full((2, 4, 2), 100.0, dtype=torch.float64)
    P[:, 1:, :] = 101.0
    with pytest.raises(ValueError):
        with torch.no_grad():
            rollout_multi(
                P, learned_allocation_weight_fn(RogueAllocation()),
                floor=FLOOR, cost_rate=COST_RATE)
    with pytest.raises(ValueError):
        with torch.no_grad():
            rollout_multi(
                P, learned_budget_weight_fn(
                    RogueFraction(), equal_weight_allocator(2)),
                floor=FLOOR, cost_rate=COST_RATE)


def test_stage3_neural_cppi_7_part_2_validate_allocation_dtype_tol():
    # Float32 cannot sum to one more precisely than its own
    # rounding, so it is judged at 10 * eps of its dtype.
    assert validate_allocation(
        torch.tensor([[0.4, 0.6]], dtype=torch.float32)) is not None
    with pytest.raises(ValueError):
        validate_allocation(
            torch.tensor([[0.5, 0.50001]], dtype=torch.float32))
    # Float64 keeps the 1e-9 bound.
    with pytest.raises(ValueError):
        validate_allocation(
            torch.tensor([[0.5, 0.5000001]], dtype=torch.float64))
    assert validate_allocation(
        torch.tensor([[0.25, 0.75]], dtype=torch.float64)) is not None


# --- asynchronous regimes ----------------------------------------------------------


def test_stage3_neural_cppi_7_part_2_async_sampler():
    from dhl.markets.real import load_async_ticker_returns

    async_returns = load_async_ticker_returns(TICKERS)
    # Each ticker keeps its own history: SPY back to 2007, TLT/GLD
    # from 2015. No pre-inception price is invented.
    assert async_returns["SPY"]["dates"][0] == "2007-01-04"
    assert async_returns["TLT"]["dates"][0] == "2015-01-05"
    assert async_returns["GLD"]["dates"][0] == "2015-01-05"

    P, provenance = block_bootstrap_paths_async(
        async_returns, TICKERS, 8, 21, seed=11)
    assert P.shape == (8, 22, 3)
    assert bool(np.isfinite(P).all()) and bool((P > 0).all())
    # Every block source date is a real committed date for that asset.
    for t in TICKERS:
        committed = set(async_returns[t]["dates"])
        assert set(provenance[t]["block_source_dates"]) <= committed
        assert provenance[t]["series_start"] == async_returns[t]["dates"][0]
        assert provenance[t]["series_end"] == async_returns[t]["dates"][-1]
    # SPY blocks span the 2015 boundary: the sampler mixes the
    # pre-2015 regimes (including 2008) with later ones, while TLT
    # and GLD never draw before their 2015 inception.
    spy_dates = provenance["SPY"]["block_source_dates"]
    assert spy_dates[0] < "2015-01-02" < spy_dates[-1]
    assert provenance["TLT"]["block_source_dates"][0] >= "2015-01-02"
    assert provenance["GLD"]["block_source_dates"][0] >= "2015-01-02"

    # A regime-restricted draw stays inside its regime.
    _, prov08 = block_bootstrap_paths_async(
        async_returns, TICKERS, 4, 21, seed=5,
        regimes={"SPY": ("2008-01-01", "2008-12-31")})
    assert all(d.startswith("2008")
               for d in prov08["SPY"]["block_source_dates"])
    # A regime before a ticker's history raises instead of
    # inventing prices for it.
    with pytest.raises(ValueError):
        block_bootstrap_paths_async(
            async_returns, TICKERS, 2, 21, seed=5,
            regimes={"TLT": ("2008-01-01", "2008-12-31")})


# --- training and ablation report ----------------------------------------------------


def _tiny_async_sampler(async_returns, horizon=10):
    def sampler(n, s):
        P, _ = block_bootstrap_paths_async(
            async_returns, TICKERS, n, horizon, seed=s)
        return P
    return sampler


def test_stage3_neural_cppi_7_part_2_training_smoke():
    from dhl.markets.real import load_async_ticker_returns

    async_returns = load_async_ticker_returns(TICKERS)
    sampler = _tiny_async_sampler(async_returns, horizon=10)
    policy = seeded_policy(JointBudgetAllocationPolicy, 3, seed=11)
    init_hash = policy_init_hash(policy)
    history = train_budget_ablation_policy(
        policy, jointly_learned_weight_fn(policy), sampler, 10,
        n_epochs=3, batch_size=8, seed=11, log_every=0)
    assert len(history) == 3
    assert all(np.isfinite(h) for h in history)
    # Training moved the weights.
    assert policy_init_hash(policy) != init_hash
    # The trained policy still runs through the contract cleanly.
    P_np, _ = block_bootstrap_paths_async(
        async_returns, TICKERS, 2, 10, seed=99)
    P = torch.as_tensor(P_np, dtype=torch.float64)
    with torch.no_grad():
        V_T, _, _, ledger = rollout_multi(
            P, jointly_learned_weight_fn(policy), floor=FLOOR,
            cost_rate=COST_RATE, return_path=True, return_ledger=True)
    assert bool(np.isfinite(V_T.numpy()).all())
    assert ledger_multi_asset_violations(
        ledger, P_np, V_T.numpy(), tol=TOL) == 0


def test_stage3_neural_cppi_7_part_2_ablation_report_smoke():
    from dhl.markets.real import load_async_ticker_returns

    aligned = _aligned()
    async_returns = load_async_ticker_returns(TICKERS)
    sampler = _tiny_async_sampler(async_returns, horizon=10)
    scenarios = []
    P_np = block_bootstrap_paths_multi(
        aligned[1], TICKERS, 2, 10, 21, S0=V0, seed=7201)
    provenance = price_provenance(
        TICKERS, aligned[0], "genuine",
        "block bootstrap of committed daily bars (AdjClose)")
    scenarios.append((7201, P_np, provenance))
    sigmas = (0.15, 0.25, 0.35)
    _, _, provenance_sim = simulated_prices(TICKERS, 11, sigmas, seed=7202)
    P_sim = np.empty((2, 11, 3))
    for j, sigma in enumerate(sigmas):
        P_sim[:, :, j] = simulate_gbm(2, 10, 10 / 252.0, V0, 0.02,
                                      sigma, seed=7202 + j)
    scenarios.append((7202, P_sim, provenance_sim))

    report = multi_asset_ablation_report(
        sampler, scenarios, n_epochs=2, batch_size=4, seed=11)
    assert report["n_scenarios"] == 2
    assert report["self_financing_violations"] == 0
    assert report["oracle"]["max_terminal_diff"] <= 1e-6
    names = [row["controller"] for row in report["controllers"]]
    assert names == ["equal_weight", "vol_parity",
                     "conservative_dynamic", "risk_parity",
                     "allocation_only", "budget_only", "jointly_learned",
                     "classic_m4_mix", "buy_and_hold"]
    for row in report["controllers"]:
        assert row["n_paths"] == 4
        assert row["gross_exposure_max"] <= MULTI_CAP + TOL
        assert np.isfinite(row["mean_terminal_wealth"])
        assert row["mean_fees"] >= 0.0
    for name, info in report["training"].items():
        assert info["init_hash"] != info["trained_hash"]
        assert info["n_epochs"] == 2
        assert np.isfinite(info["last_objective"])
    rq = report["research_question"]
    assert rq["best_deterministic"] in (
        "equal_weight", "vol_parity", "conservative_dynamic",
        "risk_parity", "classic_m4_mix")
    assert np.isfinite(rq["joint_minus_best_deterministic"])
