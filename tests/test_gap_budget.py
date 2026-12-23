"""Stage 3 neural-cppi R3: dynamic risk multiplier, jump-aware cushion.

Fixture-first tests for ``dhl.risk.downside_quantiles`` and
``dhl.benchmarks.dynamic_cppi``. All fixtures are hand-built price
shapes or committed in-repo SPY data; no future label is used
anywhere. The causality test proves perturbing returns after a step
cannot change ``q_t`` or any decision at or before that step.

Honesty labels. The real-episode comparison runs on previously-viewed
in-repo SPY windows (COVID Feb-Apr 2020, the 2022 drawdown), used as a
regression and comparison only: no in-repo episode family is
genuinely unseen, so no freshness is claimed. The learned arm trains
a small policy on pre-2020 block-bootstrap paths inside the test;
the verdict it produces is the verdict of that small training run,
and the report states the training budget alongside it. The headline
acceptance ("the neural method outperforms the strongest rule on
eligible real episodes") is evaluated in the run record with a fuller
training budget, not asserted by these tests: the tests prove the
pipeline, the determinism, and the comparison arithmetic, and print
the verdict they observe.
"""

import numpy as np
import pytest
import torch

from dhl.benchmarks import dynamic_cppi as dyn
from dhl.benchmarks import cppi_rules as rules
from dhl.benchmarks.dynamic_cppi import (
    compare_dynamic_multiplier, delayed_weight_fn, dynamic_multiplier,
    dynamic_quantile_weight_fn, ew_semivol_weight_fn, gap_prices,
    multiplier_series, run_r3, run_sensitivity, select_dynamic_params,
    tail_scaled_weight_fn,
)
from dhl.eval.chrono import window_paths_in_range
from dhl.experiments.cppi_learned import (
    BLOCK_LEN, CAP, COST_RATE, CPPIPolicy, FLOOR, V0,
    block_bootstrap_paths, evaluate, rollout, seeded_policy,
    train_cppi_policy,
)
from dhl.markets.real import load_spy_daily, log_returns
from dhl.risk.downside_quantiles import (
    causal_loss_quantile, coverage_failures, downside_semideviation,
    jump_failures, one_step_losses,
)
from dhl.risk.forecast import rolling_quantile_forecast


# --- fixtures ---------------------------------------------------------------

def _log_returns_from_losses(losses):
    """Log returns whose one-step losses are exactly ``losses``."""
    return -np.asarray(losses, dtype=float)


def _prices_from_log_returns(r, s0=100.0):
    r = np.asarray(r, dtype=float)
    return float(s0) * np.exp(np.concatenate([[0.0], np.cumsum(r)]))


def _double_gap_prices(gap1=-0.20, gap2=-0.15, gap_step=30, n_steps=60,
                       start=100.0):
    """Flat prices with two overnight gaps at consecutive steps."""
    prices = np.full(int(n_steps) + 1, float(start))
    prices[int(gap_step) + 1] = float(start) * (1.0 + float(gap1))
    prices[int(gap_step) + 2:] = (float(start) * (1.0 + float(gap1))
                                  * (1.0 + float(gap2)))
    return prices


def _spy_returns_pre2020():
    data = load_spy_daily()
    dates = list(data["dates"])
    rets = log_returns(data["adjclose"])
    mask = np.array(dates[1:]) < "2020-01-01"
    return rets[mask]


def _real_episode_paths():
    data = load_spy_daily()
    dates = list(data["dates"])
    prices = np.asarray(data["adjclose"])
    covid, _ = window_paths_in_range(dates, prices, "2020-02-19",
                                     "2020-05-01", 30, stride=3, s0=V0)
    drawdown, _ = window_paths_in_range(dates, prices, "2022-01-03",
                                        "2022-10-14", 30, stride=5, s0=V0)
    return np.concatenate([covid, drawdown], axis=0)


# --- multiplier formula -----------------------------------------------------

def test_r3_multiplier_formula_and_validation():
    # m = min(m_max, c / (q + eps)); calm -> m_max, violent -> low m.
    # q = 0.02 gives c / q = 25, which the m_max = 4 cap clips to 4.
    assert dynamic_multiplier(0.02, c=0.5, m_max=4.0) == 4.0
    assert dynamic_multiplier(0.2, c=0.5, m_max=4.0) == pytest.approx(
        0.5 / (0.2 + 1e-6))
    assert dynamic_multiplier(0.0, c=0.5, m_max=4.0) == 4.0
    assert dynamic_multiplier(0.5, c=0.5, m_max=4.0) == pytest.approx(
        0.5 / (0.5 + 1e-6))
    # (The cost-buffer tightening lives one level up, in
    # multiplier_series / dynamic_quantile_weight_fn, and is covered
    # by test_r3_cost_buffer_tightens_multiplier.)
    with pytest.raises(ValueError):
        dynamic_multiplier(-0.01)
    with pytest.raises(ValueError):
        dynamic_multiplier(0.02, c=0.0)
    with pytest.raises(ValueError):
        dynamic_multiplier(0.02, m_max=0.0)


def test_r3_multiplier_tensor_elementwise():
    q = torch.tensor([0.0, 0.2, 0.5], dtype=torch.float64)
    m = dynamic_multiplier(q, c=0.5, m_max=4.0)
    assert m.shape == q.shape
    assert float(m[0]) == 4.0
    assert float(m[1]) == pytest.approx(0.5 / (0.2 + 1e-6))
    assert float(m[2]) == pytest.approx(0.5 / (0.5 + 1e-6))
    with pytest.raises(ValueError):
        dynamic_multiplier(torch.tensor([-0.01, 0.02]))


# --- causal quantile ----------------------------------------------------------

def test_r3_quantile_uses_only_past_returns():
    losses = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.01, 0.02, 0.03,
                       0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10])
    r = _log_returns_from_losses(losses)
    q = causal_loss_quantile(r, window=10, alpha=0.95, min_loss=0.0,
                             safety=1.0)
    assert q.shape == losses.shape
    assert q[0] == 0.0  # no history yet: the floor, not zero data
    for i in range(1, 10):
        assert q[i] == pytest.approx(
            np.quantile(losses[:i], 0.95, method="linear"))
    for i in range(10, len(losses)):
        assert q[i] == pytest.approx(
            np.quantile(losses[i - 10:i], 0.95, method="linear"))
    # Safety and floor scale the bound, they do not move the window.
    q2 = causal_loss_quantile(r, window=10, alpha=0.95, min_loss=0.005,
                              safety=2.0)
    assert q2[0] == 0.005
    assert q2[5] == pytest.approx(
        max(0.005, 2.0 * np.quantile(losses[:5], 0.95, method="linear")))


def test_r3_quantile_causality():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0, 0.01, size=120)
    r[50] = -0.10
    q = causal_loss_quantile(r, window=20, alpha=0.95)
    r_perturbed = r.copy()
    r_perturbed[80:] = -0.30  # a crash that only ever happens later
    q_perturbed = causal_loss_quantile(r_perturbed, window=20, alpha=0.95)
    # Nothing after step 79 can move any bound at or before step 79.
    assert np.array_equal(q[:80], q_perturbed[:80])
    assert not np.array_equal(q[80:], q_perturbed[80:])

    S = torch.as_tensor(_prices_from_log_returns(r)[None, :],
                        dtype=torch.float64)
    S_perturbed = torch.as_tensor(
        _prices_from_log_returns(r_perturbed)[None, :],
        dtype=torch.float64)
    m = multiplier_series(S)
    m_perturbed = multiplier_series(S_perturbed)
    assert torch.equal(m[:, :80], m_perturbed[:, :80])
    assert not torch.equal(m[:, 80:], m_perturbed[:, 80:])


def test_r3_quantile_matches_r8_rolling_forecast():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0, 0.015, size=100)
    losses = one_step_losses(r)
    q = causal_loss_quantile(r, window=20, alpha=0.95, min_loss=0.0,
                             safety=1.0)
    rolled = rolling_quantile_forecast(losses, window=20, alpha=0.95)
    # R8's output i is the forecast for period window + i.
    assert np.allclose(q[20:], rolled, atol=1e-12)


def test_r3_quantile_single_jump_barely_moves():
    # One isolated jump in a calm 20-day window barely moves a 95%
    # empirical quantile: 19 calm days and 1 jump put the 95th
    # percentile almost exactly at the floor. The rule therefore does
    # NOT de-risk after a single jump; the floor and the safety
    # multiplier are the guards, and the coverage report measures
    # the misses. Pin this property instead of hiding it.
    r = np.zeros(100)
    r[50] = -0.10
    q = causal_loss_quantile(r, window=20, alpha=0.95, min_loss=0.005,
                             safety=1.0)
    assert q[49] == 0.005
    assert q[51] == pytest.approx(0.005, abs=1e-9)
    assert q[70] == pytest.approx(0.005, abs=1e-9)
    m = dynamic_multiplier(torch.as_tensor(q))
    assert float(m[51]) == 4.0  # still at m_max after one jump


def test_r3_quantile_clustered_losses_raise_bound():
    r = np.array([0.0 if i % 2 == 0 else -0.06 for i in range(100)])
    q = causal_loss_quantile(r, window=20, alpha=0.95, min_loss=0.005,
                             safety=1.0)
    assert q[90] == pytest.approx(0.06)
    m = dynamic_multiplier(torch.as_tensor(q), c=0.5, m_max=4.0)
    # c / q = 8.33 still exceeds m_max = 4, so a 6% tail loss does
    # NOT cut the multiplier yet: the rule only de-risks once the
    # bound passes c / m_max = 0.125. Pin that threshold behaviour.
    assert float(m[90]) == 4.0
    # A 20% tail loss does cut it: m = 0.5 / 0.20 = 2.5.
    r2 = np.array([0.0 if i % 2 == 0 else -0.20 for i in range(100)])
    q2 = causal_loss_quantile(r2, window=20, alpha=0.95, min_loss=0.005,
                              safety=1.0)
    assert q2[90] == pytest.approx(0.20)
    m2 = dynamic_multiplier(torch.as_tensor(q2), c=0.5, m_max=4.0)
    assert float(m2[90]) == pytest.approx(0.5 / (0.20 + 1e-6))


def test_r3_coverage_failures_hand_computed():
    q = np.array([0.005, 0.005, 0.02, 0.02])
    losses = np.array([0.001, 0.010, 0.015, 0.030])
    out = coverage_failures(q, losses)
    assert out["n"] == 4
    assert out["n_fail"] == 2
    assert out["fail_rate"] == pytest.approx(0.5)
    assert out["fail_idx"] == [1, 3]
    with pytest.raises(ValueError):
        coverage_failures(q, losses[:3])


def test_r3_jump_failures_only_jump_periods():
    q = np.array([0.005, 0.005, 0.005, 0.005])
    losses = np.array([0.001, 0.010, 0.040, 0.002])
    out = jump_failures(q, losses, jump_threshold=0.03)
    assert out["n_jumps"] == 1
    assert out["n_jump_fail"] == 1
    assert out["jump_fail_rate"] == pytest.approx(1.0)
    assert out["jump_idx"] == [2]
    # No jumps at all: the rate is None, not 0 (there is no evidence).
    out_none = jump_failures(q, np.array([0.001, 0.002, 0.001, 0.002]),
                             jump_threshold=0.03)
    assert out_none["n_jumps"] == 0
    assert out_none["jump_fail_rate"] is None


def test_r3_downside_semideviation():
    r = np.array([0.01, -0.02, 0.03, -0.04, 0.0, -0.01])
    semi = downside_semideviation(r, window=4)
    assert semi.shape == r.shape
    assert semi[0] == 0.0
    # Expanding: semi[2] from down moves in r[:2] = [0.01, -0.02].
    assert semi[2] == pytest.approx(np.sqrt(np.mean([0.0, 0.02 ** 2])))
    # Rolling: semi[5] from r[1:5] = [-0.02, 0.03, -0.04, 0.0].
    assert semi[5] == pytest.approx(
        np.sqrt(np.mean([0.02 ** 2, 0.0, 0.04 ** 2, 0.0])))
    with pytest.raises(ValueError):
        downside_semideviation(r, window=0)

# --- budget invariant, cap, floor -------------------------------------------

def test_r3_budget_invariant_zero_costs():
    # Volatile history (5 alternating 0 / -20% days) lifts q_t to
    # ~0.22, so the multiplier is ~2.24, and the -10% gap that
    # follows is inside the bound: the gap may consume at most
    # c = 0.50 of the cushion. Checked both at the weight-function
    # level (exact) and through a full zero-fee rollout (end to end).
    # The history is deliberately short: 60 volatile days would grind
    # the cushion itself to ~0 before the gap, making the rollout
    # check vacuous.
    losses = np.array([0.0 if i % 2 == 0 else 0.2231 for i in range(10)])
    gap = np.array([0.1054])  # -10% simple move
    r = _log_returns_from_losses(np.concatenate([losses, gap,
                                                 np.zeros(30)]))
    S_np = _prices_from_log_returns(r)
    S = torch.as_tensor(S_np[None, :], dtype=torch.float64)
    fn = dynamic_quantile_weight_fn(S, c=0.50, m_max=4.0)
    m = fn.multiplier_series
    assert float(m[0, 10]) == pytest.approx(0.5 / (0.2231 + 1e-6),
                                            rel=0.02)
    V = torch.tensor([100.0], dtype=torch.float64)
    w = fn(10, V, 0.5, torch.tensor([0.1]), {})
    assert float(w[0]) == pytest.approx(float(m[0, 10]) * 10.0 / 100.0)
    # The gap loss on the risky leg is w * 0.10 of wealth; the budget
    # is c * cushion / V = 0.50 * 10 / 100 of wealth.
    assert float(w[0]) * 0.10 <= 0.50 * 10.0 / 100.0
    with torch.no_grad():
        V_T, path = rollout(S, fn, cost_rate=0.0, return_path=True)
    v_pre, v_post = float(path[0, 10]), float(path[0, 11])
    consumed = (v_pre - v_post) / max(v_pre - FLOOR, 0.0)
    print(f"\nvolatile-history gap: m10={float(m[0, 10]):.3f} "
          f"consumed={consumed:.3f}")
    assert 0.0 < consumed <= 0.50 + 0.02
    assert float(V_T[0]) >= FLOOR


def test_r3_weight_capped_floored_and_zero_cushion():
    S = torch.as_tensor(gap_prices(gap=-0.05)[None, :],
                        dtype=torch.float64)
    fn = dynamic_quantile_weight_fn(S, c=0.50, m_max=8.0, cap=1.5)
    # Deep cushion at m_max: the cap binds, it never leaks above it.
    w = fn(0, torch.tensor([180.0], dtype=torch.float64), 0.5,
           torch.tensor([0.5]), {})
    assert float(w[0]) == pytest.approx(1.5)
    # Zero cushion (at the floor) and negative cushion (below it):
    # the rule holds nothing risky.
    for v in (90.0, 85.0):
        w = fn(0, torch.tensor([v], dtype=torch.float64), 0.5,
               torch.tensor([0.0]), {})
        assert float(w[0]) == 0.0
    # The multiplier itself never exceeds m_max on any path.
    rng = np.random.default_rng(2)
    S_big = torch.as_tensor(
        block_bootstrap_paths(_spy_returns_pre2020(), 50, 30, BLOCK_LEN,
                              S0=V0, seed=3), dtype=torch.float64)
    m = multiplier_series(S_big, m_max=4.0)
    assert bool((m <= 4.0).all())


def test_r3_cost_buffer_tightens_multiplier():
    r = np.array([0.0 if i % 2 == 0 else -0.06 for i in range(100)])
    S = torch.as_tensor(_prices_from_log_returns(r)[None, :],
                        dtype=torch.float64)
    m_free = dynamic_quantile_weight_fn(S, cost_buffer=0.0).multiplier_series
    m_buf = dynamic_quantile_weight_fn(S, cost_buffer=0.20).multiplier_series
    assert bool((m_buf <= m_free).all())
    assert float(m_buf[0, 90]) < float(m_free[0, 90])


# --- sensitivity fixtures -----------------------------------------------------

def test_r3_gap_size_sensitivity_arithmetic():
    rows = run_sensitivity()
    assert len(rows) == 20  # 4 gaps x (2 fees x 2 delays + 1 classic)
    by_key = {(r["gap"], r["cost_rate"], r["delayed"], r["arm"]): r
              for r in rows}
    # On flat history q is at its floor, so m = 4 and the gap consumes
    # m * |gap| of the cushion: 5% -> 0.20, 10% -> 0.40.
    for gap, expected in ((0.05, 0.20), (0.10, 0.40)):
        row = by_key[(gap, COST_RATE, False, "dynamic")]
        assert row["cushion_consumed"] == pytest.approx(expected, abs=0.02)
        assert not row["breached"]
        classic = by_key[(gap, COST_RATE, False, "classic_m4")]
        assert classic["cushion_consumed"] == pytest.approx(
            expected, abs=0.02)
    # A 20% gap from flat history is larger than the bound the rule
    # was budgeting for (q was at its 0.005 floor): it consumes 0.80
    # of the cushion, breaking the c = 0.50 budget. The rule survives
    # it (V_T stays above the floor) but the budget breach is a
    # number in the table, not a hidden assumption.
    row20 = by_key[(0.20, COST_RATE, False, "dynamic")]
    assert row20["cushion_consumed"] == pytest.approx(0.80, abs=0.02)
    assert row20["cushion_consumed"] > 0.50
    assert not row20["breached"]
    row30 = by_key[(0.30, COST_RATE, False, "dynamic")]
    assert row30["cushion_consumed"] == pytest.approx(1.20, abs=0.02)
    assert row30["breached"]


def test_r3_gap_timing_before_vs_after_rebalance():
    S_a = torch.as_tensor(gap_prices(gap=-0.20, gap_step=30)[None, :],
                          dtype=torch.float64)
    S_b = torch.as_tensor(gap_prices(gap=-0.20, gap_step=29)[None, :],
                          dtype=torch.float64)
    m_a = dynamic_quantile_weight_fn(S_a, window=5).multiplier_series
    m_b = dynamic_quantile_weight_fn(S_b, window=5).multiplier_series
    # Gap after the step-30 rebalance: nothing seen yet, m stays max.
    assert float(m_a[0, 30]) == 4.0
    # Gap before the step-30 rebalance: the -20% loss is inside the
    # 5-day window, the 95th percentile is ~0.18, m drops to ~2.80.
    assert float(m_b[0, 30]) == pytest.approx(0.5 / (0.1785 + 1e-6),
                                              rel=0.02)
    assert float(m_b[0, 30]) < 4.0
    # The de-risking lasts exactly while the jump is in the window.
    assert all(float(m_b[0, i]) < 4.0 for i in range(31, 35))
    assert float(m_b[0, 35]) == 4.0


def test_r3_liquidity_shock_fees_ordering():
    rows = run_sensitivity()
    by_key = {(r["gap"], r["cost_rate"], r["delayed"], r["arm"]): r
              for r in rows}
    cheap = by_key[(0.05, COST_RATE, False, "dynamic")]
    dear = by_key[(0.05, 0.01, False, "dynamic")]
    assert dear["fees"] > cheap["fees"]
    assert dear["terminal_wealth"] < cheap["terminal_wealth"]


def test_r3_rebalancing_delay_breaks_the_bound():
    # Two consecutive gaps, -20% then -15%, window 5, zero fees.
    # On time, the first gap lifts q so the second gap is taken at
    # m ~ 2.80 and consumes ~0.42 of the remaining cushion (inside
    # the c = 0.50 budget). Delayed one day, the second gap is taken
    # at the stale pre-gap weight (m = 4 on the pre-gap cushion) and
    # consumes more than the whole remaining cushion: the floor is
    # breached. The delay voids the simultaneity the bound assumes.
    S = torch.as_tensor(_double_gap_prices()[None, :],
                        dtype=torch.float64)
    fn = dynamic_quantile_weight_fn(S, window=5, c=0.50, m_max=4.0)
    delayed = delayed_weight_fn(fn)
    with torch.no_grad():
        V_on, path_on, led_on = rollout(S, fn, cost_rate=0.0,
                                        return_path=True,
                                        return_ledger=True)
        V_del, path_del, led_del = rollout(S, delayed, cost_rate=0.0,
                                           return_path=True,
                                           return_ledger=True)
    m = fn.multiplier_series
    assert float(m[0, 30]) == 4.0
    assert float(m[0, 31]) == pytest.approx(0.5 / (0.1785 + 1e-6),
                                            rel=0.02)
    # The delayed arm's in-force weight at step 31 is the stale
    # pre-gap decision, far above the on-time one.
    w_on_31 = float(led_on["weight"][0, 31])
    w_del_31 = float(led_del["weight"][0, 31])
    assert w_del_31 > 5.0 * w_on_31
    cushion_31 = float(path_on[0, 31]) - FLOOR
    c_on = (float(path_on[0, 31]) - float(path_on[0, 32])) / cushion_31
    c_del = (float(path_del[0, 31]) - float(path_del[0, 32])) / cushion_31
    print(f"\ndouble gap: on-time consumed={c_on:.3f} "
          f"delayed consumed={c_del:.3f}")
    assert 0.35 < c_on < 0.50
    assert c_del > 1.0
    assert float(V_on[0]) >= FLOOR
    assert float(V_del[0]) < FLOOR


# --- comparators ---------------------------------------------------------------

def test_r3_ew_semivol_multiplier_ordering():
    S_flat = torch.as_tensor(gap_prices(gap=-0.05)[None, :],
                             dtype=torch.float64)
    m_flat = ew_semivol_weight_fn(S_flat).multiplier_series
    # No downside measured before the gap: m_max. Once the -5% gap
    # enters the trailing window the multiplier de-risks below the
    # base instead of staying pinned at the cap.
    assert bool((m_flat[0, :31] == 8.0).all())
    assert float(m_flat[0, 31]) < 4.0
    r = np.array([0.10 if i % 2 == 0 else -0.10 for i in range(100)])
    S_vol = torch.as_tensor(_prices_from_log_returns(r)[None, :],
                            dtype=torch.float64)
    m_vol = ew_semivol_weight_fn(S_vol).multiplier_series
    assert float(m_vol[0, 90]) == pytest.approx(1.0)  # clipped at m_min
    assert float(m_vol[0, 90]) < 4.0
    # Causality: later returns cannot move earlier multipliers.
    r2 = r.copy()
    r2[80:] = 0.30
    S_vol2 = torch.as_tensor(_prices_from_log_returns(r2)[None, :],
                             dtype=torch.float64)
    m_vol2 = ew_semivol_weight_fn(S_vol2).multiplier_series
    assert torch.equal(m_vol[:, :80], m_vol2[:, :80])


def test_r3_ew_semivol_uses_annualized_vol_scale():
    # Alternating +-1% daily log returns: daily RMS vol is 0.01, so
    # annualized vol is 0.01 * sqrt(252) = 0.1587, just above the
    # 0.15 reference, and downside semideviation is
    # sqrt(0.5 * 0.01**2) = 0.00707 against a 0.01 reference. The
    # multiplier must therefore sit near
    # 4 * (0.15 / 0.1587) * (0.01 / 0.00707) = 5.35, inside the
    # clip range. Comparing the daily RMS against the annualized
    # reference instead inflated the vol ratio about sixteenfold
    # and pinned the multiplier at the 8.0 cap, which is how this
    # comparator behaved on 97.4% of committed SPY history.
    r = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(100)])
    S = torch.as_tensor(_prices_from_log_returns(r)[None, :],
                        dtype=torch.float64)
    m = ew_semivol_weight_fn(S).multiplier_series
    expected = 4.0 * (0.15 / (0.01 * np.sqrt(252.0))) \
        * (0.01 / np.sqrt(0.5 * 0.01 ** 2))
    assert float(m[0, 90]) == pytest.approx(expected, rel=0.02)
    assert float(m[0, 90]) < 8.0
    # A violent tape (alternating +-3%) must de-risk below the base
    # multiplier, not stay pinned at the cap.
    r_hot = np.array([0.03 if i % 2 == 0 else -0.03
                      for i in range(100)])
    S_hot = torch.as_tensor(_prices_from_log_returns(r_hot)[None, :],
                            dtype=torch.float64)
    m_hot = ew_semivol_weight_fn(S_hot).multiplier_series
    assert float(m_hot[0, 90]) < 4.0


def test_r3_tail_scaled_multiplier_ordering():
    S_flat = torch.as_tensor(gap_prices(gap=-0.05)[None, :],
                             dtype=torch.float64)
    m_flat = tail_scaled_weight_fn(S_flat).multiplier_series
    assert float(m_flat[0, 0]) == 8.0  # q at floor -> clipped at m_max
    r = np.array([0.0 if i % 2 == 0 else -0.06 for i in range(100)])
    S_vol = torch.as_tensor(_prices_from_log_returns(r)[None, :],
                            dtype=torch.float64)
    m_vol = tail_scaled_weight_fn(S_vol).multiplier_series
    assert float(m_vol[0, 90]) == pytest.approx(
        4.0 * 0.02 / (0.06 + COST_RATE + 1e-8), rel=0.02)
    assert float(m_vol[0, 90]) < float(m_flat[0, 0])


# --- selection and ladder --------------------------------------------------------

def test_r3_select_dynamic_params_tuning_only():
    rets = _spy_returns_pre2020()
    tuning = block_bootstrap_paths(rets, 60, 30, BLOCK_LEN, S0=V0, seed=11)
    candidates = [{"c": 0.30, "m_max": 3.0}, {"c": 0.50, "m_max": 4.0},
                  {"c": 0.70, "m_max": 6.0}]
    chosen, provenance = select_dynamic_params(candidates, tuning)
    assert chosen in candidates
    assert provenance["n_tuning_paths"] == 60
    assert provenance["criterion"] == \
        "min terminal breaches, then max mean wealth"
    # Deterministic on the same tuning set; a different tuning set
    # may choose differently, which is the point of tuning-only
    # selection: the choice never sees the evaluation paths.
    chosen2, _ = select_dynamic_params(candidates, tuning)
    assert chosen2 == chosen


def test_r3_compare_ladder_complete_no_policy():
    rets = _spy_returns_pre2020()
    tuning = block_bootstrap_paths(rets, 60, 30, BLOCK_LEN, S0=V0, seed=11)
    eval_S = block_bootstrap_paths(rets, 40, 30, BLOCK_LEN, S0=V0, seed=12)
    chosen, _ = select_dynamic_params(
        [{"c": 0.30, "m_max": 3.0}, {"c": 0.50, "m_max": 4.0}], tuning)
    table = compare_dynamic_multiplier(eval_S, chosen)
    expected = {"dynamic", "classic_m2", "classic_m3", "classic_m4",
                "classic_m4_brake", "dynamic_vol", "ew_semivol",
                "tail_scaled"}
    assert set(table["arms"]) == expected
    for name, metrics in table["arms"].items():
        assert np.isfinite(metrics["mean_wealth"]), name
        assert 0 <= metrics["breach_count_terminal"] <= 40, name
    assert table["verdict"]["learned_present"] is False
    assert table["verdict"]["best_rule"] in expected
    assert table["verdict"]["outperforms"] is None
    # Deterministic: the same inputs give the same table.
    table2 = compare_dynamic_multiplier(eval_S, chosen)
    for name in expected:
        assert table["arms"][name]["mean_wealth"] == pytest.approx(
            table2["arms"][name]["mean_wealth"])


def test_r3_warm_history_changes_step0_bound():
    S = torch.as_tensor(gap_prices(gap=-0.05)[None, :],
                        dtype=torch.float64)
    m_cold = dynamic_quantile_weight_fn(S, m_max=8.0).multiplier_series
    assert float(m_cold[0, 0]) == 8.0  # no history: q at floor
    # 60 days of volatile pre-window history (alternating 100 / 90):
    # the step-0 bound is already ~0.105, so the step-0 multiplier
    # is 0.5 / 0.105 = 4.74, well below the cold 8.0.
    hist = np.array([100.0 * (0.90 if i % 2 else 1.0)
                     for i in range(60)])
    m_warm = dynamic_quantile_weight_fn(
        S, m_max=8.0, history=hist).multiplier_series
    assert float(m_warm[0, 0]) == pytest.approx(0.5 / (0.1054 + 1e-6),
                                                rel=0.02)
    assert float(m_warm[0, 0]) < float(m_cold[0, 0])


# --- real episodes ---------------------------------------------------------------

def test_r3_real_episode_comparison():
    rets = _spy_returns_pre2020()
    tuning = block_bootstrap_paths(rets, 200, 30, BLOCK_LEN, S0=V0,
                                   seed=21)
    eval_S = _real_episode_paths()
    assert eval_S.shape[1] == 31
    policy = seeded_policy(CPPIPolicy, seed=0)
    sampler = lambda n, s: block_bootstrap_paths(  # noqa: E731
        rets, n, 30, BLOCK_LEN, S0=V0, seed=s)
    train_cppi_policy(policy, sampler, 30, n_epochs=2, batch_size=128,
                      seed=0, log_every=1000)
    result = run_r3(tuning, eval_S, policy=policy,
                    candidates=[{"c": 0.30, "m_max": 3.0},
                                {"c": 0.50, "m_max": 4.0},
                                {"c": 0.70, "m_max": 6.0}])
    arms = result["comparison"]["arms"]
    assert "learned_constrained" in arms
    assert result["comparison"]["verdict"]["learned_present"] is True
    assert result["selected_params"] in (
        {"c": 0.30, "m_max": 3.0}, {"c": 0.50, "m_max": 4.0},
        {"c": 0.70, "m_max": 6.0})
    assert result["selection"]["n_tuning_paths"] == 200
    assert result["comparison"]["arms"]["dynamic"]["n_paths"] == \
        int(eval_S.shape[0])
    verdict = result["comparison"]["verdict"]
    print(f"\nreal episodes ({eval_S.shape[0]} paths, COVID + 2022): "
          f"best rule {verdict['best_rule']} "
          f"({verdict['best_rule_mean_wealth']:.2f}, "
          f"{verdict['best_rule_breaches']} breaches); learned "
          f"({verdict['learned_mean_wealth']:.2f}, "
          f"{verdict['learned_breaches']} breaches); "
          f"outperforms={verdict['outperforms']}")
    # Determinism on the same inputs (policy trained once, reused).
    result2 = run_r3(tuning, eval_S, policy=policy,
                     candidates=[{"c": 0.30, "m_max": 3.0},
                                 {"c": 0.50, "m_max": 4.0},
                                 {"c": 0.70, "m_max": 6.0}])
    for name in arms:
        assert result["comparison"]["arms"][name]["mean_wealth"] == \
            pytest.approx(
                result2["comparison"]["arms"][name]["mean_wealth"])
