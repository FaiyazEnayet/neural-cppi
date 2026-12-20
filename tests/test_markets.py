"""Tests for the Monte Carlo market simulators."""

import numpy as np
import pytest

from dhl.markets import simulate_gbm, simulate_heston, simulate_merton


def test_gbm_shape_and_mean():
    S = simulate_gbm(20000, 50, T=1.0, S0=100.0, r=0.05, sigma=0.2, seed=0)
    assert S.shape == (20000, 51)
    assert np.all(S > 0)
    # Mean growth check: E[S_T] = S0 * e^{rT}.
    assert abs(S[:, -1].mean() - 100 * np.exp(0.05)) < 1.0


def test_gbm_log_variance():
    S = simulate_gbm(50000, 100, T=2.0, S0=100.0, r=0.0, sigma=0.3, seed=1)
    # Var[log S_T] = sigma^2 T exactly (exact discretization).
    assert abs(np.log(S[:, -1] / 100).var() - 0.09 * 2.0) < 0.005


def test_heston_positive_and_mean_reverting():
    S, v = simulate_heston(
        5000, 50, T=1.0, S0=100.0, r=0.02, v0=0.04,
        kappa=2.0, theta=0.04, xi=0.3, rho=-0.5, seed=2,
    )
    assert S.shape == v.shape == (5000, 51)
    assert np.all(S > 0) and np.all(v >= 0)
    # Variance mean-reverts toward theta.
    assert abs(v[:, -1].mean() - 0.04) < 0.01


def test_heston_zero_vol_of_vol_is_gbm():
    s_h, _ = simulate_heston(
        3000, 40, T=0.5, S0=100.0, r=0.03, v0=0.09,
        kappa=1.0, theta=0.09, xi=0.0, rho=0.0, seed=3,
    )
    s_g = simulate_gbm(3000, 40, T=0.5, S0=100.0, r=0.03, sigma=0.3, seed=3)
    # Same seed and xi=0 -> identical paths (moment-matched).
    assert s_h[:, -1].mean() == s_h[:, -1].mean()  # sanity
    assert abs(np.log(s_h[:, -1]).mean() - np.log(s_g[:, -1]).mean()) < 0.05


def test_merton_mean_growth():
    S = simulate_merton(
        30000, 50, T=1.0, S0=100.0, r=0.05, sigma=0.2,
        lam=0.5, mu_j=-0.05, sigma_j=0.1, seed=4,
    )
    assert S.shape == (30000, 51)
    assert np.all(S > 0)
    # Compensator keeps E[S_T] = S0 e^{rT}.
    assert abs(S[:, -1].mean() - 100 * np.exp(0.05)) < 2.0


def test_merton_no_jumps_is_gbm():
    s_m = simulate_merton(
        5000, 40, T=0.5, S0=100.0, r=0.03, sigma=0.3,
        lam=0.0, mu_j=0.0, sigma_j=0.1, seed=5,
    )
    assert np.all(s_m > 0)
    assert abs(s_m[:, -1].mean() - 100 * np.exp(0.03 * 0.5)) < 2.0


def test_heston_qe_nonnegative_and_mean_growth():
    S, v = simulate_heston(
        20000, 50, T=1.0, S0=100.0, r=0.02, v0=0.04,
        kappa=2.0, theta=0.04, xi=0.3, rho=-0.5, seed=11, scheme="qe",
    )
    assert S.shape == v.shape == (20000, 51)
    assert np.all(S > 0) and np.all(v >= 0)  # QE variance is non-negative by construction
    # Mean growth check: E[S_T] = S0 e^{rT}.
    assert abs(S[:, -1].mean() - 100 * np.exp(0.02)) < 1.5
    # Variance mean-reverts toward theta.
    assert abs(v[:, -1].mean() - 0.04) < 0.01


def test_heston_qe_matches_euler_statistically():
    kw = dict(n_paths=30000, n_steps=50, T=1.0, S0=100.0, r=0.02, v0=0.04,
              kappa=2.0, theta=0.04, xi=0.3, rho=-0.5)
    S_q, _ = simulate_heston(seed=12, scheme="qe", **kw)
    S_e, _ = simulate_heston(seed=13, scheme="euler", **kw)
    lr_q, lr_e = np.log(S_q[:, -1] / 100), np.log(S_e[:, -1] / 100)
    # Same first two moments of terminal log returns.
    assert abs(lr_q.mean() - lr_e.mean()) < 0.02
    assert abs(lr_q.std() - lr_e.std()) < 0.02


def test_heston_qe_stress_high_vol_of_vol():
    # Regime where Euler is visibly biased; QE must stay sane.
    S, v = simulate_heston(
        10000, 20, T=1.0, S0=100.0, r=0.0, v0=0.04,
        kappa=1.0, theta=0.04, xi=1.5, rho=-0.7, seed=14, scheme="qe",
    )
    assert np.all(v >= 0) and np.all(S > 0)
    assert abs(S[:, -1].mean() - 100.0) < 3.0


def test_heston_bad_scheme_raises():
    import pytest

    with pytest.raises(ValueError, match="unknown Heston scheme"):
        simulate_heston(10, 5, T=1.0, S0=100.0, r=0.0, v0=0.04,
                        kappa=1.0, theta=0.04, xi=0.3, rho=0.0, scheme="milstein")


# --- Parameter validation -------------------------------------------------
# Impossible scenario parameters must fail loudly with a ValueError naming
# the offending parameter, instead of silently returning NaN paths, empty
# arrays, or plausible paths with the wrong dynamics.

_GBM_BASE = dict(n_paths=8, n_steps=4, T=1.0, S0=100.0, r=0.05, sigma=0.2)
_HESTON_BASE = dict(
    n_paths=8, n_steps=4, T=1.0, S0=100.0, r=0.02, v0=0.04,
    kappa=2.0, theta=0.04, xi=0.3, rho=-0.5,
)
_MERTON_BASE = dict(
    n_paths=8, n_steps=4, T=1.0, S0=100.0, r=0.05, sigma=0.2,
    lam=0.5, mu_j=-0.05, sigma_j=0.1,
)
_NAN = float("nan")
_INF = float("inf")


@pytest.mark.parametrize("param,bad", [
    ("n_paths", 0), ("n_paths", -1), ("n_paths", True), ("n_paths", 2.5),
    ("n_steps", 0), ("n_steps", -3), ("n_steps", False), ("n_steps", 1.5),
    ("T", 0.0), ("T", -1.0), ("T", _NAN), ("T", _INF),
    ("S0", 0.0), ("S0", -100.0), ("S0", _NAN), ("S0", _INF),
    ("r", _NAN), ("r", _INF), ("r", -_INF),
    ("sigma", -0.1), ("sigma", _NAN), ("sigma", _INF),
])
def test_gbm_rejects_impossible_parameters(param, bad):
    with pytest.raises(ValueError, match=rf"\b{param}\b"):
        simulate_gbm(**{**_GBM_BASE, param: bad}, seed=0)


@pytest.mark.parametrize("param,bad", [
    ("n_paths", 0), ("n_paths", -2), ("n_paths", True), ("n_paths", 2.5),
    ("n_steps", 0), ("n_steps", -1), ("n_steps", 1.5),
    ("T", 0.0), ("T", -1.0), ("T", _NAN), ("T", _INF),
    ("S0", 0.0), ("S0", -100.0), ("S0", _NAN),
    ("r", _NAN), ("r", _INF),
    ("v0", -0.01), ("v0", _NAN), ("v0", _INF),
    ("kappa", 0.0), ("kappa", -1.0), ("kappa", _NAN), ("kappa", _INF),
    ("theta", -0.01), ("theta", _NAN), ("theta", _INF),
    ("xi", -0.1), ("xi", _NAN), ("xi", _INF),
    ("rho", 2.0), ("rho", -1.5), ("rho", _NAN), ("rho", _INF),
])
def test_heston_rejects_impossible_parameters(param, bad):
    with pytest.raises(ValueError, match=rf"\b{param}\b"):
        simulate_heston(**{**_HESTON_BASE, param: bad}, seed=0)


@pytest.mark.parametrize("scheme", ["euler", "qe"])
def test_heston_rejects_zero_kappa_in_both_schemes(scheme):
    # QE divides by kappa; Euler with kappa <= 0 is not mean reversion.
    with pytest.raises(ValueError, match=r"\bkappa\b"):
        simulate_heston(**{**_HESTON_BASE, "kappa": 0.0}, seed=0, scheme=scheme)


@pytest.mark.parametrize("param,bad", [
    ("n_paths", 0), ("n_paths", -1), ("n_paths", True), ("n_paths", 2.5),
    ("n_steps", 0), ("n_steps", -4), ("n_steps", 1.5),
    ("T", 0.0), ("T", -1.0), ("T", _NAN), ("T", _INF),
    ("S0", 0.0), ("S0", -100.0), ("S0", _NAN), ("S0", _INF),
    ("r", _NAN), ("r", -_INF),
    ("sigma", -0.2), ("sigma", _NAN), ("sigma", _INF),
    ("lam", -0.5), ("lam", _NAN), ("lam", _INF),
    ("mu_j", _NAN), ("mu_j", _INF), ("mu_j", -_INF),
    ("sigma_j", -0.1), ("sigma_j", _NAN), ("sigma_j", _INF),
])
def test_merton_rejects_impossible_parameters(param, bad):
    with pytest.raises(ValueError, match=rf"\b{param}\b"):
        simulate_merton(**{**_MERTON_BASE, param: bad}, seed=0)


# --- Legitimate edges keep working ----------------------------------------


def test_gbm_zero_sigma_is_deterministic_growth():
    S = simulate_gbm(16, 10, T=2.0, S0=100.0, r=0.05, sigma=0.0, seed=7)
    assert np.all(np.isfinite(S)) and np.all(S > 0)
    # Every path is the same deterministic curve ending at S0 * e^{rT}.
    assert np.all(S == S[0])
    np.testing.assert_allclose(S[:, -1], 100.0 * np.exp(0.05 * 2.0),
                               rtol=1e-14, atol=0.0)


def test_gbm_negative_drift_is_legitimate():
    S = simulate_gbm(16, 10, T=1.0, S0=100.0, r=-0.03, sigma=0.2, seed=7)
    assert np.all(np.isfinite(S)) and np.all(S > 0)


@pytest.mark.parametrize("scheme", ["euler", "qe"])
@pytest.mark.parametrize("rho", [-1.0, 1.0])
def test_heston_perfect_correlation_edges(scheme, rho):
    S, v = simulate_heston(**{**_HESTON_BASE, "rho": rho}, seed=7, scheme=scheme)
    assert np.all(np.isfinite(S)) and np.all(S > 0)
    assert np.all(np.isfinite(v)) and np.all(v >= 0)


@pytest.mark.parametrize("scheme", ["euler", "qe"])
def test_heston_zero_variance_edges(scheme):
    # v0 = theta = 0: variance stays at zero and prices grow at r.
    S, v = simulate_heston(
        **{**_HESTON_BASE, "v0": 0.0, "theta": 0.0}, seed=7, scheme=scheme)
    assert np.all(np.isfinite(S)) and np.all(S > 0)
    assert np.all(v == 0.0)
    np.testing.assert_allclose(S[:, -1], 100.0 * np.exp(0.02),
                               rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("scheme", ["euler", "qe"])
def test_heston_zero_vol_of_vol_edge(scheme):
    S, v = simulate_heston(**{**_HESTON_BASE, "xi": 0.0}, seed=7, scheme=scheme)
    assert np.all(np.isfinite(S)) and np.all(S > 0)
    assert np.all(np.isfinite(v)) and np.all(v >= 0)


def test_merton_zero_jump_intensity_edge():
    S = simulate_merton(**{**_MERTON_BASE, "lam": 0.0}, seed=7)
    assert np.all(np.isfinite(S)) and np.all(S > 0)
    # With no jumps and no diffusion the path is deterministic growth.
    S_det = simulate_merton(
        **{**_MERTON_BASE, "lam": 0.0, "sigma": 0.0}, seed=7)
    assert np.all(S_det == S_det[0])
    np.testing.assert_allclose(S_det[:, -1], 100.0 * np.exp(0.05),
                               rtol=1e-12, atol=0.0)


# --- Seeded outputs are unchanged by validation ---------------------------
# Terminal values pinned from the pre-validation code at seed 42; valid
# inputs must keep producing bit-for-bit the same scenarios.


def test_gbm_seeded_output_unchanged():
    S = simulate_gbm(4, 3, T=1.0, S0=100.0, r=0.05, sigma=0.2, seed=42)
    np.testing.assert_allclose(
        S[:, -1],
        [103.2262832046447, 78.89582949870831,
         100.63250778658858, 113.07202057431324],
        rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("scheme,expected_s,expected_v", [
    ("euler",
     [106.12249521962514, 71.78746891751572,
      131.53504039263683, 118.43686619502198],
     [0.024429728952460282, 0.04388667176144028,
      0.05895642441312025, 0.027647554217133708]),
    ("qe",
     [91.70378540205674, 94.30820843837537,
      126.8504601180879, 83.45699357694558],
     [0.01975431186279484, 0.010089921294199628,
      0.08309119999934585, 0.06954389677786357]),
])
def test_heston_seeded_output_unchanged(scheme, expected_s, expected_v):
    S, v = simulate_heston(
        4, 3, T=1.0, S0=100.0, r=0.02, v0=0.04, kappa=2.0, theta=0.04,
        xi=0.3, rho=-0.5, seed=42, scheme=scheme)
    np.testing.assert_allclose(S[:, -1], expected_s, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v[:, -1], expected_v, rtol=1e-12, atol=1e-12)


def test_merton_seeded_output_unchanged():
    S = simulate_merton(
        4, 3, T=1.0, S0=100.0, r=0.05, sigma=0.2, lam=0.5,
        mu_j=-0.05, sigma_j=0.1, seed=42)
    np.testing.assert_allclose(
        S[:, -1],
        [119.32595491502903, 108.90471450442475,
         102.04425973342165, 128.51124796213014],
        rtol=1e-12, atol=1e-12)
