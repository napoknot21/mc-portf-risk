import numpy as np
import pytest
import scipy.stats as stats

from src.simulation import (
    estimate_mean_cov, fit_student_t_dof, simulate_normal_log_returns, simulate_student_t_log_returns,
    simulate_bootstrap_log_returns, historical_horizon_log_returns, ewma_covariance, ewma_variance_filter,
    simulate_fhs_log_returns, log_returns_to_pnl, run_simulations, SIMULATED_METHODS,
)


def relative_error (a, b) :
    return np.abs(a - b).max() / np.abs(b).max()


def test_normal_simulation_reproduces_mean_and_covariance (returns_matrix) :

    mu, cov = estimate_mean_cov(returns_matrix)
    sims = simulate_normal_log_returns(mu, cov, 400_000, 1, np.random.default_rng(0))

    assert sims.shape == (400_000, 4)
    assert relative_error(np.cov(sims, rowvar=False), cov) < 0.02
    assert np.abs(sims.mean(axis=0) - mu).max() < 1e-4


def test_normal_horizon_scales_covariance_by_h (returns_matrix) :

    mu, cov = estimate_mean_cov(returns_matrix)
    sims = simulate_normal_log_returns(mu, cov, 200_000, 10, np.random.default_rng(0))

    assert relative_error(np.cov(sims, rowvar=False), 10 * cov) < 0.03


def test_student_t_keeps_the_covariance_with_fatter_tails (returns_matrix) :

    mu, cov = estimate_mean_cov(returns_matrix)
    sims = simulate_student_t_log_returns(mu, cov, 6.0, 400_000, 1, np.random.default_rng(0))

    assert relative_error(np.cov(sims, rowvar=False), cov) < 0.05
    assert stats.kurtosis(sims[:, 2]) > 1.0                             # normal: 0, t(6): 3


def test_student_t_needs_finite_variance (returns_matrix) :

    mu, cov = estimate_mean_cov(returns_matrix)

    with pytest.raises(ValueError) :
        simulate_student_t_log_returns(mu, cov, 2.0, 10, 1, np.random.default_rng(0))


def test_student_t_dof_fit () :

    rng = np.random.default_rng(0)

    assert fit_student_t_dof(stats.t.rvs(5, size=50_000, random_state=rng)) == pytest.approx(5.0, rel=0.15)
    assert fit_student_t_dof(rng.normal(size=50_000)) > 30              # normal = infinite dof


def test_bootstrap_only_draws_real_days (returns_matrix) :

    sims = simulate_bootstrap_log_returns(returns_matrix, 1_000, 1, np.random.default_rng(0))
    real_days = {tuple(row) for row in returns_matrix}

    assert all(tuple(row) in real_days for row in sims)


def test_historical_windows_are_sums_of_consecutive_days (returns_matrix) :

    windows = historical_horizon_log_returns(returns_matrix, 10)

    assert windows.shape == (returns_matrix.shape[0] - 9, 4)
    np.testing.assert_allclose(windows[7], returns_matrix[7:17].sum(axis=0))
    np.testing.assert_allclose(historical_horizon_log_returns(returns_matrix, 1), returns_matrix)

    with pytest.raises(ValueError) :
        historical_horizon_log_returns(returns_matrix, returns_matrix.shape[0] + 1)


def test_ewma_covariance_matches_the_riskmetrics_recursion (returns_matrix) :

    lam = 0.94
    centred = returns_matrix - returns_matrix.mean(axis=0)
    cov = np.cov(returns_matrix, rowvar=False)

    for row in centred :
        cov = lam * cov + (1 - lam) * np.outer(row, row)

    assert relative_error(ewma_covariance(returns_matrix, lam), cov) < 1e-10


def test_ewma_filter_matches_a_plain_loop (returns_matrix) :

    lam = 0.94
    z, sigma_next, mu = ewma_variance_filter(returns_matrix, lam)

    centred = returns_matrix - mu
    sigma2 = np.empty_like(centred)
    sigma2[0] = centred.var(axis=0, ddof=1)

    for t in range(1, len(centred)) :
        sigma2[t] = lam * sigma2[t - 1] + (1 - lam) * centred[t - 1] ** 2

    np.testing.assert_allclose(z, centred / np.sqrt(sigma2))
    np.testing.assert_allclose(sigma_next ** 2, lam * sigma2[-1] + (1 - lam) * centred[-1] ** 2)


def test_fhs_rescales_shocks_to_todays_volatility () :

    z = np.random.default_rng(1).standard_normal((5_000, 2))
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    sigma_next = np.array([0.01, 0.03])

    sims = simulate_fhs_log_returns(z, sigma_next, np.zeros(2), 200_000, 1, np.random.default_rng(0))

    np.testing.assert_allclose(sims.std(axis=0), sigma_next, rtol=0.02)


def test_pnl_repricing () :

    pnl = log_returns_to_pnl(np.log(np.array([[1.10, 0.95]])), np.array([0.5, 0.5]), 1_000)
    assert pnl[0] == pytest.approx(1_000 * (0.5 * 0.10 + 0.5 * -0.05))


def test_run_simulations_is_reproducible (log_returns) :

    first = run_simulations(log_returns, n_sims=1_000, seed=7, verbose=False)
    second = run_simulations(log_returns, n_sims=1_000, seed=7, verbose=False)

    assert set(first) == {"Historical", *SIMULATED_METHODS}

    for method in first :
        np.testing.assert_array_equal(first[method], second[method])
