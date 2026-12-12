import numpy as np
import pytest
import scipy.stats as stats

from src.risk import (
    var_es_from_pnl, parametric_normal_var_es, compute_risk_table, compute_risk_contributions,
)
from src.simulation import run_simulations


def test_var_es_on_a_known_sample () :

    # Losses 1..100: the 5% quantile of the PnL is -95.05, the tail is -96..-100
    var, es = var_es_from_pnl(-np.arange(1, 101), alpha=0.95)

    assert var == pytest.approx(95.05)
    assert es == pytest.approx(98.0)
    assert es >= var


@pytest.mark.parametrize("pnl, alpha", [([], 0.99), ([1.0, 2.0], 1.0), ([1.0, 2.0], 0.0)])
def test_var_es_reject_bad_inputs (pnl, alpha) :

    with pytest.raises(ValueError) :
        var_es_from_pnl(np.array(pnl), alpha)


def test_parametric_normal_closed_form () :

    var, es = parametric_normal_var_es(mu=0.0, sigma=0.01, alpha=0.99, portfolio_value_0=1_000_000)

    assert var == pytest.approx(stats.norm.ppf(0.99) * 10_000)          # 23,263
    assert es == pytest.approx(stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01 * 10_000)   # 26,652


def test_empirical_var_es_converge_to_the_normal_formula () :

    pnl = np.random.default_rng(0).normal(0.0, 10_000, 2_000_000)

    var, es = var_es_from_pnl(pnl, 0.99)
    var_exact, es_exact = parametric_normal_var_es(0.0, 0.01, 0.99, 1_000_000)

    assert var == pytest.approx(var_exact, rel=0.005)
    assert es == pytest.approx(es_exact, rel=0.005)


def test_risk_table_has_one_row_per_method_and_level (log_returns) :

    samples = run_simulations(log_returns, horizon_days=1, n_sims=5_000, verbose=False)
    statistics = {"mean_daily" : 0.0, "vol_daily" : 0.01}

    table = compute_risk_table(samples, statistics, horizon_days=1, confidence_levels=[0.95, 0.99])

    assert table.height == 2 * (len(samples) + 1)                        # + the closed-form normal row
    assert set(table["Method"]) == {"Normal", *samples}
    assert (table["ES"] >= table["VaR"]).all()


def test_es_contributions_add_up_to_the_portfolio_es (log_returns) :

    contributions = compute_risk_contributions(log_returns, methods=["Historical", "MC Normal"], n_sims=20_000)
    samples = run_simulations(log_returns, horizon_days=1, n_sims=10, verbose=False)
    _, historical_es = var_es_from_pnl(samples["Historical"], 0.99)

    for method in ["Historical", "MC Normal"] :

        data = contributions.filter(contributions["Method"] == method)
        assert data["Share"].sum() == pytest.approx(1.0)
        # diversification: the parts held alone are riskier than the sum of contributions
        assert data["Standalone_ES"].sum() >= data["Component_ES"].sum()

    historical = contributions.filter(contributions["Method"] == "Historical")
    assert historical["Component_ES"].sum() == pytest.approx(historical_es)
