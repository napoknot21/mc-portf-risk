import numpy as np
import polars as pl
import pytest

from src.backtest import (
    kupiec_pof_test, christoffersen_independence_test, rolling_var_forecasts, summarize_backtest,
)


def test_kupiec_reference_value () :

    # 250 days, 99% VaR, 10 breaches: textbook LR = 12.955 -> rejected
    result = kupiec_pof_test(250, 10, 0.99)

    assert result["LR"] == pytest.approx(12.955, abs=1e-3)
    assert result["p_value"] < 0.001


def test_kupiec_exact_rate_and_zero_breaches () :

    assert kupiec_pof_test(1_000, 10, 0.99)["LR"] == 0.0
    assert np.isfinite(kupiec_pof_test(250, 0, 0.99)["LR"])


def test_christoffersen_detects_clusters () :

    spread = np.zeros(1_000, dtype=bool)
    spread[::100] = True                                                # 10 isolated breaches

    clustered = np.zeros(1_000, dtype=bool)
    clustered[500:510] = True                                           # the same 10, in a row

    assert christoffersen_independence_test(spread)["p_value"] > 0.05
    assert christoffersen_independence_test(clustered)["p_value"] < 1e-6
    assert christoffersen_independence_test(clustered)["n11"] == 9


@pytest.fixture
def small_backtest (log_returns) :
    return rolling_var_forecasts(log_returns, window=250, n_sims=500, confidence_levels=[0.99], seed=0, verbose=False)


def test_rolling_forecasts_shape (log_returns, small_backtest) :

    n_test = log_returns.height - 250
    assert small_backtest.height == 6 * n_test                          # 6 methods, 1 level
    assert (small_backtest["VaR"] > 0).all()
    assert small_backtest["Breach"].to_list() == (small_backtest["PnL"] < -small_backtest["VaR"]).to_list()


def test_rolling_forecasts_never_look_ahead (log_returns, small_backtest) :

    # A crash on day k must not change any forecast made for days up to k
    k = 400
    crashed = log_returns.with_columns(
        pl.when(pl.int_range(pl.len()) == k).then(-0.5).otherwise(pl.col("Log_SPY")).alias("Log_SPY")
    )
    after = rolling_var_forecasts(crashed, window=250, n_sims=500, confidence_levels=[0.99], seed=0, verbose=False)

    crash_date = log_returns["Date"][k]
    before_crash = lambda df : df.filter(pl.col("Date") <= crash_date)["VaR"].to_numpy()

    np.testing.assert_array_equal(before_crash(small_backtest), before_crash(after))
    assert not np.array_equal(small_backtest["VaR"].to_numpy(), after["VaR"].to_numpy())


def test_summary_counts_breaches (small_backtest) :

    summary = summarize_backtest(small_backtest)

    assert summary.height == 6
    for row in summary.iter_rows(named=True) :

        group = small_backtest.filter((pl.col("Method") == row["Method"]) & (pl.col("Confidence") == row["Confidence"]))
        assert row["Breaches"] == group["Breach"].sum()
        assert row["Verdict"] in {"Accepted", "Rejected"}
