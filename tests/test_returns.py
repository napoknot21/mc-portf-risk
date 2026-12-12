import numpy as np
import polars as pl
import pytest

from src.returns import compute_daily_log_returns, compute_portfolio_pnl
from src.stats import compute_return_statistics

from conftest import TICKERS, WEIGHTS


def test_log_returns_match_price_ratios (prices, log_returns) :

    assert log_returns.height == prices.height - 1
    assert log_returns.columns == ["Date", *[f"Log_{t}" for t in TICKERS]]

    expected = np.log(prices["SPY"][1] / prices["SPY"][0])
    assert log_returns["Log_SPY"][0] == pytest.approx(expected)


def test_log_returns_sort_unordered_dates (prices, log_returns) :

    shuffled = prices.sample(fraction=1.0, shuffle=True, seed=1)
    assert compute_daily_log_returns(shuffled).equals(log_returns)


@pytest.mark.parametrize("bad_value", [0.0, -1.0, None])
def test_log_returns_reject_bad_prices (prices, bad_value) :

    broken = prices.with_columns(
        pl.when(pl.int_range(pl.len()) == 10).then(bad_value).otherwise(pl.col("GLD")).alias("GLD")
    )
    assert compute_daily_log_returns(broken) is None


def test_log_returns_need_two_rows (prices) :
    assert compute_daily_log_returns(prices.head(1)) is None


def test_portfolio_pnl_formula (log_returns) :

    pnl_df = compute_portfolio_pnl(log_returns=log_returns, active_weights=WEIGHTS, portfolio_value_0=1_000_000)

    row = log_returns.row(0, named=True)
    expected = 1_000_000 * sum(w * (np.exp(row[f"Log_{t}"]) - 1) for t, w in WEIGHTS.items())

    assert pnl_df["PnL"][0] == pytest.approx(expected)
    assert pnl_df["Portfolio_Return"][0] == pytest.approx(expected / 1_000_000)


def test_portfolio_pnl_rejects_bad_weights (log_returns) :

    assert compute_portfolio_pnl(log_returns=log_returns, active_weights={"SPY" : 0.5, "TLT" : 0.3}) is None
    assert compute_portfolio_pnl(log_returns=log_returns, active_weights={"SPY" : 0.5, "QQQ" : 0.5}) is None


def test_return_statistics_of_a_normal_sample () :

    rng = np.random.default_rng(0)
    pnl_df = pl.DataFrame({"Portfolio_Return" : rng.normal(0.001, 0.01, 200_000)})
    stats = compute_return_statistics(pnl_df)

    assert stats["mean_annual"] == pytest.approx(stats["mean_daily"] * 252)
    assert stats["vol_annual"] == pytest.approx(stats["vol_daily"] * np.sqrt(252))
    assert stats["vol_daily"] == pytest.approx(0.01, rel=0.01)
    assert abs(stats["skew"]) < 0.03
    assert abs(stats["excess_kurtosis"]) < 0.05
