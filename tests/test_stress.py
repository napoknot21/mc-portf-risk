import numpy as np
import pytest

from src.stress import compute_stress_scenarios, compute_stressed_var
from src.returns import compute_portfolio_pnl

from conftest import TICKERS, WEIGHTS


def test_hypothetical_shock_pnl (log_returns) :

    df = compute_stress_scenarios(log_returns, historical_scenarios={},
                                  hypothetical_scenarios={"Crash" : {"SPY" : -0.20, "TLT" : 0.10}})
    row = df.filter(df["Scenario"] == "Crash").row(0, named=True)

    assert row["PnL"] == pytest.approx(1_000_000 * (0.40 * -0.20 + 0.30 * 0.10))
    assert row["PnL_EFA"] == 0.0


def test_historical_window_equals_the_price_change (prices, log_returns) :

    start, end = str(prices["Date"][100]), str(prices["Date"][150])
    df = compute_stress_scenarios(log_returns, historical_scenarios={"Window" : (start, end)}, hypothetical_scenarios={})
    row = df.filter(df["Scenario"] == "Window").row(0, named=True)

    expected = 1_000_000 * sum(w * (prices[t][150] / prices[t][100] - 1) for t, w in WEIGHTS.items())

    assert row["PnL"] == pytest.approx(expected)
    assert row["Days"] == 50


def test_worst_day_is_the_minimum_pnl (log_returns) :

    df = compute_stress_scenarios(log_returns, historical_scenarios={}, hypothetical_scenarios={})
    worst_day = df.filter(df["Scenario"] == "Worst 1-day period")["PnL"][0]

    pnl = compute_portfolio_pnl(log_returns=log_returns)["PnL"]
    assert worst_day == pytest.approx(pnl.min())


def test_stressed_var_is_the_worst_window (log_returns) :

    result = compute_stressed_var(log_returns, alpha=0.99, window=250)

    assert result["VaR"] >= result["current_VaR"]
    assert result["ES"] >= result["VaR"]
    assert compute_stressed_var(log_returns.head(100), window=250) is None
