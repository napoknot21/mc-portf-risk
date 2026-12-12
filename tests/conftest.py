"""
Shared fixtures: synthetic market data, so the tests never depend on data/ or on the network.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

TICKERS = ["EFA", "GLD", "SPY", "TLT"]          # same tickers as config.ACTIVE_WEIGHTS
WEIGHTS = {"EFA" : 0.15, "GLD" : 0.15, "SPY" : 0.40, "TLT" : 0.30}


def make_prices (n_days : int = 600, seed : int = 0) -> pl.DataFrame :
    """
    Correlated geometric random walk, one column per ticker, business days from 2020-01-01.
    """
    rng = np.random.default_rng(seed)

    cov = np.array([
        [1.10, 0.10, 0.95, -0.10],
        [0.10, 1.00, 0.05,  0.20],
        [0.95, 0.05, 1.20, -0.20],
        [-0.10, 0.20, -0.20, 0.80],
    ]) * 1e-4
    returns = rng.multivariate_normal(np.full(4, 2e-4), cov, size=n_days - 1)
    prices = 100.0 * np.exp(np.vstack([np.zeros(4), np.cumsum(returns, axis=0)]))

    dates = pl.date_range(dt.date(2020, 1, 1), dt.date(2030, 1, 1), "1d", eager=True)
    dates = dates.filter(dates.dt.weekday() <= 5).head(n_days)

    return pl.DataFrame({"Date" : dates, **{ticker : prices[:, i] for i, ticker in enumerate(TICKERS)}})


@pytest.fixture
def prices () -> pl.DataFrame :
    return make_prices()


@pytest.fixture
def log_returns (prices) -> pl.DataFrame :
    from src.returns import compute_daily_log_returns
    return compute_daily_log_returns(prices)


@pytest.fixture
def returns_matrix (log_returns) -> np.ndarray :
    from src.simulation import get_log_return_matrix
    return get_log_return_matrix(log_returns, TICKERS)


@pytest.fixture
def weights () -> np.ndarray :
    return np.array([WEIGHTS[ticker] for ticker in TICKERS])
