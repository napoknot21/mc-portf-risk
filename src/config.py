from __future__ import annotations

import os
import polars as pl

from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

BASE_DIR_ROOT = Path(__file__).resolve().parent.parent

# Portfolio variables

PORTFOLIO_VALUE_0 = 1_000_000.00

ACTIVE_WEIGHTS = {

    "EFA" : 0.15,
    "GLD" : 0.15,
    "SPY" : 0.40,
    "TLT" : 0.30,

}

# Risk measures

CONFIDENCE_LEVELS = [0.95, 0.99]    # VaR / ES confidence levels (alpha)
RISK_HORIZONS = [1, 10]             # horizons in trading days (10 days = Basel standard)

# Monte Carlo

N_SIMULATIONS = 100_000             # number of simulated paths per method
RANDOM_SEED = 42                    # fixed seed -> reproducible results

# EWMA volatility (RiskMetrics)

EWMA_LAMBDA = 0.94                  # decay: yesterday weighs 6%, a day 50 days ago 0.3%

# Backtest (rolling 1-day VaR forecasts compared with the realised PnL)

BACKTEST_WINDOW = 500               # estimation window in trading days (~2 years)
BACKTEST_N_SIMULATIONS = 10_000     # paths per day and per method (refitted every day)
BACKTEST_SIGNIFICANCE = 0.05        # a test rejects the model if its p-value < 5%

# Different paths

DATA_DIRECTORY_NAME = "data"
DATA_DIRECTORY_ABS_PATH = str(os.path.join(BASE_DIR_ROOT,DATA_DIRECTORY_NAME))

DATA_CSV_FILENAME = "data.csv"
DATA_EXCEL_FILENAME = "data.xlsx"

# Market data (downloaded from yfinance if no valid local file)

DATA_DATE_COLUMN_NAME = "Date"
DATA_TICKERS = list(ACTIVE_WEIGHTS.keys())

DATA_START_DATE = "2014-01-01"
DATA_END_DATE = "2026-11-05"        # exclusive in yfinance ; None = up to today

DATA_MIN_ROWS = 252                 # at least one year of trading days

DATA_SCHEMA_OVERRIDES = {

    DATA_DATE_COLUMN_NAME : pl.Date,
    **{ticker : pl.Float64 for ticker in DATA_TICKERS},

}


# Plots and images paths

PLOTS_DIRECTORY_NAME = "imgs"
PLOTS_DIRECTORY_ABS_PATH = str(os.path.join(BASE_DIR_ROOT,PLOTS_DIRECTORY_NAME))


