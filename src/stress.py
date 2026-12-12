from __future__ import annotations

import numpy as np
import polars as pl

from typing import Optional, Dict, Tuple

from src.config import (
    ACTIVE_WEIGHTS, PORTFOLIO_VALUE_0,
    STRESS_HISTORICAL_SCENARIOS, STRESS_HYPOTHETICAL_SCENARIOS, STRESSED_VAR_WINDOW,
)
from src.simulation import get_log_return_matrix, historical_horizon_log_returns, log_returns_to_pnl


# =====================================================================================
# Stress tests: what if a crisis happens to the portfolio held today?
# =====================================================================================
#
# VaR and ES summarise "normal bad days" (1 day in 100). A stress test asks a
# different question: how much is lost in ONE specific scenario, however unlikely.
#
#   historical   : replay a real crisis window on today's weights
#                  (Covid 2020: SPY -33.7%, EFA -32.6%, TLT +14.2%, GLD -3.6%)
#   hypothetical : shock each asset by hand, including moves never seen together
#   worst windows: the worst real 1-day and 10-day losses of the history
#   stressed VaR : Basel 2.5, the 99% VaR of the worst 250-day period of history
#
# Holdings are fixed during the scenario (no rebalancing, no stop-loss).
# =====================================================================================


def compute_stress_scenarios (

        log_returns : Optional[pl.DataFrame] = None,

        historical_scenarios : Optional[Dict[str, Tuple[str, str]]] = None,
        hypothetical_scenarios : Optional[Dict[str, Dict[str, float]]] = None,

        active_weights : Optional[Dict[str, float]] = None,
        portfolio_value_0 : Optional[float] = None,

        date_column_name : str = "Date"

    ) -> Optional[pl.DataFrame] :
    """
    PnL of the portfolio in each stress scenario, with the PnL of every asset.

    Historical window (start, end): from the close of `start` to the close of `end`,
        R_i = sum of the daily log returns of asset i on the days in (start, end]

    Hypothetical: the given simple return of each asset (missing asset = 0).

    Returns:
        Optional[pl.DataFrame] : one row per scenario

            Type          Scenario            Start       End         Days  PnL_EFA  ...  PnL    PnL_pct
            Historical    Covid crash 2020    2020-02-19  2020-03-23  23    -48_900  ...  ...    ...
            Hypothetical  Gold crash          None        None        None  0        ...  ...    ...
    """
    if log_returns is None or log_returns.is_empty() :

        print("[-] No log returns available to run the stress tests.")
        return None

    historical_scenarios = STRESS_HISTORICAL_SCENARIOS if historical_scenarios is None else historical_scenarios
    hypothetical_scenarios = STRESS_HYPOTHETICAL_SCENARIOS if hypothetical_scenarios is None else hypothetical_scenarios
    active_weights = ACTIVE_WEIGHTS if active_weights is None else active_weights
    portfolio_value_0 = PORTFOLIO_VALUE_0 if portfolio_value_0 is None else portfolio_value_0

    tickers = list(active_weights.keys())
    weights = np.array([active_weights[ticker] for ticker in tickers])     # (n_assets,)

    rows = []

    def add_row (kind : str, name : str, simple_returns : np.ndarray, start = None, end = None, days = None) -> None :

        asset_pnl = portfolio_value_0 * weights * simple_returns            # (n_assets,)

        rows.append({

            "Type" : kind,
            "Scenario" : name,
            "Start" : start,
            "End" : end,
            "Days" : days,
            **{f"PnL_{ticker}" : float(asset_pnl[i]) for i, ticker in enumerate(tickers)},
            "PnL" : float(asset_pnl.sum()),
            "PnL_pct" : float(asset_pnl.sum() / portfolio_value_0),

        })

    # ---- Real crises replayed on today's weights
    for name, (start, end) in historical_scenarios.items() :

        start_date, end_date = pl.lit(start).str.to_date(), pl.lit(end).str.to_date()
        window = log_returns.filter((pl.col(date_column_name) > start_date) & (pl.col(date_column_name) <= end_date))

        if window.is_empty() :

            print(f"[-] Stress scenario '{name}': no data between {start} and {end}, skipped.")
            continue

        total_log_returns = get_log_return_matrix(window, tickers).sum(axis=0)          # (n_assets,)
        add_row("Historical", name, np.expm1(total_log_returns),
                window[date_column_name][0], window[date_column_name][-1], window.height)

    # ---- Worst real 1-day and 10-day windows of the whole history
    returns = get_log_return_matrix(log_returns, tickers)                               # (n_days, n_assets)
    dates = log_returns[date_column_name]

    for horizon_days in (1, 10) :

        windows = historical_horizon_log_returns(returns, horizon_days)                 # (n_windows, n_assets)
        worst = int(np.argmin(log_returns_to_pnl(windows, weights, portfolio_value_0)))

        add_row("Worst window", f"Worst {horizon_days}-day period", np.expm1(windows[worst]),
                dates[worst], dates[worst + horizon_days - 1], horizon_days)

    # ---- Hand-made shocks
    for name, shocks in hypothetical_scenarios.items() :
        add_row("Hypothetical", name, np.array([shocks.get(ticker, 0.0) for ticker in tickers]))

    return pl.DataFrame(rows)


def compute_stressed_var (

        log_returns : Optional[pl.DataFrame] = None,

        alpha : float = 0.99,
        window : Optional[int] = None,

        active_weights : Optional[Dict[str, float]] = None,
        portfolio_value_0 : Optional[float] = None,

        date_column_name : str = "Date"

    ) -> Optional[Dict] :
    """
    Basel stressed VaR: the 1-day historical VaR computed on the worst `window`-day
    period of history (the one with the highest VaR), instead of the recent one.

    Returns:
        Optional[Dict] : {"VaR", "ES", "start", "end", "current_VaR"}
            current_VaR = same VaR on the last `window` days, for comparison
    """
    if log_returns is None or log_returns.is_empty() :

        print("[-] No log returns available to compute the stressed VaR.")
        return None

    window = STRESSED_VAR_WINDOW if window is None else window
    active_weights = ACTIVE_WEIGHTS if active_weights is None else active_weights
    portfolio_value_0 = PORTFOLIO_VALUE_0 if portfolio_value_0 is None else portfolio_value_0

    tickers = list(active_weights.keys())
    weights = np.array([active_weights[ticker] for ticker in tickers])
    pnl = log_returns_to_pnl(get_log_return_matrix(log_returns, tickers), weights, portfolio_value_0)   # (n_days,)

    if len(pnl) < window :

        print(f"[-] Only {len(pnl)} days of data, the stressed VaR needs {window}.")
        return None

    # All the 250-day windows at once: (n_windows, window)
    windows = np.lib.stride_tricks.sliding_window_view(pnl, window)
    vars_ = -np.quantile(windows, 1.0 - alpha, axis=1)                                 # (n_windows,)

    worst = int(np.argmax(vars_))
    worst_pnl = windows[worst]
    tail = worst_pnl[worst_pnl <= -vars_[worst]]
    dates = log_returns[date_column_name]

    return {

        "VaR" : float(vars_[worst]),
        "ES" : float(-tail.mean()),
        "start" : dates[worst],
        "end" : dates[worst + window - 1],
        "current_VaR" : float(vars_[-1]),

    }


def print_stress_results (

        stress_df : Optional[pl.DataFrame] = None,
        stressed_var : Optional[Dict] = None

    ) -> None :
    """
    Pretty print of the stress scenarios and of the stressed VaR.
    """
    if stress_df is None or stress_df.is_empty() :

        print("[-] No stress results to print.")
        return None

    asset_columns = [column for column in stress_df.columns if column.startswith("PnL_") and column != "PnL_pct"]

    print("\nStress tests on today's portfolio (PnL in currency, holdings fixed)")
    print(f"{'Scenario':<30}{'Period':<25}" + "".join(f"{c[4:]:>9}" for c in asset_columns) + f"{'PnL':>10}{'PnL %':>8}")

    for row in stress_df.iter_rows(named=True) :

        period = f"{row['Start']} -> {row['End']}" if row["Start"] is not None else "instant shock"
        print(f"{row['Scenario']:<30}{period:<25}" + "".join(f"{row[c]:>9,.0f}" for c in asset_columns)
              + f"{row['PnL']:>10,.0f}{row['PnL_pct']:>8.1%}")

    if stressed_var :

        print(f"\nStressed 1-day 99% VaR (worst 250 days, {stressed_var['start']} -> {stressed_var['end']}): "
              f"VaR {stressed_var['VaR']:,.0f}, ES {stressed_var['ES']:,.0f}   "
              f"| same VaR on the last 250 days: {stressed_var['current_VaR']:,.0f}")

    return None
