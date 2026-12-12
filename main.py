from __future__ import annotations

import sys
import argparse

from src.download import ensure_data_available
from src.data import load_csv_data_file
from src.returns import compute_daily_log_returns, compute_portfolio_pnl
from src.stats import compute_return_statistics
from src.config import RISK_HORIZONS
from src.simulation import run_simulations, UNCONDITIONAL_METHODS, EWMA_METHODS
from src.risk import (
    compute_risk_table, print_risk_table, compute_var_convergence, compute_risk_contributions, print_risk_contributions,
)
from src.stress import compute_stress_scenarios, compute_stressed_var, print_stress_results
from src.backtest import rolling_var_forecasts, summarize_backtest, print_backtest_summary
from src.plots import (
    plot_returns_histogram, plot_pnl_distributions, plot_var_convergence, plot_risk_comparison, plot_backtest,
    plot_risk_contributions, plot_stress_tests,
)


def parse_args () -> argparse.Namespace :
    """
    Command line options.
    """
    parser = argparse.ArgumentParser(description="Monte Carlo portfolio risk pipeline.")
    parser.add_argument("--force-download", action="store_true", help="download the prices again even if local data is valid")
    parser.add_argument("--no-show", action="store_true", help="save the plots without opening them")
    parser.add_argument("--skip-backtest", action="store_true", help="skip the rolling backtest (the slowest step, ~15 s)")

    return parser.parse_args()


def main (force_download : bool = False, show_plots : bool = True, run_backtest : bool = True) -> int :
    """
    Run the pipeline: prices -> log returns -> portfolio PnL -> statistics
    -> Monte Carlo VaR / ES for each horizon -> risk contributions -> stress tests -> backtest -> plots.
    Returns 0 on success, 1 if a step produced no data.
    """
    if not ensure_data_available(force_download=force_download) :
        return 1

    dataframe = load_csv_data_file()

    if dataframe is None :
        return 1

    print(dataframe)

    log_returns = compute_daily_log_returns(dataframe)

    if log_returns is None :
        return 1

    print(log_returns)

    pnl_df = compute_portfolio_pnl(dataframe, log_returns=log_returns)

    if pnl_df is None :
        return 1

    print(pnl_df)

    stats = compute_return_statistics(pnl_df)

    if stats is None :
        return 1

    print(stats)

    risk_tables = {}

    for horizon_days in RISK_HORIZONS :

        pnl_samples = run_simulations(log_returns, horizon_days=horizon_days)
        risk_df = compute_risk_table(pnl_samples, stats, horizon_days=horizon_days)

        if risk_df is None :
            return 1

        print_risk_table(risk_df, horizon_days=horizon_days)
        plot_pnl_distributions(pnl_samples, risk_df, horizon_days=horizon_days, show=show_plots)

        risk_tables[horizon_days] = risk_df

    print("\n[*] Monte Carlo convergence (1-day 99% VaR, 50 runs per N)...")
    convergence_df = compute_var_convergence(log_returns, alpha=0.99, horizon_days=1)

    plot_var_convergence(convergence_df, risk_tables.get(1), alpha=0.99, horizon_days=1, show=show_plots)
    plot_risk_comparison(risk_tables, alpha=0.99, show=show_plots)
    plot_returns_histogram(pnl_df, stats, show=show_plots)

    # Which asset the risk comes from (12 years of history vs today's volatility)
    contributions_df = compute_risk_contributions(log_returns, methods=["Historical", "FHS"], alpha=0.99, horizon_days=1)
    print_risk_contributions(contributions_df, alpha=0.99, horizon_days=1)
    plot_risk_contributions(contributions_df, alpha=0.99, horizon_days=1, show=show_plots)

    # Stress tests: real crises and hand-made shocks on today's portfolio
    stress_df = compute_stress_scenarios(log_returns)
    print_stress_results(stress_df, compute_stressed_var(log_returns, alpha=0.99))
    plot_stress_tests(stress_df, risk_tables.get(10), alpha=0.99, horizon_days=10, show=show_plots)

    if run_backtest :

        backtest_df = rolling_var_forecasts(log_returns)
        summary_df = summarize_backtest(backtest_df)

        if summary_df is None :
            return 1

        print_backtest_summary(summary_df)
        plot_backtest(backtest_df, summary_df, alpha=0.99, methods=["Historical", *UNCONDITIONAL_METHODS], show=show_plots)
        plot_backtest(backtest_df, summary_df, alpha=0.99, methods=EWMA_METHODS, reference_method="Historical",
                      filename_suffix="_ewma", show=show_plots)

    return 0


if __name__ == "__main__" :
    args = parse_args()
    sys.exit(main(force_download=args.force_download, show_plots=not args.no_show, run_backtest=not args.skip_backtest))
