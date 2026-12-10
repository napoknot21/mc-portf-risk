from __future__ import annotations

import sys

from src.data import load_csv_data_file
from src.returns import compute_daily_log_returns, compute_portfolio_pnl
from src.stats import compute_return_statistics
from src.plots import plot_returns_histogram


def main () -> int :
    """
    Run the pipeline: prices -> log returns -> portfolio PnL -> statistics -> plot.
    Returns 0 on success, 1 if a step produced no data.
    """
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
    plot_returns_histogram(pnl_df, stats)

    return 0


if __name__ == "__main__" :
    sys.exit(main())
