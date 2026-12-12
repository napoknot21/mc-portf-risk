from __future__ import annotations

import numpy as np
import polars as pl
import scipy.stats as stats

from typing import Optional, Dict, List

from src.config import (
    ACTIVE_WEIGHTS, PORTFOLIO_VALUE_0, CONFIDENCE_LEVELS, RANDOM_SEED,
    BACKTEST_WINDOW, BACKTEST_N_SIMULATIONS, BACKTEST_SIGNIFICANCE,
)
from src.simulation import (
    SIMULATED_METHODS, get_log_return_matrix, estimate_model_inputs,
    simulate_pnl, log_returns_to_pnl,
)


# =====================================================================================
# Backtest: would the VaR have worked in real time?
# =====================================================================================
#
# For every day t after the first `window` days:
#
#   1. estimate the models on the `window` days BEFORE t only   (no look-ahead)
#   2. forecast the 1-day VaR for day t, for each method
#   3. compare with the PnL really made on day t
#      breach (exception) = the loss of day t is larger than the forecast VaR
#
#      days:   [ ......... window = 500 days ......... ] [ t ]
#                      estimation, then forecast VaR ->   realised PnL(t)
#
# A good 99% VaR is breached on ~1% of the days (Kupiec test), and the breaches
# do not come in clusters (Christoffersen test).
# =====================================================================================


def rolling_var_forecasts (

        log_returns : Optional[pl.DataFrame] = None,

        window : Optional[int] = None,
        n_sims : Optional[int] = None,
        confidence_levels : Optional[List[float]] = None,
        seed : Optional[int] = None,

        active_weights : Optional[Dict[str, float]] = None,
        portfolio_value_0 : Optional[float] = None,

        date_column_name : str = "Date",
        verbose : bool = True

    ) -> Optional[pl.DataFrame] :
    """
    Rolling out-of-sample 1-day VaR forecasts, one row per (day, method, alpha).

    Methods:
        Historical     empirical quantile of the window's PnL
        MC Normal      Monte Carlo, multivariate normal fitted on the window
        MC Student-t   Monte Carlo, multivariate Student-t fitted on the window
        Bootstrap      Monte Carlo, days of the window resampled
        MC EWMA        Monte Carlo, multivariate normal with the EWMA covariance of the window
        FHS            filtered historical simulation (real shocks, today's EWMA vol)

    Returns:
        Optional[pl.DataFrame] : long format

            Date         Method        Confidence   VaR        PnL        Breach
            2015-12-29   Historical    0.99         13_025.2      675.0   false     <- first day after the window
            2015-12-30   Historical    0.99         13_025.2   -5_181.4   false
            ...
            2020-03-12   MC Normal     0.99         12_043.9  -58_880.6   true      <- Covid crash
            2020-03-12   FHS           0.99         48_133.4  -58_880.6   true      <- EWMA already 4x higher
    """
    if log_returns is None or log_returns.is_empty() :

        print("[-] No log returns available to run the backtest.")
        return None

    window = BACKTEST_WINDOW if window is None else window
    n_sims = BACKTEST_N_SIMULATIONS if n_sims is None else n_sims
    confidence_levels = CONFIDENCE_LEVELS if confidence_levels is None else confidence_levels
    seed = RANDOM_SEED if seed is None else seed
    active_weights = ACTIVE_WEIGHTS if active_weights is None else active_weights
    portfolio_value_0 = PORTFOLIO_VALUE_0 if portfolio_value_0 is None else portfolio_value_0

    tickers = list(active_weights.keys())
    missing_tickers = [ticker for ticker in tickers if f"Log_{ticker}" not in log_returns.columns]

    if missing_tickers :

        print(f"[-] No log returns for weighted tickers: {missing_tickers}. Cannot run the backtest.")
        return None

    weights = np.array([active_weights[ticker] for ticker in tickers])     # (n_assets,)
    returns = get_log_return_matrix(log_returns, tickers)                   # (n_days, n_assets)
    dates = log_returns[date_column_name].to_list()

    n_days = returns.shape[0]

    if n_days <= window :

        print(f"[-] Only {n_days} days of data, the backtest needs more than the {window}-day window.")
        return None

    # Realised PnL of every day, same repricing as the simulations   (n_days,)
    realised_pnl = log_returns_to_pnl(returns, weights, portfolio_value_0)

    rng = np.random.default_rng(seed)
    methods = ["Historical", *SIMULATED_METHODS]

    # VaR forecasts: method -> alpha -> (n_test_days,)
    forecasts = {method : {alpha : np.empty(n_days - window) for alpha in confidence_levels} for method in methods}

    if verbose :
        print(f"[*] Backtest: {n_days - window:,} days, {window}-day window, {n_sims:,} paths per day and method...")

    for i, t in enumerate(range(window, n_days)) :

        window_returns = returns[t - window : t]                            # (window, n_assets), days before t only
        inputs = estimate_model_inputs(window_returns, weights)

        samples = {

            "Historical" : realised_pnl[t - window : t],
            **{method : simulate_pnl(method, inputs, n_sims, 1, rng, portfolio_value_0) for method in SIMULATED_METHODS},

        }

        for method, pnl in samples.items() :

            # VaR = - (1 - alpha) quantile, for every alpha in one call
            quantiles = np.quantile(pnl, [1.0 - alpha for alpha in confidence_levels])

            for alpha, quantile in zip(confidence_levels, quantiles) :
                forecasts[method][alpha][i] = -quantile

    test_dates = dates[window:]
    test_pnl = realised_pnl[window:]

    frames = [

        pl.DataFrame({

            date_column_name : test_dates,
            "Method" : method,
            "Confidence" : alpha,
            "VaR" : forecasts[method][alpha],
            "PnL" : test_pnl,
            "Breach" : test_pnl < -forecasts[method][alpha],

        })

        for method in methods
        for alpha in confidence_levels

    ]

    return pl.concat(frames)


def kupiec_pof_test (n_obs : int, n_breaches : int, alpha : float) -> Dict[str, float] :
    """
    Kupiec Proportion Of Failures test: is the breach rate equal to 1 - alpha?

        p     = 1 - alpha                (expected breach rate, 1% for a 99% VaR)
        p_hat = n_breaches / n_obs       (observed breach rate)

        LR_pof = -2 ln[ (1 - p)^(n - x) p^x ] + 2 ln[ (1 - p_hat)^(n - x) p_hat^x ]  ~  chi2(1)

    Small p-value -> too many (or too few) breaches -> the VaR level is wrong.

    Example: 2729 days, 99% VaR -> 27.3 breaches expected
        34 breaches -> LR 1.55, p-value 0.21    -> accepted
        52 breaches -> LR 17.9, p-value 0.00002 -> rejected
    """
    p = 1.0 - alpha
    x = n_breaches
    p_hat = x / n_obs

    log_likelihood_null = (n_obs - x) * np.log(1.0 - p) + x * np.log(p)
    log_likelihood_alt = _bernoulli_log_likelihood(n_obs - x, x, p_hat)

    lr = float(max(-2.0 * (log_likelihood_null - log_likelihood_alt), 0.0)) + 0.0     # + 0.0 turns -0.0 into 0.0

    return {"LR" : lr, "p_value" : float(stats.chi2.sf(lr, df=1))}


def christoffersen_independence_test (breaches : np.ndarray) -> Dict[str, float] :
    """
    Christoffersen independence test: does a breach today make a breach tomorrow
    more likely? (A good VaR reacts to a crisis, so breaches should not cluster.)

    Counts the transitions between consecutive days:

        n00 : no breach -> no breach        n01 : no breach -> breach
        n10 : breach    -> no breach        n11 : breach    -> breach

        pi_01 = n01 / (n00 + n01)    P(breach | no breach yesterday)
        pi_11 = n11 / (n10 + n11)    P(breach | breach yesterday)

        LR_ind compares "pi_01 = pi_11" (independent) with "pi_01 != pi_11"  ~  chi2(1)

    Small p-value -> breaches come in clusters -> the VaR reacts too slowly.
    """
    breaches = np.asarray(breaches, dtype=bool)

    previous, current = breaches[:-1], breaches[1:]

    n00 = int(np.sum(~previous & ~current))
    n01 = int(np.sum(~previous & current))
    n10 = int(np.sum(previous & ~current))
    n11 = int(np.sum(previous & current))

    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    pi_01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi_11 = n11 / (n10 + n11) if (n10 + n11) else 0.0

    log_likelihood_null = _bernoulli_log_likelihood(n00 + n10, n01 + n11, pi)
    log_likelihood_alt = _bernoulli_log_likelihood(n00, n01, pi_01) + _bernoulli_log_likelihood(n10, n11, pi_11)

    lr = float(max(-2.0 * (log_likelihood_null - log_likelihood_alt), 0.0)) + 0.0     # + 0.0 turns -0.0 into 0.0

    return {"LR" : lr, "p_value" : float(stats.chi2.sf(lr, df=1)), "n11" : n11}


def _bernoulli_log_likelihood (n_zeros : int, n_ones : int, p : float) -> float :
    """
    log[ (1 - p)^n_zeros * p^n_ones ], with the convention 0 * log(0) = 0.
    """
    log_likelihood = 0.0

    if n_zeros :
        log_likelihood += n_zeros * np.log(1.0 - p)

    if n_ones :
        log_likelihood += n_ones * np.log(p)

    return float(log_likelihood)


def summarize_backtest (

        backtest_df : Optional[pl.DataFrame] = None,
        significance : Optional[float] = None

    ) -> Optional[pl.DataFrame] :
    """
    One row per (method, alpha): breach count and the three coverage tests.

        Kupiec (POF)          right NUMBER of breaches ?           chi2(1)
        Christoffersen (IND)  breaches INDEPENDENT of each other ?  chi2(1)
        Conditional coverage  both at once: LR_cc = LR_pof + LR_ind  chi2(2)

    Returns:
        Optional[pl.DataFrame] :

            Method      Confidence  Days  Breaches  Expected  Rate    p_POF  p_IND  p_CC   Verdict
            Historical  0.99        2729  31        27.3      1.14%   0.485  0.000  0.000  Rejected
            MC Normal   0.99        2729  48        27.3      1.76%   0.000  0.000  0.000  Rejected
            FHS         0.95        2729  142       136.5     5.20%   0.628  0.098  0.226  Accepted
            ...
    """
    if backtest_df is None or backtest_df.is_empty() :

        print("[-] No backtest results to summarize.")
        return None

    significance = BACKTEST_SIGNIFICANCE if significance is None else significance

    rows = []

    for (method, alpha), group in backtest_df.group_by(["Method", "Confidence"], maintain_order=True) :

        breaches = group["Breach"].to_numpy()
        n_obs, n_breaches = len(breaches), int(breaches.sum())

        pof = kupiec_pof_test(n_obs, n_breaches, alpha)
        ind = christoffersen_independence_test(breaches)

        lr_cc = pof["LR"] + ind["LR"]
        p_cc = float(stats.chi2.sf(lr_cc, df=2))

        rows.append({

            "Method" : method,
            "Confidence" : alpha,
            "Days" : n_obs,
            "Breaches" : n_breaches,
            "Expected" : n_obs * (1.0 - alpha),
            "Rate" : n_breaches / n_obs,
            "Consecutive" : ind["n11"],
            "p_POF" : pof["p_value"],
            "p_IND" : ind["p_value"],
            "p_CC" : p_cc,
            "Verdict" : "Accepted" if p_cc >= significance else "Rejected",

        })

    return pl.DataFrame(rows).sort(["Confidence", "Method"], descending=[True, False])


def print_backtest_summary (summary_df : Optional[pl.DataFrame] = None) -> None :
    """
    Pretty print of the backtest summary.
    """
    if summary_df is None or summary_df.is_empty() :

        print("[-] No backtest summary to print.")
        return None

    print("\nBacktest of 1-day VaR (p-values: small = model rejected)")
    print(f"{'Method':<14}{'Conf.':>6}{'Breaches':>10}{'Expected':>10}{'Rate':>8}{'Consec.':>9}"
          f"{'p POF':>8}{'p IND':>8}{'p CC':>8}  Verdict")

    for row in summary_df.iter_rows(named=True) :

        print(
            f"{row['Method']:<14}{row['Confidence']:>6.0%}{row['Breaches']:>10}{row['Expected']:>10.1f}"
            f"{row['Rate']:>8.2%}{row['Consecutive']:>9}{row['p_POF']:>8.3f}{row['p_IND']:>8.3f}{row['p_CC']:>8.3f}"
            f"  {row['Verdict']}"
        )

    return None
