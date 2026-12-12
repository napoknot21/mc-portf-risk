from __future__ import annotations

import numpy as np
import polars as pl
import scipy.stats as stats

from typing import Optional, Dict, List, Tuple

from src.config import CONFIDENCE_LEVELS, PORTFOLIO_VALUE_0, RANDOM_SEED
from src.simulation import (
    UNCONDITIONAL_METHODS, prepare_model_inputs, simulate_pnl, simulate_scenarios, historical_horizon_log_returns,
)
from src.config import N_SIMULATIONS


# Convention used everywhere in this module:
#   VaR and ES are reported as POSITIVE losses.
#   VaR_alpha = loss that is exceeded with probability (1 - alpha)
#   ES_alpha  = average loss on the days when the loss is at least VaR_alpha


def var_es_from_pnl (

        pnl : np.ndarray,
        alpha : float

    ) -> Tuple[float, float] :
    """
    VaR and ES at confidence level `alpha` from any sample of PnL
    (historical, simulated, bootstrapped...). Works in currency or in returns:
    the result is in the same unit as `pnl`.

    Returns:
        Tuple[float, float] : (VaR, ES), both as positive losses
    """
    pnl = np.asarray(pnl, dtype=float)

    if pnl.size == 0 :
        raise ValueError("Empty PnL sample.")

    if not 0.0 < alpha < 1.0 :
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    # (1 - alpha) quantile of the PnL = the left tail
    quantile = float(np.quantile(pnl, 1.0 - alpha))
    tail = pnl[pnl <= quantile]

    var = -quantile
    es = -float(tail.mean())

    return var, es


def historical_var_es (

        pnl_df : pl.DataFrame,
        alpha : float,

        pnl_column_name : str = "PnL"

    ) -> Tuple[float, float] :
    """
    Historical VaR / ES: empirical quantile of the realised daily PnL.
    No distribution assumption, but only uses what already happened.
    """
    pnl = pnl_df.select(pl.col(pnl_column_name)).to_numpy().flatten()

    return var_es_from_pnl(pnl, alpha)


def parametric_normal_var_es (

        mu : float,
        sigma : float,
        alpha : float,

        portfolio_value_0 : Optional[float] = None

    ) -> Tuple[float, float] :
    """
    Parametric (Gaussian) VaR / ES on the portfolio return R ~ N(mu, sigma²):

        VaR = (z * sigma - mu) * V0                        with z = Phi^-1(alpha)
        ES  = (sigma * phi(z) / (1 - alpha) - mu) * V0
    """
    portfolio_value_0 = PORTFOLIO_VALUE_0 if portfolio_value_0 is None else portfolio_value_0

    if not 0.0 < alpha < 1.0 :
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    z = stats.norm.ppf(alpha)

    var = (z * sigma - mu) * portfolio_value_0
    es = (sigma * stats.norm.pdf(z) / (1.0 - alpha) - mu) * portfolio_value_0

    return float(var), float(es)


def compute_risk_table (

        pnl_samples : Optional[Dict[str, np.ndarray]] = None,
        statistics : Optional[Dict[str, float]] = None,

        horizon_days : int = 1,

        confidence_levels : Optional[List[float]] = None,
        portfolio_value_0 : Optional[float] = None

    ) -> Optional[pl.DataFrame] :
    """
    VaR and ES over `horizon_days` for each method and confidence level.

    Args:
        pnl_samples : method name -> PnL sample over the horizon (see simulation.run_simulations)
        statistics : daily return statistics, used for the parametric normal row.
            Over h days it uses the sqrt(h) rule: mean * h, vol * sqrt(h).

    Returns:
        Optional[pl.DataFrame] : columns Method, Confidence, VaR, ES, VaR_pct, ES_pct
    """
    if not pnl_samples :

        print("[-] No PnL samples available to compute risk measures.")
        return None

    if not statistics :

        print("[-] No statistics available to compute risk measures.")
        return None

    confidence_levels = CONFIDENCE_LEVELS if confidence_levels is None else confidence_levels
    portfolio_value_0 = PORTFOLIO_VALUE_0 if portfolio_value_0 is None else portfolio_value_0

    mu = statistics["mean_daily"] * horizon_days
    sigma = statistics["vol_daily"] * np.sqrt(horizon_days)

    normal_label = "Normal" if horizon_days == 1 else "Normal √h"

    rows = []

    for alpha in confidence_levels :

        methods = {

            normal_label : parametric_normal_var_es(mu, sigma, alpha, portfolio_value_0),
            **{name : var_es_from_pnl(pnl, alpha) for name, pnl in pnl_samples.items()},

        }

        for method, (var, es) in methods.items() :

            rows.append(
            
                {
                    "Method" : method,
                    "Confidence" : alpha,
                    "VaR" : var,
                    "ES" : es,
                    "VaR_pct" : var / portfolio_value_0,
                    "ES_pct" : es / portfolio_value_0,
                }
            
            )

    return pl.DataFrame(rows)


def compute_var_convergence (

        log_returns : Optional[pl.DataFrame] = None,

        alpha : float = 0.99,
        horizon_days : int = 1,

        n_sims_grid : Optional[List[int]] = None,
        n_repeats : int = 50,
        seed : Optional[int] = None,

        methods : Optional[List[str]] = None

    ) -> Optional[pl.DataFrame] :
    """
    How stable is the Monte Carlo VaR depending on the number of simulations N?

    For each method and each N, the simulation is run `n_repeats` times with
    different random draws. The spread of the VaR across repeats is the
    Monte Carlo error: it shrinks like 1 / sqrt(N).
    By default only the three unconditional methods (the EWMA ones behave the same way).

    Returns:
        Optional[pl.DataFrame] : one row per (method, N)

            Method          N_sims   VaR_p05    VaR_median   VaR_p95
            MC Normal          500   12_803.1   14_314.5     15_585.6
            MC Normal      100_000   14_308.6   14_447.2     14_560.9      <- band 10x narrower
            MC Student-t       500   12_529.7   16_109.8     20_245.7
            MC Student-t   100_000   16_170.8   16_452.1     16_723.7
            ...
    """
    inputs = prepare_model_inputs(log_returns)

    if inputs is None :
        return None

    n_sims_grid = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000] if n_sims_grid is None else n_sims_grid
    seed = RANDOM_SEED if seed is None else seed
    methods = UNCONDITIONAL_METHODS if methods is None else methods

    rng = np.random.default_rng(seed)
    rows = []

    for method in methods :

        for n_sims in n_sims_grid :

            vars_ = [

                var_es_from_pnl(simulate_pnl(method, inputs, n_sims, horizon_days, rng), alpha)[0]
                for _ in range(n_repeats)

            ]

            rows.append({

                "Method" : method,
                "N_sims" : n_sims,
                "VaR_p05" : float(np.percentile(vars_, 5)),
                "VaR_median" : float(np.median(vars_)),
                "VaR_p95" : float(np.percentile(vars_, 95)),

            })

    return pl.DataFrame(rows)


def compute_risk_contributions (

        log_returns : Optional[pl.DataFrame] = None,

        methods : Optional[List[str]] = None,
        alpha : float = 0.99,
        horizon_days : int = 1,

        n_sims : Optional[int] = None,
        seed : Optional[int] = None,
        portfolio_value_0 : Optional[float] = None

    ) -> Optional[pl.DataFrame] :
    """
    Which asset the portfolio ES comes from (Euler allocation of the ES).

    In every scenario the portfolio PnL is the sum of the asset PnLs:

        PnL = sum_i PnL_i ,   PnL_i = V0 * w_i * (exp(R_i) - 1)

    On the tail scenarios (portfolio PnL <= -VaR), the ES splits exactly:

        ES = - mean(PnL | tail) = sum_i [ - mean(PnL_i | tail) ] = sum_i Component_ES_i

    Component_ES_i = what asset i loses, on average, on the portfolio's worst days.
    It is negative for a hedge (an asset that gains when the portfolio crashes).

    Standalone_ES_i = ES of the position in asset i held alone. The sum of the
    standalone ES minus the portfolio ES is the diversification benefit.

    Args:
        methods : "Historical" (real days) and/or any simulated method; default Historical and FHS

    Returns:
        Optional[pl.DataFrame] : one row per (method, asset)

            Method      Asset  Weight  Standalone_ES  Component_ES  Share     (1 day, 99%)
            Historical  EFA    0.15         6_421         5_323      0.21
            Historical  GLD    0.15         5_768         2_175      0.09
            Historical  SPY    0.40        17_763        15_868      0.64
            Historical  TLT    0.30         8_833         1_466      0.06     <- the hedge
            FHS         GLD    0.15         9_046         5_229      0.26     <- gold is volatile today
            ...
    """
    inputs = prepare_model_inputs(log_returns)

    if inputs is None :
        return None

    methods = ["Historical", "FHS"] if methods is None else methods
    n_sims = N_SIMULATIONS if n_sims is None else n_sims
    seed = RANDOM_SEED if seed is None else seed
    portfolio_value_0 = PORTFOLIO_VALUE_0 if portfolio_value_0 is None else portfolio_value_0

    rng = np.random.default_rng(seed)
    weights = inputs["weights"]
    rows = []

    for method in methods :

        if method == "Historical" :
            scenarios = historical_horizon_log_returns(inputs["returns"], horizon_days)       # (n_windows, n_assets)

        else :
            scenarios = simulate_scenarios(method, inputs, n_sims, horizon_days, rng)        # (n_sims, n_assets)

        asset_pnl = portfolio_value_0 * weights * np.expm1(scenarios)                      # (n, n_assets)
        portfolio_pnl = asset_pnl.sum(axis=1)                                              # (n,)

        _, portfolio_es = var_es_from_pnl(portfolio_pnl, alpha)
        tail = portfolio_pnl <= np.quantile(portfolio_pnl, 1.0 - alpha)                    # same tail as var_es_from_pnl

        component_es = -asset_pnl[tail].mean(axis=0)                                       # (n_assets,), sums to portfolio_es

        for i, ticker in enumerate(inputs["tickers"]) :

            rows.append({

                "Method" : method,
                "Asset" : ticker,
                "Weight" : float(weights[i]),
                "Standalone_ES" : var_es_from_pnl(asset_pnl[:, i], alpha)[1],
                "Component_ES" : float(component_es[i]),
                "Share" : float(component_es[i] / portfolio_es),

            })

    return pl.DataFrame(rows)


def print_risk_contributions (

        contributions_df : Optional[pl.DataFrame] = None,
        alpha : float = 0.99,
        horizon_days : int = 1

    ) -> None :
    """
    Pretty print of the ES contributions, one block per method.
    """
    if contributions_df is None or contributions_df.is_empty() :

        print("[-] No risk contributions to print.")
        return None

    print(f"\n{horizon_days}-day {alpha:.0%} ES by asset (Euler allocation, sums to the portfolio ES)")

    for method in contributions_df["Method"].unique(maintain_order=True) :

        data = contributions_df.filter(pl.col("Method") == method)
        total, standalone = data["Component_ES"].sum(), data["Standalone_ES"].sum()

        print(f"\n{method}")
        print(f"{'Asset':<8}{'Weight':>8}{'Alone ES':>12}{'Contrib. ES':>13}{'Share':>8}")

        for row in data.iter_rows(named=True) :

            print(f"{row['Asset']:<8}{row['Weight']:>8.0%}{row['Standalone_ES']:>12,.0f}"
                  f"{row['Component_ES']:>13,.0f}{row['Share']:>8.0%}")

        print(f"{'Total':<8}{data['Weight'].sum():>8.0%}{standalone:>12,.0f}{total:>13,.0f}{1:>8.0%}"
              f"   diversification benefit {standalone - total:,.0f} ({1 - total / standalone:.0%})")

    return None


def print_risk_table (

        risk_df : Optional[pl.DataFrame] = None,
        horizon_days : int = 1

    ) -> None :
    """
    Pretty print of the risk table.
    """
    if risk_df is None or risk_df.is_empty() :

        print("[-] No risk measures to print.")
        return None

    print(f"\n{horizon_days}-day VaR / ES (positive = loss)")
    print(f"{'Method':<14}{'Conf.':>7}{'VaR':>14}{'ES':>14}{'VaR %':>9}{'ES %':>9}")

    for row in risk_df.iter_rows(named=True) :

        print(
            f"{row['Method']:<14}{row['Confidence']:>7.0%}"
            f"{row['VaR']:>14,.0f}{row['ES']:>14,.0f}"
            f"{row['VaR_pct']:>9.2%}{row['ES_pct']:>9.2%}"
        )

    return None
