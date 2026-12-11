from __future__ import annotations

import numpy as np
import polars as pl
import scipy.stats as stats

from typing import Optional, Dict, List, Tuple

from src.config import CONFIDENCE_LEVELS, PORTFOLIO_VALUE_0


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
