from __future__ import annotations

import numpy as np
import polars as pl
import scipy.stats as stats

from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from typing import Optional, Dict, Tuple, List

from src.config import ACTIVE_WEIGHTS, PORTFOLIO_VALUE_0, N_SIMULATIONS, RANDOM_SEED, EWMA_LAMBDA


# =====================================================================================
# Monte Carlo engine
# =====================================================================================
#
# Pipeline of this module (example: 4 assets EFA, GLD, SPY, TLT, 100_000 paths):
#
#   log_returns (polars, 3229 days)
#       |  get_log_return_matrix
#       v
#   returns         (3229, 4)        real daily log returns
#       |  estimate_mean_cov, fit_student_t_dof, ewma_covariance, ewma_variance_filter
#       v
#   mu (4,), cov (4, 4), dof, ...    model parameters
#       |  simulate_*  /  historical_horizon_log_returns
#       v
#   scenarios       (100_000, 4)     log return of each asset over the horizon, per path
#       |  log_returns_to_pnl
#       v
#   pnl             (100_000,)       portfolio PnL in USD, per path
#       |  risk.var_es_from_pnl
#       v
#   VaR, ES
#
# Every simulator returns a (n_sims, n_assets) matrix: one row = one possible future,
# one column = one asset. Example (MC Normal, 1 day, seed 42):
#
#                 EFA       GLD       SPY       TLT
#   path 0    [ 0.00351, -0.00962,  0.00846,  0.00464]
#   path 1    [-0.02054, -0.01619, -0.01541, -0.00356]     <- a bad day
#   path 2    [ 0.00008, -0.00829,  0.00612,  0.00405]
#   ...         (100_000 rows)
# =====================================================================================


def get_log_return_matrix (

        log_returns : pl.DataFrame,
        tickers : List[str]

    ) -> np.ndarray :
    """
    Daily log returns as a (n_days, n_assets) numpy matrix, columns in the order of `tickers`.
    This is the only place where we leave polars for numpy.

    Example, tickers = ["EFA", "GLD", "SPY", "TLT"] -> shape (3229, 4):

                       EFA       GLD       SPY       TLT
        2014-01-03 [ 0.00106,  0.01087, -0.00016,  0.00000]
        2014-01-06 [-0.00121,  0.00176, -0.00290,  0.00420]
        2014-01-07 [ 0.00560, -0.00571,  0.00612,  0.00253]
        ...          (3229 rows, no Date column: row i = day i)
    """
    return log_returns.select([f"Log_{ticker}" for ticker in tickers]).to_numpy()


def estimate_mean_cov (returns : np.ndarray) -> Tuple[np.ndarray, np.ndarray] :
    """
    Sample mean vector and covariance matrix of daily log returns.

    Args:
        returns : (n_days, n_assets) matrix from get_log_return_matrix

    Returns:
        mu  : (n_assets,)           average daily log return of each asset
        cov : (n_assets, n_assets)  covariance matrix (variances on the diagonal)

    Example on the real data:

        mu  = [0.00026, 0.00036, 0.00051, 0.00004]       (EFA, GLD, SPY, TLT)

        cov =        EFA       GLD       SPY       TLT
              EFA [ 0.00011,  0.00002,  0.00010, -0.00001]
              GLD [ 0.00002,  0.00011,  0.00001,  0.00002]
              SPY [ 0.00010,  0.00001,  0.00012, -0.00002]
              TLT [-0.00001,  0.00002, -0.00002,  0.00008]

        daily vols = sqrt(diag(cov)) = [1.07%, 1.03%, 1.08%, 0.91%]
        correlation EFA/SPY = 0.84, SPY/TLT = -0.18 (bonds hedge equities)
    """
    mu = returns.mean(axis=0)
    cov = np.cov(returns, rowvar=False, ddof=1)

    return mu, cov


def fit_student_t_dof (

        returns : np.ndarray,
        dof_bounds : Tuple[float, float] = (2.05, 200.0)

    ) -> float :
    """
    Degrees of freedom (nu) of a Student-t whose variance is fixed to the sample variance.
    Small nu = fat tails ; nu -> infinity = normal distribution.

    A free-scale fit (stats.t.fit) tends to give nu <= 2 on fat-tailed returns,
    i.e. an infinite variance. Here the data is standardised and only nu is fitted
    by maximum likelihood:

        z = (x - mean) / std ,   z ~ sqrt((nu - 2) / nu) * T_nu   (variance 1)

    Args:
        returns : (n_days,) one series, here the daily portfolio log return (returns @ weights)

    Example on the real portfolio: nu = 3.70
        stats.t.fit (free scale) would give nu = 1.99 -> unusable
        99% quantile of z : data -2.69 | Student-t (nu=3.7) -2.66 | normal -2.33
    """
    returns = np.asarray(returns, dtype=float)
    z = (returns - returns.mean()) / returns.std(ddof=1)

    def negative_log_likelihood (nu : float) -> float :

        scale = np.sqrt((nu - 2.0) / nu)
        return -float(np.sum(stats.t.logpdf(z / scale, nu) - np.log(scale)))

    result = minimize_scalar(negative_log_likelihood, bounds=dof_bounds, method="bounded")

    return float(result.x)


def simulate_normal_log_returns (

        mu : np.ndarray,
        cov : np.ndarray,

        n_sims : int,
        horizon_days : int,

        rng : np.random.Generator

    ) -> np.ndarray :
    """
    Multivariate normal Monte Carlo.

    Each day:  r = mu + L z,   z ~ N(0, I)  (4 independent standard normals)
                               L = Cholesky factor of cov  (L @ L.T == cov)

    Multiplying by L turns independent draws into correlated ones with exactly
    the covariance `cov`. Real L (lower triangular):

               [ 0.01066,  0      ,  0      ,  0      ]
        L   =  [ 0.00174,  0.01010,  0      ,  0      ]
               [ 0.00910, -0.00084,  0.00573,  0      ]   <- SPY row reuses EFA's shock (corr 0.84)
               [-0.00129,  0.00254, -0.00064,  0.00863]

    `horizon_days` independent days are drawn and summed (log returns add up over time).

    Returns:
        (n_sims, n_assets) : log return of each asset over the horizon, per path
    """
    chol = np.linalg.cholesky(cov)
    total = np.zeros((n_sims, len(mu)))

    for _ in range(horizon_days) :

        z = rng.standard_normal((n_sims, len(mu)))      # (n_sims, n_assets), independent N(0, 1)
        total += mu + z @ chol.T                        # (n_sims, n_assets), correlated

    return total


def simulate_student_t_log_returns (

        mu : np.ndarray,
        cov : np.ndarray,
        dof : float,

        n_sims : int,
        horizon_days : int,
        rng : np.random.Generator

    ) -> np.ndarray :
    """
    Multivariate Student-t Monte Carlo, same mean and covariance as the data:

        r = mu + sqrt((nu - 2) / nu) * L z / sqrt(W / nu),   W ~ chi2(nu)

    - L z is the correlated normal draw of simulate_normal_log_returns.
    - W is ONE number per path and per day, shared by all assets. When W is small,
      every asset gets a big move on the same day: that is a crash.
    - sqrt((nu - 2) / nu) rescales so that the covariance is still `cov` (needs nu > 2).
      Same volatility as the normal, only the shape of the tails changes.

    Example (1 day, nu = 3.7): most paths look like normal ones, a few are extreme:

                 EFA       GLD       SPY       TLT
        path 0 [ 0.02518, -0.00146,  0.01171,  0.01420]
        path 1 [ 0.00313,  0.00171, -0.00005,  0.00976]
        path 2 [-0.00273, -0.00072, -0.00364,  0.00752]

    Returns:
        (n_sims, n_assets) : log return of each asset over the horizon, per path
    """
    if dof <= 2.0 :
        raise ValueError(f"Student-t needs dof > 2 to have a finite covariance, got {dof}.")

    chol = np.linalg.cholesky(cov)
    scale = np.sqrt((dof - 2.0) / dof)
    total = np.zeros((n_sims, len(mu)))

    for _ in range(horizon_days) :

        z = rng.standard_normal((n_sims, len(mu)))      # (n_sims, n_assets)
        w = rng.chisquare(dof, size=(n_sims, 1))        # (n_sims, 1), one shock per path, all assets

        total += mu + scale * (z @ chol.T) / np.sqrt(w / dof)

    return total


def simulate_bootstrap_log_returns (

        returns : np.ndarray,

        n_sims : int,
        horizon_days : int,
        rng : np.random.Generator

    ) -> np.ndarray :
    """
    Historical bootstrap Monte Carlo: no distribution assumed, real past days are
    drawn at random (with replacement) and summed over the horizon.

    A whole row is drawn at once (all assets of the same day together), so the real
    dependence between assets is kept, crashes included.

    Example, horizon 10 days:

        days = [[1520,   87, 3001, ...],     (n_sims, 10) random day indices (illustrative)
                [ 412, 2210,    5, ...],
                ...]
        returns[days]           -> (n_sims, 10, n_assets)  the 10 drawn days of each path
        returns[days].sum(1)    -> (n_sims, n_assets)       10-day log return per path

                 EFA       GLD       SPY       TLT
        path 0 [-0.00969, -0.03239, -0.00308,  0.02093]
        path 1 [-0.01903,  0.01743, -0.00649, -0.00992]

    Returns:
        (n_sims, n_assets) : log return of each asset over the horizon, per path
    """
    days = rng.integers(0, returns.shape[0], size=(n_sims, horizon_days))

    return returns[days].sum(axis=1)


def historical_horizon_log_returns (

        returns : np.ndarray,
        horizon_days : int

    ) -> np.ndarray :
    """
    Realised log returns over every (overlapping) window of `horizon_days` days.
    No simulation: this is the historical benchmark.

        window 0 = days 0..9, window 1 = days 1..10, ...  ->  n_days - h + 1 windows

    Computed with a cumulative sum: sum(days i..i+h-1) = cumsum[i+h] - cumsum[i].

    Example, h = 10 -> shape (3220, 4):

                     EFA       GLD       SPY       TLT
        window 0 [ 0.01655,  0.01506,  0.00817,  0.02770]
        window 1 [ 0.01250,  0.01365,  0.00409,  0.03188]
        ...

    With h = 1 this is simply `returns` itself (3229 real days).
    """
    if horizon_days > returns.shape[0] :
        raise ValueError(f"Horizon of {horizon_days} days is longer than the data ({returns.shape[0]} days).")

    cumulative = np.vstack([np.zeros(returns.shape[1]), np.cumsum(returns, axis=0)])   # (n_days + 1, n_assets)

    return cumulative[horizon_days:] - cumulative[:-horizon_days]


# =====================================================================================
# EWMA volatility (RiskMetrics): recent days weigh more
# =====================================================================================
#
# The models above give the same weight to every day of the sample: a crash
# yesterday counts as much as a calm day two years ago, so the VaR reacts slowly
# (see the backtest: breaches come in clusters). EWMA weighs day k in the past by
#
#     (1 - lambda) * lambda^k        lambda = 0.94  ->  6% for yesterday, 5.6% the day before, ...
#
#     k (days ago)     0       1       5       20      50      100
#     weight         6.0%    5.6%    4.4%    1.7%    0.3%    0.01%
#
# so the volatility is mostly driven by the last ~1-2 months.
# =====================================================================================


def ewma_covariance (

        returns : np.ndarray,
        lam : float = EWMA_LAMBDA

    ) -> np.ndarray :
    """
    EWMA covariance matrix forecast for the day AFTER the last row of `returns`:

        cov = sum_k  w_k * e_(T-k) e_(T-k)^T ,   w_k = (1 - lam) lam^k / (1 - lam^n)

    with e = returns - mean (k = 0 is the last day). Same as the RiskMetrics recursion
    cov_(t+1) = lam * cov_t + (1 - lam) * e_t e_t^T, the weights are only normalised
    so they sum to 1 on a finite sample.

    Example: on the whole sample (last day 2026-11-04)
        daily vols, sample  = [1.07%, 1.03%, 1.08%, 0.91%]      (EFA, GLD, SPY, TLT)
        daily vols, EWMA    = [0.87%, 1.69%, 0.81%, 0.69%]      <- gold much more volatile than usual
    """
    centred = returns - returns.mean(axis=0)                            # (n_days, n_assets)
    n_days = returns.shape[0]

    weights = (1.0 - lam) * lam ** np.arange(n_days)[::-1]              # (n_days,), last day weighs (1 - lam)
    weights /= weights.sum()

    return (centred * weights[:, None]).T @ centred                     # (n_assets, n_assets)


def ewma_variance_filter (

        returns : np.ndarray,
        lam : float = EWMA_LAMBDA

    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray] :
    """
    Day-by-day EWMA variance of each asset, used to "filter" the history:

        sigma2_t = lam * sigma2_(t-1) + (1 - lam) * e_(t-1)^2     (forecast of day t, made the day before)
        z_t      = e_t / sigma_t                                  (standardised residual)

    A -3% day in a calm market (sigma 0.6%) gives z = -5: a huge shock.
    The same -3% in a crisis (sigma 3%) gives z = -1: a normal day for that regime.
    The z's have a variance ~1 and keep the real fat tails and the real
    cross-asset dependence (a whole row = one day, all assets).

    Returns:
        z          : (n_days, n_assets)  standardised residuals
        sigma_next : (n_assets,)         EWMA vol forecast for the day after the sample
        mu         : (n_assets,)         sample mean used to centre the returns

    Example (whole sample): z.std(axis=0) ~ [1.0, 1.0, 1.0, 1.0]
    """
    mu = returns.mean(axis=0)
    centred = returns - mu                                              # (n_days, n_assets)

    # Recursion on all assets at once:  y[t] = lam * y[t-1] + (1 - lam) * x[t-1],  y[0] = sample variance
    initial = centred.var(axis=0, ddof=1)
    sigma2, _ = lfilter([0.0, 1.0 - lam], [1.0, -lam], centred ** 2, axis=0, zi=initial[None, :])

    sigma2_next = lam * sigma2[-1] + (1.0 - lam) * centred[-1] ** 2     # (n_assets,), forecast for tomorrow

    return centred / np.sqrt(sigma2), np.sqrt(sigma2_next), mu


def simulate_fhs_log_returns (

        z : np.ndarray,
        sigma_next : np.ndarray,
        mu : np.ndarray,

        n_sims : int,
        horizon_days : int,
        rng : np.random.Generator

    ) -> np.ndarray :
    """
    Filtered Historical Simulation: a bootstrap of the standardised residuals z,
    rescaled with TODAY's EWMA volatility:

        r = mu + sigma_next * z_d ,   d = random past day (whole row, all assets)

    - shape of the shocks (fat tails, crashes, correlations): the real past days
    - size of the shocks: the current volatility, not the average one

    Over h days the vol is kept at sigma_next (EWMA has no mean reversion).

    Returns:
        (n_sims, n_assets) : log return of each asset over the horizon, per path
    """
    days = rng.integers(0, z.shape[0], size=(n_sims, horizon_days))     # (n_sims, h) random past days

    return (mu + sigma_next * z[days]).sum(axis=1)                      # (n_sims, h, n_assets) -> (n_sims, n_assets)


def log_returns_to_pnl (

        horizon_log_returns : np.ndarray,
        weights : np.ndarray,

        portfolio_value_0 : float

    ) -> np.ndarray :
    """
    Reprice the portfolio in each scenario:

        PnL = V0 * sum_i w_i * (exp(R_i) - 1)

    Same formula as returns.compute_portfolio_pnl, applied to all paths at once.
    exp(R) - 1 turns a log return into a simple return (expm1 is the precise version).
    Holdings are kept fixed over the horizon (no rebalancing).

    Example, V0 = 1_000_000, weights = [0.15, 0.15, 0.40, 0.30]:

        horizon_log_returns (n_sims, 4)                ->  pnl (n_sims,)
        [ 0.00351, -0.00962,  0.00846,  0.00464]       ->     3_886 USD
        [-0.02054, -0.01619, -0.01541, -0.00356]       ->   -12_640 USD
        [ 0.00008, -0.00829,  0.00612,  0.00405]       ->     2_445 USD
    """
    return portfolio_value_0 * (np.expm1(horizon_log_returns) @ weights)


# Same weight for every day of the sample
UNCONDITIONAL_METHODS = ["MC Normal", "MC Student-t", "Bootstrap"]

# EWMA: recent days weigh more, the VaR follows the current volatility
EWMA_METHODS = ["MC EWMA", "FHS"]

SIMULATED_METHODS = UNCONDITIONAL_METHODS + EWMA_METHODS


def prepare_model_inputs (

        log_returns : Optional[pl.DataFrame] = None,
        active_weights : Optional[Dict[str, float]] = None

    ) -> Optional[Dict] :
    """
    Everything the simulators need, estimated once from the real data.

    Returns:
        Optional[Dict] :
            {
                "tickers" : ["EFA", "GLD", "SPY", "TLT"],
                "weights" : array([0.15, 0.15, 0.40, 0.30]),     (n_assets,)
                "returns" : array(...),                            (n_days, n_assets)
                "mu"      : array([0.00026, ...]),                 (n_assets,)
                "cov"     : array(...),                            (n_assets, n_assets)
                "dof"     : 3.70,
                "ewma_cov"   : array(...),                         (n_assets, n_assets)
                "fhs_z"      : array(...),                         (n_days, n_assets)
                "fhs_sigma"  : array([...]),                       (n_assets,)
            }
    """
    if log_returns is None or log_returns.is_empty() :

        print("[-] No log returns available to run the simulations.")
        return None

    active_weights = ACTIVE_WEIGHTS if active_weights is None else active_weights

    tickers = list(active_weights.keys())
    missing_tickers = [ticker for ticker in tickers if f"Log_{ticker}" not in log_returns.columns]

    if missing_tickers :

        print(f"[-] No log returns for weighted tickers: {missing_tickers}. Cannot run simulations.")
        return None

    weights = np.array([active_weights[ticker] for ticker in tickers])     # (n_assets,)  [0.15, 0.15, 0.40, 0.30]
    returns = get_log_return_matrix(log_returns, tickers)                   # (n_days, n_assets)

    return {"tickers" : tickers, **estimate_model_inputs(returns, weights)}


def estimate_model_inputs (

        returns : np.ndarray,
        weights : np.ndarray

    ) -> Dict :
    """
    Model parameters from a (n_days, n_assets) matrix of daily log returns.
    Used on the whole history, or on each rolling window of the backtest.

    Returns:
        Dict : {"weights", "returns", "mu", "cov", "dof", "ewma_cov", "fhs_z", "fhs_sigma"}
               (see prepare_model_inputs)
    """
    mu, cov = estimate_mean_cov(returns)                                    # (n_assets,), (n_assets, n_assets)
    dof = fit_student_t_dof(returns @ weights)                              # float, ~3.7
    fhs_z, fhs_sigma, _ = ewma_variance_filter(returns)                     # (n_days, n_assets), (n_assets,)

    return {

        "weights" : weights,
        "returns" : returns,
        "mu" : mu,
        "cov" : cov,
        "dof" : dof,
        "ewma_cov" : ewma_covariance(returns),                              # (n_assets, n_assets)
        "fhs_z" : fhs_z,
        "fhs_sigma" : fhs_sigma,

    }


def simulate_scenarios (

        method : str,
        inputs : Dict,

        n_sims : int,
        horizon_days : int,
        rng : np.random.Generator

    ) -> np.ndarray :
    """
    Log return scenarios of ONE simulated method (see SIMULATED_METHODS).

    Returns:
        (n_sims, n_assets) : log return of each asset over the horizon, per path
    """
    if method == "MC Normal" :
        return simulate_normal_log_returns(inputs["mu"], inputs["cov"], n_sims, horizon_days, rng)

    if method == "MC Student-t" :
        return simulate_student_t_log_returns(inputs["mu"], inputs["cov"], inputs["dof"], n_sims, horizon_days, rng)

    if method == "Bootstrap" :
        return simulate_bootstrap_log_returns(inputs["returns"], n_sims, horizon_days, rng)

    if method == "MC EWMA" :
        return simulate_normal_log_returns(inputs["mu"], inputs["ewma_cov"], n_sims, horizon_days, rng)

    if method == "FHS" :
        return simulate_fhs_log_returns(inputs["fhs_z"], inputs["fhs_sigma"], inputs["mu"], n_sims, horizon_days, rng)

    raise ValueError(f"Unknown simulation method '{method}', expected one of {SIMULATED_METHODS}.")


def simulate_pnl (

        method : str,
        inputs : Dict,

        n_sims : int,
        horizon_days : int,
        rng : np.random.Generator,

        portfolio_value_0 : Optional[float] = None

    ) -> np.ndarray :
    """
    PnL sample of ONE simulated method (see SIMULATED_METHODS).

    Returns:
        (n_sims,) : portfolio PnL in currency, e.g. array([3_886.2, -12_640.2, ...])
    """
    portfolio_value_0 = PORTFOLIO_VALUE_0 if portfolio_value_0 is None else portfolio_value_0
    scenarios = simulate_scenarios(method, inputs, n_sims, horizon_days, rng)

    return log_returns_to_pnl(scenarios, inputs["weights"], portfolio_value_0)


def run_simulations (

        log_returns : Optional[pl.DataFrame] = None,

        horizon_days : int = 1,
        n_sims : Optional[int] = None,
        seed : Optional[int] = None,

        active_weights : Optional[Dict[str, float]] = None,
        portfolio_value_0 : Optional[float] = None,

        verbose : bool = True

    ) -> Optional[Dict[str, np.ndarray]] :
    """
    PnL samples over `horizon_days` for each method:

        Historical     realised PnL over overlapping windows (no simulation)
        MC Normal      Monte Carlo, multivariate normal
        MC Student-t   Monte Carlo, multivariate Student-t (fat tails)
        Bootstrap      Monte Carlo, resampled historical days
        MC EWMA        Monte Carlo, multivariate normal with the EWMA (current) covariance
        FHS            filtered historical simulation: real shocks, rescaled to today's EWMA vol

    Returns:
        Optional[Dict[str, np.ndarray]] : method name -> PnL sample (in currency)

    Example (horizon 1 day, 100_000 paths):

        {
            "Historical"   : array([ 1_733.6, 185.6, ...]),       shape (3229,)
            "MC Normal"    : array([ 3_886.2, -12_640.2, ...]),   shape (100_000,)
            "MC Student-t" : array([...]),                        shape (100_000,)
            "Bootstrap"    : array([...]),                        shape (100_000,)
        }

    Same seed -> same paths -> same VaR at every run.
    """
    inputs = prepare_model_inputs(log_returns, active_weights)

    if inputs is None :
        return None

    n_sims = N_SIMULATIONS if n_sims is None else n_sims
    seed = RANDOM_SEED if seed is None else seed
    portfolio_value_0 = PORTFOLIO_VALUE_0 if portfolio_value_0 is None else portfolio_value_0

    rng = np.random.default_rng(seed)

    if verbose :
        print(f"[*] {horizon_days}-day horizon: {n_sims:,} paths per method, seed {seed}, Student-t dof {inputs['dof']:.2f}")

    historical = historical_horizon_log_returns(inputs["returns"], horizon_days)

    # method -> (n_paths,) PnL in currency
    return {

        "Historical" : log_returns_to_pnl(historical, inputs["weights"], portfolio_value_0),
        **{
            method : simulate_pnl(method, inputs, n_sims, horizon_days, rng, portfolio_value_0)
            for method in SIMULATED_METHODS
        },

    }
