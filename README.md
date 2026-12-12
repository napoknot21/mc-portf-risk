# MonteCarlo Portfolio Risk

Value at Risk (VaR) and Expected Shortfall (ES) of a multi-asset ETF portfolio, estimated with
historical, parametric and Monte Carlo methods, backtested day by day out of sample, broken down
by asset, and stress-tested against real and hypothetical crises.

| Portfolio | Weight | Role |
|---|---|---|
| SPY (S&P 500) | 40 % | US equities |
| EFA (MSCI EAFE) | 15 % | developed ex-US equities |
| TLT (20y+ Treasuries) | 30 % | long bonds, equity hedge |
| GLD (gold) | 15 % | diversifier |

1,000,000 USD, daily data from 2014-01-02 to 2026-11-04 (3,229 daily returns). The ETFs are quoted
in USD, so every PnL is in USD.

**Headline results (99 %, 1 day):** VaR ≈ 16–17k (1.7 %), ES ≈ 21–25k. A normal model understates
the VaR by 15 % and the ES by 50 %. The best model in the backtest is Filtered Historical Simulation
(FHS). The worst scenario is the 2022 inflation shock (−24 %), when bonds fell together with equities.


## Phases

### Phase 0: Data and cleaning

- `download.py` uses a local `data/data.csv` or `data/data.xlsx` if it is valid, i.e. non-empty,
  with every ticker, the dates, at least 252 rows and no missing or non-positive prices. Otherwise
  it downloads adjusted close prices from yfinance and saves both files.
- `returns.py` computes daily log returns per asset and the portfolio PnL with fixed holdings:
  `PnL = V0 · Σ wᵢ (exp(rᵢ) − 1)`.
- `stats.py` computes mean, volatility, skewness and excess kurtosis (bias-corrected).

The portfolio has an annual volatility of 10.1 %, a skew of −0.22 and an **excess kurtosis of 10.6**
(0 for a normal). The worst day, 2020-03-12 (−58.9k), is a 9.2σ move: a normal distribution would
practically never produce it.

![returns histogram](imgs/returns_histogram.png)

### Phase 1: Historical and parametric VaR / ES

- **Historical:** the empirical quantile of the realised PnL. ES is the mean loss beyond the VaR.
- **Parametric normal:** `VaR = (zσ − μ)·V0`, `ES = (σ·φ(z)/(1−α) − μ)·V0`. The 10-day horizon
  uses the √h rule.

VaR and ES are reported as positive losses, at 95 % and 99 %, over 1 and 10 days.

### Phase 2: Monte Carlo engine

`simulation.py` turns the (n_days × n_assets) return matrix into 100,000 simulated scenarios:

| Method | How a scenario is drawn |
|---|---|
| MC Normal | multivariate normal, correlated with a Cholesky factor of the covariance |
| MC Student-t | multivariate Student-t with the same covariance; ν ≈ 3.7 fitted by MLE with the variance fixed |
| Bootstrap | whole historical days resampled with replacement (keeps the real cross-asset dependence) |

`risk.compute_var_convergence` reruns each method 50 times for each N from 500 to 100,000. At
N = 100,000 the Monte Carlo error is ±0.1k to ±0.4k, far smaller than the gaps between methods.

| 99 % | VaR 1d | ES 1d | VaR 10d | ES 10d |
|---|---|---|---|---|
| Historical | 16.8k | 24.8k | 51.0k | 78.0k |
| Normal (closed form) | 14.5k | 16.7k | 43.4k | 50.2k |
| MC Normal | 14.5k | 16.5k | 42.9k | 49.2k |
| MC Student-t | 16.5k | 23.4k | 44.7k | 56.4k |
| Bootstrap | 16.8k | 24.6k | 48.1k | 59.3k |

How to read it:

- **95 % vs 99 %:** at 95 % all methods agree. At 99 % the fat-tailed methods give a 15 % higher
  VaR and a 50 % higher ES than the normal ones.
- **10 days:** the √h rule and the iid bootstrap both underestimate the 10-day risk. Real 10-day
  windows contain consecutive crash days, as in March 2020.

![VaR convergence](imgs/var_convergence_1d.png)

### Phase 3: Plots

`plots.py` produces every figure in one shared style: one fixed colour per method, a colour-blind
safe palette, direct labels and recessive grids.

| Figure | Shows |
|---|---|
| `pnl_distributions_{1,10}d.png` | PnL histogram per method (log scale), loss tail beyond the VaR highlighted |
| `var_convergence_1d.png` | Monte Carlo VaR and its 5–95 % band against N |
| `risk_comparison.png` | VaR (hollow dot) and ES (filled dot) per method and horizon |

![PnL distributions](imgs/pnl_distributions_1d.png)
![risk comparison](imgs/risk_comparison.png)

### Phase 4: Backtest

`backtest.py` checks whether the VaR would have worked in real time. For each of the 2,729 days
after the first 500:

1. it fits every model on the previous 500 days only (no look-ahead) and simulates 10,000 paths;
2. it forecasts the 1-day VaR;
3. it compares the forecast with the realised PnL. If the loss is larger than the VaR, that day is
   a breach.

Tests applied to the breaches:

- **Kupiec POF:** is the number of breaches right (1 % of days)?
- **Christoffersen independence:** do breaches come in clusters?
- **Conditional coverage:** both tests at once.
- **Basel traffic light:** breaches over 250 days. Green is 0–4, yellow 5–9, red 10 or more.

Result: Historical, Bootstrap and Student-t have about the right number of breaches. MC Normal has
48 against 27.3 expected. **All are rejected for clustering**: they react too slowly when a crisis
starts, because every day in the window has the same weight.

![backtest](imgs/backtest_99.png)

### Phase 5a: EWMA volatility and Filtered Historical Simulation

Two conditional models, where recent days weigh more (RiskMetrics, λ = 0.94, so yesterday weighs
6 %):

- **MC EWMA:** a multivariate normal with the EWMA covariance.
- **FHS:** each past day is divided by its EWMA volatility, which gives standardised shocks z. The
  z are bootstrapped and rescaled by today's volatility. This keeps the real fat tails and makes
  the VaR react to the current regime.

| 99 % backtest | Breaches (27.3 expected) | Kupiec p | Christoffersen p | Mean overshoot on breach days |
|---|---|---|---|---|
| Historical | 31 | 0.485 | 0.000 | 10.0k |
| MC Normal | 48 | 0.000 | 0.000 | 8.0k |
| MC EWMA | 61 | 0.000 | 0.013 | 4.7k |
| **FHS** | **33** | **0.288** | **0.007** | **3.7k** |

What this shows:

- **EWMA alone fixes the reaction speed, not the tails.** MC EWMA breaches too often, mostly in
  calm years.
- **FHS fixes both.** It has the right number of breaches, overshoots three times smaller, mostly
  green Basel zones, and it is accepted at 95 %. On 2020-03-12 its VaR was already 48k, against
  13.8k for Historical.
- **The cost is a volatile VaR:** from 6k to 83k within weeks.

![backtest EWMA](imgs/backtest_99_ewma.png)

### Phase 5b: Risk contributions and stress tests

**ES by asset (Euler allocation).** On the portfolio's tail scenarios, each asset is allocated its
average loss. The contributions add up exactly to the portfolio ES.

| 1d 99 % | Capital | Share of ES, history | Share of ES, today (FHS) |
|---|---|---|---|
| SPY | 40 % | 64 % | 48 % |
| EFA | 15 % | 21 % | 16 % |
| GLD | 15 % | 9 % | 26 % |
| TLT | 30 % | 6 % | 10 % |

Equities hold 55 % of the capital but carry 85 % of the tail risk, and TLT is the hedge. Today,
gold's share of the risk has almost tripled: its EWMA volatility is 1.69 % per day, against 1.03 %
on average.

![risk contributions](imgs/risk_contributions_1d.png)

**Stress tests** (`stress.py`), all on today's weights with holdings fixed:

- real crises replayed: China 2015, Q4 2018, Covid 2020, 2022, April 2025 tariffs;
- the worst real 1-day and 10-day periods;
- hand-made shocks;
- the Basel stressed VaR, i.e. the VaR of the worst 250-day window of history.

| Scenario | PnL |
|---|---|
| 2022 inflation and rates (equities **and** bonds down) | −244k (−24.4 %) |
| Hypothetical equity crash with bonds falling | −190k |
| Worst 10-day period (March 2020) | −167k |
| Covid crash 2020 (TLT +43k cushions) | −146k |
| Hypothetical equity crash with bonds rallying | −100k |

The same equity crash costs 100k or 190k depending on the bonds. The portfolio relies on a negative
stock–bond correlation, and no VaR estimated on the past captures a break in it. The stressed VaR
is 40.2k, 2.1 times the VaR of the last 250 days (19.1k).

![stress tests](imgs/stress_tests.png)


## Setup

Requires Python 3.10 or later (developed on 3.14).

```bash
git clone https://github.com/napoknot21/mc-portf-risk
```

```bash
cd mc-portf-risk
```
```python
python -m venv .venv
```

If using MacOS or Linux
```
source .venv/bin/activate
```

Otherwise for Windows
```
venv\Scripts\activate
```

Finally
```
pip install -r requirements.txt
```

## Usage

Run from the repository root:

```bash
python main.py                     # full pipeline, plots opened one by one
```

```bash
python main.py --no-show           # save the plots in imgs/ without opening them
```

```bash
python main.py --skip-backtest     # skip the rolling backtest (the slowest step)
```

```bash
python main.py --force-download    # download the prices again even if data/ is valid
```

The full pipeline takes about 25 s: the backtest about 15 s, the rest a few seconds. It prints the
risk tables, the contributions, the stress results and the backtest summary, and saves 9 figures
in `imgs/`.

## Tests

```bash
python -m pytest
```

45 tests run in about 6 s on synthetic prices, so they need neither `data/` nor the network
(the yfinance download is replaced by a stub). They check every building block against an
independent reference:

| File | Checks |
|---|---|
| `test_returns.py` | log returns and PnL against hand computations, bad prices and weights rejected, statistics of a normal sample |
| `test_risk.py` | VaR / ES on a known sample and against the normal closed form, risk table, ES contributions summing to the portfolio ES |
| `test_simulation.py` | each simulator reproduces its covariance, 10-day covariance = 10x, Student-t dof fit, EWMA against the RiskMetrics recursion, FHS rescaling, seed reproducibility |
| `test_backtest.py` | Kupiec reference value (250 days, 10 breaches: LR 12.955), Christoffersen detects clusters, **no look-ahead**: a crash on day k changes no forecast up to day k |
| `test_stress.py` | shock and crisis-window PnL against price changes, worst day, stressed VaR |
| `test_download.py` | file validation, and the CSV / XLSX / download fallback order in a temporary folder |


## Configuration

Everything is set in `src/config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `ACTIVE_WEIGHTS` | SPY 40, TLT 30, EFA 15, GLD 15 | portfolio; the tickers are also downloaded |
| `PORTFOLIO_VALUE_0`, `CURRENCY` | 1,000,000, USD | portfolio value |
| `CONFIDENCE_LEVELS`, `RISK_HORIZONS` | [0.95, 0.99], [1, 10] | VaR / ES levels and horizons (days) |
| `N_SIMULATIONS`, `RANDOM_SEED` | 100,000, 42 | Monte Carlo paths, reproducibility |
| `EWMA_LAMBDA` | 0.94 | EWMA decay |
| `BACKTEST_WINDOW`, `BACKTEST_N_SIMULATIONS` | 500, 10,000 | estimation window, paths per day |
| `STRESS_HISTORICAL_SCENARIOS` | 5 crises | `name: (start, end)` windows to replay |
| `STRESS_HYPOTHETICAL_SCENARIOS` | 5 shocks | `name: {ticker: simple return}` |
| `DATA_START_DATE`, `DATA_END_DATE` | 2014-01-01, 2026-11-05 | download range |

After changing the tickers or the dates, run with `--force-download`.

## Project structure

```
.
├── data                              # prices (created by download.py if missing)
│   ├── data.csv
│   └── data.xlsx
├── imgs                              # figures generated by main.py
│   ├── backtest_99.png
│   ├── backtest_99_ewma.png
│   ├── pnl_distributions_1d.png
│   ├── pnl_distributions_10d.png
│   ├── returns_histogram.png
│   ├── risk_comparison.png
│   ├── risk_contributions_1d.png
│   ├── stress_tests.png
│   └── var_convergence_1d.png
├── main.py                           # pipeline and command line options
├── pytest.ini                        # test settings
├── README.md
├── requirements.txt
├── src
│   ├── backtest.py                   # rolling forecasts, Kupiec / Christoffersen tests
│   ├── config.py                     # all settings
│   ├── data.py                       # CSV loading
│   ├── download.py                   # local file validation, yfinance download
│   ├── plots.py                      # all figures
│   ├── returns.py                    # log returns, portfolio PnL
│   ├── risk.py                       # VaR / ES, risk tables, convergence, ES contributions
│   ├── simulation.py                 # Monte Carlo engine (Normal, Student-t, Bootstrap, EWMA, FHS)
│   ├── stats.py                      # return statistics
│   └── stress.py                     # stress scenarios, stressed VaR
└── tests                             # pytest suite, synthetic data only
    ├── conftest.py                   # shared fixtures (synthetic prices)
    ├── test_backtest.py
    ├── test_download.py
    ├── test_returns.py
    ├── test_risk.py
    ├── test_simulation.py
    └── test_stress.py
```

## Limitations (To improve)

- **Currency:** PnL is in USD. A EUR investor would also carry EUR/USD risk, which is not modelled.
- **Fixed holdings:** no rebalancing or stop-loss over the horizon or during a stress scenario.
- **Hand-picked parameters:** the 500-day window and λ = 0.94 are set by hand. A GARCH model would
  estimate the reaction speed from the data.
- **Backtest noise:** with 10,000 paths per day, breach counts move by about ±3–4 between runs, and
  with ~27 expected breaches the Kupiec test has low power.
- **Past data only:** historical and simulated scenarios never exceed what the past contains, which
  is why the stress tests are there.
