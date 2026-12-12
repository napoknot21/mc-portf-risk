from __future__ import annotations

import os
import numpy as np
import polars as pl
import scipy.stats as stats
import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter, FuncFormatter
from typing import Optional, Dict

from src.config import PLOTS_DIRECTORY_ABS_PATH, N_SIMULATIONS


# =====================================================================================
# Style shared by the risk plots
# =====================================================================================
#
# One fixed color per method, identical in every figure (color follows the method,
# never its position). Categorical slots 1-4 of the reference palette, validated
# for colour-blind separation; Historical is the benchmark, so it stays neutral.
# Three of the colours are below 3:1 contrast on white: every series is therefore
# named directly on the plot (panel title or axis label), never by colour alone.

METHOD_COLORS = {

    "Historical" : "#4d4d4d",
    "MC Normal" : "#257de0",
    "MC Student-t" : "#f47230",
    "Bootstrap" : "#00b894",
    "Normal" : "#f2a600",
    "Normal √h" : "#f2a600",
    "MC EWMA" : "#ee7fac",
    "FHS" : "#008a17",

}

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e5e5e5"

# Thousands of EUR on the axes: 16_840 -> "16.8k"
KEUR_FORMATTER = FuncFormatter(lambda value, _ : f"{value / 1_000:,.0f}k")


def _style_axis (ax : plt.Axes, grid_axis : str = "y") -> None :
    """
    Recessive axes: no top/right spines, solid hairline grid behind the data.
    """
    for side in ("top", "right") :
        ax.spines[side].set_visible(False)

    for side in ("left", "bottom") :
        ax.spines[side].set_color(TEXT_SECONDARY)
        ax.spines[side].set_linewidth(0.8)

    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)

    return None


def _save_and_show (fig : plt.Figure, filename : str, save : bool, show : bool) -> None :
    """
    Save the figure in the plots directory, then show or close it.
    """
    if save :

        os.makedirs(PLOTS_DIRECTORY_ABS_PATH, exist_ok=True)
        path = os.path.join(PLOTS_DIRECTORY_ABS_PATH, filename)
        fig.savefig(path, dpi=150, facecolor="white")
        print(f"[+] Saved plot: {path}")

    if show :
        plt.show()

    else :
        plt.close(fig)

    return None


def plot_returns_histogram (
        
        pnl_df: Optional[pl.DataFrame] = None,
        statistics: Optional[Dict[str, float]] = None,

        portfolio_return_col: str = "Portfolio_Return",

        n_bins: int = 100,
        save: bool = True,
        show: bool = True,

    ) -> None :
    """
    Histogram of daily portfolio returns vs a normal with the same mean and vol,
    on a linear scale (the centre) and a log scale (the tails).
    """
    if pnl_df is None or pnl_df.is_empty() :

        print("[-] No PnL data available to plot histogram.")
        return None

    returns = pnl_df.select(pl.col(portfolio_return_col)).to_numpy().flatten()

    if not statistics :
        
        print("[-] No statistics available to plot histogram.")
        return None
 
    mu, sigma = statistics["mean_daily"], statistics["vol_daily"]

    # 2. Shared bins, so both panels are comparable
    bin_edges = np.linspace(returns.min(), returns.max(), n_bins + 1)
    one_day_density = 1.0 / (len(returns) * (bin_edges[1] - bin_edges[0]))  # height of a 1-day bar
    
    x = np.linspace(returns.min(), returns.max(), 500)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, log_scale in zip(axes, [False, True]):
        # 3. Observed vs normal
        ax.hist(returns, bins=bin_edges, density=True, alpha=0.55,
                label=f"Observed daily returns (n = {len(returns):,})")

        ax.plot(x, stats.norm.pdf(x, mu, sigma), lw=2,
                label=f"Normal N(μ, σ), σ = {sigma:.2%}")

        # 4. ±4σ markers: beyond them, a normal says "almost never"
        for k in (-4, 4):
            ax.axvline(mu + k * sigma, color="grey", ls=":", lw=1)

        # 5. Axes and titles
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Daily portfolio return")

        if log_scale :

            ax.set_yscale("log")
            ax.set_ylim(0.5 * one_day_density, 3 * stats.norm.pdf(mu, mu, sigma))
            
            ax.set_ylabel("Density (log scale)")
            ax.set_title("Log scale: the tails\n(dotted = ±4σ; lowest bars = a single day)")
        
        else :

            ax.set_ylabel("Density")
            ax.set_title("Linear scale: the centre of the distribution")
        
        ax.legend(loc="upper left", fontsize=9, frameon=False)
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"Daily portfolio returns vs normal  |  vol {statistics['vol_annual']:.1%}/yr, "
        f"skew {statistics['skew']:.2f}, excess kurtosis {statistics['excess_kurtosis']:.1f}")
    fig.tight_layout()

    # 6. Save
    _save_and_show(fig, "returns_histogram.png", save, show)

    return None


def plot_pnl_distributions (

        pnl_samples : Optional[Dict[str, np.ndarray]] = None,
        risk_df : Optional[pl.DataFrame] = None,

        horizon_days : int = 1,
        alpha : float = 0.99,

        n_bins : int = 120,
        clip_quantile : float = 0.0005,

        save : bool = True,
        show : bool = True

    ) -> None :
    """
    One panel per method (Historical, MC Normal, MC Student-t, Bootstrap, MC EWMA, FHS):
    histogram of the PnL over the horizon, the loss tail beyond the VaR highlighted,
    VaR and ES marked and labelled. Shared axes, so the panels compare directly.

    The x-axis is clipped to the [0.05%, 99.95%] quantiles of all samples together,
    otherwise a handful of extreme Student-t paths squash everything else.
    """
    if not pnl_samples :

        print("[-] No PnL samples available to plot distributions.")
        return None

    if risk_df is None or risk_df.is_empty() :

        print("[-] No risk table available to plot distributions.")
        return None

    methods = [method for method in METHOD_COLORS if method in pnl_samples]

    all_pnl = np.concatenate([pnl_samples[method] for method in methods])
    x_min, x_max = np.quantile(all_pnl, [clip_quantile, 1.0 - clip_quantile])
    bin_edges = np.linspace(x_min, x_max, n_bins + 1)

    n_cols = int(np.ceil(len(methods) / 2))
    fig, axes = plt.subplots(2, n_cols, figsize=(5.2 * n_cols, 7), sharex=True, sharey=True, squeeze=False)

    for ax in axes.flat[len(methods):] :
        ax.set_visible(False)

    for ax, method in zip(axes.flat, methods) :

        pnl = pnl_samples[method]
        color = METHOD_COLORS[method]

        row = risk_df.filter((pl.col("Method") == method) & (pl.col("Confidence") == alpha)).row(0, named=True)
        var, es = row["VaR"], row["ES"]

        # Same weight per observation in both histograms, so the tail bars sit
        # exactly on top of the full ones: weight = 1 / (n * bin width) -> density
        weight = 1.0 / (len(pnl) * (bin_edges[1] - bin_edges[0]))
        tail = pnl[pnl <= -var]

        # Whole distribution, light ; loss tail beyond the VaR, full colour
        ax.hist(pnl, bins=bin_edges, weights=np.full(len(pnl), weight), color=color, alpha=0.30, linewidth=0)
        ax.hist(tail, bins=bin_edges, weights=np.full(len(tail), weight), color=color, alpha=1.0, linewidth=0)

        # Labels to the right of each line (inside the plot even for a far-left ES),
        # on a white box so the VaR line can cross the ES label without hiding it
        for value, label, height in ((-var, f"VaR {var / 1_000:,.1f}k", 0.92), (-es, f"ES {es / 1_000:,.1f}k", 0.80)) :

            ax.axvline(value, color=TEXT_PRIMARY, linewidth=1.2, zorder=3)
            ax.annotate(label, xy=(value, height), xycoords=ax.get_xaxis_transform(),
                        xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=9, color=TEXT_PRIMARY, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))

        n_label = f"{len(pnl):,} real {'days' if horizon_days == 1 else 'windows'}" if method == "Historical" \
            else f"{len(pnl):,} simulated paths"

        ax.set_title(f"{method}  ·  {n_label}", loc="left", fontsize=11, color=TEXT_PRIMARY)
        ax.xaxis.set_major_formatter(KEUR_FORMATTER)
        _style_axis(ax)

    # Log scale: the tail (a few % of the mass) is the point of the figure,
    # on a linear scale it is a flat line. Lowest visible level ~ a single path.
    one_path = 1.0 / (max(len(pnl_samples[method]) for method in methods) * (bin_edges[1] - bin_edges[0]))
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylim(bottom=one_path)

    for ax in axes[1] :
        ax.set_xlabel(f"{horizon_days}-day PnL (EUR)", color=TEXT_SECONDARY)

    for ax in axes[:, 0] :
        ax.set_ylabel("Density (log scale)", color=TEXT_SECONDARY)

    fig.suptitle(
        f"{horizon_days}-day portfolio PnL by method, {alpha:.0%} VaR and ES  "
        f"(dark bars = losses beyond the VaR)",
        x=0.01, ha="left", fontsize=13, color=TEXT_PRIMARY,
    )
    fig.text(0.01, 0.005, f"x-axis clipped to the {clip_quantile:.2%}–{1 - clip_quantile:.2%} quantiles of all samples.",
             fontsize=8, color=TEXT_SECONDARY)

    fig.tight_layout(rect=(0, 0.02, 1, 1))
    _save_and_show(fig, f"pnl_distributions_{horizon_days}d.png", save, show)

    return None


def plot_var_convergence (

        convergence_df : Optional[pl.DataFrame] = None,
        risk_df : Optional[pl.DataFrame] = None,

        alpha : float = 0.99,
        horizon_days : int = 1,

        save : bool = True,
        show : bool = True

    ) -> None :
    """
    One panel per simulated method: median VaR and its 5%-95% band across repeated
    runs, against the number of simulations N (log scale). The band is the Monte Carlo
    error; it narrows like 1 / sqrt(N). Reference lines: historical VaR on every panel,
    and the closed-form normal VaR on the MC Normal panel (its exact limit).
    """
    if convergence_df is None or convergence_df.is_empty() :

        print("[-] No convergence data available to plot.")
        return None

    if risk_df is None or risk_df.is_empty() :

        print("[-] No risk table available to plot convergence.")
        return None

    def reference_var (method : str) -> Optional[float] :

        rows = risk_df.filter((pl.col("Method") == method) & (pl.col("Confidence") == alpha))
        return rows["VaR"][0] if rows.height else None

    historical_var = reference_var("Historical")
    normal_var = reference_var("Normal")

    methods = convergence_df["Method"].unique(maintain_order=True).to_list()
    fig, axes = plt.subplots(1, len(methods), figsize=(13, 4.5), sharey=True)

    for ax, method in zip(np.atleast_1d(axes), methods) :

        data = convergence_df.filter(pl.col("Method") == method).sort("N_sims")
        n = data["N_sims"].to_numpy()
        color = METHOD_COLORS[method]

        ax.fill_between(n, data["VaR_p05"].to_numpy(), data["VaR_p95"].to_numpy(), color=color, alpha=0.20, linewidth=0)
        ax.plot(n, data["VaR_median"].to_numpy(), color=color, linewidth=2, marker="o", markersize=5)

        references = [(historical_var, "Historical")]

        if method == "MC Normal" :
            references.append((normal_var, "Closed-form normal"))

        for value, label in references :

            if value is None :
                continue

            ax.axhline(value, color=METHOD_COLORS["Historical" if label == "Historical" else "Normal"], linewidth=1.2)
            # Historical label on the left above its line ; closed-form label on the
            # right below its line, where the band is narrow and hides nothing
            is_historical = label == "Historical"

            ax.annotate(f"{label} {value / 1_000:,.1f}k", xy=(0.02 if is_historical else 0.86, value),
                        xycoords=ax.get_yaxis_transform(),
                        xytext=(0, 4 if is_historical else -8), textcoords="offset points",
                        ha="left" if is_historical else "right", va="bottom" if is_historical else "top",
                        fontsize=8.5, color=TEXT_PRIMARY,
                        zorder=4, bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))

        ax.axvline(N_SIMULATIONS, color=TEXT_SECONDARY, linewidth=0.8)
        ax.text(N_SIMULATIONS, 0.02, f" N used = {N_SIMULATIONS:,} ", transform=ax.get_xaxis_transform(),
                ha="right", fontsize=8, color=TEXT_SECONDARY)

        last = data.row(-1, named=True)
        half_width = (last["VaR_p95"] - last["VaR_p05"]) / 2

        ax.set_title(f"{method}  ·  ±{half_width / 1_000:,.2f}k at N = {last['N_sims']:,}",
                     loc="left", fontsize=11, color=TEXT_PRIMARY)
        ax.set_xscale("log")
        ax.set_xlabel("Number of simulations N (log scale)", color=TEXT_SECONDARY)
        ax.yaxis.set_major_formatter(KEUR_FORMATTER)
        _style_axis(ax, grid_axis="both")

    np.atleast_1d(axes)[0].set_ylabel(f"{horizon_days}-day {alpha:.0%} VaR (EUR)", color=TEXT_SECONDARY)

    fig.suptitle(
        f"Monte Carlo {alpha:.0%} VaR vs number of simulations  "
        f"(line = median, band = 5%–95% over repeated runs)",
        x=0.01, ha="left", fontsize=13, color=TEXT_PRIMARY,
    )

    fig.tight_layout()
    _save_and_show(fig, f"var_convergence_{horizon_days}d.png", save, show)

    return None


def plot_risk_comparison (

        risk_tables : Optional[Dict[int, pl.DataFrame]] = None,
        alpha : float = 0.99,

        save : bool = True,
        show : bool = True

    ) -> None :
    """
    One panel per horizon, one row per method: VaR (hollow dot) and ES (filled dot)
    joined by a line, values labelled. The gap between the two dots shows how much
    worse the average tail loss is than the VaR threshold.

    Args:
        risk_tables : horizon in days -> risk table from risk.compute_risk_table
    """
    if not risk_tables :

        print("[-] No risk tables available to plot the comparison.")
        return None

    horizons = sorted(risk_tables)
    n_methods = max(risk_tables[h]["Method"].n_unique() for h in horizons)
    fig, axes = plt.subplots(1, len(horizons), figsize=(13, 1.5 + 0.55 * n_methods))

    for ax, horizon_days in zip(np.atleast_1d(axes), horizons) :

        data = risk_tables[horizon_days].filter(pl.col("Confidence") == alpha)
        methods = [method for method in METHOD_COLORS if method in data["Method"].to_list()]

        for y, method in enumerate(reversed(methods)) :

            row = data.filter(pl.col("Method") == method).row(0, named=True)
            color = METHOD_COLORS[method]

            ax.plot([row["VaR"], row["ES"]], [y, y], color=color, linewidth=2, zorder=2)
            ax.scatter(row["VaR"], y, s=70, facecolor="white", edgecolor=color, linewidth=2, zorder=3)
            ax.scatter(row["ES"], y, s=70, color=color, edgecolor="white", linewidth=2, zorder=3)

            ax.text(row["VaR"], y + 0.22, f"{row['VaR'] / 1_000:,.1f}k", ha="center", fontsize=8.5, color=TEXT_SECONDARY)
            ax.text(row["ES"], y + 0.22, f"{row['ES'] / 1_000:,.1f}k", ha="center", fontsize=8.5, color=TEXT_PRIMARY)

        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(list(reversed(methods)), color=TEXT_PRIMARY, fontsize=10)
        ax.set_ylim(-0.6, len(methods) - 0.3)

        ax.set_title(f"{horizon_days}-day horizon", loc="left", fontsize=11, color=TEXT_PRIMARY)
        ax.set_xlabel("Loss (EUR)", color=TEXT_SECONDARY)
        ax.xaxis.set_major_formatter(KEUR_FORMATTER)
        _style_axis(ax, grid_axis="x")

    legend_handles = [

        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="white",
                   markeredgecolor=TEXT_SECONDARY, markeredgewidth=2, label=f"VaR {alpha:.0%}"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=TEXT_SECONDARY, label=f"ES {alpha:.0%}"),

    ]

    fig.legend(handles=legend_handles, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"{alpha:.0%} VaR and ES by method (portfolio of 1M EUR)",
                 x=0.01, ha="left", fontsize=13, color=TEXT_PRIMARY)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_and_show(fig, "risk_comparison.png", save, show)

    return None

# Status colours (Basel traffic light, breaches). Reserved for states, never for a
# method; always shown with a text label, never colour alone.
STATUS_GOOD = "#0aac23"
STATUS_WARNING = "#fbb315"
STATUS_CRITICAL = "#dc3c3d"


def plot_backtest (

        backtest_df : Optional[pl.DataFrame] = None,
        summary_df : Optional[pl.DataFrame] = None,

        alpha : float = 0.99,
        basel_window : int = 250,

        methods : Optional[list] = None,
        filename_suffix : str = "",
        reference_method : Optional[str] = None,

        date_column_name : str = "Date",

        save : bool = True,
        show : bool = True

    ) -> None :
    """
    Args:
        methods : methods to draw (default: all of the backtest)
        filename_suffix : appended to the file name, e.g. "_ewma" -> backtest_99_ewma.png
        reference_method : drawn in the Basel panel only, as a benchmark (no PnL panel)

    Top panels, one per method: realised daily PnL (grey), the VaR forecast made
    the day before (method colour, drawn as a loss line), breaches marked in red.

    Bottom panel: number of breaches over the last `basel_window` days for each
    method, on the Basel traffic-light zones (99% VaR, 250 days):
    green 0-4, yellow 5-9, red 10+ breaches.
    """
    if backtest_df is None or backtest_df.is_empty() :

        print("[-] No backtest results available to plot.")
        return None

    data = backtest_df.filter(pl.col("Confidence") == alpha).sort(date_column_name)

    if data.is_empty() :

        print(f"[-] No backtest results at {alpha:.0%} to plot.")
        return None

    available = data["Method"].unique().to_list()
    methods = [method for method in METHOD_COLORS if method in available and (methods is None or method in methods)]
    basel_methods = ([reference_method] if reference_method in available else []) + methods

    fig, axes = plt.subplots(len(methods) + 1, 1, figsize=(13, 2.4 * len(methods) + 3.2), sharex=True,
                             gridspec_kw={"height_ratios" : [1] * len(methods) + [1.3]})

    # Same PnL scale on every method panel, so the VaR lines compare directly
    for ax in axes[1:-1] :
        ax.sharey(axes[0])

    # ---- One panel per method: PnL, -VaR, breaches
    for ax, method in zip(axes[:-1], methods) :

        rows = data.filter(pl.col("Method") == method)
        dates = rows[date_column_name].to_numpy()
        breaches = rows["Breach"].to_numpy()
        pnl = rows["PnL"].to_numpy()

        ax.plot(dates, pnl, color="#b3b3b3", linewidth=0.6, zorder=1)
        ax.plot(dates, -rows["VaR"].to_numpy(), color=METHOD_COLORS[method], linewidth=1.5, zorder=2)
        ax.scatter(dates[breaches], pnl[breaches], s=22, marker="v", color=STATUS_CRITICAL,
                   edgecolor="white", linewidth=0.6, zorder=3)

        title = f"{method}  ·  {int(breaches.sum())} breaches"

        if summary_df is not None :

            stats_row = summary_df.filter((pl.col("Method") == method) & (pl.col("Confidence") == alpha))

            if stats_row.height :

                row = stats_row.row(0, named=True)
                title += f" ({row['Expected']:.1f} expected)  ·  Kupiec p = {row['p_POF']:.3f}  ·  " \
                         f"Christoffersen p = {row['p_IND']:.3f}  ·  {row['Verdict'].lower()}"

        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT_PRIMARY)
        ax.yaxis.set_major_formatter(KEUR_FORMATTER)
        ax.set_ylabel("PnL (EUR)", color=TEXT_SECONDARY, fontsize=9)
        _style_axis(ax)

    # ---- Rolling breach count on the Basel zones
    ax = axes[-1]

    counts = (
        data.select(date_column_name, "Method", "Breach")
        .with_columns(pl.col("Breach").cast(pl.Int32).rolling_sum(basel_window).over("Method").alias("Count"))
        .drop_nulls("Count")
    )

    y_max = max(12, int(counts["Count"].max()) + 2)

    for low, high, color, label in ((0, 4.5, STATUS_GOOD, "green zone (0-4)"),
                                    (4.5, 9.5, STATUS_WARNING, "yellow zone (5-9)"),
                                    (9.5, y_max, STATUS_CRITICAL, "red zone (10+)")) :

        ax.axhspan(low, high, color=color, alpha=0.12, linewidth=0, zorder=0)
        ax.text(0.005, (low + min(high, y_max)) / 2, label, transform=ax.get_yaxis_transform(),
                va="center", fontsize=8.5, color=TEXT_SECONDARY)

    for method in basel_methods :

        rows = counts.filter(pl.col("Method") == method)
        is_reference = method == reference_method
        ax.plot(rows[date_column_name].to_numpy(), rows["Count"].to_numpy(), color=METHOD_COLORS[method],
                linewidth=1.2 if is_reference else 1.6, linestyle="--" if is_reference else "-",
                label=f"{method} (reference)" if is_reference else method)

    ax.set_ylim(0, y_max)
    ax.set_ylabel(f"Breaches, last {basel_window} days", color=TEXT_SECONDARY, fontsize=9)
    ax.set_title(f"Basel traffic light: breaches over the last {basel_window} days "
                 f"(expected {basel_window * (1 - alpha):.1f})", loc="left", fontsize=10.5, color=TEXT_PRIMARY)
    ax.legend(loc="upper right", ncol=len(basel_methods), frameon=False, fontsize=9)
    _style_axis(ax)

    fig.suptitle(
        f"Backtest of the 1-day {alpha:.0%} VaR, forecast each day from the previous days only  "
        f"(grey = realised PnL, line = -VaR, red ▼ = breach)",
        x=0.01, ha="left", fontsize=12.5, color=TEXT_PRIMARY,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.98))
    _save_and_show(fig, f"backtest_{int(round(alpha * 100))}{filename_suffix}.png", save, show)

    return None


def plot_risk_contributions (

        contributions_df : Optional[pl.DataFrame] = None,

        alpha : float = 0.99,
        horizon_days : int = 1,

        save : bool = True,
        show : bool = True

    ) -> None :
    """
    One panel per method: for each asset, its share of the capital (light bar) next to
    its share of the portfolio ES (method colour). An asset whose ES bar is longer than
    its capital bar adds more risk than its weight suggests; a hedge has a short ES bar.
    """
    if contributions_df is None or contributions_df.is_empty() :

        print("[-] No risk contributions available to plot.")
        return None

    methods = contributions_df["Method"].unique(maintain_order=True).to_list()
    fig, axes = plt.subplots(1, len(methods), figsize=(6.5 * len(methods), 4.2), sharex=True, squeeze=False)

    captions = {"Historical" : "12 years of real days, same weight each",
                "FHS" : "today's EWMA volatility, real shocks"}

    for ax, method in zip(axes[0], methods) :

        data = contributions_df.filter(pl.col("Method") == method)
        assets = data["Asset"].to_list()[::-1]
        y = np.arange(len(assets))
        height = 0.36

        weights = data["Weight"].to_numpy()[::-1]
        shares = data["Share"].to_numpy()[::-1]

        ax.barh(y + height / 2, weights, height=height, color="#d0d0d0", edgecolor="white", linewidth=1, label="share of capital")
        ax.barh(y - height / 2, shares, height=height, color=METHOD_COLORS[method], edgecolor="white", linewidth=1,
                label=f"share of {alpha:.0%} ES")

        for yi, weight, share in zip(y, weights, shares) :

            ax.text(weight + 0.008, yi + height / 2, f"{weight:.0%}", va="center", fontsize=8.5, color=TEXT_SECONDARY)
            ax.text(max(share, 0) + 0.008, yi - height / 2, f"{share:.0%}", va="center", fontsize=9, color=TEXT_PRIMARY)

        es_total = data["Component_ES"].sum()
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(assets, fontsize=10, color=TEXT_PRIMARY)
        ax.set_title(f"{method}  ·  ES {es_total / 1_000:,.1f}k  ·  {captions.get(method, '')}",
                     loc="left", fontsize=10.5, color=TEXT_PRIMARY)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Share of the portfolio", color=TEXT_SECONDARY)
        _style_axis(ax, grid_axis="x")

    max_share = max(contributions_df["Share"].max(), contributions_df["Weight"].max())
    axes[0, 0].set_xlim(min(0.0, contributions_df["Share"].min() - 0.05), max_share + 0.1)

    handles = [plt.Rectangle((0, 0), 1, 1, color="#d0d0d0"),
               plt.Rectangle((0, 0), 1, 1, color=TEXT_SECONDARY)]
    fig.legend(handles, ["share of capital (weight)", f"share of the {alpha:.0%} ES (colour = method)"],
               loc="upper right", ncol=2, frameon=False, fontsize=9)

    fig.suptitle(f"Where the {horizon_days}-day {alpha:.0%} ES comes from, by asset (Euler allocation)",
                 x=0.01, ha="left", fontsize=13, color=TEXT_PRIMARY)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save_and_show(fig, f"risk_contributions_{horizon_days}d.png", save, show)

    return None


def plot_stress_tests (

        stress_df : Optional[pl.DataFrame] = None,
        risk_df : Optional[pl.DataFrame] = None,

        alpha : float = 0.99,
        horizon_days : int = 10,

        save : bool = True,
        show : bool = True

    ) -> None :
    """
    Portfolio PnL in each stress scenario (one bar each, grouped by type), with the
    historical `horizon_days` VaR and ES as reference lines: how far beyond the
    "1 in 100" loss each crisis goes.
    """
    if stress_df is None or stress_df.is_empty() :

        print("[-] No stress results available to plot.")
        return None

    groups = [("Historical", "Real crises, replayed on today's weights"),
              ("Worst window", "Worst real periods of the history"),
              ("Hypothetical", "Hand-made instant shocks")]

    labels, values, positions, headers = [], [], [], []
    y = 0.0

    for kind, header in groups :

        data = stress_df.filter(pl.col("Type") == kind)

        if data.is_empty() :
            continue

        headers.append((y, header))
        y += 0.9

        for row in data.iter_rows(named=True) :

            days = f"  ({row['Days']} days)" if row["Days"] is not None and kind == "Historical" else ""
            labels.append(f"{row['Scenario']}{days}")
            values.append(row["PnL"])
            positions.append(y)
            y += 1.0

        y += 0.5

    positions = -np.array(positions)       # first scenario on top
    values = np.array(values)

    fig, ax = plt.subplots(figsize=(12, 0.42 * len(values) + 2.2))

    ax.barh(positions, values, height=0.68, color="#8c8c8c", edgecolor="white", linewidth=1)

    for yi, value in zip(positions, values) :

        ax.text(value - abs(values).max() * 0.01 if value < 0 else value + abs(values).max() * 0.01, yi,
                f"{value / 1_000:,.0f}k",
                va="center", ha="right" if value < 0 else "left", fontsize=9, color=TEXT_PRIMARY)

    for yh, header in headers :
        ax.text(0.0, -yh, header, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=10, color=TEXT_PRIMARY, fontweight="bold")

    # Reference: historical VaR and ES over the same kind of horizon
    if risk_df is not None and not risk_df.is_empty() :

        rows = risk_df.filter((pl.col("Method") == "Historical") & (pl.col("Confidence") == alpha))

        if rows.height :

            row = rows.row(0, named=True)

            # ES label to the left of its line (room), VaR label to the right of its line (short)
            for value, text, side in ((row["ES"], f"historical {horizon_days}-day {alpha:.0%} ES  {row['ES'] / 1_000:,.0f}k", -1),
                                      (row["VaR"], f"VaR  {row['VaR'] / 1_000:,.0f}k", 1)) :

                ax.axvline(-value, color=TEXT_PRIMARY, linewidth=1.1, linestyle="--", zorder=3)
                ax.annotate(text, xy=(-value, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(4 * side, -2),
                            textcoords="offset points", ha="left" if side > 0 else "right", va="top",
                            fontsize=8.5, color=TEXT_PRIMARY,
                            bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))

    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=9.5, color=TEXT_PRIMARY)
    ax.set_ylim(positions.min() - 0.8, 0.9)
    ax.set_xlim(min(values.min() * 1.15, 0), max(values.max() * 1.15, 0) + abs(values).max() * 0.02)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.xaxis.set_major_formatter(KEUR_FORMATTER)
    ax.set_xlabel("Portfolio PnL over the scenario (EUR, 1M portfolio)", color=TEXT_SECONDARY)
    _style_axis(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.suptitle("Stress tests: portfolio PnL if each crisis happened to today's portfolio",
                 x=0.01, ha="left", fontsize=13, color=TEXT_PRIMARY)
    fig.text(0.01, 0.01, "Holdings fixed during the scenario. Crises last from 1 day to 9 months: "
             "the VaR / ES lines (10 days) are a scale, not a like-for-like comparison.",
             fontsize=8, color=TEXT_SECONDARY)

    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    _save_and_show(fig, "stress_tests.png", save, show)

    return None
