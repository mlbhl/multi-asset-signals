"""
charts.py — Signal portfolio charts

Charts (saved to results/<source>/chart_<name>_YYYYMMDD.png):
  frontier  ex-post efficient frontier vs. assets and long-only strategies
  comb      the combined portfolio and its signals: cumulative returns, latest
            weights, and long-only allocation by asset group over time

The latest weights name the month to hold them in and the last price date they
are based on. The optimised portfolio has its own charts in optimized_port.py.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator, PercentFormatter

from src.config import ASSET_GROUPS, DEFAULT_CONFIG, ModelConfig, RESULTS_DIR
from src.performance import rebase
from src.portfolio import generate_results


SIGNAL_NAMES = {
    'mom': 'Momentum', 'rev': 'Reversal', 'seas': 'Seasonality',
    'ftrd': 'Fast Trend', 'strd': 'Slow Trend', 'comb': 'Combined',
}

INK, INK_2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
GROUP_COLORS = dict(zip(ASSET_GROUPS, ['#257de0', '#f47230', '#00b894']))
ASSET_COLORS = {a: GROUP_COLORS[g] for g, members in ASSET_GROUPS.items() for a in members}
SIGNAL_COLORS = {   # kept apart from the asset group colours
    'mom': '#7b4bd1', 'rev': '#008a17', 'seas': '#ec4647', 'ftrd': '#d6338a', 'strd': '#9a6b00',
}

STYLE = {
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK_2, 'axes.titlecolor': INK,
    'axes.titlelocation': 'left', 'axes.titlesize': 11, 'axes.axisbelow': True,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.8,
    'xtick.color': INK_2, 'ytick.color': INK_2, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'text.color': INK, 'legend.frameon': False, 'legend.fontsize': 9,
}


# ============================================================
# Helpers
# ============================================================
def weight_label(data: dict) -> str:
    """Month in which to hold the latest weights, and the price date behind them."""
    month  = data['ret'].index[-1].to_period('M') + 1
    status = ', provisional' if data['provisional'] else ''
    return f"for {month} (prices to {data['signal_date']:%Y-%m-%d}{status})"


def _group_legend(target, extra: list = (), **kwargs) -> None:
    handles = [Patch(color=c, label=g) for g, c in GROUP_COLORS.items()]
    target.legend(handles=[*handles, *extra], **kwargs)


def percent_axis(ax: plt.Axes) -> None:
    """Whole-percent y labels, on steps that need no rounding (1, 2, 5, 10 …)."""
    ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def _symmetric_limit(values) -> float:
    return float(np.nanmax(np.abs(np.asarray(values, dtype=float)))) * 1.15


def _label_points(
    ax: plt.Axes,
    points: list[tuple[float, float, str]],
    line: np.ndarray,
) -> None:
    """Label scatter points, trying positions around each one until the label
    clears the other labels, the points, and the line."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    marks    = ax.transData.transform([(x, y) for x, y, _ in points] + [tuple(p) for p in line])
    placed   = []
    offsets  = [(r * dx, r * dy) for r in (7, 14, 22)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))]

    for x, y, text in points:
        for dx, dy in offsets:
            label = ax.annotate(
                text, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=9,
                ha='left' if dx > 0 else 'right' if dx < 0 else 'center',
                va='bottom' if dy > 0 else 'top' if dy < 0 else 'center',
            )
            box = label.get_window_extent(renderer)
            if not (any(box.overlaps(b) for b in placed)
                    or any(box.padded(3).contains(*m) for m in marks)):
                break
            label.remove()
        else:   # no free position: fall back to the first one
            label = ax.annotate(text, (x, y), xytext=offsets[0],
                                textcoords='offset points', fontsize=9, va='center')
            box = label.get_window_extent(renderer)
        placed.append(box)


# ============================================================
# Efficient frontier
# ============================================================
def efficient_frontier(
    mu: np.ndarray, sigma: np.ndarray, n_points: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Long-only, fully invested frontier.

    mu must be excess returns, so the max-Sharpe portfolio needs no further
    risk-free adjustment.

    Returns
    -------
    w_minvar, w_sharpe : portfolio weights
    frontier           : (n_points, 2) array of (volatility, mean)
    """
    n    = len(mu)
    root = np.linalg.cholesky(sigma).T

    def _min_risk(constraints) -> np.ndarray:
        w = cp.Variable(n, nonneg=True)
        cp.Problem(cp.Minimize(cp.sum_squares(root @ w)), constraints(w)).solve()
        if w.value is None:
            raise RuntimeError('Frontier optimisation failed')
        return w.value

    w_minvar = _min_risk(lambda w: [cp.sum(w) == 1])
    w_sharpe = _min_risk(lambda w: [mu @ w == 1])     # scale-free form
    w_sharpe = w_sharpe / w_sharpe.sum()

    # Stop just short of max(mu), where the feasible set shrinks to one asset
    targets  = np.linspace(mu @ w_minvar, mu.max() * (1 - 1e-6), n_points)
    frontier = []
    for target in targets:
        w = _min_risk(lambda w: [cp.sum(w) == 1, mu @ w == target])
        frontier.append((np.sqrt(w @ sigma @ w), target))
    return w_minvar, w_sharpe, np.array(frontier)


def plot_frontier(price: pd.DataFrame, portfolios_lo: dict[str, pd.Series]) -> plt.Figure:
    """Assets and long-only strategies (after costs) over their common sample."""
    asset_ret = price.pct_change().dropna()
    strat_ret = pd.DataFrame(portfolios_lo).pct_change().dropna()
    start     = max(asset_ret.index[0], strat_ret.index[0])
    asset_ret, strat_ret = asset_ret[start:], strat_ret[start:]

    mu, sigma = asset_ret.mean().values * 12, asset_ret.cov().values * 12
    w_minvar, w_sharpe, frontier = efficient_frontier(mu, sigma)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.grid(True, axis='both')
    ax.plot(frontier[:, 0], frontier[:, 1], color=INK_2, linewidth=2, zorder=2,
            label='Efficient frontier (ex-post)')

    points = []
    for w, name in ((w_minvar, 'Min variance'), (w_sharpe, 'Max Sharpe')):
        x, y = np.sqrt(w @ sigma @ w), mu @ w
        ax.scatter(x, y, s=70, color='white', edgecolor=INK, linewidth=1.5, zorder=4)
        points.append((x, y, name))

    vols, means = strat_ret.std() * np.sqrt(12), strat_ret.mean() * 12
    ax.scatter(vols, means, s=60, marker='D', color=INK, edgecolor='white', linewidth=1,
               zorder=4, label='Strategy (long-only, after costs)')
    names   = {**SIGNAL_NAMES, 'bm': 'Benchmark'}
    points += [(vols[k], means[k], names[k]) for k in strat_ret.columns]

    vols = asset_ret.std() * np.sqrt(12)
    for group, members in ASSET_GROUPS.items():
        ax.scatter(vols[members], asset_ret[members].mean() * 12, s=60, zorder=3,
                   color=GROUP_COLORS[group], edgecolor='white', linewidth=1, label=group)
    points += [(vols[a], m, a) for a, m in zip(price.columns, mu)]

    ax.set_xlim(left=0)
    ax.set_xlabel('Volatility (annualised)')
    ax.set_ylabel('Mean excess return (annualised)')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(f'Efficient frontier, {start:%Y-%m} to {asset_ret.index[-1]:%Y-%m}')
    ax.legend(loc='upper left')
    fig.tight_layout()
    _label_points(ax, points, frontier)
    return fig


# ============================================================
# Combined portfolio
# ============================================================
def draw_allocation(ax: plt.Axes, weights: pd.DataFrame) -> None:
    """Stack the total weight of each asset group over time."""
    groups = pd.DataFrame({g: weights[m].sum(axis=1) for g, m in ASSET_GROUPS.items()})
    ax.stackplot(groups.index, groups.T.values, labels=groups.columns,
                 colors=[GROUP_COLORS[g] for g in groups], edgecolor='white', linewidth=1.5)
    ax.set_xlim(groups.index[0], groups.index[-1])
    ax.set_ylim(0, groups.sum(axis=1).max() * 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel('Weight')


def _plot_index(ax: plt.Axes, portfolios: pd.DataFrame, start: str | None, name: str) -> None:
    """Cumulative index of the signals, their combination and the benchmark, if any."""
    index = rebase(portfolios, start)
    for key in index:
        if key == 'bm':
            style = dict(color=INK_2, linewidth=1.5, linestyle=(0, (4, 2)), zorder=1.5)
        elif key == 'comb':
            style = dict(color=INK, linewidth=2.2, zorder=3)
        else:
            style = dict(color=SIGNAL_COLORS[key], linewidth=1.5)
        ax.plot(index.index, index[key], label={**SIGNAL_NAMES, 'bm': 'Benchmark'}[key], **style)
    ax.set_xlim(index.index[0], index.index[-1])
    ax.yaxis.set_major_formatter('{x:,.0f}')
    ax.set_title(f'{name}, {index.index[0]:%Y-%m} = 1,000')


def plot_comb(
    weights_ls: dict[str, pd.DataFrame],
    weights_lo: dict[str, pd.DataFrame],
    portfolios_ls: dict[str, pd.Series],
    portfolios_lo: dict[str, pd.Series],
    signals: tuple[str, ...],
    label: str,
    alloc_start: str,
) -> plt.Figure:
    """
    Combined portfolio and the signals behind it: cumulative returns, latest
    weights, and long-only allocation by asset group.

    The long-only allocation is not fixed at 100%: the trend signals let the net
    position vary over time.
    """
    names = [*signals, 'comb']
    asof  = weights_lo['comb'].index[-1]

    fig = plt.figure(figsize=(14, 18), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.1)
    top, mid, low = fig.subfigures(3, 1, height_ratios=[7.5, 6.5, 4])

    # Cumulative returns: whole sample (log scale) and the last three years
    axs    = top.subplots(2, 2)
    recent = str(asof.year - 3)
    for row, name, portfolios, keys in (
        (axs[0], 'Long-only', portfolios_lo, [*names, 'bm']),
        (axs[1], 'Long-short', portfolios_ls, names),
    ):
        index = pd.DataFrame({k: portfolios[k] for k in keys}).dropna()
        _plot_index(row[0], index, None, f'{name} (log scale)')
        row[0].set_yscale('log')
        row[0].yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
        row[0].yaxis.set_major_formatter('{x:,.0f}')
        row[0].yaxis.set_minor_locator(NullLocator())
        _plot_index(row[1], index, recent, name)
    top.suptitle('Cumulative excess return after costs', x=0.01, ha='left')
    top.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper right', ncol=len(names) + 1)

    # Latest weights: long-only above, long-short below
    axs = mid.subplots(2, len(names), sharex=True, sharey='row')
    for row, weights in zip(axs, (weights_lo, weights_ls)):
        latest = pd.DataFrame({s: weights[s].loc[asof] for s in names})
        for ax, sig in zip(row, names):
            ax.bar(latest.index, latest[sig], width=0.7,
                   color=[ASSET_COLORS[a] for a in latest.index])
            ax.axhline(0, color=AXIS, linewidth=1)
            ax.set_title(SIGNAL_NAMES[sig])
            ax.tick_params(axis='x', rotation=90)
        limit = _symmetric_limit(latest)
        row[0].set_ylim(0 if weights is weights_lo else -limit, limit)
        percent_axis(row[0])
    for ax in axs[0]:
        x = np.arange(len(weights_lo['bm'].columns))
        ax.hlines(weights_lo['bm'].loc[asof], x - 0.42, x + 0.42, color=INK, linewidth=1.5)
    axs[0, 0].set_ylabel('Long-only weight')
    axs[1, 0].set_ylabel('Long-short weight')
    mid.suptitle(f'Weights {label}', x=0.01, ha='left')
    _group_legend(mid, extra=[Line2D([], [], color=INK, linewidth=1.5, label='Benchmark')],
                  loc='upper right', ncol=4)

    # Long-only allocation over time
    ax = low.subplots()
    draw_allocation(ax, weights_lo['comb'][alloc_start:])
    ax.axhline(1, color=INK, linewidth=1.5, linestyle=(0, (5, 3)), label='100% invested')
    low.suptitle('Combined long-only allocation by asset group', x=0.01, ha='left')
    low.legend(*ax.get_legend_handles_labels(), loc='upper right', ncol=4)
    return fig


# ============================================================
# Main
# ============================================================
def run(
    data: dict,
    config: ModelConfig = DEFAULT_CONFIG,
    alloc_start: str | None = None,
    out_dir: Path = RESULTS_DIR,
) -> None:
    """
    alloc_start  : allocation chart start (default: 4 years before the last data year)
    """
    print("Generating portfolios …")
    (weights_ls, _, _, portfolios_cost_ls,
     weights_lo, _, _, portfolios_cost_lo) = generate_results(
        data['ret'], config, signal_ret=data['signal_ret'])

    alloc_start = alloc_start or str(weights_lo['comb'].index[-1].year - 4)

    print("Rendering charts …")
    out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figures = {
            'frontier': plot_frontier(data['price'], portfolios_cost_lo),
            'comb':     plot_comb(weights_ls, weights_lo, portfolios_cost_ls, portfolios_cost_lo,
                                  config.comb_signals, weight_label(data), alloc_start),
        }
        for name, fig in figures.items():
            out_path = out_dir / f"chart_{name}_{date.today():%Y%m%d}.png"
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            print(f"  {out_path}")
