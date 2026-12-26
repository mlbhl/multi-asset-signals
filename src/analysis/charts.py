"""
charts.py — Portfolio and signal charts

Charts (saved to results/chart_<name>_YYYYMMDD.png):
  frontier        ex-post efficient frontier vs. assets and long-only strategies
  scorecard       latest combined long-only tilt by asset
  signal_heatmap  latest long-only tilt by asset and signal
  allocation      combined long-only allocation by asset group over time
  signal_history  combined long-short weight history by asset
  latest_weights  latest long-short weights by strategy

Tilts are measured against the equal-weight benchmark. The three charts of latest
weights name the month to hold them in and the last price date they are based on.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from src.config import ASSET_GROUPS, ASSET_TITLES, DEFAULT_CONFIG, ModelConfig, RESULTS_DIR
from src.portfolio import generate_results


SIGNAL_NAMES = {
    'mom': 'Momentum', 'rev': 'Reversal', 'seas': 'Seasonality',
    'ftrd': 'Fast Trend', 'strd': 'Slow Trend', 'comb': 'Combined',
}

INK, INK_2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
GROUP_COLORS = dict(zip(ASSET_GROUPS, ['#257de0', '#f47230', '#00b894']))
ASSET_COLORS = {a: GROUP_COLORS[g] for g, members in ASSET_GROUPS.items() for a in members}
DIVERGING    = LinearSegmentedColormap.from_list('tilt', ['#dc3c3d', '#efefef', '#257de0'])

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


def _group_legend(target, **kwargs) -> None:
    target.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLORS.items()], **kwargs)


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
# Latest positions
# ============================================================
def latest_tilts(weights_lo: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Latest long-only weight minus the equal-weight benchmark (assets x signals)."""
    asof = weights_lo['comb'].index[-1]
    bm   = weights_lo['bm'].loc[asof]
    return pd.DataFrame({s: weights_lo[s].loc[asof] - bm for s in SIGNAL_NAMES})


def plot_scorecard(tilts: pd.DataFrame, label: str) -> plt.Figure:
    comb = tilts['comb']
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(comb.index, comb, width=0.6, color=[ASSET_COLORS[a] for a in comb.index])
    ax.axhline(0, color=AXIS, linewidth=1)
    limit = _symmetric_limit(comb)
    ax.set_ylim(-limit, limit)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel('Weight minus benchmark')
    ax.set_title(f'Asset class scorecard: combined long-only weights {label}', pad=28)
    _group_legend(ax, loc='lower left', bbox_to_anchor=(0, 1), ncol=3, borderaxespad=0.3)
    fig.tight_layout()
    return fig


def plot_signal_heatmap(tilts: pd.DataFrame, label: str) -> plt.Figure:
    limit = float(tilts.abs().max().max())
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(tilts.rename(columns=SIGNAL_NAMES) * 100, ax=ax, cmap=DIVERGING,
                vmin=-limit * 100, vmax=limit * 100, annot=True, fmt='+.1f',
                linewidths=2, linecolor='white', cbar=False)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.tick_params(axis='y', rotation=0)
    ax.set_ylabel('')
    ax.set_title(f'Long-only weight minus benchmark (%p) {label}', pad=12)
    fig.tight_layout()
    return fig


def plot_latest_weights(weights_ls: dict[str, pd.DataFrame], label: str) -> plt.Figure:
    asof   = weights_ls['comb'].index[-1]
    latest = pd.DataFrame({s: weights_ls[s].loc[asof] for s in SIGNAL_NAMES})
    limit  = _symmetric_limit(latest)
    colors = [ASSET_COLORS[a] for a in latest.index]

    fig, axs = plt.subplots(2, 3, figsize=(15, 7), sharey=True)
    for ax, (sig, name) in zip(axs.flat, SIGNAL_NAMES.items()):
        ax.bar(latest.index, latest[sig], width=0.6, color=colors)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_title(name)
        ax.tick_params(axis='x', rotation=45)
    axs[0, 0].set_ylim(-limit, limit)
    axs[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axs[:, 0]:
        ax.set_ylabel('Long-short weight')
    fig.suptitle(f'Long-short weights by strategy {label}', x=0.01, ha='left')
    _group_legend(fig, loc='upper right', ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


# ============================================================
# History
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


def plot_allocation(weights: pd.DataFrame, start: str) -> plt.Figure:
    """
    Stacked group allocation. The total is not fixed at 100%: the trend signals
    let the net position vary over time.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    draw_allocation(ax, weights[start:])
    ax.axhline(1, color=INK, linewidth=1.5, linestyle=(0, (4, 3)), label='100% invested')
    ax.set_title('Combined long-only allocation by asset group', pad=28)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=4, borderaxespad=0.3)
    fig.tight_layout()
    return fig


def plot_signal_history(weights: pd.DataFrame, start: str) -> plt.Figure:
    weights = weights[start:]
    limit   = _symmetric_limit(weights)

    fig, axs = plt.subplots(3, 5, figsize=(14, 7), sharex=True, sharey=True)
    for ax, asset in zip(axs.flat, weights.columns):
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.plot(weights.index, weights[asset], color=ASSET_COLORS[asset], linewidth=1.5)
        ax.axvspan(weights.index[-2], weights.index[-1], color=INK_2, alpha=0.15, linewidth=0)
        ax.set_title(ASSET_TITLES[asset], fontsize=10)
    axs[0, 0].set_ylim(-limit, limit)
    axs[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axs[0, 0].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
    axs[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%y-%m'))

    # Hide unused panels; the panel above each one takes over its date labels
    n_cols = axs.shape[1]
    for i in range(len(weights.columns), axs.size):
        axs.flat[i].set_visible(False)
        axs.flat[i - n_cols].tick_params(axis='x', labelbottom=True)

    fig.suptitle('Combined long-short weight by asset (shaded: latest month)', x=0.01, ha='left')
    _group_legend(fig, loc='upper right', ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


# ============================================================
# Main
# ============================================================
def run(
    data: dict,
    config: ModelConfig = DEFAULT_CONFIG,
    alloc_start: str | None = None,
    signal_start: str | None = None,
    out_dir: Path = RESULTS_DIR,
) -> None:
    """
    alloc_start  : allocation chart start (default: 4 years before the last data year)
    signal_start : signal history start (default: 2 years before the last data year)
    """
    print("Generating portfolios …")
    (weights_ls, _, _, _,
     weights_lo, _, _, portfolios_cost_lo) = generate_results(
        data['ret'], config, signal_ret=data['signal_ret'])

    asof         = weights_lo['comb'].index[-1]
    label        = weight_label(data)
    tilts        = latest_tilts(weights_lo)
    alloc_start  = alloc_start  or str(asof.year - 4)
    signal_start = signal_start or str(asof.year - 2)

    print("Rendering charts …")
    out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figures = {
            'frontier':       plot_frontier(data['price'], portfolios_cost_lo),
            'scorecard':      plot_scorecard(tilts, label),
            'signal_heatmap': plot_signal_heatmap(tilts, label),
            'allocation':     plot_allocation(weights_lo['comb'], alloc_start),
            'signal_history': plot_signal_history(weights_ls['comb'], signal_start),
            'latest_weights': plot_latest_weights(weights_ls, label),
        }
        for name, fig in figures.items():
            out_path = out_dir / f"chart_{name}_{date.today():%Y%m%d}.png"
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            print(f"  {out_path}")
