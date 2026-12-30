"""
optimized_port.py — Section 6: Optimised Portfolio (MVO)

Runs a constrained mean-variance optimisation against the benchmark in
src/config.py (BENCHMARK_WEIGHTS), made of the assets it can hold that month. Both
portfolios are measured after transaction costs.

Expected return = benchmark-implied return + bet size * IC * volatility * signal score
  - the implied return is what makes the benchmark optimal without a signal
  - the score averages the signals' standardised ranks
  - the IC is one assumed value for all assets and months (ModelConfig.ic)
  - the bet size is lower after rough months and higher after calm ones (optimizer.bet_size)
Risk = volatilities and halved correlations from daily returns, the recent ones weighted more

An asset can be held once it has the 12 months of returns the risk model needs.

The minimum and maximum weight of each asset and asset group are set in
src/config.py (ASSET_LIMITS, GROUP_LIMITS).

ml_optimized.py runs the same optimisation on a different score, without the bet size.

Needs daily prices, so it runs on the yfinance data only.

Output saved to: results/yfinance/optimized_port_YYYYMMDD.xlsx
                 results/yfinance/chart_opt_YYYYMMDD.png          performance and weights
                 results/yfinance/chart_opt_exp_ret_YYYYMMDD.png  expected return history
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from src.analysis.charts import (
    ASSET_COLORS, AXIS, GRID, GROUP_COLORS, INK, INK_2, STYLE, draw_allocation, percent_axis,
    weight_label,
)
from src.config import (
    ASSET_GROUPS, ASSET_LIMITS, ASSET_TITLES, BENCHMARK_WEIGHTS, DEFAULT_CONFIG, GROUP_LIMITS,
    ModelConfig, RESULTS_DIR,
)
from src.performance import summary_stats, rebase
from src.portfolio import benchmark_weights, generate_portfolio, generate_signals
from src.optimizer import bet_size, expected_returns, generate_opt_weight, risk_model
from src.signals import generate_score


# ============================================================
# Weight limits
# ============================================================
def _weight_limits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Asset and group limits as (min, max) tables.

    Stops with an error if no portfolio can satisfy them, because the optimiser
    would otherwise fall back to the benchmark in every month.
    """
    assets = pd.DataFrame(ASSET_LIMITS, index=['min', 'max']).T
    groups = pd.DataFrame(GROUP_LIMITS, index=['min', 'max']).T

    for limits in (assets, groups):
        bad = limits.index[~limits['min'].between(0, limits['max'])]
        if len(bad):
            raise ValueError(f"Limits need 0 <= min <= max: {', '.join(bad)}")

    # Range each group can reach given its own limit and those of its assets
    reach = pd.DataFrame({g: assets.loc[members].sum() for g, members in ASSET_GROUPS.items()}).T
    reach['min'] = reach['min'].combine(groups['min'], max)
    reach['max'] = reach['max'].combine(groups['max'], min)

    bad = reach.index[reach['min'] > reach['max'] + 1e-9]
    if len(bad):
        raise ValueError(f"Group limits conflict with the asset limits: {', '.join(bad)}")
    if reach['min'].sum() > 1 + 1e-9 or reach['max'].sum() < 1 - 1e-9:
        raise ValueError(
            f"Weights cannot sum to 100%: the limits allow a total of "
            f"{reach['min'].sum():.0%} to {reach['max'].sum():.0%}")
    return assets, groups


# ============================================================
# Main
# ============================================================
def run(
    data: dict,
    config: ModelConfig = DEFAULT_CONFIG,
    h_period: int = 1,
    to_cons: float = 10.0,
    start: str | None = None,
    chart: bool = True,
    out_dir: Path = RESULTS_DIR / 'yfinance',
    signals: list[pd.DataFrame] | None = None,
    size_bets: bool = True,
    name: str = 'optimized',
    tag: str = '',
    title: str = 'Optimised',
    extra_sheets: dict[str, pd.DataFrame] | None = None,
) -> None:
    """
    h_period  : weight-smoothing holding period (months)
    to_cons   : max one-way monthly turnover (%)
    start     : first year of the charts and statistics (default: first optimised month)
    signals   : signals behind the score (default: config.comb_signals)
    size_bets : scale the signal part of the expected returns by bet_size()
    name, tag : portfolio name in the output, and an addition to the file names
    title     : portfolio name in the charts
    extra_sheets : more tables for the workbook
    """
    ret        = data['ret']
    signal_ret = data['signal_ret']
    asset_limits, group_limits = _weight_limits()
    asset_limits = asset_limits.loc[ret.columns]

    # ------------------------------------------------------------------
    # 1. Risk model and benchmark
    # ------------------------------------------------------------------
    print("Estimating risk model …")
    vols, corrs, covs = risk_model(data['raw'], data['signal_days'], signal_ret,
                                   min_assets=config.min_signal_assets)

    held   = vols.notna()
    months = signal_ret.index[signal_ret.index >= vols.index[0]]
    bm_wgt = benchmark_weights(held).reindex(months, method='ffill')

    # ------------------------------------------------------------------
    # 2. Expected returns
    # ------------------------------------------------------------------
    print("Estimating expected returns …")
    if signals is None:
        by_name = generate_signals(signal_ret, config)
        signals = [by_name[s] for s in config.comb_signals]
    score   = generate_score(signals, held)
    size    = bet_size(signal_ret) if size_bets else None
    exp_ret = expected_returns(score, vols, covs, bm_wgt, config.ic, config.gamma, size)
    exp_ret = exp_ret.reindex(months, method='ffill')
    implied = expected_returns(score, vols, covs, bm_wgt, 0, config.gamma)   # IC = 0: no signal
    implied = implied.reindex(months, method='ffill')

    # ------------------------------------------------------------------
    # 3. Optimisation
    # ------------------------------------------------------------------
    print(f"Optimising from {months[0]:%Y-%m} …")
    opt_wgt = generate_opt_weight(
        exp_ret, vols, corrs, covs, config.gamma,
        h_period=h_period,
        bm=bm_wgt,
        min_cons=asset_limits['min'],
        max_cons=asset_limits['max'],
        group_cons=[(ASSET_GROUPS[g], lim['min'], lim['max'])
                    for g, lim in group_limits.iterrows()],
        to_cons=to_cons,
    )
    opt_wgt = opt_wgt.clip(lower=0)   # remove numerically tiny negatives
    bm_wgt  = bm_wgt.loc[opt_wgt.index]
    _, opt_idx, opt_turn = generate_portfolio(ret, opt_wgt, tcost=config.tcost)
    _, bm_idx,  bm_turn  = generate_portfolio(ret, bm_wgt,  tcost=config.tcost)

    # ------------------------------------------------------------------
    # 4. Performance statistics
    # ------------------------------------------------------------------
    print("Computing performance statistics …")
    names = [name, 'bm']
    port  = pd.concat([opt_idx, bm_idx], axis=1, keys=names)
    port  = rebase(port, start)
    turn  = pd.concat([opt_turn, bm_turn], axis=1, keys=names).loc[port.index]

    stats = pd.concat([
        summary_stats(port, bm_price=port['bm']),
        turn.mean().to_frame('avg_turnover').T,
    ])

    # ------------------------------------------------------------------
    # 5. Latest weights against the benchmark and the limits
    # ------------------------------------------------------------------
    assets = pd.DataFrame({name: opt_wgt.iloc[-1], 'bm': bm_wgt.iloc[-1]})
    groups = pd.DataFrame({g: assets.loc[members].sum() for g, members in ASSET_GROUPS.items()}).T
    latest = pd.concat([assets.join(asset_limits), groups.join(group_limits)])
    latest.insert(2, 'active', latest[name] - latest['bm'])
    latest['last_ret'] = ret.iloc[-1]

    # ------------------------------------------------------------------
    # 6. Charts
    # ------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    if chart:
        label   = weight_label(data)
        prefix  = name.replace('optimized', 'opt')
        with plt.rc_context(STYLE):
            figures = {
                prefix:              _plot_optimized(port, stats, latest, opt_wgt[start:], label,
                                                     title),
                f'{prefix}_exp_ret': _plot_expected_returns(exp_ret[start:], implied[start:],
                                                            label, title),
            }
            for chart_name, fig in figures.items():
                fig.savefig(out_dir / f"chart_{chart_name}{tag}_{date.today():%Y%m%d}.png", dpi=150)
                plt.close(fig)

    # ------------------------------------------------------------------
    # 7. Excel export
    # ------------------------------------------------------------------
    out_path = out_dir / f"{name}_port{tag}_{date.today():%Y%m%d}.xlsx"
    print(f"Writing {out_path} …")

    with pd.ExcelWriter(out_path, engine='xlsxwriter') as writer:
        stats.to_excel(writer,   sheet_name='perf_stats')
        latest.to_excel(writer,  sheet_name='latest_weights')
        opt_wgt.to_excel(writer, sheet_name='weights_hist')
        port.to_excel(writer,    sheet_name='index')
        if size is not None:
            size.loc[opt_wgt.index].to_excel(writer, sheet_name='bet_size')
        for sheet, table in (extra_sheets or {}).items():
            table.to_excel(writer, sheet_name=sheet)


# ============================================================
# Chart helpers
# ============================================================
def _draw_stats(ax: plt.Axes, stats: pd.DataFrame, titles: dict[str, str]) -> None:
    """Table of the main statistics, one row for each portfolio in titles."""
    active  = stats.loc['mean'] - stats.at['mean', 'bm']
    stats   = pd.concat([stats, active.to_frame('active').T])
    columns = {
        'Mean return':       ('mean',         '{:.2%}'),
        'CAGR':              ('cagr',         '{:.2%}'),
        'Volatility':        ('vol',          '{:.2%}'),
        'Sharpe ratio':      ('sharpe',       '{:.2f}'),
        'Max drawdown':      ('mdd',          '{:.1%}'),
        'Worst month':       ('min',          '{:.1%}'),
        'Active return':     ('active',       '{:.2%}'),
        'Tracking error':    ('te',           '{:.2%}'),
        'Information ratio': ('ir',           '{:.2f}'),
        'Monthly turnover':  ('avg_turnover', '{:.1%}'),
    }
    rows = []
    for port, title in titles.items():
        blank = ('active', 'te', 'ir') if port == 'bm' else ()   # measured against itself
        rows.append([title] + ['–' if key in blank else fmt.format(stats.at[key, port])
                              for key, fmt in columns.values()])

    table = ax.table(rows, colLabels=['', *columns], bbox=[0, 0, 1, 1], edges='horizontal')
    table.auto_set_font_size(False)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_text_props(fontsize=9 if row == 0 else 11, color=INK_2 if row == 0 else INK,
                            ha='left' if col == 0 else 'center')
    ax.axis('off')


def _plot_optimized(
    port: pd.DataFrame, stats: pd.DataFrame, latest: pd.DataFrame, weights: pd.DataFrame,
    label: str, title: str,
) -> plt.Figure:
    """
    port holds the optimised portfolio in its first column, then the benchmark.

    Top: performance statistics. Left: cumulative index of both portfolios, and the
    optimised one relative to the benchmark. Right: latest weights against the
    benchmark and the limits, and group weights over time.
    """
    fig, axs = plt.subplot_mosaic(
        [['stats', 'stats'], ['index', 'latest'], ['relative', 'groups']],
        figsize=(17, 11), layout='constrained', height_ratios=[0.27, 1.25, 1])
    ax1, ax2, ax3, ax4 = (axs[k] for k in ('index', 'latest', 'relative', 'groups'))
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.12)

    name = port.columns[0]
    _draw_stats(axs['stats'], stats, {name: title, 'bm': 'Benchmark'})
    axs['stats'].set_title(
        f'Performance, {port.index[0]:%Y-%m} to {port.index[-1]:%Y-%m} '
        f'(annual, excess of cash, after costs; turnover is one-way)')

    above = dict(loc='lower left', bbox_to_anchor=(0, 1), borderaxespad=0.3,
                 columnspacing=1.2, handlelength=1.5)

    ax1.plot(port.index, port[name], color='#257de0', linewidth=2, label=title)
    mix = '/'.join(f'{100 * sum(BENCHMARK_WEIGHTS[a] for a in members):.0f}'
                   for members in ASSET_GROUPS.values())
    ax1.plot(port.index, port['bm'], color=INK_2, linewidth=2,
             label=f'Benchmark ({mix} equity/bonds/alternatives)')
    ax1.set_title(f'Cumulative excess return after costs, {port.index[0]:%Y-%m} = 1,000', pad=28)
    ax1.yaxis.set_major_formatter('{x:,.0f}')
    ax1.legend(ncol=2, **above)

    relative = port[name] / port['bm'] - 1
    ax3.axhline(0, color=INK, linewidth=1)
    ax3.plot(relative.index, relative, color='#257de0', linewidth=2)
    ax3.set_title(f'{title} relative to benchmark, cumulative')
    ax3.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    for ax in (ax1, ax3):
        ax.set_xlim(port.index[0], port.index[-1])

    assets = latest.loc[weights.columns]
    x      = np.arange(len(assets))
    ax2.bar(x, assets['max'] - assets['min'], bottom=assets['min'], width=0.84, color=GRID)
    ax2.bar(x, assets[name], width=0.6, color=[ASSET_COLORS[a] for a in assets.index])
    ax2.hlines(assets['bm'], x - 0.42, x + 0.42, color=INK, linewidth=1.5)
    for i, (weight, top) in enumerate(zip(assets[name], assets['max'])):
        ax2.annotate(f'{weight:.1%}', (i, max(weight, top)), xytext=(0, 4),
                     textcoords='offset points', ha='center', fontsize=9)
    ax2.set_xticks(x, assets.index)
    ax2.set_ylim(0, assets[[name, 'bm', 'max']].max().max() * 1.12)
    percent_axis(ax2)
    ax2.set_ylabel('Weight')
    ax2.set_title(f'{title} weights {label}', pad=28)
    handles = [Patch(color=c, label=f"{g} {latest.loc[g, name]:.0%}")
               for g, c in GROUP_COLORS.items()]
    handles += [Line2D([], [], color=INK, linewidth=1.5, label='Benchmark'),
                Patch(color=GRID, label='Min-max limit')]
    ax2.legend(handles=handles, ncol=5, **above)

    draw_allocation(ax4, weights)
    ax4.set_ylim(0, 1)
    ax4.set_title(f'{title} weights by asset group', pad=28)
    ax4.legend(ncol=3, **above)

    return fig


def _plot_expected_returns(
    exp_ret: pd.DataFrame, implied: pd.DataFrame, label: str, title: str,
) -> plt.Figure:
    """Expected return of each asset and the part implied by the benchmark over
    time. The gap between the two is what the signals add or take away."""
    n_cols   = max(len(members) for members in ASSET_GROUPS.values())
    fig, axs = plt.subplots(len(ASSET_GROUPS), n_cols, figsize=(3.2 * n_cols, 9),
                            sharex=True, sharey='row')
    for row, members in zip(axs, ASSET_GROUPS.values()):
        for ax, asset in zip(row, members):
            ax.axhline(0, color=AXIS, linewidth=1)
            ax.plot(implied.index, implied[asset], color=INK_2, linewidth=1.5)
            ax.plot(exp_ret.index, exp_ret[asset], color=ASSET_COLORS[asset], linewidth=1.5)
            ax.set_title(f'{ASSET_TITLES[asset]}  {exp_ret[asset].iloc[-1]:.1%} '
                         f'({implied[asset].iloc[-1]:.1%})')
        for ax in row[len(members):]:
            ax.set_visible(False)
    for ax in axs[:, 0]:
        percent_axis(ax)
    axs[0, 0].set_xlim(exp_ret.index[0], exp_ret.index[-1])
    axs[0, 0].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    axs[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    # The lowest panel of each column shows the dates
    for column in axs.T:
        [ax for ax in column if ax.get_visible()][-1].tick_params(axis='x', labelbottom=True)

    fig.suptitle(f'{title}: annual expected excess return (each row has its own scale). '
                 f'Beside each name: value {label}, benchmark-implied in parentheses',
                 x=0.01, ha='left')
    handles  = [Line2D([], [], color=c, label=g) for g, c in GROUP_COLORS.items()]
    handles += [Line2D([], [], color=INK_2, label='Implied by the benchmark (no signal)')]
    fig.legend(handles=handles, loc='lower right', bbox_to_anchor=(0.99, 0.12))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig
