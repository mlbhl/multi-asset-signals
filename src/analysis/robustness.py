"""
robustness.py — Section 4: Robustness Checks (Long-only portfolios)

Tests:
  4.1  Model specifications  (ranking / holding / weighting)
  4.2  Asset universes       (random sub-samples of assets)
  4.3  Subsamples            (decade-level sub-periods)
  4.4  Transaction costs     (varying one-way cost)

Output saved to: results/robustness_YYYYMMDD.xlsx
"""
from __future__ import annotations

import random
from datetime import date
from itertools import product
from pathlib import Path

import pandas as pd

from src.config import DEFAULT_CONFIG, ASSETS, ModelConfig, RESULTS_DIR
from src.performance import summary_stats
from src.portfolio import generate_portfolio, generate_results
from src.signals import (
    fill_missing_weight, generate_cs_weight, generate_signal, generate_ts_weight,
)


# Samples with fewer months of portfolio and factor data are skipped
MIN_MONTHS = 24


# ============================================================
# Shared helper
# ============================================================
def _stats(
    price: pd.Series | pd.DataFrame,
    bm_price: pd.Series,
    sevenfactor: pd.DataFrame,
    rows: list[str],
) -> pd.DataFrame:
    """Selected statistics, excluding the last 2 months (factor data lag)."""
    return summary_stats(
        pd.DataFrame(price).iloc[:-2], factor_ret=sevenfactor, bm_price=bm_price,
    ).loc[rows]


# ============================================================
# Section 4.1a — Individual signal robustness
# ============================================================
def _test_spec_individual(
    ret: pd.DataFrame,
    signal_ret: pd.DataFrame,
    sevenfactor: pd.DataFrame,
    config: ModelConfig,
) -> dict[str, pd.DataFrame]:
    """
    Vary ranking period and holding period for each signal individually.
    All other parameters are held at their config values.
    """
    STAT_ROWS = ['nsamples', 'ir', 'alpha', 'alpha-t-stat']
    cfg = config.replace(tcost=0.0)

    grid: dict[str, tuple[list, list]] = {
        'mom':  ([3, 6, 9],            [1, 6, 12, 24, 60]),
        'rev':  ([36, 60, 120],        [1, 6, 12, 24, 60]),
        'seas': ([120, 180, 240],      [1, 6, 12, 24, 60]),
        'ftrd': ([1, 2, 3],            [1, 6, 12, 24, 60]),
        'strd': ([10, 11, 12],         [1, 6, 12, 24, 60]),
    }
    # Map signal name → index in generate_signal return tuple
    sig_idx = {'mom': 0, 'rev': 1, 'seas': 2, 'ftrd': 3, 'strd': 4}

    results: dict[str, pd.DataFrame] = {}

    for sig_name, (ranks, holds) in grid.items():
        idx  = sig_idx[sig_name]
        stype = 'cs' if sig_name in ('mom', 'rev', 'seas') else 'ts'

        table = pd.DataFrame(
            index=pd.MultiIndex.from_product([ranks, STAT_ROWS]),
            columns=holds,
            dtype=float,
        )

        for r, h in product(ranks, holds):
            # Vary one lookback; skip periods stay at their config values
            kw = {f'{sig_name}p': r, 'momk': cfg.momk, 'revk': cfg.revk,
                  'min_assets': cfg.min_signal_assets}
            sig = generate_signal(signal_ret, **kw)[idx]

            if stype == 'cs':
                _, lo_wgt = generate_cs_weight(
                    sig, method=cfg.method, quantile=cfg.quantile, holding=h
                )
            else:
                _, lo_wgt = generate_ts_weight(sig, holding=h)
            if cfg.neutral_missing:
                lo_wgt = fill_missing_weight(lo_wgt, sig, signal_ret)

            if len(lo_wgt.index.intersection(sevenfactor.index)) < MIN_MONTHS:
                continue   # left empty in the table

            pf, _, _ = generate_portfolio(ret, lo_wgt, tcost=0.0)

            # Equal-weight benchmark
            bm_wgt = signal_ret.loc[lo_wgt.index].apply(
                lambda row: row.where(row.isna(), 1 / row.notna().sum()).fillna(0),
                axis=1,
            )
            bm_pf, _, _ = generate_portfolio(ret, bm_wgt, tcost=0.0)

            stat = _stats(pf, bm_pf, sevenfactor, STAT_ROWS)

            for row_name in STAT_ROWS:
                table.loc[(r, row_name), h] = float(stat.loc[row_name].iloc[0])

        results[sig_name] = table

    return results


# ============================================================
# Section 4.1b — Combined signal: holding period robustness
# ============================================================
def _test_spec_comb(
    ret: pd.DataFrame,
    signal_ret: pd.DataFrame,
    sevenfactor: pd.DataFrame,
    config: ModelConfig,
) -> pd.DataFrame:
    STAT_ROWS    = ['nsamples', 'ir', 'alpha', 'alpha-t-stat']
    holding_combs = [1, 2, 3, 6, 12, 24, 60]

    table = pd.DataFrame(index=STAT_ROWS, columns=holding_combs, dtype=float)

    for h in holding_combs:
        cfg = config.replace(holding_comb=h, tcost=0.0)
        weights_lo, _, portfolios_lo, _ = generate_results(ret, cfg, 'lo', signal_ret)

        stat = _stats(portfolios_lo['comb'], portfolios_lo['bm'], sevenfactor, STAT_ROWS)

        table[h] = stat.values.ravel()

    return table


# ============================================================
# Section 4.1c — Weighting / grouping methods
# ============================================================
def _test_method(
    ret: pd.DataFrame,
    signal_ret: pd.DataFrame,
    sevenfactor: pd.DataFrame,
    config: ModelConfig,
) -> pd.DataFrame:
    STAT_ROWS = ['nsamples', 'ir', 'alpha', 'alpha-t-stat']
    methods   = ['quantile', 'proportion', 'rank']
    quantiles = ['median', 'tercile', 'quartile']
    rows      = []

    for method, quant in product(methods, quantiles):
        # proportion / rank don't use quantile grouping → test only once
        if method in ('proportion', 'rank') and quant in ('tercile', 'quartile'):
            continue

        cfg = config.replace(tcost=0.0, method=method, quantile=quant)
        weights_lo, _, portfolios_lo, _ = generate_results(ret, cfg, 'lo', signal_ret)

        label = method if method in ('proportion', 'rank') else f'{method}-{quant}'
        stat  = _stats(portfolios_lo['comb'], portfolios_lo['bm'], sevenfactor, STAT_ROWS)

        rows.append(pd.DataFrame(stat.values.T, index=[label], columns=STAT_ROWS))

    return pd.concat(rows)


# ============================================================
# Section 4.2 — Asset universe robustness
# ============================================================
def _test_universe(
    ret: pd.DataFrame,
    signal_ret: pd.DataFrame,
    sevenfactor: pd.DataFrame,
    config: ModelConfig,
    n_samples: int,
    n_assets: int,
    seed: int,
) -> pd.DataFrame:
    random.seed(seed)
    STAT_ROWS = ['ir', 'alpha', 'alpha-t-stat']
    # Sampled universes are smaller, so scale the minimum breadth with them
    min_assets = round(config.min_signal_assets * n_assets / len(ASSETS))
    cfg       = config.replace(tcost=0.0, min_signal_assets=min_assets)

    results: dict[int, pd.DataFrame] = {}
    for i in range(n_samples):
        sampled     = random.sample(ASSETS, n_assets)
        _, _, portfolios_lo, _ = generate_results(
            ret[sampled], cfg, 'lo', signal_ret[sampled])

        pf_df = pd.DataFrame(portfolios_lo)
        results[i] = _stats(pf_df.drop(columns=['bm']), pf_df['bm'], sevenfactor, STAT_ROWS)

    return pd.concat(results)


# ============================================================
# Section 4.3 — Subsamples (decade-level)
# ============================================================
def _test_subsample(
    ret: pd.DataFrame,
    signal_ret: pd.DataFrame,
    sevenfactor: pd.DataFrame,
    config: ModelConfig,
) -> pd.DataFrame:
    cfg        = config.replace(tcost=0.0)
    _, _, portfolios_lo, _ = generate_results(ret, cfg, 'lo', signal_ret)

    STAT_ROWS   = ['ir', 'alpha', 'alpha-t-stat']
    start_years = [1970, 1980, 1990, 2000, 2010, 2020]
    interval    = 10
    results: dict[str, pd.DataFrame] = {}

    pf_df = pd.DataFrame(portfolios_lo)

    for yr in start_years:
        sub = pf_df.loc[f'{yr - 1}-12-01': f'{yr + interval - 1}-12-31']
        if len(sub.index.intersection(sevenfactor.index)) < MIN_MONTHS:
            print(f"  Skipping {yr}s: under {MIN_MONTHS} months of portfolio and factor data")
            continue
        results[str(yr)] = _stats(sub.drop(columns=['bm']), sub['bm'], sevenfactor, STAT_ROWS)

    return pd.concat(results)


# ============================================================
# Section 4.4 — Transaction costs
# ============================================================
def _test_tcost(
    ret: pd.DataFrame,
    signal_ret: pd.DataFrame,
    sevenfactor: pd.DataFrame,
    config: ModelConfig,
) -> pd.DataFrame:
    STAT_ROWS = ['ir', 'alpha', 'alpha-t-stat']
    tcosts    = [0.000, 0.001, 0.002, 0.003, 0.004, 0.005]
    results   = []

    for tc in tcosts:
        cfg = config.replace(tcost=tc)
        weights_lo, turnovers_lo, _, portfolios_cost_lo = generate_results(ret, cfg, 'lo', signal_ret)

        pf_cost = pd.DataFrame(portfolios_cost_lo)
        turns   = pd.DataFrame(turnovers_lo)

        stat = _stats(pf_cost.drop(columns=['bm']), pf_cost['bm'], sevenfactor, STAT_ROWS)
        stat.loc['avg_turnover'] = turns.iloc[:-2].drop(columns=['bm']).mean()
        stat.loc['nsamples']     = (
            summary_stats(pf_cost.iloc[:-2].drop(columns=['bm'])).loc['nsamples']
        )
        results.append((f'{tc * 100:.1f}%', stat))

    # Stack all tcost frames; append nsamples and avg_turnover at bottom
    combined = pd.concat(
        {label: df for label, df in results}
    )
    return combined


# ============================================================
# Main
# ============================================================
def run(
    data: dict,
    config: ModelConfig = DEFAULT_CONFIG,
    n_samples: int = 20,
    n_assets: int = 10,
    seed: int = 42,
    out_dir: Path = RESULTS_DIR,
) -> None:
    ret         = data['ret']
    signal_ret  = data['signal_ret']
    sevenfactor = data['sevenfactor']

    print("4.1 Model specification tests …")
    spec_individual = _test_spec_individual(ret, signal_ret, sevenfactor, config)
    spec_comb       = _test_spec_comb(ret, signal_ret, sevenfactor, config)
    test_method_df  = _test_method(ret, signal_ret, sevenfactor, config)

    print("4.2 Asset universe tests …")
    universe_df = _test_universe(
        ret, signal_ret, sevenfactor, config,
        n_samples=n_samples,
        n_assets=n_assets,
        seed=seed,
    )

    print("4.3 Subsample tests …")
    subsample_df = _test_subsample(ret, signal_ret, sevenfactor, config)

    print("4.4 Transaction cost tests …")
    tcost_df = _test_tcost(ret, signal_ret, sevenfactor, config)

    # ------------------------------------------------------------------
    # Excel export
    # ------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"robustness_{date.today():%Y%m%d}.xlsx"
    print(f"Writing {out_path} …")

    with pd.ExcelWriter(out_path, engine='xlsxwriter') as writer:
        for sig_name, df in spec_individual.items():
            df.to_excel(writer, sheet_name=f'spec_{sig_name}')

        spec_comb.to_excel(writer,      sheet_name='spec_comb')
        test_method_df.to_excel(writer, sheet_name='spec_method')
        universe_df.to_excel(writer,    sheet_name='universe')
        subsample_df.to_excel(writer,   sheet_name='subsample')
        tcost_df.to_excel(writer,       sheet_name='tcost')
