"""
run.py — Run one or more analyses on a single data load

  python run.py main                     Section 3: main results
  python run.py robustness               Section 4: robustness checks
  python run.py driving                  Section 5: driving forces
  python run.py optimized                Section 6: optimised portfolio vs. benchmark
  python run.py ml-optimized --source yfinance
                                         the same optimisation on ridge regression forecasts
  python run.py charts                   signal portfolio charts
  python run.py main charts              several at once
  python run.py all                      everything

Outputs are saved with the run date in the file name: to results/ for the Excel
data, and to results/<source>/ for the others (e.g. results/yfinance/).
"""
from __future__ import annotations

import argparse
import math
import os
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
from dotenv import load_dotenv
load_dotenv()

from src.analysis import (
    charts, driving_forces, main_test, ml_optimized, optimized_port, robustness,
)
from src.config import DEFAULT_CONFIG, RESULTS_DIR
from src.data_loader import load_all


# ETFs launched on different dates, so signals and the optimiser wait until 10
# assets have enough history, and an asset without a signal counts as neutral.
# Signals are made the day before month-end and traded at the month-end close.
SOURCE_CONFIGS = {
    'yfinance': DEFAULT_CONFIG.replace(min_signal_assets=10, neutral_missing=True, lag=1),
}

ANALYSES = {
    'main':       lambda data, cfg, a, out: main_test.run(data, cfg, out_dir=out),
    'robustness': lambda data, cfg, a, out: robustness.run(
        data, cfg, n_samples=a.n_universe_samples, n_assets=a.n_sampled_assets, seed=a.seed,
        out_dir=out),
    'driving':    lambda data, cfg, a, out: driving_forces.run(data, cfg, out_dir=out),
    'optimized':  lambda data, cfg, a, out: optimized_port.run(
        data, cfg, h_period=a.h_period, to_cons=a.to_cons,
        start=a.start_date or ('2016' if a.source == 'excel' else None),
        chart=not a.no_chart, out_dir=out),
    'ml-optimized': lambda data, cfg, a, out: ml_optimized.run(
        data, cfg, alpha=a.ridge_alpha, h_period=a.h_period, to_cons=a.to_cons,
        start=a.start_date, chart=not a.no_chart, out_dir=out),
    'charts':     lambda data, cfg, a, out: charts.run(
        data, cfg, alloc_start=a.alloc_start, out_dir=out),
}

# Needs the daily prices and the market index that only this source loads
YFINANCE_ONLY = 'ml-optimized'


def _penalty(text: str) -> float | None:
    """A positive number, or None for 'auto'."""
    if text == 'auto':
        return None
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError(f"needs 'auto' or a number above 0, got {text!r}")
    return value


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Run multi-asset signal analyses')
    p.add_argument('analyses', nargs='+', choices=[*ANALYSES, 'all'], help='Analyses to run')

    g = p.add_argument_group('data')
    g.add_argument('--proxy', default=None, help='Proxy URL, e.g. http://host:port')
    g.add_argument('--source', default='excel',
                   choices=['excel', 'yfinance', 'alphavantage', 'eodhd'],
                   help='Data source (default: excel)')
    g.add_argument('--av-api-key', default=os.environ.get('ALPHA_VANTAGE_API_KEY'),
                   help='Alpha Vantage API key (default: from .env)')
    g.add_argument('--eodhd-api-key', default=os.environ.get('EODHD_API_KEY'),
                   help='EODHD API key (default: from .env)')

    g.add_argument('--lag', type=int, default=None,
                   help='Trading days from the signal to the month-end trade; needs '
                        'daily prices (default: 1 for yfinance, otherwise 0)')

    g = p.add_argument_group('robustness')
    g.add_argument('--seed', type=int, default=42,
                   help='Random seed for universe sampling (default: 42)')
    g.add_argument('--n-universe-samples', type=int, default=20,
                   help='Number of random universe sub-samples (default: 20)')
    g.add_argument('--n-sampled-assets', type=int, default=10,
                   help='Assets per random sub-sample (default: 10)')

    g = p.add_argument_group('optimized and ml-optimized')
    g.add_argument('--no-chart', action='store_true', help='Skip chart rendering')
    g.add_argument('--h-period', type=int, default=1,
                   help='Weight-smoothing holding period in months (default: 1)')
    g.add_argument('--to-cons', type=float, default=10.0,
                   help='Max one-way monthly turnover in %% (default: 10)')
    g.add_argument('--start-date', default=None,
                   help='Chart / stats start year (default: 2016 for excel, '
                        'otherwise the first optimised month)')

    g = p.add_argument_group('ml-optimized')
    g.add_argument('--ridge-alpha', type=_penalty, default='auto', metavar='auto|NUMBER',
                   help='Ridge penalty: auto picks one each month by leaving out past months one '
                        'at a time; a larger number shrinks the coefficients more (default: auto)')

    g = p.add_argument_group('charts')
    g.add_argument('--alloc-start', default=None,
                   help='Allocation chart start (default: 4 years before the last data year)')

    args = p.parse_args()
    if YFINANCE_ONLY in args.analyses and args.source != 'yfinance':
        p.error(f'{YFINANCE_ONLY} needs --source yfinance')
    return args


def main() -> None:
    args  = parse_args()
    names = list(ANALYSES) if 'all' in args.analyses else list(dict.fromkeys(args.analyses))
    if args.source != 'yfinance':
        names = [name for name in names if name != YFINANCE_ONLY]

    config = SOURCE_CONFIGS.get(args.source, DEFAULT_CONFIG)
    if args.lag is not None:
        config = config.replace(lag=args.lag)

    # The Excel results stay in results/, where generate_paper.py reads them
    out_dir = RESULTS_DIR if args.source == 'excel' else RESULTS_DIR / args.source

    print("Loading data …")
    data = load_all(proxy=args.proxy, source=args.source,
                    av_api_key=args.av_api_key, eodhd_api_key=args.eodhd_api_key,
                    lag=config.lag)

    if config.min_signal_assets:
        print(f"Each signal needs at least {config.min_signal_assets} assets")
    if config.lag:
        print(f"Signals are made {config.lag} trading day(s) before the month-end trade")

    for name in names:
        print(f"\n=== {name} ===")
        ANALYSES[name](data, config, args, out_dir)

    print("\nDone.")


if __name__ == '__main__':
    main()
