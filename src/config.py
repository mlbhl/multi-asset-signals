"""
config.py — Project-level constants and model configuration.
"""
from __future__ import annotations
from dataclasses import dataclass, replace as dc_replace
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR    = Path(__file__).parent.parent
DATA_DIR    = ROOT_DIR / 'data'
RESULTS_DIR = ROOT_DIR / 'results'

# ---------------------------------------------------------------------------
# Asset universe
# ---------------------------------------------------------------------------
ASSET_GROUPS = {
    'Global Equity': ['VOO', 'QQQ', 'EFA', 'EEM', 'EWY'],
    'Global Bond':   ['VGIT', 'VGLT', 'LQD', 'HYG', 'BNDX'],
    'Alternatives':  ['GSG', 'GLD', 'IYR'],
}
ASSETS = [asset for members in ASSET_GROUPS.values() for asset in members]
SP500_INDEX = '^GSPC'   # yfinance only: market index behind the betas in ridge.py

# Excel only: assets quoted in local currency, and the column with its units per US dollar
EXCEL_FX = {'EWY': 'KRW'}

ASSET_TITLES = {
    'VOO':  'S&P 500',
    'QQQ':  'NASDAQ 100',
    'EFA':  'MSCI EAFE',
    'EEM':  'MSCI EM',
    'EWY':  'Korea',
    'VGIT': 'US Treasury-Mid',
    'VGLT': 'US Treasury-Long',
    'LQD':  'US IG',
    'HYG':  'US HY',
    'BNDX': 'Global ex-US Bond',
    'GSG':  'Commodities',
    'GLD':  'Gold',
    'IYR':  'REITs',
}

# ---------------------------------------------------------------------------
# Benchmark: 50% equity, 30% bonds, 20% alternatives. Within each group the weights
# approximate late-2026 market values, rounded, with at least 2% in each asset. QQQ
# stands in for part of the US market value and GSG has no market value of its own.
# Months without some of the assets: see portfolio.benchmark_weights().
# ---------------------------------------------------------------------------
BENCHMARK_WEIGHTS = {
    'VOO':  0.20,
    'QQQ':  0.12,
    'EFA':  0.12,
    'EEM':  0.04,
    'EWY':  0.02,
    'VGIT': 0.05,
    'VGLT': 0.03,
    'LQD':  0.06,
    'HYG':  0.02,
    'BNDX': 0.14,
    'GSG':  0.04,
    'GLD':  0.08,
    'IYR':  0.08,
}

# ---------------------------------------------------------------------------
# Default model parameters
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    # --- Signal lookback periods ---
    momp:  int = 6    # Cross-sectional momentum (Jegadeesh & Titman 1993)
    momk:  int = 0    # Momentum skip period
    revp:  int = 60   # Long-term reversal (De Bondt & Thaler 1985)
    revk:  int = 12   # Reversal skip period
    seasp: int = 120  # Seasonality (Heston & Sadka 2008)
    ftrdp: int = 1    # Fast trend / TS momentum (Moskowitz, Ooi & Pedersen 2012)
    strdp: int = 12   # Slow trend / TS momentum

    # --- Holding periods (Jegadeesh & Titman 1993 method) ---
    holding_mom:  int = 1
    holding_rev:  int = 1
    holding_seas: int = 1
    holding_ftrd: int = 1
    holding_strd: int = 1
    holding_comb: int = 1

    # --- Weighting method ---
    method:   str = 'quantile'  # 'quantile' | 'proportion' | 'rank'
    quantile: str = 'tercile'   # 'median' | 'tercile' | 'quartile' | 'quintile' | 'decile'

    # --- Signals to combine into 'comb' portfolio and the optimiser's score ---
    # Reversal has lost money since 2010; seasonality did not improve the optimised portfolio
    comb_signals: tuple[str, ...] = ('mom', 'ftrd', 'strd')

    # --- Minimum breadth ---
    # A signal trades only in months when at least this many assets have it
    # (0 = no minimum). 'comb' averages whichever signals trade that month.
    # The optimiser likewise starts once this many assets have a full risk
    # history (0 = all of them).
    min_signal_assets: int = 0

    # --- Missing signals (long-only) ---
    # Weight of a listed asset that a signal cannot rate yet: its equal-weight
    # share (True), or 0 as if the signal had rated it low (False).
    neutral_missing: bool = False

    # --- Implementation lag ---
    # Trades are made at the month-end close, on signals from the close this
    # many trading days earlier (needs daily prices)
    lag: int = 0

    # --- Transaction costs (one-way) ---
    tcost: float = 0.001

    # --- Optimiser ---
    ic:    float = 0.05  # Assumed monthly IC of the combined signal score (Grinold 1994)
    gamma: float = 3.0   # Risk aversion; also sets the benchmark's implied return

    def replace(self, **kwargs) -> 'ModelConfig':
        """Return a new ModelConfig with selected fields overridden."""
        return dc_replace(self, **kwargs)


DEFAULT_CONFIG = ModelConfig()

# ---------------------------------------------------------------------------
# Optimiser limits: (min, max) portfolio weight
# ---------------------------------------------------------------------------
ASSET_LIMITS = {
    'VOO':  (0.00, 0.30),
    'QQQ':  (0.00, 0.20),
    'EFA':  (0.00, 0.20),
    'EEM':  (0.00, 0.20),
    'EWY':  (0.00, 0.20),
    'VGIT': (0.00, 0.20),
    'VGLT': (0.00, 0.20),
    'LQD':  (0.00, 0.20),
    'HYG':  (0.00, 0.20),
    'BNDX': (0.00, 0.20),
    'GSG':  (0.00, 0.20),
    'GLD':  (0.00, 0.20),
    'IYR':  (0.00, 0.20),
}

# Total weight of each group; (0.00, 1.00) means no group limit
GROUP_LIMITS = {
    'Global Equity': (0.20, 0.80),
    'Global Bond':   (0.10, 0.80),
    'Alternatives':  (0.00, 0.40),
}
