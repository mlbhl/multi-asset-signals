"""
ridge.py — Ridge regression that predicts how the assets will rank next month.

One set of coefficients is estimated for all assets, and re-estimated every month
on all earlier months (Gu, Kelly & Xiu 2020 use the same design for stocks).

X : 12 features per asset, known at the close of the signal day
Y : rank of the asset's next-month excess return / volatility

Both are ranks across assets within a month, centred on 0 (about -0.5 to +0.5).
Ranks keep a few extreme months from dominating the estimates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SP500_INDEX

# Penalties to choose from when none is given
ALPHAS = np.logspace(1, 5, 17)

# Learning starts in the first month when this many assets have features:
# ranks among one or two assets say little
MIN_ASSETS = 5

# Months to learn from before the first forecast
MIN_MONTHS = 60


# ---------------------------------------------------------------------------
# Features and target
# ---------------------------------------------------------------------------
def _volatility(signal_ret: pd.DataFrame) -> pd.DataFrame:
    """24-month volatility; an asset is used only while it has one."""
    return signal_ret.rolling(24).std() * np.sqrt(12)


def _centred_rank(x: pd.DataFrame, usable: pd.DataFrame) -> pd.DataFrame:
    """Rank across the usable assets of each month, as a share of them, with mean 0."""
    rank = x.reindex(usable.index).where(usable).rank(axis=1, pct=True)
    return rank.sub(rank.mean(axis=1), axis=0)


def _residual_momentum(ret: pd.DataFrame, window: int = 36, lookback: int = 12) -> pd.DataFrame:
    """
    Momentum of the return that the average asset does not explain (Blitz, Huij &
    Martens 2011): residuals of a 36-month regression, summed over the last 12
    months except the latest, per unit of residual risk.
    """
    out = {}
    for end in range(window, len(ret) + 1):
        past = ret.iloc[end - window:end].dropna(axis=1)
        if past.shape[1] < 5:
            continue
        x     = np.column_stack([np.ones(window), past.mean(axis=1)])
        resid = past.to_numpy() - x @ np.linalg.lstsq(x, past.to_numpy(), rcond=None)[0]
        out[ret.index[end - 1]] = pd.Series(
            resid[-lookback:-1].sum(axis=0) / resid.std(axis=0), past.columns)
    return pd.DataFrame(out).T.reindex(columns=ret.columns)


def _beta(
    daily_ret: pd.DataFrame, market_ret: pd.Series, signal_days: pd.Series, weeks: int = 151,
) -> pd.DataFrame:
    """Beta to the market over about 3 years of 5-day returns."""
    n_days, out = weeks * 5, {}
    for month, end in zip(signal_days.index, daily_ret.index.get_indexer(signal_days) + 1):
        if end <= n_days:
            continue
        assets = daily_ret.iloc[end - n_days:end].dropna(axis=1)
        weekly = assets.to_numpy().reshape(weeks, 5, -1).sum(axis=1)
        market = market_ret.iloc[end - n_days:end].to_numpy().reshape(weeks, 5).sum(axis=1)
        market = market - market.mean()
        out[month] = pd.Series(market @ weekly / (market @ market), assets.columns)
    return pd.DataFrame(out).T.reindex(columns=daily_ret.columns)


def build_features(
    raw: pd.DataFrame, signal_ret: pd.DataFrame, signal_days: pd.Series,
) -> dict[str, pd.DataFrame]:
    """
    The 12 features by name (month x asset). A feature an asset does not have yet
    is 0, the average rank; an asset without 24 months of returns is NaN.

    Parameters
    ----------
    raw         : daily prices of the assets and SP500_INDEX
    signal_ret  : monthly excess returns between signal days
    signal_days : signal day of each month
    """
    signal_days = signal_days.loc[signal_ret.index]
    vol         = _volatility(signal_ret)
    price       = raw[signal_ret.columns].ffill()
    daily_ret   = price.pct_change()
    market_ret  = raw[SP500_INDEX].ffill().pct_change()

    def past_return(months: int, skip: int = 0) -> pd.DataFrame:
        return signal_ret.shift(skip).rolling(months - skip).sum() / vol

    def on_signal_day(daily: pd.DataFrame) -> pd.DataFrame:
        return daily.loc[signal_days].set_axis(signal_days.index)

    features = {
        # Trend, and the return of the two years before the last one
        'ret_1m':       past_return(1),
        'ret_3m':       past_return(3),
        'ret_6m':       past_return(6),
        'ret_12m':      past_return(12),
        'ret_36_12m':   past_return(36, skip=12),
        'residual_mom': _residual_momentum(signal_ret),
        # Shape of the daily returns (Baltas & Salinas 2019; Bali, Cakici & Whitelaw 2011)
        'neg_skew':     -on_signal_day(daily_ret.rolling(252).skew()),
        'max_day':      on_signal_day(daily_ret.rolling(21).max()) / vol,
        # Risk
        'vol_change':   on_signal_day(daily_ret.rolling(21).std() / daily_ret.rolling(252).std()),
        'beta':         _beta(daily_ret, market_ret, signal_days),
        # Distance from the 52-week high (George & Hwang 2004) and the 200-day average (Faber 2007)
        'high_52w':     on_signal_day(price / price.rolling(252).max() - 1) / vol,
        'ma_200d':      on_signal_day(price / price.rolling(200).mean() - 1) / vol,
    }
    usable = vol.notna()
    return {name: _centred_rank(x, usable).fillna(0).where(usable) for name, x in features.items()}


def build_target(signal_ret: pd.DataFrame) -> pd.DataFrame:
    """Rank of next month's excess return / volatility (NaN in the latest month)."""
    vol = _volatility(signal_ret)
    return _centred_rank(signal_ret.shift(-1) / vol, vol.notna())


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------
def _solve(xx: np.ndarray, xy: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge coefficients from X'X and X'y (stacks of them are solved one by one)."""
    return np.linalg.solve(xx + alpha * np.eye(xx.shape[-1]), xy[..., None])[..., 0]


def _choose_penalty(xx: np.ndarray, xy: np.ndarray) -> float:
    """
    The penalty in ALPHAS that best predicts months left out of the estimation, one
    at a time. Assets move together within a month, so leaving out single assets
    would let the rest of their month give the answer away and favour a weak penalty.

    xx, xy : X'X and X'y of each month
    """
    errors = []
    for alpha in ALPHAS:
        coef = _solve(xx.sum(axis=0) - xx, xy.sum(axis=0) - xy, alpha)
        # Squared error in each left-out month, without y'y, which is the same for all
        errors.append(np.einsum('mi,mij,mj', coef, xx, coef) - 2 * (coef * xy).sum())
    return ALPHAS[np.argmin(errors)]


def ridge_forecast(
    features: dict[str, pd.DataFrame],
    target: pd.DataFrame,
    alpha: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Predict each month's target from a ridge regression on all earlier months,
    starting with the first that has MIN_ASSETS assets.

    The latest target a month can learn from is its own return, known at the close
    of its signal day.

    Parameters
    ----------
    alpha : penalty on the squared coefficients; None picks one of ALPHAS each
            month by cross-validation on the earlier months

    Returns
    -------
    forecast : predicted centred rank (month x asset)
    model    : penalty and coefficients used each month
    """
    x      = pd.DataFrame({name: feature.stack() for name, feature in features.items()})
    y      = target.stack().reindex(x.index)
    counts = x.groupby(level=0).size()
    months = counts.index[(counts >= MIN_ASSETS).cummax()]

    # X and Y both average 0 each month, so the regression needs no intercept
    xx, xy = [], []
    for t in months:
        known = y.loc[t].notna()
        x_t   = x.loc[t][known].to_numpy()
        xx.append(x_t.T @ x_t)
        xy.append(x_t.T @ y.loc[t][known].to_numpy())
    xx, xy = np.array(xx), np.array(xy)

    forecast, model = {}, {}
    for i, t in enumerate(months[MIN_MONTHS:], start=MIN_MONTHS):
        penalty     = _choose_penalty(xx[:i], xy[:i]) if alpha is None else alpha
        coef        = _solve(xx[:i].sum(axis=0), xy[:i].sum(axis=0), penalty)
        forecast[t] = x.loc[t] @ coef
        model[t]    = {'alpha': penalty, **dict(zip(x.columns, coef))}

    return pd.DataFrame(forecast).T.reindex(columns=target.columns), pd.DataFrame(model).T
