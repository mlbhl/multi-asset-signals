"""
optimizer.py — Risk model, expected returns and mean-variance portfolio optimisation.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import cvxpy as cp


# ---------------------------------------------------------------------------
# Risk model
# ---------------------------------------------------------------------------
def _shrink_corr(ret: np.ndarray) -> np.ndarray:
    """
    Correlation matrix shrunk toward the average correlation (Ledoit & Wolf 2004,
    "Honey, I Shrunk the Sample Covariance Matrix"). The shrinkage intensity is
    estimated from the same returns.

    ret : returns without missing values (month x asset)
    """
    x    = (ret - ret.mean(axis=0)) / ret.std(axis=0)
    t, n = x.shape
    corr = x.T @ x / t

    avg    = (corr.sum() - n) / (n * (n - 1))
    target = np.full((n, n), avg)
    np.fill_diagonal(target, 1)

    # Sampling variance of the correlations, and its covariance with the target
    var = (x ** 2).T @ (x ** 2) / t - corr ** 2
    cov = (x ** 3).T @ x / t - corr
    np.fill_diagonal(cov, 0)
    error = var.sum() - (np.trace(var) + avg * cov.sum())

    intensity = np.clip(error / ((corr - target) ** 2).sum() / t, 0, 1)
    return (1 - intensity) * corr + intensity * target


def risk_model(
    ret: pd.DataFrame,
    min_assets: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Estimate volatilities (24 months), shrunk correlations (60 months), and
    covariances each month.

    Parameters
    ----------
    ret       : monthly return DataFrame
    min_assets: keep only months where at least this many assets have 60 months
                of returns (0 = all assets); the other assets are NaN that month

    Returns
    -------
    vols       : annualised volatility DataFrame  (monthly index)
    corr_shrunk: shrunk correlation DataFrame     (MultiIndex: date × asset)
    cov_shrunk : shrunk covariance DataFrame      (MultiIndex: date × asset)
    """
    usable = ret.notna().rolling(60).sum() == 60
    dates  = usable.index[usable.sum(axis=1) >= (min_assets or ret.shape[1])]

    vols = (ret.rolling(24).std() * np.sqrt(12)).where(usable).loc[dates]

    corr_shrunk, cov_shrunk = {}, {}
    for t in dates:
        assets = ret.columns[usable.loc[t]]
        corr   = _shrink_corr(ret.loc[:t, assets].iloc[-60:].to_numpy())
        corr_shrunk[t] = pd.DataFrame(corr, assets, assets).reindex(ret.columns, columns=ret.columns)
        cov_shrunk[t]  = corr_shrunk[t] * np.outer(vols.loc[t], vols.loc[t])

    corr_shrunk = pd.concat(corr_shrunk)
    cov_shrunk  = pd.concat(cov_shrunk)

    return vols, corr_shrunk, cov_shrunk


# ---------------------------------------------------------------------------
# Bet size
# ---------------------------------------------------------------------------
def bet_size(ret: pd.DataFrame, min_assets: int = 10) -> pd.Series:
    """
    Multiplier on the signal alpha: below 1 after months rougher than usual, above
    1 after calmer ones, between 0.5 and 2.

    The 24-month volatilities behind the alpha and the risk react late. If actual
    volatility is m times the estimate, the alpha grows by m and the variance by
    m squared, so the best bet is 1/m of the original one.

    Dispersion is the stdev across assets of (monthly return / own 24-month
    volatility). The multiplier is its average so far divided by its average over
    the last 6 months.

    ret        : monthly return DataFrame
    min_assets : leave out months with fewer assets, whose dispersion is unreliable
    """
    scaled     = ret / ret.rolling(24).std()
    dispersion = scaled.std(axis=1).where(scaled.notna().sum(axis=1) >= min_assets)
    recent     = dispersion.rolling(6).mean()
    usual      = recent.expanding(12).mean()
    return (usual / recent).clip(0.5, 2).fillna(1).rename('bet_size')


# ---------------------------------------------------------------------------
# Expected returns
# ---------------------------------------------------------------------------
def expected_returns(
    score: pd.DataFrame,
    vols: pd.DataFrame,
    covs: pd.DataFrame,
    bm: pd.DataFrame,
    ic: float,
    gamma: float,
    size: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Annual expected excess returns: benchmark-implied return + signal alpha.

    The implied return, 2 * gamma * cov @ bm, is the one that makes the benchmark
    optimal when there is no signal (Black & Litterman 1992). The alpha is
    IC * volatility * score (Grinold 1994), so it scales a unitless score to a
    return each asset can plausibly earn.

    Parameters
    ----------
    score : combined signal score, mean 0 and stdev 1 across assets
    vols  : annualised volatilities from risk_model()
    covs  : annualised covariances from risk_model()
    bm    : benchmark weights by date
    ic    : information coefficient of the score for the next month's return
    gamma : risk aversion used in the optimisation
    size  : multiplier on the alpha by month, from bet_size() (default: 1). The
            implied return needs none: it scales with the variance, like the risk
    """
    implied = pd.DataFrame(
        {t: 2 * gamma * covs.loc[t].mul(bm.loc[t], axis=1).sum(axis=1) for t in vols.index}
    ).T
    alpha = ic * np.sqrt(12) * vols * score.loc[vols.index]   # monthly IC -> annual
    if size is not None:
        alpha = alpha.mul(size.loc[vols.index], axis=0)
    return implied + alpha


# ---------------------------------------------------------------------------
# Optimisation strategies
# ---------------------------------------------------------------------------
def _bm_weights(exp_ret: pd.Series, bm: Optional[np.ndarray]) -> np.ndarray:
    """Return benchmark weights (equal weight if bm is None)."""
    if bm is None:
        n = len(exp_ret)
        return np.full(n, 1.0 / n)
    return np.asarray(bm)


def _mvo(
    exp_ret: pd.Series,
    cov: np.ndarray,
    gamma: float,
    prev: Optional[np.ndarray] = None,
    bm: Optional[np.ndarray] = None,
    min_cons: Optional[np.ndarray] = None,
    max_cons: Optional[np.ndarray] = None,
    group_cons: Optional[list[tuple[list[str], float, float]]] = None,
    ar_cons: Optional[float] = None,
    vol_cons: Optional[float] = None,
    to_cons: Optional[float] = None,
    te_cons: Optional[float] = None,
) -> Optional[np.ndarray]:
    """
    Mean-variance optimisation (long-only, fully invested).

    Parameters
    ----------
    exp_ret      : expected excess returns (annual, 0.05 = 5%)
    cov          : covariance matrix (annualised)
    gamma        : risk-aversion coefficient
    prev         : previous portfolio weights (for turnover constraint)
    bm           : benchmark weights (for active-share / TE constraints)
    min_cons     : per-asset lower bounds (array)
    max_cons     : per-asset upper bounds (array)
    group_cons   : (assets, min, max) limits on the total weight of asset groups
    ar_cons      : maximum active share (0-1 scale)
    vol_cons     : maximum annualised volatility (%, e.g. 10 → 10%)
    to_cons      : maximum one-way monthly turnover (%, e.g. 10 → 10%)
    te_cons      : maximum tracking error (%, e.g. 5 → 5%)

    Returns
    -------
    Optimal weight array, or None if all solvers fail.
    """
    n = len(exp_ret)
    x = cp.Variable(n)

    pret = np.array(exp_ret) @ x
    risk = cp.quad_form(x, cov)

    cons = [cp.sum(x) == 1]
    cons.append(x >= (0.01 if min_cons is None else min_cons))
    cons.append(x <= (0.50 if max_cons is None else max_cons))

    for members, lower, upper in group_cons or []:
        total = cp.sum(x[exp_ret.index.isin(members)])
        cons += [total >= lower, total <= upper]

    if ar_cons is not None and bm is not None:
        cons.append(cp.sum(cp.abs(x - bm)) <= 2 * ar_cons)

    if vol_cons is not None:
        risk_target = (vol_cons / 100) ** 2   # cov is annualised
        cons.append(risk <= risk_target)

    if to_cons is not None and prev is not None:
        cons.append(cp.sum(cp.abs(x - prev)) / 2 <= to_cons / 100)

    if te_cons is not None and bm is not None:
        te_target = (te_cons / 100) ** 2   # cov is annualised
        cons.append(cp.quad_form(x - bm, cov) <= te_target)

    prob = cp.Problem(cp.Maximize(pret - gamma * risk), cons)

    # CLARABEL first: SCS alone can miss the optimal weights by up to 0.5%p
    for solver in ['CLARABEL', 'SCS', 'OSQP', 'ECOS']:
        try:
            prob.solve(solver=solver)
            if x.value is not None:
                return x.value
        except cp.error.SolverError:
            continue

    return None  # all solvers failed


# ---------------------------------------------------------------------------
# Rolling optimised weights
# ---------------------------------------------------------------------------
def generate_opt_weight(
    exp_rets: pd.DataFrame,
    vols: pd.DataFrame,
    corrs: pd.DataFrame,
    covs: pd.DataFrame,
    gamma: float,
    h_period: int = 1,
    bm: Optional[pd.DataFrame] = None,
    min_cons: Optional[pd.Series] = None,
    max_cons: Optional[pd.Series] = None,
    group_cons: Optional[list[tuple[list[str], float, float]]] = None,
    ar_cons: Optional[float] = None,
    vol_cons: Optional[float] = None,
    to_cons: Optional[float] = None,
    te_cons: Optional[float] = None,
    start_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate rolling optimal portfolio weights.

    Each month uses only the assets that risk_model() could estimate; the
    others get a weight of 0.

    Parameters
    ----------
    exp_rets  : expected returns from expected_returns()
    vols      : annualised volatility estimates from risk_model()
    corrs     : shrunk correlation estimates from risk_model()
    covs      : shrunk covariance estimates from risk_model()
    gamma     : risk aversion, as used in expected_returns()
    h_period  : weight-smoothing holding period (months)
    bm        : benchmark weights by date
    min_cons, max_cons : weight limits by asset
    start_date: optional start date filter for output weights

    Returns
    -------
    weights : DataFrame of portfolio weights indexed by rebalancing date
    """
    # Determine rebalancing dates (intersection of signal and risk data)
    reb_date = exp_rets.index[exp_rets.index >= vols.index.min()]

    # Make mutable copies
    vols_  = vols.copy()
    corrs_ = corrs.copy()
    covs_  = covs.copy()

    # Extend risk estimates to the latest signal date if needed
    last_vol  = vols_.index[-1]
    last_cov  = covs_.index[-1][0]
    last_reb  = reb_date[-1]

    if last_vol < last_reb:
        vols_.rename(index={last_vol: last_reb}, inplace=True)
    if last_cov < last_reb:
        corrs_.rename(index={last_cov: last_reb}, level=0, inplace=True)
        covs_.rename(index={last_cov: last_reb},  level=0, inplace=True)

    rows = []
    prev_wgt: Optional[pd.Series] = None

    for t in reb_date:
        solved = None
        assets = exp_rets.columns
        if t in covs_.index.get_level_values(0):
            cov    = covs_.loc[t].dropna(how='all').dropna(how='all', axis=1)
            assets = cov.index
            solved = _mvo(
                exp_rets.loc[t, assets], cov.values, gamma,
                prev=None if prev_wgt is None else prev_wgt[assets].values,
                bm=None if bm is None else bm.loc[t, assets].values,
                min_cons=None if min_cons is None else min_cons[assets].values,
                max_cons=None if max_cons is None else max_cons[assets].values,
                group_cons=group_cons,
                ar_cons=ar_cons, vol_cons=vol_cons,
                to_cons=to_cons, te_cons=te_cons,
            )
        if solved is None:
            print(f"  {t:%Y-%m}: no solution, using benchmark weights")
            solved = _bm_weights(exp_rets.loc[t, assets],
                                 None if bm is None else bm.loc[t, assets].values)

        prev_wgt = pd.Series(solved, index=assets).reindex(exp_rets.columns, fill_value=0.0)
        rows.append(prev_wgt.to_frame(t).T)

    weights = pd.concat(rows)
    weights = weights.rolling(h_period, min_periods=h_period).mean().dropna()

    if start_date is not None:
        weights = weights[start_date:]

    return weights
