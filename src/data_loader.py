"""
data_loader.py — Load and preprocess all datasets.

Proxy usage
-----------
Pass a proxy URL string to any load function, e.g.
    proxy = 'http://46.2.90.210:8080'
Pass None (default) to disable proxy.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
from typing import Optional

import time

import numpy as np
import pandas as pd
import pandas_datareader.data as web
import requests
import statsmodels.api as sm
import yfinance as yf
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay, MonthEnd

from .config import DATA_DIR, ASSETS, EXCEL_FX, SP500_INDEX


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _make_session(proxy: Optional[str]) -> Optional[requests.Session]:
    """Return a requests.Session with proxy settings, or None."""
    if proxy is None:
        return None
    session = requests.Session()
    session.proxies.update({'http': proxy, 'https': proxy})
    return session


# ---------------------------------------------------------------------------
# Fama-French data
# ---------------------------------------------------------------------------
def load_ff_factors(
    start: str = '1970-01-01',
    proxy: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load Fama-French 5-factor (monthly) and market factor (daily) data.

    Note: Ken French's website has up to 2-month data delay.

    Returns
    -------
    fivefactor : monthly DataFrame  (MKT, SMB, HML, RMW, CMA)
    riskfree   : monthly DataFrame  (RF)
    mkt_daily  : daily DataFrame    (MKT)
    """
    kwargs: dict = {}
    session = _make_session(proxy)
    if session is not None:
        kwargs['session'] = session

    ff5_dict = web.DataReader(
        'F-F_Research_Data_5_Factors_2x3', 'famafrench', start=start, **kwargs
    )
    fivefactor = (
        ff5_dict[0]
        .div(100)
        .rename(columns={'Mkt-RF': 'MKT'})
        .drop(columns=['RF'])
    )
    fivefactor.index = fivefactor.index.astype('datetime64[ns]')
    fivefactor = fivefactor.resample('BM').last()

    riskfree = ff5_dict[0].div(100)[['RF']]
    riskfree.index = riskfree.index.astype('datetime64[ns]')
    riskfree = riskfree.resample('BM').last()

    ff_daily_dict = web.DataReader(
        'F-F_Research_Data_Factors_daily', 'famafrench', start=start, **kwargs
    )
    mkt_daily = ff_daily_dict[0].div(100).rename(columns={'Mkt-RF': 'MKT'})[['MKT']]

    return fivefactor, riskfree, mkt_daily


# ---------------------------------------------------------------------------
# Local Excel data
# ---------------------------------------------------------------------------
def load_asset_data(
    filepath: Optional[Path] = None,
    assets: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load asset price data and macro predictors from the Excel file.

    Returns
    -------
    df       : monthly asset prices in US dollars (BM frequency)
    macro_df : monthly macro predictors
    raw      : full raw DataFrame (all columns, original frequency)
    """
    if filepath is None:
        filepath = DATA_DIR / 'mas_dataset.xlsx'
    if assets is None:
        assets = ASSETS

    raw = pd.read_excel(filepath, sheet_name='data', index_col='Date')

    df = raw[assets].resample('BM').last()
    for asset, fx in EXCEL_FX.items():
        if asset in df:
            df[asset] /= raw[fx].resample('BM').last()

    macros = ['dp', 'tbl', 'lty', 'aaa', 'baa']
    macro_df = raw[macros].resample('BM').last()

    return df, macro_df, raw


# ---------------------------------------------------------------------------
# yfinance data
# ---------------------------------------------------------------------------
_FRED_MACRO_CODES = {
    'tbl': 'TB3MS',     # 3-Month Treasury Bill
    'lty': 'GS10',      # 10-Year Treasury Constant Maturity
    'aaa': 'AAA',       # Moody's Aaa Corporate Bond Yield
    'baa': 'BAA',       # Moody's Baa Corporate Bond Yield
}


def _check_prices(raw: pd.DataFrame) -> None:
    """
    Stop if a ticker has no price in the latest month. It would otherwise be
    dropped from the signals and the optimiser without notice.
    """
    last    = pd.to_datetime(raw.apply(pd.Series.last_valid_index))
    latest  = last.max()
    missing = last.index[~(last >= latest.replace(day=1))] if last.notna().any() else last.index
    if len(missing):
        raise RuntimeError(f"No current prices from yfinance for: {', '.join(missing)}. "
                           "Try again later, or check the tickers.")
    behind = last[last < latest]
    if len(behind):
        print(f"Prices end before {latest:%Y-%m-%d} for: "
              + ', '.join(f'{t} ({d:%Y-%m-%d})' for t, d in behind.items()))


def load_asset_data_yfinance(
    assets: Optional[list[str]] = None,
    start: str = '2007-01-01',
    end: Optional[str] = None,
    proxy: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load asset price data from yfinance and macro predictors from FRED.

    Parameters
    ----------
    assets : list of ETF ticker symbols (default: ASSETS from config)
    start  : download start date
    end    : download end date (default: today)
    proxy  : optional proxy URL

    Returns
    -------
    df       : monthly asset prices (BM frequency)
    macro_df : monthly macro predictors (tbl, lty, aaa, baa, dp)
    raw      : daily DataFrame with all asset prices and the S&P 500 index
    """
    if assets is None:
        assets = ASSETS

    # --- Asset prices from yfinance ---
    # Include VCLT (needed by build_seven_factor) and the S&P 500 index (needed by
    # ridge.py) even if not in assets
    extra_tickers = [t for t in ['VCLT', SP500_INDEX] if t not in assets]
    download_tickers = assets + extra_tickers

    raw = yf.download(
        download_tickers,
        start=start,
        end=end,
        proxy=proxy,
        progress=False,
    )['Close']

    # yf.download returns MultiIndex columns for multiple tickers;
    # ensure column order matches the requested tickers list
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.droplevel(0, axis=1)
    # The index has a longer history than the assets, so it does not count here
    raw = raw.reindex(columns=download_tickers).dropna(how='all', subset=assets)
    raw.index = pd.to_datetime(raw.index)
    raw.index.name = 'Date'

    # Until the close, today's row holds live prices
    now = pd.Timestamp.now(tz='America/New_York').tz_localize(None)
    if now.hour < 17:
        raw = raw[raw.index < now.normalize()]

    _check_prices(raw)

    df = raw[assets].resample('BM').last()

    # --- Macro predictors from FRED ---
    kwargs: dict = {}
    session = _make_session(proxy)
    if session is not None:
        kwargs['session'] = session

    macro_parts = {}
    for name, fred_code in _FRED_MACRO_CODES.items():
        series = web.DataReader(fred_code, 'fred', start=start, **kwargs)
        macro_parts[name] = series.iloc[:, 0]  # keep as % (consistent with Excel source)

    # FRED dates months by their first day; align to month-end before joining dp
    macro_raw = pd.DataFrame(macro_parts).resample('BM').last()

    # Dividend-price ratio (dp): approximate from S&P 500 ETF (VOO / SPY)
    # Trailing 12-month dividend yield in %, consistent with Excel source
    sp_ticker = 'VOO' if 'VOO' in assets else 'SPY'
    sp = yf.Ticker(sp_ticker)
    divs = sp.dividends
    if divs is not None and len(divs) > 0:
        divs.index = divs.index.tz_localize(None)
        annual_div = divs.resample('BM').sum().rolling(12).sum()
        sp_price = raw[sp_ticker].resample('BM').last()
        dp = (annual_div / sp_price * 100).dropna()
        dp.name = 'dp'
        macro_raw = macro_raw.join(dp)
    else:
        macro_raw['dp'] = np.nan

    return df, macro_raw, raw


# ---------------------------------------------------------------------------
# Alpha Vantage data
# ---------------------------------------------------------------------------
_AV_BASE_URL = 'https://www.alphavantage.co/query'


def _av_monthly_prices(
    ticker: str,
    api_key: str,
    proxy: Optional[str] = None,
) -> pd.Series:
    """Fetch full monthly adjusted close prices for a single ticker from Alpha Vantage."""
    params = {
        'function': 'TIME_SERIES_MONTHLY_ADJUSTED',
        'symbol': ticker,
        'apikey': api_key,
    }
    proxies = {'http': proxy, 'https': proxy} if proxy else None
    resp = requests.get(_AV_BASE_URL, params=params, proxies=proxies, timeout=30)
    data = resp.json()

    if 'Monthly Adjusted Time Series' not in data:
        note = data.get('Note', data.get('Information', str(data)))
        raise RuntimeError(f'Alpha Vantage error for {ticker}: {note}')

    ts = data['Monthly Adjusted Time Series']
    series = (
        pd.Series({k: float(v['5. adjusted close']) for k, v in ts.items()})
        .rename(ticker)
        .sort_index()
    )
    series.index = pd.to_datetime(series.index)
    return series


def load_asset_data_alphavantage(
    api_key: str,
    assets: Optional[list[str]] = None,
    start: str = '2007-01-01',
    end: Optional[str] = None,
    proxy: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load asset price data from Alpha Vantage and macro predictors from FRED.

    Parameters
    ----------
    api_key : Alpha Vantage API key (get free at alphavantage.co)
    assets  : list of ETF ticker symbols (default: ASSETS from config)
    start   : start date for filtering
    end     : end date for filtering (default: today)
    proxy   : optional proxy URL

    Returns
    -------
    df       : monthly asset prices (BM frequency)
    macro_df : monthly macro predictors (tbl, lty, aaa, baa, dp)
    raw      : daily DataFrame with all asset prices
    """
    if assets is None:
        assets = ASSETS

    # --- Asset prices from Alpha Vantage ---
    extra_tickers = [t for t in ['VCLT'] if t not in assets]
    download_tickers = assets + extra_tickers

    price_series = []
    for i, ticker in enumerate(download_tickers):
        if i > 0:
            time.sleep(12)  # free tier: 5 requests/minute
        price_series.append(_av_monthly_prices(ticker, api_key, proxy=proxy))

    raw = pd.DataFrame(price_series).T
    raw.index = pd.to_datetime(raw.index)
    raw.index.name = 'Date'
    raw = raw.sort_index()

    if start:
        raw = raw.loc[start:]
    if end:
        raw = raw.loc[:end]

    df = raw[assets].resample('BM').last()

    # --- Macro predictors from FRED (same as yfinance path) ---
    kwargs: dict = {}
    session = _make_session(proxy)
    if session is not None:
        kwargs['session'] = session

    macro_parts = {}
    for name, fred_code in _FRED_MACRO_CODES.items():
        series = web.DataReader(fred_code, 'fred', start=start, **kwargs)
        macro_parts[name] = series.iloc[:, 0]

    # FRED dates months by their first day; align to month-end before joining dp
    macro_raw = pd.DataFrame(macro_parts).resample('BM').last()

    # Dividend-price ratio (dp)
    sp_ticker = 'VOO' if 'VOO' in assets else 'SPY'
    sp_divs_params = {
        'function': 'DIVIDENDS',
        'symbol': sp_ticker,
        'apikey': api_key,
    }
    proxies = {'http': proxy, 'https': proxy} if proxy else None
    div_resp = requests.get(_AV_BASE_URL, params=sp_divs_params, proxies=proxies, timeout=30)
    div_data = div_resp.json()

    if 'data' in div_data and len(div_data['data']) > 0:
        divs = pd.Series(
            {r['ex_dividend_date']: float(r['amount']) for r in div_data['data']}
        ).sort_index()
        divs.index = pd.to_datetime(divs.index)
        annual_div = divs.resample('BM').sum().rolling(12).sum()
        sp_price = raw[sp_ticker].resample('BM').last()
        dp = (annual_div / sp_price * 100).dropna()
        dp.name = 'dp'
        macro_raw = macro_raw.join(dp)
    else:
        macro_raw['dp'] = np.nan

    return df, macro_raw, raw


# ---------------------------------------------------------------------------
# EODHD data
# ---------------------------------------------------------------------------
_EODHD_BASE_URL = 'https://eodhd.com/api'


def _eodhd_prices(
    ticker: str,
    api_key: str,
    start: str = '2007-01-01',
    proxy: Optional[str] = None,
) -> pd.Series:
    """Fetch monthly adjusted close prices for a US ticker from EODHD."""
    url = f'{_EODHD_BASE_URL}/eod/{ticker}.US'
    params = {
        'from': start,
        'period': 'm',
        'api_token': api_key,
        'fmt': 'json',
        'order': 'a',
    }
    proxies = {'http': proxy, 'https': proxy} if proxy else None
    resp = requests.get(url, params=params, proxies=proxies, timeout=30)
    data = resp.json()

    if isinstance(data, dict) and ('error' in data or 'message' in data):
        raise RuntimeError(f'EODHD error for {ticker}: {data}')
    if not data:
        raise RuntimeError(f'EODHD returned no data for {ticker}')

    series = pd.Series(
        {r['date']: r['adjusted_close'] for r in data}
    ).rename(ticker).sort_index()
    series.index = pd.to_datetime(series.index)
    return series


def load_asset_data_eodhd(
    api_key: str,
    assets: Optional[list[str]] = None,
    start: str = '2007-01-01',
    end: Optional[str] = None,
    proxy: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load asset price data from EODHD and macro predictors from FRED.

    Parameters
    ----------
    api_key : EODHD API key (register at eodhd.com)
    assets  : list of ETF ticker symbols (default: ASSETS from config)
    start   : start date for filtering
    end     : end date for filtering (default: today)
    proxy   : optional proxy URL

    Returns
    -------
    df       : monthly asset prices (BM frequency)
    macro_df : monthly macro predictors (tbl, lty, aaa, baa, dp)
    raw      : monthly DataFrame with all asset prices
    """
    if assets is None:
        assets = ASSETS

    extra_tickers = [t for t in ['VCLT'] if t not in assets]
    download_tickers = assets + extra_tickers

    price_series = []
    for ticker in download_tickers:
        price_series.append(_eodhd_prices(ticker, api_key, start=start, proxy=proxy))

    raw = pd.DataFrame(price_series).T
    raw.index = pd.to_datetime(raw.index)
    raw.index.name = 'Date'
    raw = raw.sort_index()

    if end:
        raw = raw.loc[:end]

    df = raw[assets].resample('BM').last()

    # --- Macro predictors from FRED ---
    kwargs: dict = {}
    session = _make_session(proxy)
    if session is not None:
        kwargs['session'] = session

    macro_parts = {}
    for name, fred_code in _FRED_MACRO_CODES.items():
        series = web.DataReader(fred_code, 'fred', start=start, **kwargs)
        macro_parts[name] = series.iloc[:, 0]

    # FRED dates months by their first day; align to month-end before joining dp
    macro_raw = pd.DataFrame(macro_parts).resample('BM').last()

    # Dividend-price ratio (dp) from EODHD dividends
    sp_ticker = 'VOO' if 'VOO' in assets else 'SPY'
    div_url = f'{_EODHD_BASE_URL}/div/{sp_ticker}.US'
    div_params = {
        'from': start,
        'api_token': api_key,
        'fmt': 'json',
    }
    proxies = {'http': proxy, 'https': proxy} if proxy else None
    div_resp = requests.get(div_url, params=div_params, proxies=proxies, timeout=30)
    div_data = div_resp.json()

    if isinstance(div_data, list) and len(div_data) > 0:
        divs = pd.Series(
            {r['date']: float(r['value']) for r in div_data}
        ).sort_index()
        divs.index = pd.to_datetime(divs.index)
        annual_div = divs.resample('BM').sum().rolling(12).sum()
        sp_price = raw[sp_ticker].resample('BM').last()
        dp = (annual_div / sp_price * 100).dropna()
        dp.name = 'dp'
        macro_raw = macro_raw.join(dp)
    else:
        macro_raw['dp'] = np.nan

    return df, macro_raw, raw


# ---------------------------------------------------------------------------
# Derived series
# ---------------------------------------------------------------------------
def build_returns(
    df: pd.DataFrame,
    riskfree: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute monthly excess returns and cumulative excess-return price index.

    Returns
    -------
    ret   : monthly excess returns (excess over RF)
    price : cumulative excess-return index (base 1000)
    """
    rf_ = df.join(riskfree)['RF'].ffill()
    ret = df.pct_change().sub(rf_, axis=0)[1:]
    price = np.cumprod(1 + ret) * 1000
    return ret, price


class _NYSECalendar(AbstractHolidayCalendar):
    """Scheduled NYSE holidays (one-off closures are not known in advance)."""
    rules = [
        Holiday('New Year', month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday('Juneteenth', month=6, day=19, start_date='2022-01-01', observance=nearest_workday),
        Holiday('Independence Day', month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday('Christmas', month=12, day=25, observance=nearest_workday),
    ]


def _trading_days_left(day: pd.Timestamp) -> int:
    """Trading days after `day` until the end of its month."""
    return len(pd.date_range(day + pd.Timedelta(days=1), day + MonthEnd(0),
                             freq=CustomBusinessDay(calendar=_NYSECalendar())))


def build_signal_prices(
    df: pd.DataFrame,
    raw: pd.DataFrame,
    lag: int,
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """
    Prices behind each month's signals: the close `lag` trading days before
    month-end, so that the trade can be made at the month-end close. While that
    day has not come yet, the current month uses its latest close.

    Returns
    -------
    prices      : monthly prices, labelled with the same month-ends as df
    signal_days : date of the prices in each row
    provisional : True while the latest row can still change
    """
    if lag < 0:
        raise ValueError(f'lag must be 0 or more, got {lag}')

    daily     = raw[df.columns].dropna(how='all')
    days_left = _trading_days_left(daily.index[-1])
    month_end = daily.index.searchsorted(df.index, side='right') - 1
    if lag == 0:
        return df, pd.Series(daily.index[month_end.clip(0)], df.index), days_left > 0
    if daily.index.to_series().diff().median() > pd.Timedelta(days=5):
        raise ValueError('lag needs daily prices, but this data source is monthly')

    month_end[-1] += days_left
    signal_day = np.minimum(month_end - lag, len(daily) - 1)

    prices = daily.ffill().iloc[signal_day.clip(0)].set_axis(df.index)
    prices[signal_day < 0] = np.nan
    signal_days = pd.Series(daily.index[signal_day.clip(0)], df.index)
    return prices, signal_days, days_left > lag


def build_market_states(
    fivefactor: pd.DataFrame,
    mkt_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construct market-state and volatility-state indicator variables.

    Market states — Goyal et al. (2024), Eq. (9):
        up_state   = 1 if 3-year cumulative log return >= 0
        down_state = 1 otherwise

    Volatility states — Goyal et al. (2024), Eq. (10):
        hivol_state = 1 if 12-month vol >= 36-month vol
        lovol_state = 1 otherwise

    All state variables are lagged one period to avoid look-ahead bias.
    """
    # Market state
    mkt = (
        np.log1p(fivefactor[['MKT']])
        .rolling(36).sum()
        .dropna()
        .ge(0)
        .astype(int)
        .rename(columns={'MKT': 'up_state'})
    )
    mkt['down_state'] = (mkt['up_state'] == 0).astype(int)
    mkt = mkt.shift()[1:]

    # Volatility state
    vol_12m = (mkt_daily.rolling(21 * 12).std() * np.sqrt(21)).resample('BM').last()[35:]
    vol_36m = (mkt_daily.rolling(21 * 36).std() * np.sqrt(21)).resample('BM').last()[35:]
    vol = (vol_12m >= vol_36m).astype(int).rename(columns={'MKT': 'hivol_state'})
    vol['lovol_state'] = (vol['hivol_state'] == 0).astype(int)
    vol = vol.shift()[1:]

    return mkt, vol


def build_macro_factors(macro_df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct macroeconomic predictor variables and lag one period.

    Chordia and Shivakumar (2002), Eq. (1).
    """
    df = macro_df.copy()
    df['term_factor'] = df['lty'] - df['tbl']
    df['def_factor']  = df['baa'] - df['aaa']
    macrofactor = df[['dp', 'tbl', 'term_factor', 'def_factor']].rename(
        columns={'dp': 'div_factor', 'tbl': 'yld_factor'}
    )
    return macrofactor.shift()[1:]


def build_seven_factor(
    fivefactor: pd.DataFrame,
    raw: pd.DataFrame,
    riskfree: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct 7-factor model:
        5 Fama-French factors + TERM (term premium) + DEF (default premium).

    TERM = VGLT excess return over RF
    DEF  = VCLT excess return over VGLT
    """
    bond_ret = raw[['VGLT', 'VCLT']].resample('BM').last().pct_change()
    sevenfactor = fivefactor.join(bond_ret).join(riskfree)
    sevenfactor['TERM'] = sevenfactor['VGLT'] - sevenfactor['RF']
    sevenfactor['DEF']  = sevenfactor['VCLT'] - sevenfactor['VGLT']
    sevenfactor.drop(columns=['VGLT', 'VCLT', 'RF'], inplace=True)
    sevenfactor.dropna(inplace=True)
    return sevenfactor


def build_emrp(
    macrofactor: pd.DataFrame,
    fivefactor: pd.DataFrame,
) -> tuple[pd.DataFrame, object]:
    """
    Estimate Expected Market Risk Premium (EMRP) via OLS of MKT on macro factors.

    Petkova and Zhang (2005).

    Returns
    -------
    emrp : DataFrame with EMRP fitted values and business-cycle state dummies
    res  : statsmodels OLS result object
    """
    data = macrofactor.join(fivefactor[['MKT']]).dropna()
    y = data['MKT']
    X = sm.add_constant(data.drop(columns=['MKT']))
    res = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': 12})

    emrp = pd.DataFrame(res.fittedvalues, columns=['EMRP'])
    upper_10 = np.percentile(emrp['EMRP'], 90)
    avg      = emrp['EMRP'].mean()
    lower_10 = np.percentile(emrp['EMRP'], 10)

    emrp['peak']      = (emrp['EMRP'] <= lower_10).astype(int)
    emrp['expansion'] = ((emrp['EMRP'] > lower_10) & (emrp['EMRP'] < avg)).astype(int)
    emrp['recession'] = ((emrp['EMRP'] > avg) & (emrp['EMRP'] < upper_10)).astype(int)
    emrp['trough']    = (emrp['EMRP'] >= upper_10).astype(int)
    emrp['non-trough']= (emrp['EMRP'] < upper_10).astype(int)

    return emrp, res


# ---------------------------------------------------------------------------
# Convenience: load everything at once
# ---------------------------------------------------------------------------
def load_all(
    data_file: Optional[Path] = None,
    ff_start: str = '1970-01-01',
    proxy: Optional[str] = None,
    assets: Optional[list[str]] = None,
    source: str = 'excel',
    av_api_key: Optional[str] = None,
    eodhd_api_key: Optional[str] = None,
    lag: int = 0,
) -> dict:
    """
    Load and assemble all datasets.

    Parameters
    ----------
    data_file      : path to the Excel data file (default: DATA_DIR / 'mas_dataset.xlsx')
    ff_start       : start date for Fama-French download
    proxy          : optional proxy URL, e.g. 'http://host:port'
    assets         : asset ticker list (default: ASSETS from config)
    source         : 'excel' (default), 'yfinance', 'alphavantage', or 'eodhd'
    av_api_key     : Alpha Vantage API key (required when source='alphavantage')
    eodhd_api_key  : EODHD API key (required when source='eodhd')
    lag            : trading days from the signal to the month-end trade

    Returns
    -------
    dict with keys:
        fivefactor, riskfree, mkt_daily,
        df, macro_df, raw,
        ret, price              : month-end to month-end, earned by the portfolios
        signal_ret              : returns behind the signals and risk estimates
        signal_days             : date of the prices behind each month's signals
        signal_date, provisional: the latest of these dates, and whether it can still change
        mkt, vol,
        macrofactor, sevenfactor
    """
    fivefactor, riskfree, mkt_daily = load_ff_factors(start=ff_start, proxy=proxy)

    if source == 'eodhd':
        if eodhd_api_key is None:
            raise ValueError("eodhd_api_key is required when source='eodhd'")
        df, macro_df, raw = load_asset_data_eodhd(
            api_key=eodhd_api_key, assets=assets, start=ff_start, proxy=proxy,
        )
    elif source == 'alphavantage':
        if av_api_key is None:
            raise ValueError("av_api_key is required when source='alphavantage'")
        df, macro_df, raw = load_asset_data_alphavantage(
            api_key=av_api_key, assets=assets, start=ff_start, proxy=proxy,
        )
    elif source == 'yfinance':
        df, macro_df, raw = load_asset_data_yfinance(
            assets=assets, start=ff_start, proxy=proxy,
        )
    else:
        df, macro_df, raw = load_asset_data(filepath=data_file, assets=assets)

    ret, price                      = build_returns(df, riskfree)
    signal_df, signal_days, provisional = build_signal_prices(df, raw, lag)
    signal_ret, _                   = build_returns(signal_df, riskfree)
    mkt, vol                        = build_market_states(fivefactor, mkt_daily)
    macrofactor                     = build_macro_factors(macro_df)
    sevenfactor                     = build_seven_factor(fivefactor, raw, riskfree)

    return dict(
        fivefactor=fivefactor, riskfree=riskfree, mkt_daily=mkt_daily,
        df=df, macro_df=macro_df, raw=raw,
        ret=ret, price=price,
        signal_ret=signal_ret, signal_days=signal_days, signal_date=signal_days.iloc[-1],
        provisional=provisional,
        mkt=mkt, vol=vol,
        macrofactor=macrofactor, sevenfactor=sevenfactor,
    )
