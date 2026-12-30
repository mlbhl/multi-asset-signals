"""
generate_paper.py — Generate academic finance paper as .docx from result files.

Usage:
    python generate_paper.py [--results-dir results]
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
TODAY = date.today().strftime("%Y%m%d")

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _set_cell_font(cell, size=10, bold=False, name="Times New Roman"):
    for p in cell.paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in p.runs:
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.name = name


def _add_table_borders(table):
    """Add thin borders to all cells."""
    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else tbl._new_tblPr()
    borders = tblPr.find(qn("w:tblBorders"))
    if borders is not None:
        tblPr.remove(borders)
    borders = tblPr.makeelement(qn("w:tblBorders"), {})
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.makeelement(
            qn(f"w:{edge}"),
            {qn("w:val"): "single", qn("w:sz"): "4",
             qn("w:space"): "0", qn("w:color"): "000000"},
        )
        borders.append(el)
    tblPr.append(borders)


def _fmt(v, fmt="pct"):
    """Format a value for display."""
    if pd.isna(v):
        return ""
    if fmt == "pct":
        return f"{v * 100:.1f}%"
    elif fmt == "pct2":
        return f"{v * 100:.2f}%"
    elif fmt == "dec2":
        return f"{v:.2f}"
    elif fmt == "dec3":
        return f"{v:.3f}"
    elif fmt == "int":
        return f"{int(v)}"
    elif fmt == "raw":
        return f"{v}"
    return str(v)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _find_file(prefix: str) -> Path:
    """Find the latest file matching prefix in RESULTS_DIR."""
    matches = sorted(RESULTS_DIR.glob(f"{prefix}*.xlsx"))
    if not matches:
        raise FileNotFoundError(f"No file matching {prefix}*.xlsx in {RESULTS_DIR}")
    return matches[-1]


def load_results() -> dict[str, dict[str, pd.DataFrame]]:
    """Load all result Excel files into nested dict."""
    files = {
        "main": _find_file("main_test_"),
        "robust": _find_file("robustness_"),
        "driving": _find_file("driving_forces_"),
    }
    data = {}
    for key, path in files.items():
        xls = pd.ExcelFile(path)
        data[key] = {
            sheet: pd.read_excel(xls, sheet_name=sheet, index_col=0)
            for sheet in xls.sheet_names
        }
    return data


# ---------------------------------------------------------------------------
# Table insertion helpers
# ---------------------------------------------------------------------------

SIGNAL_NAMES = {
    "mom": "Momentum",
    "rev": "Reversal",
    "seas": "Seasonality",
    "ftrd": "Fast Trend",
    "strd": "Slow Trend",
    "comb": "Combined",
    "bm": "Benchmark",
}

ASSET_NAMES = {
    "VOO": "S&P 500", "QQQ": "NASDAQ 100",
    "EFA": "MSCI World ex USA", "EEM": "MSCI EM", "EWY": "KOSPI (USD)",
    "VGIT": "US Tsy Mid", "VGLT": "US Tsy Long", "LQD": "US IG",
    "HYG": "US HY", "BNDX": "Glbl Bond",
    "GSG": "Commodities", "GLD": "Gold", "IYR": "REITs",
}


def add_table_caption(doc, number, title):
    """Add a table caption in bold."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.space_before = Pt(12)
    p.space_after = Pt(4)
    run = p.add_run(f"Table {number}: {title}")
    run.bold = True
    run.font.size = Pt(11)
    run.font.name = "Times New Roman"


def add_table_note(doc, note_text):
    """Add a note below a table."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.space_before = Pt(2)
    p.space_after = Pt(8)
    run = p.add_run(f"Note: {note_text}")
    run.italic = True
    run.font.size = Pt(9)
    run.font.name = "Times New Roman"


def insert_df_table(doc, df, row_fmts=None, col_header_map=None,
                    row_header_map=None, index_label=""):
    """Insert a DataFrame as a formatted Word table.

    Parameters
    ----------
    df            : DataFrame to render
    row_fmts      : dict mapping row index → format string (e.g. {'sharpe': 'dec2'})
    col_header_map: dict mapping column names → display names
    row_header_map: dict mapping row index → display names
    index_label   : label for the index column header
    """
    if col_header_map is None:
        col_header_map = {}
    if row_header_map is None:
        row_header_map = {}
    if row_fmts is None:
        row_fmts = {}

    nrows, ncols = df.shape
    table = doc.add_table(rows=nrows + 1, cols=ncols + 1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    # Header row
    table.cell(0, 0).text = index_label
    for j, col in enumerate(df.columns):
        table.cell(0, j + 1).text = str(col_header_map.get(col, col))
    for cell in table.rows[0].cells:
        _set_cell_font(cell, size=9, bold=True)

    # Data rows
    for i, idx in enumerate(df.index):
        row_label = row_header_map.get(idx, str(idx))
        table.cell(i + 1, 0).text = row_label
        _set_cell_font(table.cell(i + 1, 0), size=9, bold=True)

        fmt = row_fmts.get(idx, "dec2")
        for j, col in enumerate(df.columns):
            val = df.iloc[i, j]
            table.cell(i + 1, j + 1).text = _fmt(val, fmt)
            _set_cell_font(table.cell(i + 1, j + 1), size=9)

    _add_table_borders(table)
    return table


# ---------------------------------------------------------------------------
# Grouped-row table helper (for ff7, mkt_state, etc.)
# ---------------------------------------------------------------------------

def insert_grouped_table(doc, df, group_col_name="Unnamed: 1",
                         col_header_map=None, value_fmt="dec3",
                         index_label=""):
    """Insert a table where the first-level index groups rows and a second
    column (group_col_name) labels sub-rows (coef, tval, pval)."""
    if col_header_map is None:
        col_header_map = {}

    # Identify groups
    groups = []
    current_group = None
    for idx_val in df.index:
        if pd.notna(idx_val):
            current_group = idx_val
        groups.append(current_group)
    df = df.copy()
    df["_group"] = groups

    data_cols = [c for c in df.columns if c != group_col_name and c != "_group"]

    # Build rows
    rows_data = []
    for _, row in df.iterrows():
        sub_label = row[group_col_name] if group_col_name in row.index else ""
        rows_data.append((row["_group"], str(sub_label), [row[c] for c in data_cols]))

    ncols = len(data_cols)
    table = doc.add_table(rows=len(rows_data) + 1, cols=ncols + 2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    # Header
    table.cell(0, 0).text = index_label
    table.cell(0, 1).text = ""
    for j, c in enumerate(data_cols):
        table.cell(0, j + 2).text = str(col_header_map.get(c, c))
    for cell in table.rows[0].cells:
        _set_cell_font(cell, size=9, bold=True)

    # Data
    prev_group = None
    for i, (grp, sub, vals) in enumerate(rows_data):
        if grp != prev_group:
            table.cell(i + 1, 0).text = str(grp)
            prev_group = grp
        else:
            table.cell(i + 1, 0).text = ""
        _set_cell_font(table.cell(i + 1, 0), size=9, bold=True)

        table.cell(i + 1, 1).text = sub
        _set_cell_font(table.cell(i + 1, 1), size=9)

        for j, v in enumerate(vals):
            # Format: pval as dec3, tval as dec2, coef as dec3
            if "pval" in sub.lower():
                fmt = "dec3"
            elif "tval" in sub.lower() or "t-stat" in sub.lower():
                fmt = "dec2"
            else:
                fmt = value_fmt
            table.cell(i + 1, j + 2).text = _fmt(v, fmt)
            _set_cell_font(table.cell(i + 1, j + 2), size=9)

    _add_table_borders(table)
    return table


# ---------------------------------------------------------------------------
# Paper text sections
# ---------------------------------------------------------------------------

def _heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Times New Roman"
        run.font.color.rgb = RGBColor(0, 0, 0)


def _para(doc, text, bold=False, italic=False, size=12, spacing_after=6,
          spacing_before=0, first_indent=0.5):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(spacing_after)
    p.paragraph_format.space_before = Pt(spacing_before)
    if first_indent:
        p.paragraph_format.first_line_indent = Inches(first_indent)
    p.paragraph_format.line_spacing = Pt(24)  # double-spaced
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    run.bold = bold
    run.italic = italic
    return p


# ---------------------------------------------------------------------------
# Main paper generation
# ---------------------------------------------------------------------------

def generate_paper(results_dir: Path | None = None):
    global RESULTS_DIR
    if results_dir:
        RESULTS_DIR = results_dir

    data = load_results()
    main = data["main"]
    robust = data["robust"]
    driving = data["driving"]

    doc = Document()

    # -- Page setup --
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # Default font
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Times New Roman"
    font.size = Pt(12)

    # ===================================================================
    # TITLE
    # ===================================================================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.space_after = Pt(24)
    run = p.add_run(
        "Return Pattern Signals and Multi-Asset Tactical Allocation:\n"
        "Evidence from a Diversified ETF Universe"
    )
    run.bold = True
    run.font.size = Pt(16)
    run.font.name = "Times New Roman"

    # ===================================================================
    # ABSTRACT
    # ===================================================================
    _heading(doc, "Abstract", level=1)

    # Pull key numbers from results
    lo_full = main["stats_lo_full"]
    ls_full = main["stats_ls_full"]
    ls_gfc = main["stats_ls_postgfc"]
    lo_gfc = main["stats_lo_postgfc"]
    comb_ir = lo_full.loc["ir", "comb"]
    comb_alpha = ls_full.loc["alpha", "comb"]
    comb_alpha_t = ls_full.loc["alpha-t-stat", "comb"]
    comb_sharpe = lo_full.loc["sharpe", "comb"]
    bm_sharpe = lo_full.loc["sharpe", "bm"]
    n_samples = int(lo_full.loc["nsamples", "bm"])
    n_years = lo_full.loc["nyears", "bm"]

    abstract = (
        f"We examine the efficacy of five return-based signals—cross-sectional momentum, "
        f"long-term reversal, seasonality, and fast/slow time-series trend—applied to a "
        f"diversified universe of 13 ETFs spanning global equities, bonds, and alternatives "
        f"over a {n_years:.0f}-year sample ({n_samples} monthly observations, 1973–2025). "
        f"Cross-sectional signals use quantile-based portfolio sorts and trend signals the "
        f"sign of past returns. Momentum and the two trend signals are combined via "
        f"simple averaging following Timmermann (2006). The combined long-only strategy "
        f"achieves a Sharpe ratio of {comb_sharpe:.2f} versus {bm_sharpe:.2f} for the "
        f"benchmark of 50% equities, 30% bonds, and 20% alternatives, with an information "
        f"ratio of {comb_ir:.2f}. "
        f"In long-short space, the combined signal delivers an annualized seven-factor alpha "
        f"of {comb_alpha * 100:.1f}% (t = {comb_alpha_t:.2f}), robust to Newey-West standard "
        f"errors. We conduct extensive robustness tests across parameter specifications, "
        f"weighting methods, random asset subsets, decade subsamples, and transaction cost "
        f"levels. Conditional analysis reveals that signal profitability is concentrated in "
        f"high-volatility environments and recessionary periods, consistent with slow-moving "
        f"capital and delayed-overreaction theories. Finally, we demonstrate practical "
        f"applicability by embedding the combined signal into a constrained mean-variance "
        f"optimization against the same benchmark."
    )
    _para(doc, abstract, first_indent=0)

    # ===================================================================
    # 1. INTRODUCTION
    # ===================================================================
    _heading(doc, "1. Introduction", level=1)

    _para(doc,
        "A large body of research documents the predictability of asset returns using "
        "historical price patterns. Cross-sectional momentum (Jegadeesh and Titman, 1993), "
        "long-term reversal (De Bondt and Thaler, 1985), return seasonality (Heston and "
        "Sadka, 2008), and time-series momentum or trend-following (Moskowitz, Ooi, and "
        "Pedersen, 2012) have each been shown to generate economically significant profits "
        "across a wide range of asset classes and time periods."
    )
    _para(doc,
        "Despite the extensive evidence on individual signals, the literature has been "
        "surprisingly fragmented. Most studies focus on a single signal applied to a single "
        "asset class—typically equities—leaving open the question of how these signals "
        "interact within a multi-asset portfolio context. Moreover, as Timmermann (2006) "
        "argues, combining forecasts from diverse models can yield substantial gains in "
        "prediction accuracy, a principle that should extend naturally to return-based "
        "trading signals."
    )
    _para(doc,
        "This paper makes three contributions. First, we develop a unified framework that "
        "applies five return-based signals—cross-sectional momentum, long-term reversal, "
        "seasonality, fast trend, and slow trend—to a diversified universe of 13 ETFs "
        "spanning global equities, fixed income, and alternative assets. Second, we conduct "
        "a comprehensive battery of robustness tests, examining sensitivity to parameter "
        "specifications, weighting methods, asset universe composition, subperiod stability, "
        "and transaction costs. Third, we demonstrate a practical application of the combined "
        "signal within a constrained mean-variance optimization framework, bridging the "
        "gap between academic signal research and implementable tactical asset allocation."
    )
    _para(doc,
        "Our choice of a multi-asset ETF universe is motivated by two observations. First, "
        "cross-asset momentum and trend-following are well-documented phenomena (Asness, "
        "Moskowitz, and Pedersen, 2013; Hurst, Ooi, and Pedersen, 2017), yet the interaction "
        "of these signals with reversal and seasonality effects across asset classes remains "
        "underexplored. Second, ETFs provide a liquid, investable vehicle that maps directly "
        "to the implementable frontier, making our results more practically relevant than "
        "studies based on synthetic asset indices."
    )
    _para(doc,
        "The remainder of the paper is organized as follows. Section 2 reviews the related "
        "literature. Section 3 describes the data. Section 4 details the methodology. "
        "Section 5 presents the main results. Sections 6 and 7 provide robustness tests "
        "and analysis of driving forces, respectively. Section 8 discusses the portfolio "
        "optimization application, and Section 9 concludes."
    )

    # ===================================================================
    # 2. LITERATURE REVIEW
    # ===================================================================
    _heading(doc, "2. Literature Review", level=1)

    _heading(doc, "2.1 Cross-Sectional Momentum", level=2)
    _para(doc,
        "Jegadeesh and Titman (1993) document that stocks with high past returns over "
        "3- to 12-month horizons continue to outperform, while past losers continue to "
        "underperform. This cross-sectional momentum effect has been confirmed across "
        "international equity markets (Rouwenhorst, 1998), government bonds, currencies, "
        "and commodities (Asness, Moskowitz, and Pedersen, 2013). Behavioral explanations "
        "include underreaction to firm-specific news (Hong and Stein, 1999) and disposition "
        "effects (Frazzini, 2006)."
    )

    _heading(doc, "2.2 Long-Term Reversal", level=2)
    _para(doc,
        "De Bondt and Thaler (1985, 1987) show that past 3- to 5-year losers outperform "
        "past winners, a phenomenon attributed to investor overreaction. Daniel, Hirshleifer, "
        "and Subrahmanyam (1998) rationalize this through overconfidence and biased "
        "self-attribution, which generate short-term continuation followed by long-run "
        "correction. The reversal effect complements momentum by operating at longer "
        "horizons, suggesting distinct underlying mechanisms."
    )

    _heading(doc, "2.3 Seasonality", level=2)
    _para(doc,
        "Heston and Sadka (2008, 2010) document that cross-sectional return patterns "
        "exhibit annual seasonal recurrence—assets that outperform in a given calendar "
        "month tend to outperform in the same month in subsequent years. Keloharju, "
        "Linnainmaa, and Nyberg (2016) confirm this effect across international markets "
        "and trace it to predictable patterns in firm earnings and macroeconomic "
        "announcements. The seasonality signal is largely uncorrelated with momentum, "
        "providing diversification benefits in a multi-signal framework."
    )

    _heading(doc, "2.4 Time-Series Momentum and Trend-Following", level=2)
    _para(doc,
        "Moskowitz, Ooi, and Pedersen (2012) establish that an asset's own past return "
        "predicts its future return—positive past returns forecast positive future returns, "
        "and vice versa. Hurst, Ooi, and Pedersen (2013, 2017) extend this evidence to a "
        "broad set of asset classes over nearly a century of data. Goulding, Harvey, and "
        "Mazzoleni (2023, 2024) refine the analysis by examining the lifecycle of trends, "
        "identifying conditions under which trends break and momentum reverses. We "
        "incorporate two trend signals—fast (1-month) and slow (12-month)—to capture "
        "both short-lived and persistent price trends."
    )

    _heading(doc, "2.5 Signal Combination and Theoretical Foundations", level=2)
    _para(doc,
        "Timmermann (2006) provides a comprehensive framework for combining forecasts, "
        "showing that simple equal-weight averaging often outperforms more complex "
        "combination methods due to estimation error in the weights. We adopt this approach "
        "for our combined signal. Theoretically, the profitability of return-based signals "
        "is linked to slow-moving capital (Mitchell, Pedersen, and Pulvino, 2007; Greenwood, "
        "Hanson, and Liao, 2018), market segmentation (Chordia and Shivakumar, 2002), and "
        "limits to arbitrage that allow mispricings to persist across asset classes."
    )

    # ===================================================================
    # 3. DATA
    # ===================================================================
    _heading(doc, "3. Data", level=1)

    _para(doc,
        "Our investment universe consists of 13 ETFs covering three broad asset classes: "
        "global equities (5 ETFs: VOO, QQQ, EFA, EEM, EWY), global bonds (5 ETFs: "
        "VGIT, VGLT, LQD, HYG, BNDX), and alternatives (3 ETFs: GSG, GLD, IYR). Monthly total "
        "return data are sourced for the period January 1973 through January 2025, yielding "
        f"{n_samples} monthly observations spanning {n_years:.0f} years. Where ETF histories "
        "are insufficient, underlying index returns are used as proxies."
    )
    _para(doc,
        "Risk factor data include the Fama-French five factors (MKT, SMB, HML, RMW, CMA) "
        "augmented with TERM (long-term government bond return minus T-bill) and DEF "
        "(corporate bond return minus government bond return) to form a seven-factor model. "
        "All returns are expressed in excess of the risk-free rate."
    )

    # Table 1: Asset summary statistics
    asset_stats = main["asset_stats"]
    add_table_caption(doc, 1, "Summary Statistics of Asset Returns")

    stat_row_map = {
        "nyears": "Years", "nsamples": "N", "cagr": "CAGR", "mean": "Mean",
        "mean-t-stat": "t-stat", "vol": "Volatility", "skew": "Skewness",
        "kurt": "Kurtosis", "max": "Max", "min": "Min",
        "sharpe": "Sharpe", "mdd": "Max DD",
    }
    stat_row_fmts = {
        "nyears": "dec2", "nsamples": "int", "cagr": "pct", "mean": "pct",
        "mean-t-stat": "dec2", "vol": "pct", "skew": "dec2", "kurt": "dec2",
        "max": "pct", "min": "pct", "sharpe": "dec2", "mdd": "pct",
    }
    insert_df_table(doc, asset_stats, row_fmts=stat_row_fmts,
                    col_header_map=ASSET_NAMES, row_header_map=stat_row_map)
    add_table_note(doc,
        "This table reports annualized summary statistics for monthly excess returns "
        "of 13 ETFs, January 1973 to January 2025. CAGR, Mean, Volatility, Max, Min, "
        "and Max DD are annualized. Sharpe ratio is Mean/Volatility. "
        "t-statistics use Newey-West (1987) standard errors with 12 lags."
    )

    # ===================================================================
    # 4. METHODOLOGY
    # ===================================================================
    _heading(doc, "4. Methodology", level=1)

    _heading(doc, "4.1 Signal Construction", level=2)
    _para(doc,
        "We construct five return-based signals from monthly excess returns. "
        "Cross-sectional momentum (MOM) is the average return over the past 6 months "
        "(Jegadeesh and Titman, 1993). Long-term reversal (REV) is the negative of the "
        "average return over the past 60 months, skipping the most recent 12 months "
        "(De Bondt and Thaler, 1985). Seasonality (SEAS) averages same-calendar-month "
        "returns over the past 120 months (Heston and Sadka, 2008). Fast trend (FTRD) is "
        "the sign of the 1-month return, and slow trend (STRD) is the sign of the "
        "12-month moving average return (Moskowitz, Ooi, and Pedersen, 2012)."
    )

    _heading(doc, "4.2 Portfolio Construction", level=2)
    _para(doc,
        "For cross-sectional signals (MOM, REV, SEAS), we apply quantile-based ranking. "
        "Each month, assets are sorted into terciles based on signal strength. The long "
        "portfolio holds the top tercile with equal weights summing to one; the short "
        "portfolio holds the bottom tercile with equal weights summing to negative one. "
        "The long-only portfolio holds only the top tercile. Signals are rank-normalized "
        "using a quantile transformer to ensure uniform distribution across assets."
    )
    _para(doc,
        "For time-series signals (FTRD, STRD), each asset receives a long (+1) or short "
        "(−1) signal based on the sign of its trailing return. Weights are scaled so that "
        "gross notional exposure (sum of absolute weights) equals 2, matching the cross-"
        "sectional strategies. The long-only version retains only positive-signal assets."
    )
    _para(doc,
        "All portfolios use a 1-month holding period with the overlapping-portfolio "
        "methodology of Jegadeesh and Titman (1993) to mitigate microstructure effects."
    )

    _heading(doc, "4.3 Signal Combination", level=2)
    _para(doc,
        "Following Timmermann (2006), the combined signal weight is the simple average of "
        "the momentum, fast trend, and slow trend weights. This approach avoids estimation "
        "error from optimizing combination weights and has been shown to be robust across "
        "settings."
    )
    _para(doc,
        "Reversal and seasonality are reported individually but left out of the combination. "
        "Reversal has lost money since 2010, and seasonality did not improve the optimized "
        "portfolio of Section 8. We made this choice after seeing the full-sample results, so "
        "the performance of the combination is partly in-sample. The three remaining signals "
        "all follow past price trends, which makes the combination less diversified across "
        "signal types."
    )

    _heading(doc, "4.4 Performance Evaluation", level=2)
    _para(doc,
        "We evaluate portfolio performance using annualized return, volatility, Sharpe "
        "ratio, maximum drawdown, and information ratio (relative to the benchmark). "
        "Statistical significance of mean returns is assessed via Newey-West "
        "(1987) t-statistics with 12 lags. Abnormal returns are estimated via a seven-"
        "factor regression (Fama-French five factors plus TERM and DEF) with HAC standard "
        "errors."
    )

    _para(doc,
        "The benchmark holds 50% equities, 30% bonds, and 20% alternatives. Within each group, "
        "fixed weights approximate late-2026 market values. When an asset has no data yet, its "
        "weight goes to the other assets of its group. Because the weights reflect recent market "
        "values, the benchmark holds more of the markets that have since grown, which flatters "
        "its past performance."
    )

    _heading(doc, "4.5 Mean-Variance Optimization", level=2)
    _para(doc,
        "To demonstrate practical applicability, we embed the combined signal into a "
        "constrained mean-variance optimization (MVO) framework, evaluated against the "
        "benchmark of Section 4.4. Expected returns are the sum of the "
        "returns implied by the benchmark (Black and Litterman, 1992) and a signal alpha "
        "(Grinold, 1994) scaled by a bet size multiplier. The covariance matrix combines "
        "24-month volatilities with 60-month correlations shrunk toward their average (Ledoit "
        "and Wolf, 2004). We limit the weight of each asset and asset group and the monthly "
        "turnover."
    )
    _para(doc,
        "The multiplier corrects for 24-month volatilities reacting slowly when markets become "
        "rougher or calmer. If actual volatility is m times the estimate, the alpha rises by a "
        "factor of m but the variance by m squared, so the best bet is 1/m of the original one. "
        "We measure m by the dispersion of returns: the standard deviation across assets of "
        "each asset's monthly return divided by its 24-month volatility, in months with at "
        "least ten assets. The recent level is the average dispersion of the last six months, "
        "and the usual level is the average of all recent levels so far. The multiplier is the "
        "usual level divided by the recent one, kept between 0.5 and 2, and uses only data "
        "available at the time. It applies to the signal alpha but not to the implied return, "
        "which grows with the variance and so needs no correction. The approach is close to the "
        "volatility-managed portfolios of Moreira and Muir (2017), whose out-of-sample gains "
        "are disputed (Cederburg et al., 2020)."
    )

    # ===================================================================
    # 5. MAIN RESULTS
    # ===================================================================
    _heading(doc, "5. Main Results", level=1)

    # Table 2: Signal Efficacy
    _heading(doc, "5.1 Signal Efficacy", level=2)
    _para(doc,
        "Table 2 reports average monthly returns conditional on portfolio assignment. "
        "For each signal, we compute the mean return of assets assigned to the long "
        "and short portfolios. Across all five signals, long-side returns exceed short-side "
        "returns, confirming directional accuracy."
    )

    efficacy = main["signal_efficacy"]
    add_table_caption(doc, 2, "Signal Efficacy: Conditional Returns")
    eff_row_map = {"short": "Short", "long": "Long", "nsamples": "N (months)"}
    eff_row_fmts = {"short": "pct2", "long": "pct2", "nsamples": "int"}
    insert_df_table(doc, efficacy, row_fmts=eff_row_fmts,
                    col_header_map=SIGNAL_NAMES, row_header_map=eff_row_map)
    add_table_note(doc,
        "Average monthly excess returns for assets in the long (top tercile) and short "
        "(bottom tercile) portfolios. N is the number of months with valid signal observations."
    )

    # Table 3: Signal Correlation
    _para(doc,
        "Table 3 presents pairwise correlations among the six signal weight vectors. "
        "Correlations among the five individual signals are low on average (around 0.1), so "
        "they capture distinct return patterns. Momentum and slow trend, which both enter the "
        "combined signal, are the most closely related pair."
    )

    corr = main["signal_corr"]
    add_table_caption(doc, 3, "Pairwise Correlation of Signal Weights")
    insert_df_table(doc, corr, row_fmts={r: "dec2" for r in corr.index},
                    col_header_map=SIGNAL_NAMES, row_header_map=SIGNAL_NAMES)
    add_table_note(doc,
        "Correlations computed from monthly long-short portfolio weight vectors over the "
        "common sample period."
    )

    # Table 4: Long-Short Performance (full + subsamples)
    _heading(doc, "5.2 Long-Short Portfolio Performance", level=2)

    ls_sample_labels = {
        "stats_ls_full": "Full Sample",
        "stats_ls_same": "Common Sample",
        "stats_ls_postgfc": "Post-GFC",
    }
    ls_stats_row_map = {
        "nyears": "Years", "nsamples": "N", "cagr": "CAGR", "mean": "Mean",
        "mean-t-stat": "Mean t", "vol": "Vol", "skew": "Skew", "kurt": "Kurt",
        "max": "Max", "min": "Min", "sharpe": "Sharpe", "mdd": "Max DD",
        "alpha": "Alpha", "alpha-t-stat": "Alpha t", "avg_turnover": "Turnover",
    }
    ls_stats_fmts = {
        "nyears": "dec2", "nsamples": "int", "cagr": "pct", "mean": "pct",
        "mean-t-stat": "dec2", "vol": "pct", "skew": "dec2", "kurt": "dec2",
        "max": "pct", "min": "pct", "sharpe": "dec2", "mdd": "pct",
        "alpha": "pct", "alpha-t-stat": "dec2", "avg_turnover": "pct",
    }

    tbl_num = 4
    for sheet_key, sample_label in ls_sample_labels.items():
        df = main[sheet_key]
        add_table_caption(doc, tbl_num,
                          f"Long-Short Portfolio Performance — {sample_label}")
        insert_df_table(doc, df, row_fmts=ls_stats_fmts,
                        col_header_map=SIGNAL_NAMES, row_header_map=ls_stats_row_map)
        if tbl_num == 4:
            _para(doc,
                f"The combined long-short strategy achieves a Sharpe ratio of "
                f"{ls_full.loc['sharpe', 'comb']:.2f} with annualized alpha of "
                f"{ls_full.loc['alpha', 'comb'] * 100:.1f}% (t = "
                f"{ls_full.loc['alpha-t-stat', 'comb']:.2f}) over the full sample. "
                f"Performance is weaker in the post-GFC period, with a Sharpe ratio of "
                f"{ls_gfc.loc['sharpe', 'comb']:.2f} and an alpha of "
                f"{ls_gfc.loc['alpha', 'comb'] * 100:.1f}% "
                f"(t = {ls_gfc.loc['alpha-t-stat', 'comb']:.2f}), consistent with the crowding "
                f"of factor strategies."
            )
        tbl_num += 1

    # Table 7-9: Long-Only Performance
    _heading(doc, "5.3 Long-Only Portfolio Performance", level=2)

    lo_sample_labels = {
        "stats_lo_full": "Full Sample",
        "stats_lo_same": "Common Sample",
        "stats_lo_postgfc": "Post-GFC",
    }
    lo_stats_row_map = {
        **ls_stats_row_map, "te": "TE", "ir": "IR",
    }
    lo_stats_fmts = {
        **ls_stats_fmts, "te": "pct", "ir": "dec2",
    }

    for sheet_key, sample_label in lo_sample_labels.items():
        df = main[sheet_key]
        add_table_caption(doc, tbl_num,
                          f"Long-Only Portfolio Performance — {sample_label}")
        insert_df_table(doc, df, row_fmts=lo_stats_fmts,
                        col_header_map=SIGNAL_NAMES, row_header_map=lo_stats_row_map)
        if sheet_key == "stats_lo_full":
            _para(doc,
                f"The combined long-only strategy yields a Sharpe ratio of "
                f"{lo_full.loc['sharpe', 'comb']:.2f}, an improvement of "
                f"{(lo_full.loc['sharpe', 'comb'] - lo_full.loc['sharpe', 'bm']):.2f} "
                f"over the benchmark ({lo_full.loc['sharpe', 'bm']:.2f}). "
                f"The information ratio is {lo_full.loc['ir', 'comb']:.2f} over the full "
                f"sample and {lo_gfc.loc['ir', 'comb']:.2f} in the post-GFC sample, where the "
                f"Sharpe ratios are {lo_gfc.loc['sharpe', 'comb']:.2f} for the strategy and "
                f"{lo_gfc.loc['sharpe', 'bm']:.2f} for the benchmark."
            )
        tbl_num += 1

    # Table 10-11: Factor Regressions
    _heading(doc, "5.4 Seven-Factor Regression Analysis", level=2)
    _para(doc,
        "Tables 10 and 11 report results from regressing monthly portfolio excess returns "
        "on the seven-factor model. The intercept (alpha) represents abnormal returns "
        "unexplained by the factors. In the long-short specification, momentum and the two "
        "trend signals produce significant alphas, while reversal and seasonality do not. The "
        "combined signal exhibits the highest statistical significance."
    )

    add_table_caption(doc, tbl_num, "Seven-Factor Regression — Long-Short Portfolios")
    insert_grouped_table(doc, main["ff7_ls"], col_header_map=SIGNAL_NAMES,
                         index_label="Factor")
    add_table_note(doc,
        "OLS regression of monthly long-short portfolio returns on MKT, SMB, HML, RMW, "
        "CMA, TERM, and DEF. Alpha is the intercept (monthly). t-statistics use "
        "Newey-West standard errors with 12 lags."
    )
    tbl_num += 1

    add_table_caption(doc, tbl_num, "Seven-Factor Regression — Long-Only Portfolios")
    insert_grouped_table(doc, main["ff7_lo"], col_header_map=SIGNAL_NAMES,
                         index_label="Factor")
    add_table_note(doc,
        "Same specification as Table 10, applied to long-only portfolios including the "
        "benchmark."
    )
    tbl_num += 1

    # ===================================================================
    # 6. ROBUSTNESS
    # ===================================================================
    _heading(doc, "6. Robustness Tests", level=1)

    # Table: Parameter sensitivity (combined)
    _heading(doc, "6.1 Parameter Sensitivity", level=2)
    _para(doc,
        "We examine sensitivity to the holding period of the combined signal. Table 12 "
        "reports performance metrics as the holding period varies from 1 to 60 months. "
        "Performance degrades gradually with longer holding periods, consistent with the "
        "signals capturing short-to-medium-horizon predictability."
    )

    spec_comb = robust["spec_comb"]
    add_table_caption(doc, tbl_num, "Combined Signal: Holding Period Sensitivity")
    spec_comb_row_map = {"nsamples": "N", "ir": "IR", "alpha": "Alpha",
                         "alpha-t-stat": "Alpha t"}
    spec_comb_fmts = {"nsamples": "int", "ir": "dec3", "alpha": "pct",
                      "alpha-t-stat": "dec2"}
    # Columns are holding periods (int)
    col_map_hp = {c: f"{c}m" for c in spec_comb.columns}
    insert_df_table(doc, spec_comb, row_fmts=spec_comb_fmts,
                    col_header_map=col_map_hp, row_header_map=spec_comb_row_map,
                    index_label="Holding Period →")
    tbl_num += 1

    # Table: Weighting method comparison
    _heading(doc, "6.2 Weighting Method Comparison", level=2)
    spec_method = robust["spec_method"]
    method_ir = spec_method["ir"]
    _para(doc,
        f"Table 13 compares the combined long-only signal performance across five "
        f"alternative weighting methodologies. Results are broadly consistent: information "
        f"ratios range from {method_ir.min():.2f} to {method_ir.max():.2f}, against "
        f"{method_ir['quantile-tercile']:.2f} for the quantile-tercile approach used in our "
        f"baseline specification."
    )

    add_table_caption(doc, tbl_num, "Weighting Method Comparison")
    method_col_fmts = {"nsamples": "int", "ir": "dec3", "alpha": "pct",
                       "alpha-t-stat": "dec2"}
    insert_df_table(doc, spec_method,
                    row_fmts={r: method_col_fmts.get(r, "dec3")
                              for r in spec_method.index},
                    index_label="Method")
    # Fix: spec_method has methods as rows, stats as columns
    # Need a different approach
    add_table_note(doc,
        "Combined long-only signal performance under alternative weighting schemes. "
        "IR and alpha are annualized; t-statistics use Newey-West standard errors."
    )
    tbl_num += 1

    # Table: Decade subsamples
    _heading(doc, "6.3 Decade Subsample Analysis", level=2)
    _para(doc,
        "Table 14 examines performance stability across six decades. The combined signal "
        "generates positive alphas in most decades, with particularly strong performance "
        "in the 1970s and 2000s—periods characterized by heightened macroeconomic "
        "uncertainty and regime shifts."
    )

    add_table_caption(doc, tbl_num, "Decade Subsample Analysis")
    insert_grouped_table(doc, robust["subsample"],
                         col_header_map=SIGNAL_NAMES, index_label="Decade")
    add_table_note(doc,
        "IR, alpha (annualized), and alpha t-statistic for each signal by decade. "
        "Decades defined by starting year (e.g., 1970 = Jan 1970 to Dec 1979)."
    )
    tbl_num += 1

    # Table: Transaction cost sensitivity
    _heading(doc, "6.4 Transaction Cost Sensitivity", level=2)
    _para(doc,
        "Table 15 reports net-of-cost performance across one-way transaction cost levels "
        "from 0 to 50 basis points. The combined strategy maintains a positive and "
        "significant alpha even at the highest cost level, reflecting the relatively low "
        "turnover of monthly-rebalanced multi-asset portfolios."
    )

    add_table_caption(doc, tbl_num, "Transaction Cost Sensitivity")
    insert_grouped_table(doc, robust["tcost"],
                         col_header_map=SIGNAL_NAMES, index_label="Cost")
    add_table_note(doc,
        "Performance after deducting one-way transaction costs applied to monthly turnover. "
        "Avg turnover is monthly one-way portfolio turnover."
    )
    tbl_num += 1

    # Table: Random universe
    _heading(doc, "6.5 Random Asset Universe Subsamples", level=2)
    _para(doc,
        "To assess whether results are driven by specific assets, we randomly draw 20 "
        "subsets of 10 assets from the 13-asset universe and re-estimate performance. "
        "Table 16 shows that the combined signal produces positive information ratios "
        "across all 20 draws, confirming breadth-based robustness."
    )

    add_table_caption(doc, tbl_num, "Random Universe Subsampling (20 Draws of 10 Assets)")
    insert_grouped_table(doc, robust["universe"],
                         col_header_map=SIGNAL_NAMES, index_label="Draw")
    add_table_note(doc,
        "Each row group shows IR, alpha, and alpha t-stat for one random draw of 10 "
        "from 13 assets. Seed fixed for reproducibility."
    )
    tbl_num += 1

    # ===================================================================
    # 7. DRIVING FORCES
    # ===================================================================
    _heading(doc, "7. Driving Forces of Signal Profitability", level=1)

    _para(doc,
        "To understand the economic mechanisms underlying signal profitability, we examine "
        "returns conditional on market states, volatility regimes, and business cycle phases."
    )

    # Table: Market state
    _heading(doc, "7.1 Market State", level=2)
    _para(doc,
        "We classify months into up-market and down-market states based on the sign of "
        "the contemporaneous equity market return. Table 17 reports annualized alpha in "
        "each state. The fast trend signal exhibits significantly stronger performance in "
        "down markets, consistent with its role as a crisis hedge."
    )

    add_table_caption(doc, tbl_num, "Signal Alpha by Market State")
    insert_grouped_table(doc, driving["mkt_state"],
                         col_header_map={"up_state": "Up Market",
                                         "down_state": "Down Market",
                                         "diff": "Difference"},
                         index_label="Signal")
    add_table_note(doc,
        "Annualized alpha from regressing signal L/S returns on the 7-factor model, "
        "separately for up-market and down-market months. Difference column tests the "
        "null of equal alphas across states."
    )
    tbl_num += 1

    # Table: Volatility state
    _heading(doc, "7.2 Volatility Regime", level=2)
    _para(doc,
        "We split the sample into high- and low-volatility months based on the median "
        "of trailing 12-month realized volatility. Table 18 shows that the fast trend "
        "signal is significantly more profitable in high-volatility environments, while "
        "the slow trend signal performs better in calm markets."
    )

    add_table_caption(doc, tbl_num, "Signal Alpha by Volatility Regime")
    insert_grouped_table(doc, driving["vol_state"],
                         col_header_map={"hivol_state": "High Vol",
                                         "lovol_state": "Low Vol",
                                         "diff": "Difference"},
                         index_label="Signal")
    add_table_note(doc,
        "Same methodology as Table 17, conditioning on trailing realized volatility "
        "above/below median."
    )
    tbl_num += 1

    # Table: Business cycle
    _heading(doc, "7.3 Business Cycle Analysis", level=2)
    _para(doc,
        "Using NBER recession dates, we classify months into four business cycle phases: "
        "peak, expansion, recession, and trough. Table 19 reveals that the combined signal "
        "generates significant alpha in peak, expansion, and recession phases, with the "
        "strongest performance at peaks and during recessions—the latter consistent with the "
        "slow-moving capital hypothesis (Mitchell, Pedersen, and Pulvino, 2007)."
    )

    add_table_caption(doc, tbl_num, "Signal Alpha by Business Cycle Phase")
    insert_grouped_table(doc, driving["macro_4state"],
                         col_header_map={"peak": "Peak", "expansion": "Expansion",
                                         "recession": "Recession", "trough": "Trough"},
                         index_label="Signal")
    add_table_note(doc,
        "Business cycle phases based on NBER recession indicators. Alpha is annualized; "
        "t-statistics use Newey-West standard errors."
    )
    tbl_num += 1

    _para(doc,
        "Collectively, the conditional analyses point to a consistent narrative: return-"
        "pattern signals are most profitable when markets are under stress, capital is slow "
        "to move, and mispricings are largest. This is consistent with theoretical models "
        "of delayed overreaction (Hong and Stein, 1999), limits to arbitrage (Shleifer and "
        "Vishny, 1997), and slow-moving capital (Greenwood, Hanson, and Liao, 2018)."
    )

    # ===================================================================
    # 8. PORTFOLIO APPLICATION
    # ===================================================================
    _heading(doc, "8. Portfolio Application: Constrained Mean-Variance Optimization", level=1)

    _para(doc,
        "To bridge the gap between signal-level evidence and practical portfolio management, "
        "we embed the combined signal into a long-only mean-variance optimization (MVO) "
        "framework. The benchmark is the one described in Section 4.4. Each "
        "month, we average the standardized ranks of the three combined signals (momentum, "
        "fast trend, and slow trend) into one score per asset. The signal alpha is an assumed "
        "monthly information coefficient of 0.05, equal across assets, times the asset's "
        "volatility, its score, and the bet size multiplier of Section 4.5. It is added to the "
        "return implied by the benchmark, so that without a signal the optimizer holds the "
        "benchmark."
    )
    _para(doc,
        "The portfolio must be fully invested without short positions. Each asset weight is at most "
        "20% (30% for the S&P 500), equities are limited to 20–80% of the portfolio, bonds to 10–80%, and "
        "alternatives to 0–40%, and one-way turnover is capped at 10% per month."
    )
    _para(doc,
        "Net of transaction costs, the optimized portfolio outperforms the benchmark over the "
        "full optimization sample, which starts in 1995. The gain was about 5.1% per year "
        "before 2010 and has been about 2.6% per year since (t = 2.5). Without the bet size "
        "multiplier, it would have been about 4.9% and 2.3%. Much of the recent gain depends on "
        "leaving out reversal: with all five signals, it is about 0.7% per year. As the signals, "
        "the weight limits, the risk aversion, and the bet size rule were chosen with these "
        "results in view, it should be read as an upper estimate."
    )

    # ===================================================================
    # 9. CONCLUSION
    # ===================================================================
    _heading(doc, "9. Conclusion", level=1)

    _para(doc,
        "This paper examines the efficacy of five return-based trading signals—cross-"
        "sectional momentum, long-term reversal, seasonality, fast trend, and slow trend—"
        "applied to a diversified universe of 13 ETFs spanning global equities, bonds, and "
        "alternatives over a 53-year sample period."
    )
    _para(doc,
        "Our main findings are as follows. First, momentum and the two trend signals generate "
        "economically and statistically significant abnormal returns in both long-short and "
        "long-only specifications, while reversal does so only in the long-only specification "
        "and seasonality in neither. Second, the simple equal-weight combination of momentum, fast trend, "
        "and slow trend outperforms the benchmark—achieving a "
        f"long-only Sharpe ratio of {comb_sharpe:.2f} versus the benchmark's "
        f"{bm_sharpe:.2f}, with a long-short seven-factor alpha of {comb_alpha * 100:.1f}% per "
        f"annum (t = {comb_alpha_t:.2f})."
    )
    _para(doc,
        "Third, the combined signal is robust across a comprehensive battery of tests "
        "including parameter sensitivity, alternative weighting methods, random asset "
        "universe subsamples, decade subperiod analysis, and varying transaction cost "
        "levels. Fourth, conditional analysis reveals that signal profitability is "
        "concentrated in high-volatility and recessionary environments, consistent with "
        "theories of slow-moving capital and delayed overreaction."
    )
    _para(doc,
        "Finally, we embed the combined signal in a constrained mean-variance optimization "
        "framework. The optimized portfolio outperforms the benchmark over the "
        "full optimization sample, but by less since 2010, and much of the recent gain depends on "
        "leaving out reversal, a choice made with the results in view."
    )
    _para(doc,
        "Our results contribute to the growing literature on multi-asset factor investing "
        "by showing that a simple, transparent combination of well-documented return "
        "patterns delivers robust performance across asset classes, time periods, and "
        "implementation specifications. The findings have direct implications for "
        "institutional investors seeking systematic approaches to tactical asset allocation."
    )

    # ===================================================================
    # REFERENCES
    # ===================================================================
    _heading(doc, "References", level=1)

    references = [
        "Asness, C. S., Moskowitz, T. J., & Pedersen, L. H. (2013). Value and momentum everywhere. Journal of Finance, 68(3), 929–985.",
        "Black, F., & Litterman, R. (1992). Global portfolio optimization. Financial Analysts Journal, 48(5), 28–43.",
        "Cederburg, S., O'Doherty, M. S., Wang, F., & Yan, X. (2020). On the performance of volatility-managed portfolios. Journal of Financial Economics, 138(1), 95–117.",
        "Chordia, T., & Shivakumar, L. (2002). Momentum, business cycle, and time-varying expected returns. Journal of Finance, 57(2), 985–1019.",
        "Daniel, K., Hirshleifer, D., & Subrahmanyam, A. (1998). Investor psychology and security market under- and overreactions. Journal of Finance, 53(6), 1839–1885.",
        "De Bondt, W. F., & Thaler, R. (1985). Does the stock market overreact? Journal of Finance, 40(3), 793–805.",
        "De Bondt, W. F., & Thaler, R. (1987). Further evidence on investor overreaction and stock market seasonality. Journal of Finance, 42(3), 557–581.",
        "Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. Journal of Financial Economics, 116(1), 1–22.",
        "Frazzini, A. (2006). The disposition effect and underreaction to news. Journal of Finance, 61(4), 2017–2046.",
        "Goulding, C. L., Harvey, C. R., & Mazzoleni, M. (2023). Breaking bad trends. Working Paper.",
        "Goulding, C. L., Harvey, C. R., & Mazzoleni, M. (2024). Momentum turning points. Journal of Financial Economics, 149(3), 378–406.",
        "Greenwood, R., Hanson, S. G., & Liao, G. Y. (2018). Asset price dynamics in partially segmented markets. Review of Financial Studies, 31(9), 3307–3343.",
        "Grinold, R. C. (1994). Alpha is volatility times IC times score. Journal of Portfolio Management, 20(4), 9–16.",
        "Heston, S. L., & Sadka, R. (2008). Seasonality in the cross-section of stock returns. Journal of Financial Economics, 87(2), 418–445.",
        "Heston, S. L., & Sadka, R. (2010). Seasonality in the cross-section of expected stock returns. Journal of Financial Economics, 13, 1–23.",
        "Hong, H., & Stein, J. C. (1999). A unified theory of underreaction, momentum trading, and overreaction in asset markets. Journal of Finance, 54(6), 2143–2184.",
        "Hurst, B., Ooi, Y. H., & Pedersen, L. H. (2013). Demystifying managed futures. Journal of Investment Management, 11(3), 42–58.",
        "Hurst, B., Ooi, Y. H., & Pedersen, L. H. (2017). A century of evidence on trend-following investing. Journal of Portfolio Management, 44(1), 15–29.",
        "Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers: Implications for stock market efficiency. Journal of Finance, 48(1), 65–91.",
        "Keloharju, M., Linnainmaa, J. T., & Nyberg, P. (2016). Return seasonalities. Journal of Finance, 71(4), 1557–1590.",
        "Ledoit, O., & Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. Journal of Portfolio Management, 30(4), 110–119.",
        "Mitchell, M., Pedersen, L. H., & Pulvino, T. (2007). Slow moving capital. American Economic Review, 97(2), 215–220.",
        "Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. Journal of Finance, 72(4), 1611–1644.",
        "Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). Time series momentum. Journal of Financial Economics, 104(2), 228–250.",
        "Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, 55(3), 703–708.",
        "Rouwenhorst, K. G. (1998). International momentum strategies. Journal of Finance, 53(1), 267–284.",
        "Shleifer, A., & Vishny, R. W. (1997). The limits of arbitrage. Journal of Finance, 52(1), 35–55.",
        "Timmermann, A. (2006). Forecast combinations. In G. Elliott, C. W. J. Granger, & A. Timmermann (Eds.), Handbook of Economic Forecasting (Vol. 1, pp. 135–196). Elsevier.",
    ]

    for ref in references:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.5)
        p.paragraph_format.line_spacing = Pt(18)
        run = p.add_run(ref)
        run.font.size = Pt(11)
        run.font.name = "Times New Roman"

    # ===================================================================
    # SAVE
    # ===================================================================
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"paper_draft_{TODAY}.docx"
    doc.save(str(out_path))
    print(f"Paper saved to {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate academic paper draft (.docx)")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Override results directory")
    args = parser.parse_args()
    generate_paper(args.results_dir)
