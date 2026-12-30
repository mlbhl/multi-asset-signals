"""
ml_optimized.py — Optimised portfolio on ridge regression forecasts (yfinance only)

Same risk model, expected return formula, limits, turnover cap, costs and
benchmark as optimized_port.py. The score differs: instead of averaging three
signals, a ridge regression predicts how the assets will rank next month (see
src/ridge.py), and the ranks of its forecasts are the score. The bet size is not
adjusted, because that did not lift this version above optimized_port.py.

Output saved to: results/yfinance/ml_optimized_port_YYYYMMDD.xlsx   sheet 'ridge' has the
                                                       penalty and coefficients by month
                 results/yfinance/chart_ml_opt_YYYYMMDD.png
                 results/yfinance/chart_ml_opt_exp_ret_YYYYMMDD.png
With a fixed penalty the names carry it, e.g. ml_optimized_port_alpha10000_YYYYMMDD.xlsx.
"""
from __future__ import annotations

from pathlib import Path

from src.analysis import optimized_port
from src.config import DEFAULT_CONFIG, ModelConfig, RESULTS_DIR
from src.ridge import build_features, build_target, ridge_forecast


def run(
    data: dict,
    config: ModelConfig = DEFAULT_CONFIG,
    alpha: float | None = None,
    h_period: int = 1,
    to_cons: float = 10.0,
    start: str | None = None,
    chart: bool = True,
    out_dir: Path = RESULTS_DIR / 'yfinance',
) -> None:
    """
    alpha : ridge penalty; None picks one each month by cross-validation on past data

    The other parameters are those of optimized_port.run().
    """
    print(f"Training ridge regression (penalty: {'auto' if alpha is None else f'{alpha:g}'}) …")
    signal_ret      = data['signal_ret']
    features        = build_features(data['raw'], signal_ret, data['signal_days'])
    forecast, model = ridge_forecast(features, build_target(signal_ret), alpha)
    if alpha is None:
        print(f"Latest penalty chosen: {model['alpha'].iloc[-1]:,.0f}")

    optimized_port.run(
        data, config, h_period=h_period, to_cons=to_cons, start=start, chart=chart,
        out_dir=out_dir,
        signals=[forecast],
        size_bets=False,
        name='ml_optimized',
        tag='' if alpha is None else f'_alpha{alpha:g}',
        title='ML-optimised',
        extra_sheets={'ridge': model},
    )
