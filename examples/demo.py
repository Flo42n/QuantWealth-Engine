"""End-to-end demo of QuantWealth Engine on 5 ETFs (real Yahoo data)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from quantwealth.backtest.backtest import backtest_portfolio, out_of_sample_backtest
from quantwealth.data.market_data import (
    clean_prices,
    compute_asset_statistics,
    download_prices,
)
from quantwealth.pipeline import analyze_prices
from quantwealth.plots import (
    plot_backtest,
    plot_efficient_frontier,
    plot_wealth_projection,
)
from quantwealth.simulation.projection import compare_projections, project_strategy

TICKERS = ["VT", "IEF", "GLD", "BIL", "VNQ"]
START, END = "2015-01-01", "2024-12-31"
RISK_FREE_RATE = 0.016
INITIAL_CAPITAL = 10_000
MONTHLY_CONTRIBUTION = 200
YEARS = 20
TARGET = 200_000
OUTPUT = Path("docs/images")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


prices = clean_prices(download_prices(TICKERS, START, END))
mu, cov, _ = compute_asset_statistics(prices)
print(f"{len(prices)} days x {len(TICKERS)} assets")


table = analyze_prices(prices, RISK_FREE_RATE)
print("\nStrategies:")
print(table.round(3))


projections = compare_projections(
    table, INITIAL_CAPITAL, MONTHLY_CONTRIBUTION, YEARS, target=TARGET
)
print("\nProjections:")
print(projections.round(2))


print("\nOut-of-sample test:")
print(out_of_sample_backtest(prices, "2020-01-01", RISK_FREE_RATE).round(3))


values = pd.DataFrame(
    {
        name: backtest_portfolio(prices, table.loc[name, TICKERS].to_numpy(dtype=float))
        for name in ["profile_1", "profile_3", "profile_5"]
    }
)


wealth = project_strategy(
    table, "profile_3", INITIAL_CAPITAL, MONTHLY_CONTRIBUTION, YEARS, seed=0
)
figures = {
    "frontier.png": plot_efficient_frontier(mu, cov, table, TICKERS),
    "projection.png": plot_wealth_projection(wealth, target=TARGET),
    "backtest.png": plot_backtest(values),
}

OUTPUT.mkdir(parents=True, exist_ok=True)
for filename, fig in figures.items():
    fig.savefig(OUTPUT / filename, dpi=150, bbox_inches="tight")

print(f"\nCharts saved in {OUTPUT}")
