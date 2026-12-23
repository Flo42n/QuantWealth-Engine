import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from numpy.typing import NDArray

from .portfolio.optimizer import efficient_frontier


def plot_efficient_frontier(
    expected_returns: NDArray[np.float64],
    covariance: NDArray[np.float64],
    table: pd.DataFrame,
    tickers: list[str],
    max_weights: NDArray[np.float64] | None = None,
) -> Figure:
    """Plot the efficient frontier, single assets and compared strategies."""

    frontier_returns, frontier_volatility, _ = efficient_frontier(
        expected_returns, covariance, n_points=50, max_weights=max_weights
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(frontier_volatility, frontier_returns, color="blue")

    assets_volatility = np.sqrt(np.diag(covariance))
    ax.scatter(assets_volatility, expected_returns, color="grey")

    for ticker, x, y in zip(tickers, assets_volatility, expected_returns):
        ax.annotate(ticker, (x, y))

    ax.scatter(table["volatility"], table["return"], color="red")
    for name, x, y in zip(table.index, table["volatility"], table["return"]):
        ax.annotate(name, (x, y), xytext=(6, 6), textcoords="offset points")

    ax.grid(alpha=0.3)

    ax.set_xlabel("Volatility")
    ax.set_ylabel("Return")
    ax.set_title("Efficient frontier")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))

    return fig


def plot_wealth_projection(
    wealth: NDArray[np.float64],
    target: float | None = None,
) -> Figure:
    """Plot the median and 5th-95th percentile band of simulated wealth over time."""

    fig, ax = plt.subplots(figsize=(8, 5))

    if target is not None:
        ax.axhline(y=target, color="red", linestyle="--", label="Target")

    axis = 0
    if wealth.shape == (241, 10000):
        axis = 1

    p_5, p_50, p_95 = np.percentile(wealth, [5, 50, 95], axis=axis)

    x = np.arange(wealth.shape[1]) / 12
    ax.plot(x, p_50, color="blue", label="Median")
    ax.plot(x, p_5, color="blue", linewidth=0.5)
    ax.plot(x, p_95, color="blue", linewidth=0.5)
    ax.fill_between(x, p_5, p_95, interpolate=True, alpha=0.3, label="5% - 95% range")

    ax.grid(alpha=0.3)

    ax.set_xlabel("Years")
    ax.set_ylabel("Wealth (€)")
    ax.set_title("Wealth projection")
    ax.legend()

    return fig


def plot_backtest(values: pd.DataFrame) -> Figure:
    """Plot the value and drawdown of each backtested strategy over time."""

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, height_ratios=[2, 1]
    )

    x = values.index

    for col in values.columns:
        top.plot(x, values[col], label=col)

    top.set_ylabel("Portfolio Value (€)")
    top.set_title("Backtest")
    top.legend()

    bottom.plot(x, (values - values.cummax()) / values.cummax())

    bottom.set_xlabel("Date")
    bottom.set_ylabel("Drawdown")

    bottom.yaxis.set_major_formatter(PercentFormatter(1.0))

    return fig
