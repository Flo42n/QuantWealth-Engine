import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from numpy.typing import NDArray

from .portfolio.optimizer import efficient_frontier


def _place_strategy_labels(
    ax: Axes,
    names: list[str],
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    fontsize: float = 10,
) -> None:
    """Write strategy names above-left of their points, stacked so they never overlap."""

    to_data = ax.transData.inverted()
    points = ax.transData.transform(np.column_stack([xs, ys]))

    pixels_per_point = ax.figure.dpi / 72
    line_height = 1.4 * fontsize * pixels_per_point
    shift = 8 * pixels_per_point
    char_width = 0.6 * fontsize * pixels_per_point

    last_y = -np.inf
    for i in np.argsort(points[:, 1]):
        px, py = points[i]
        label_y = max(py + shift, last_y + line_height)
        last_y = label_y

        fits_left = px - shift - char_width * len(names[i]) > ax.bbox.x0
        label_x = px - shift if fits_left else px + shift
        moved = label_y - py > 2 * shift

        ax.annotate(
            names[i],
            xy=(xs[i], ys[i]),
            xytext=tuple(to_data.transform((label_x, label_y))),
            textcoords="data",
            ha="right" if fits_left else "left",
            va="center",
            fontsize=fontsize,
            arrowprops={"arrowstyle": "-", "color": "grey", "lw": 0.6}
            if moved
            else None,
        )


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
        ax.annotate(
            ticker,
            (x, y),
            xytext=(6, -6),
            textcoords="offset points",
            va="top",
            color="dimgrey",
        )

    ax.scatter(table["volatility"], table["return"], color="red", zorder=3)
    ax.margins(x=0.08, y=0.15)
    _place_strategy_labels(
        ax,
        list(table.index),
        table["volatility"].to_numpy(dtype=float),
        table["return"].to_numpy(dtype=float),
    )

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
