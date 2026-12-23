"""Tests for quantwealth.plots: check what each chart contains, not its style."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from quantwealth.plots import (
    plot_backtest,
    plot_efficient_frontier,
    plot_wealth_projection,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


# --- plot_efficient_frontier --------------------------------------------------


@pytest.fixture
def frontier_figure():
    expected_returns = np.array([0.10, 0.04])
    covariance = np.array([[0.04, 0.0], [0.0, 0.01]])
    table = pd.DataFrame(
        {"return": [0.052, 0.07, 0.09], "volatility": [0.0894, 0.1118, 0.1803]},
        index=["min_variance", "max_sharpe", "profile_5"],
    )
    return plot_efficient_frontier(
        expected_returns, covariance, table, ["STOCK", "BOND"]
    )


def test_frontier_draws_one_curve_with_matching_points(frontier_figure):
    assert isinstance(frontier_figure, Figure)
    (curve,) = frontier_figure.axes[0].lines
    assert len(curve.get_xdata()) == len(curve.get_ydata()) == 50


def test_frontier_puts_volatility_on_x_and_return_on_y(frontier_figure):
    assets, strategies = frontier_figure.axes[0].collections
    np.testing.assert_allclose(assets.get_offsets(), [[0.2, 0.10], [0.1, 0.04]])
    np.testing.assert_allclose(
        strategies.get_offsets(), [[0.0894, 0.052], [0.1118, 0.07], [0.1803, 0.09]]
    )


def test_frontier_labels_every_point(frontier_figure):
    labels = {text.get_text() for text in frontier_figure.axes[0].texts}
    assert labels == {"STOCK", "BOND", "min_variance", "max_sharpe", "profile_5"}


# --- plot_wealth_projection ---------------------------------------------------


@pytest.fixture
def wealth():
    """100 paths over 2 years (24 months + month 0)."""
    final = np.linspace(5_000, 30_000, 100)
    return np.linspace(np.full(100, 10_000.0), final, 25, axis=1)


def has_line(ax, expected):
    return any(
        len(line.get_ydata()) == len(expected)
        and np.allclose(line.get_ydata(), expected)
        for line in ax.lines
    )


def test_projection_draws_median_in_years(wealth):
    ax = plot_wealth_projection(wealth).axes[0]
    median = np.median(wealth, axis=0)
    assert has_line(ax, median)
    for line in ax.lines:
        if len(line.get_xdata()) == 25:
            np.testing.assert_allclose(line.get_xdata(), np.arange(25) / 12)


def test_projection_band_spans_5th_to_95th_percentile(wealth):
    ax = plot_wealth_projection(wealth).axes[0]
    (band,) = ax.collections
    heights = band.get_paths()[0].vertices[:, 1]
    low, high = np.percentile(wealth[:, -1], [5, 95])
    assert heights.min() == pytest.approx(low)
    assert heights.max() == pytest.approx(high)


def test_projection_draws_target_only_when_given(wealth):
    without = plot_wealth_projection(wealth).axes[0]
    with_target = plot_wealth_projection(wealth, target=20_000).axes[0]
    assert len(with_target.lines) == len(without.lines) + 1
    assert has_line(with_target, [20_000, 20_000])


# --- plot_backtest ------------------------------------------------------------


@pytest.fixture
def values():
    return pd.DataFrame(
        {"calm": [100.0, 101, 102, 103], "risky": [100.0, 120, 90, 110]},
        index=pd.bdate_range("2024-01-01", periods=4),
    )


def test_backtest_top_panel_shows_each_strategy(values):
    top, _ = plot_backtest(values).axes
    assert [line.get_label() for line in top.lines] == ["calm", "risky"]
    for line, name in zip(top.lines, values.columns, strict=True):
        np.testing.assert_allclose(line.get_ydata(), values[name])
    assert top.get_legend() is not None


def test_backtest_bottom_panel_shows_drawdown(values):
    _, bottom = plot_backtest(values).axes
    calm, risky = bottom.lines
    np.testing.assert_allclose(calm.get_ydata(), [0, 0, 0, 0])
    np.testing.assert_allclose(risky.get_ydata(), [0, 0, -0.25, 110 / 120 - 1])


def test_backtest_uses_same_color_in_both_panels(values):
    top, bottom = plot_backtest(values).axes
    top_colors = [line.get_color() for line in top.lines]
    assert top_colors == [line.get_color() for line in bottom.lines]
    assert len(set(top_colors)) == 2


def test_backtest_does_not_modify_input(values):
    before = values.copy()
    plot_backtest(values)
    pd.testing.assert_frame_equal(values, before)
