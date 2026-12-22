import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..data.market_data import clean_prices
from ..portfolio.metrics import simple_returns

_WEIGHT_TOLERANCE = 1e-8


def backtest_portfolio(
    prices: pd.DataFrame,
    weights: NDArray[np.float64],
    initial_capital: float = 10_000.0,
    rebalance_every: int | None = 21,
    transaction_cost: float = 0.0,
) -> pd.Series:
    """Simulate the value of a periodically rebalanced portfolio."""

    prices = clean_prices(prices)
    weights = np.asarray(weights, dtype=np.float64)

    if weights.ndim != 1 or weights.size != prices.shape[1]:
        raise ValueError(
            f"weights must be a 1D array with {prices.shape[1]} entries "
            "(one per column of prices)."
        )

    if not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite.")

    if np.any(weights < -_WEIGHT_TOLERANCE):
        raise ValueError("weights must be non-negative.")

    if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("weights must sum to 1.")

    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be a strictly positive finite number.")

    if not np.isfinite(transaction_cost) or not 0 <= transaction_cost < 1:
        raise ValueError("transaction_cost must be in [0, 1).")

    if rebalance_every is not None and (
        isinstance(rebalance_every, bool)
        or not isinstance(rebalance_every, int)
        or rebalance_every <= 0
    ):
        raise ValueError("rebalance_every must be None or a strictly positive integer.")

    weights = np.clip(weights, 0.0, None)
    weights = weights / weights.sum()

    daily_returns = simple_returns(prices.to_numpy(dtype=np.float64))

    holdings = initial_capital * weights
    values = [initial_capital]

    for day, returns in enumerate(daily_returns, start=1):
        holdings = holdings * (1.0 + returns)

        if rebalance_every is not None and day % rebalance_every == 0:
            total = holdings.sum()
            target = total * weights
            cost = transaction_cost * np.abs(target - holdings).sum()
            holdings = (total - cost) * weights

        values.append(holdings.sum())

    return pd.Series(values, index=prices.index, name="portfolio_value")


def performance_metrics(
    values: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Compute performance statistics of a portfolio value series."""

    if not isinstance(values, pd.Series):
        raise ValueError("values must be a pandas Series.")  # noqa: TRY004

    if len(values) < 3:
        raise ValueError("values must contain at least 3 points.")

    v = values.to_numpy(dtype=np.float64)

    if not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("values must be finite and strictly positive.")

    if not np.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite.")

    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, int)
        or periods_per_year <= 0
    ):
        raise ValueError("periods_per_year must be a strictly positive integer.")

    returns = simple_returns(v)
    growth = v[-1] / v[0]

    volatility = float(np.std(returns, ddof=1) * np.sqrt(periods_per_year))
    mean_return = float(np.mean(returns) * periods_per_year)

    if volatility == 0.0:
        sharpe = float("nan")
    else:
        sharpe = (mean_return - risk_free_rate) / volatility

    return {
        "total_return": float(growth - 1.0),
        "annualized_return": float(growth ** (periods_per_year / len(returns)) - 1.0),
        "volatility": volatility,
        "sharpe": float(sharpe),
        "max_drawdown": float(np.min(v / np.maximum.accumulate(v) - 1.0)),
    }


def out_of_sample_backtest(
    prices: pd.DataFrame,
    split_date: str,
    risk_free_rate: float,
    periods_per_year: int = 252,
    max_weights: NDArray[np.float64] | None = None,
    rebalance_every: int | None = 21,
    transaction_cost: float = 0.0,
    initial_capital: float = 10_000.0,
) -> pd.DataFrame:
    """Optimize on prices before split_date, then backtest after it.

    Weights are chosen with analyze_prices on the training period only
    (dates < split_date) and evaluated on the test period (dates >= split_date),
    which the optimizer never saw. Returns one row per strategy with the
    expected return / volatility from training and the realized metrics
    from the test period.
    """
    from ..pipeline import analyze_prices

    prices = clean_prices(prices)
    split = pd.Timestamp(split_date)

    train = prices.loc[prices.index < split]
    test = prices.loc[prices.index >= split]

    if len(train) < 3 or len(test) < 3:
        raise ValueError(
            "split_date must leave at least 3 dates on each side "
            f"(got {len(train)} before and {len(test)} after)."
        )

    table = analyze_prices(train, risk_free_rate, periods_per_year, max_weights)

    rows = {}
    for strategy in table.index:
        weights = table.loc[strategy, prices.columns].to_numpy(dtype=np.float64)
        values = backtest_portfolio(
            test,
            weights,
            initial_capital=initial_capital,
            rebalance_every=rebalance_every,
            transaction_cost=transaction_cost,
        )
        realized = performance_metrics(values, risk_free_rate, periods_per_year)
        rows[strategy] = {
            "expected_return": float(table.loc[strategy, "return"]),
            "expected_volatility": float(table.loc[strategy, "volatility"]),
            **realized,
        }

    return pd.DataFrame.from_dict(rows, orient="index")
