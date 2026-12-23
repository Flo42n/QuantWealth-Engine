# QuantWealth Engine

A Python engine that turns historical ETF prices into optimized portfolios, and answers a practical question: **"If I invest €10,000 plus €200 a month, what are my chances of reaching my goal?"**

It covers the full chain: market data, statistics, portfolio optimization, risk profiles, Monte Carlo simulation, backtesting and charts.

![Efficient frontier](docs/images/frontier.png)

## Features

- **Market data:** downloads adjusted prices from Yahoo Finance, then validates and aligns them.
- **Portfolio optimization:** minimum variance, maximum Sharpe ratio and efficient frontier, long-only, with optional maximum weights.
- **Risk profiles:** five investor profiles, from cautious (1) to aggressive (5).
- **Wealth projection:** 10,000 Monte Carlo paths with monthly contributions, and the probability of reaching a target.
- **Backtesting:** periodic rebalancing, transaction costs and maximum drawdown.
- **Out-of-sample test:** optimizes on one period and measures the result on a later one.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/flo42n/quantwealth-engine.git
cd quantwealth-engine
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Quick start

```python
from quantwealth.pipeline import analyze_tickers
from quantwealth.simulation.projection import compare_projections

table = analyze_tickers(
    ["VT", "IEF", "GLD", "BIL", "VNQ"],
    start="2015-01-01",
    end="2024-12-31",
    risk_free_rate=0.016,
)
print(table.round(3))

print(compare_projections(table, 10_000, 200, years=20, target=200_000).round(2))
```

To run the full demo and regenerate the charts on this page:

```bash
python examples/demo.py
```

## Results

The demo uses five ETFs from 2015 to 2024: global stocks (VT), US Treasuries (IEF), gold (GLD), short-term Treasury bills (BIL) and US real estate (VNQ).

### Will I reach €200,000 in 20 years?

Starting with €10,000 and adding €200 a month (€58,000 paid in total):

| Profile | Expected return | Volatility | Bad case (5%) | Median | Chance of reaching €200,000 |
|---|---|---|---|---|---|
| 1 (cautious) | 4.5% | 4.2% | €81,266 | €101,012 | 0% |
| 2 | 7.4% | 8.5% | €92,835 | €146,130 | 14% |
| 3 (balanced) | 9.5% | 11.6% | €101,167 | €191,558 | 46% |
| 4 | 9.7% | 12.3% | €99,607 | €195,934 | 48% |
| 5 (aggressive) | 10.1% | 14.8% | €89,608 | €200,726 | 50% |

Moving from profile 3 to profile 5 adds only about 4 points of probability, but the bad case gets about €11,600 worse.

![Wealth projection for profile 3](docs/images/projection.png)

### Do the predictions hold up?

Portfolios are optimized on 2015-2019 only, then tested on 2020-2024:

| Strategy | Predicted return | Realized return | Predicted volatility | Realized volatility | Max drawdown |
|---|---|---|---|---|---|
| Max Sharpe | 5.5% | 4.3% | 5.1% | 8.9% | -19.9% |
| Profile 1 | 5.4% | 4.1% | 5.0% | 8.7% | -19.9% |
| Profile 3 | 8.2% | 10.2% | 10.0% | 16.3% | -27.3% |
| Profile 5 | 9.3% | 9.8% | 13.4% | 20.3% | -34.2% |

Realized returns landed on both sides of the predictions, but **risk was underestimated for all four strategies**. A model trained on calm years did not anticipate 2020 and 2022.

### Backtest

![Portfolio value and drawdown](docs/images/backtest.png)

This chart covers the same period used to optimize the portfolios, so it is optimistic by construction. The out-of-sample table above is the fairer test.

## How it works

1. **Statistics.** Daily simple returns, annualized over 252 trading days.
2. **Optimization.** Solved with SciPy's SLSQP. Weights are non-negative and sum to 1.
3. **Risk profiles.** Each profile maximizes `w·μ − (λ/2)·wᵀΣw`, where the risk aversion λ goes from 16 (profile 1) to 1 (profile 5).
4. **Simulation.** Monthly returns are drawn from a normal distribution with mean `μ/12` and standard deviation `σ/√12`. Contributions are added at the end of each month.

## Limitations

- Expected returns are historical averages, which are poor predictors of future returns.
- Normal, independent monthly returns underestimate crashes and ignore volatility clustering.
- Inflation, taxes and fund fees beyond those already in ETF prices are not modeled.
- Results depend on the chosen ETFs and period. The out-of-sample test uses a single split.

This is an educational project, not investment advice.

## Tests

```bash
python -m pytest
```

The suite has more than 370 tests. They use synthetic prices and a fake Yahoo Finance, so they run offline.

## Project structure

```text
src/quantwealth/
├── data/          # download, clean and summarize prices
├── portfolio/     # metrics, optimizer, risk profiles, comparison
├── simulation/    # Monte Carlo and wealth projections
├── backtest/      # backtest and out-of-sample test
├── pipeline.py    # from tickers to strategy table
└── plots.py       # charts
examples/demo.py   # full demo
tests/unit/        # unit tests
```
