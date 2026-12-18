import numpy as np
from numpy.typing import NDArray

from .optimizer import mean_variance_utility_portfolio


RISK_AVERSION_MAP = {
    1: 16.0,
    2: 8.0,
    3: 4.0,
    4: 2.0,
    5: 1.0
}

def risk_tolerance_to_aversion(
    risk_tolerance: int
) -> float:
    """Convert a risk tolerance score into a risk-aversion coefficient."""

    if type(risk_tolerance) is not int:
        raise ValueError("risk_tolerance must be an integer.")

    if not 1 <= risk_tolerance <= 5:
        raise ValueError("risk_tolerance must be an integer between 1 and 5 included.")

    return RISK_AVERSION_MAP[risk_tolerance]



def risk_based_portfolio(
    expected_returns: NDArray[np.float64],
    covariance: NDArray[np.float64],
    risk_tolerance: int,
    max_weights: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Compute portfolio weights for a given risk tolerance."""

    risk_aversion = risk_tolerance_to_aversion(risk_tolerance)

    return mean_variance_utility_portfolio(
        expected_returns,
        covariance,
        risk_aversion,
        max_weights
    )

