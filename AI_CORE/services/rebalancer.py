import numpy as np


def calculate_portfolio_weights(current_prices, holdings):

    portfolio_value = np.sum(current_prices * holdings)

    weights = (current_prices * holdings) / (portfolio_value + 1e-9)

    return weights


def should_rebalance(current_weights, target_weights, threshold=0.05):
    """Check if allocation drift exceeds threshold."""

    drift = np.abs(np.array(current_weights) - np.array(target_weights))

    return drift.max() > threshold


def should_rebalance_regime(current_regime, previous_regime):
    """Check if market regime has changed."""

    return current_regime != previous_regime


def rebalance_portfolio(portfolio_value, target_weights, prices):

    new_holdings = (portfolio_value * target_weights) / (prices + 1e-9)

    return new_holdings


def get_regime_target_weights(regime, num_assets):
    """
    Return target weights based on market regime.
    0 = bull (overweight stocks), 1 = bear (defensive), 2 = sideways (balanced)
    """

    if num_assets == 6:
        if regime == 0:  # bull
            return np.array([0.25, 0.25, 0.20, 0.15, 0.05, 0.10])
        elif regime == 1:  # bear
            return np.array([0.10, 0.10, 0.10, 0.15, 0.30, 0.25])
        else:  # sideways
            return np.array([0.15, 0.15, 0.15, 0.20, 0.15, 0.20])

    # Fallback: equal weights
    return np.ones(num_assets) / num_assets