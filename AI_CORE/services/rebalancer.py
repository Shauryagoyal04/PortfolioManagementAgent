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


def get_regime_target_weights(regime, num_assets, asset_names=None):
    """
    Return target weights based on market regime and sector.
    0 = bull, 1 = bear, 2 = sideways

    Uses sector tags from asset_universe to assign:
      Bull → overweight growth + banking, underweight defensive
      Bear → overweight defensive, underweight growth + banking
      Sideways → balanced across all sectors
    """
    if asset_names is not None:
        from data.raw.asset_universe import ASSET_SECTOR

        sectors = [ASSET_SECTOR.get(a, "growth") for a in asset_names]
        n_growth = sectors.count("growth")
        n_banking = sectors.count("banking")
        n_defensive = sectors.count("defensive")

        if regime == 0:  # bull
            growth_share, bank_share, def_share = 0.40, 0.35, 0.25
        elif regime == 1:  # bear
            growth_share, bank_share, def_share = 0.20, 0.20, 0.60
        else:  # sideways
            growth_share, bank_share, def_share = 0.30, 0.30, 0.40

        weights = np.zeros(num_assets)
        for i, s in enumerate(sectors):
            if s == "growth" and n_growth > 0:
                weights[i] = growth_share / n_growth
            elif s == "banking" and n_banking > 0:
                weights[i] = bank_share / n_banking
            elif s == "defensive" and n_defensive > 0:
                weights[i] = def_share / n_defensive
            else:
                weights[i] = 1.0 / num_assets

        return weights / weights.sum()

    # Fallback: equal weights
    return np.ones(num_assets) / num_assets