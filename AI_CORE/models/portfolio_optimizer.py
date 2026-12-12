import numpy as np
from scipy.optimize import minimize
from app.config import RISK_FREE_RATE


def _annual_means(returns, expected_returns):
    if expected_returns is None:
        return returns.mean().values * 252  # annualized history
    return np.asarray(expected_returns, dtype=float)


def optimize_portfolio(returns, risk_free_rate=RISK_FREE_RATE, expected_returns=None):
    """
    Markowitz Mean-Variance Optimization.
    Finds the portfolio weights that maximize the Sharpe Ratio.

    returns: daily returns used for the covariance (and, by default, the means).
    expected_returns: optional annual expected return per asset (e.g. from the
        LSTM) to use instead of the historical mean.
    """

    mean_returns = _annual_means(returns, expected_returns)
    cov_matrix = returns.cov() * 252      # annualized

    num_assets = len(mean_returns)

    def neg_sharpe(weights):
        port_return = np.dot(weights, mean_returns)
        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return -(port_return - risk_free_rate) / (port_vol + 1e-9)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0) for _ in range(num_assets)]
    init_weights = np.ones(num_assets) / num_assets

    result = minimize(
        neg_sharpe,
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if result.success:
        weights = result.x
    else:
        # Fallback to equal weighting
        weights = init_weights

    portfolio_return = np.dot(weights, mean_returns)
    portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

    return weights, portfolio_return, portfolio_vol


def optimize_for_target_return(returns, target_return, risk_free_rate=RISK_FREE_RATE, expected_returns=None):
    """
    Minimize portfolio volatility subject to achieving a target annual return.
    If the target is infeasible (higher than max achievable), fall back to
    maximizing Sharpe ratio.
    """
    mean_returns = _annual_means(returns, expected_returns)
    cov_matrix = returns.cov() * 252
    num_assets = len(mean_returns)

    target = target_return / 100.0  # convert percentage to decimal

    def portfolio_vol(weights):
        return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": lambda w: np.dot(w, mean_returns) - target},
    ]
    bounds = [(0.0, 1.0) for _ in range(num_assets)]
    init_weights = np.ones(num_assets) / num_assets

    result = minimize(
        portfolio_vol,
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if result.success and np.dot(result.x, mean_returns) >= target * 0.95:
        weights = result.x
        portfolio_return = np.dot(weights, mean_returns)
        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return weights, portfolio_return, port_vol

    # Target infeasible — fall back to max Sharpe
    return optimize_portfolio(returns, risk_free_rate, expected_returns)


def min_variance_portfolio(returns):
    """Find the minimum variance portfolio."""

    cov_matrix = returns.cov() * 252
    num_assets = len(returns.columns)

    def portfolio_variance(weights):
        return np.dot(weights.T, np.dot(cov_matrix, weights))

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0) for _ in range(num_assets)]
    init_weights = np.ones(num_assets) / num_assets

    result = minimize(
        portfolio_variance,
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    return result.x if result.success else init_weights