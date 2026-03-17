import numpy as np
import pandas as pd


def backtest_portfolio(price_df, weights, initial_capital=10000):

    # compute daily returns
    returns = price_df.pct_change().dropna()

    # portfolio returns
    portfolio_returns = returns.dot(weights)

    # portfolio value over time
    portfolio_value = (1 + portfolio_returns).cumprod() * initial_capital

    final_value = portfolio_value.iloc[-1]

    total_return = (final_value / initial_capital - 1) * 100

    sharpe = np.mean(portfolio_returns) / np.std(portfolio_returns) * np.sqrt(252)

    # max drawdown
    running_max = portfolio_value.cummax()
    drawdown = (portfolio_value - running_max) / running_max
    max_drawdown = drawdown.min() * 100

    results = {
        "Final Portfolio Value": final_value,
        "Total Return (%)": total_return,
        "Sharpe Ratio": sharpe,
        "Max Drawdown (%)": max_drawdown
    }

    return portfolio_value, results


def backtest_portfolio_detailed(price_df, initial_weights, initial_capital=10000,
                                regimes=None, investor_type="Moderate"):
    """
    Dynamic backtest that rebalances monthly based on market regime.

    Weights change each month according to the detected regime (Bull/Bear/Sideways)
    and the investor's risk profile.

    Returns:
        portfolio_value_series: pd.Series of daily portfolio values
        monthly_allocations: list of dicts with date and per-asset weights/values
        daily_values: list of dicts with date and portfolio value
        results: dict with summary metrics
    """
    from services.rebalancer import get_regime_target_weights

    # Ensure DatetimeIndex
    if not isinstance(price_df.index, pd.DatetimeIndex):
        price_df = price_df.copy()
        price_df.index = pd.to_datetime(price_df.index, utc=True).tz_localize(None)

    returns = price_df.pct_change().dropna()
    num_assets = len(price_df.columns)

    # Investor type controls how much we follow regime weights vs optimizer weights
    blend = {"Conservative": 0.7, "Moderate": 0.5, "Aggressive": 0.3}
    regime_blend = blend.get(investor_type, 0.5)

    # Build a per-day weight array based on monthly regime rebalancing
    daily_weights = np.empty((len(returns), num_assets))
    current_weights = np.array(initial_weights, dtype=float)

    # Track which month we're in to detect month boundaries
    prev_month = None
    monthly_allocations = []
    portfolio_value = initial_capital
    portfolio_values_list = []

    for i, (date, day_return) in enumerate(returns.iterrows()):
        cur_month = (date.year, date.month)

        # Rebalance at each new month
        if cur_month != prev_month:
            if regimes is not None and i < len(regimes):
                regime = int(regimes[i])
                regime_weights = get_regime_target_weights(regime, num_assets)
                # Blend regime weights with optimizer weights
                current_weights = (1 - regime_blend) * initial_weights + regime_blend * regime_weights
                # Normalize
                current_weights = current_weights / current_weights.sum()
            # else: keep current_weights as-is

            # Record monthly allocation
            allocation = {
                "date": date.strftime("%Y-%m-%d"),
                "portfolio_value": round(float(portfolio_value), 2),
            }
            for j, asset in enumerate(price_df.columns):
                allocation[f"{asset}_weight"] = round(float(current_weights[j]) * 100, 2)
                allocation[f"{asset}_value"] = round(float(portfolio_value * current_weights[j]), 2)
            monthly_allocations.append(allocation)

            prev_month = cur_month

        daily_weights[i] = current_weights

        # Daily portfolio return with current weights
        day_portfolio_return = np.dot(day_return.values, current_weights)
        portfolio_value *= (1 + day_portfolio_return)
        portfolio_values_list.append(portfolio_value)

    # Build series
    portfolio_value_series = pd.Series(portfolio_values_list, index=returns.index)

    final_value = portfolio_value_series.iloc[-1]
    total_return = (final_value / initial_capital - 1) * 100

    portfolio_returns = portfolio_value_series.pct_change().dropna()
    sharpe = np.mean(portfolio_returns) / np.std(portfolio_returns) * np.sqrt(252) if np.std(portfolio_returns) > 0 else 0

    running_max = portfolio_value_series.cummax()
    drawdown = (portfolio_value_series - running_max) / running_max
    max_drawdown = drawdown.min() * 100

    # Daily portfolio values as list
    daily_values = [
        {"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
        for d, v in portfolio_value_series.items()
    ]

    results = {
        "initial_investment": float(initial_capital),
        "final_portfolio_value": round(float(final_value), 2),
        "capital_gain": round(float(final_value - initial_capital), 2),
        "total_return_pct": round(float(total_return), 2),
        "sharpe_ratio": round(float(sharpe), 4),
        "max_drawdown_pct": round(float(max_drawdown), 2),
        "annualized_volatility": round(float(np.std(portfolio_returns) * np.sqrt(252) * 100), 2),
    }

    return portfolio_value_series, monthly_allocations, daily_values, results