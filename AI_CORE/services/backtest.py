import numpy as np
import pandas as pd

def backtest_strategy(predictions, actual_returns, initial_capital=10000):

    capital = initial_capital
    portfolio_values = [capital]

    for pred, actual in zip(predictions, actual_returns):

        # Trading rule
        if pred > 0:
            capital = capital * (1 + actual)

        portfolio_values.append(capital)

    portfolio_values = np.array(portfolio_values)

    total_return = (portfolio_values[-1] - initial_capital) / initial_capital

    returns = np.diff(portfolio_values) / portfolio_values[:-1]

    sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-9) * np.sqrt(252)

    cumulative_max = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()

    results = {
        "Final Portfolio Value": portfolio_values[-1],
        "Total Return (%)": total_return * 100,
        "Sharpe Ratio": sharpe_ratio,
        "Max Drawdown (%)": max_drawdown * 100
    }

    return portfolio_values, results