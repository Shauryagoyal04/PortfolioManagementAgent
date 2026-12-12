import numpy as np

from app.config import RISK_FREE_RATE, MAX_DRAWDOWN_LIMIT, VAR_LIMIT, VOLATILITY_LIMIT


def calculate_sharpe(returns, risk_free_rate=RISK_FREE_RATE):
    """Annualised Sharpe ratio of daily returns; risk_free_rate is annual."""

    excess = np.array(returns) - risk_free_rate / 252
    return np.mean(excess) / (np.std(excess) + 1e-9) * np.sqrt(252)


def calculate_max_drawdown(portfolio_values):

    values = np.array(portfolio_values)
    peak = np.maximum.accumulate(values)
    drawdown = (values - peak) / (peak + 1e-9)

    return float(drawdown.min())


def calculate_var(returns, confidence=0.95):
    """Historical Value at Risk."""

    returns = np.array(returns)
    var = np.percentile(returns, (1 - confidence) * 100)

    return float(var)


def calculate_portfolio_volatility(returns):
    """Annualized portfolio volatility."""

    return float(np.std(returns) * np.sqrt(252))


class RiskManager:
    """Monitors portfolio risk and can flag when limits are breached."""

    def __init__(self, max_drawdown_limit=MAX_DRAWDOWN_LIMIT, var_limit=VAR_LIMIT,
                 volatility_limit=VOLATILITY_LIMIT):

        self.max_drawdown_limit = max_drawdown_limit
        self.var_limit = var_limit
        self.volatility_limit = volatility_limit

    def check_risk(self, portfolio_values, returns):
        """Return a dict of risk metrics and whether limits are breached."""

        metrics = {}

        metrics["sharpe_ratio"] = calculate_sharpe(returns)
        metrics["max_drawdown"] = calculate_max_drawdown(portfolio_values)
        metrics["var_95"] = calculate_var(returns, 0.95)
        metrics["volatility"] = calculate_portfolio_volatility(returns)

        breaches = []

        if metrics["max_drawdown"] < self.max_drawdown_limit:
            breaches.append("max_drawdown")

        if metrics["var_95"] < self.var_limit:
            breaches.append("var")

        if metrics["volatility"] > self.volatility_limit:
            breaches.append("volatility")

        metrics["breaches"] = breaches
        metrics["risk_ok"] = len(breaches) == 0

        return metrics

    def should_reduce_risk(self, portfolio_values, returns):
        """Returns True if any risk limit is breached."""

        metrics = self.check_risk(portfolio_values, returns)
        return not metrics["risk_ok"]