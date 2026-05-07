"""
Train the DQN strategy controller by simulating episodes over historical data.

Each episode:
  1. Start at a random month in the training period
  2. DQN picks strategy (risk level, max assets, rebalance)
  3. QAOA selects assets, Markowitz allocates weights
  4. Simulate forward one rebalancing period (1 month)
  5. Compute reward = Sharpe-like metric with drawdown penalty
  6. Repeat for several months

The DQN learns which strategy parameters work best in different
market conditions (regime, predicted returns, portfolio state).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from models.dqn_agent import (
    DQNAgent, build_dqn_state, decode_action, get_state_size, NUM_ACTIONS
)
from models.portfolio_optimizer import optimize_portfolio
from services.regime_detection import detect_market_regime


def compute_reward(monthly_return, volatility, max_drawdown, risk_free_monthly=0.07/12):
    """Sharpe-like reward with drawdown penalty."""
    sharpe = (monthly_return - risk_free_monthly) / (volatility + 1e-8)
    drawdown_penalty = max(0, -max_drawdown - 0.05) * 10  # penalize drawdowns > 5%
    return sharpe - drawdown_penalty


def train_dqn(num_episodes=500, episode_months=12):
    """Train DQN on historical multi-asset data."""
    from app.config import DEFAULT_ASSETS
    from services.data_services import load_train_data, fetch_train_data

    num_assets = len(DEFAULT_ASSETS)
    state_size = get_state_size(num_assets)

    print(f"State size: {state_size}, Action space: {NUM_ACTIONS}")
    print(f"Training DQN for {num_episodes} episodes, {episode_months} months each\n")

    # Load training price data (2005-2020)
    try:
        price_df = load_train_data()
    except FileNotFoundError:
        print("Fetching training data...")
        price_df = fetch_train_data(DEFAULT_ASSETS)

    # Only keep columns that are in DEFAULT_ASSETS
    available = [a for a in DEFAULT_ASSETS if a in price_df.columns]
    price_df = price_df[available]

    returns_df = price_df.pct_change().dropna()
    dates = returns_df.index

    # Pre-compute regime for the whole series (using first asset as market proxy)
    regime_series = price_df[available[0]]
    if not isinstance(regime_series, pd.Series):
        regime_series = pd.Series(regime_series.squeeze(), index=price_df.index)
    regime_df = regime_series.rename("Close").to_frame()
    regime_df = detect_market_regime(regime_df)
    regimes = regime_df["regime"].reindex(returns_df.index).fillna(0).astype(int).values

    # Simple transition matrix estimation (rolling)
    def estimate_transition_matrix(regime_seq, window=60):
        seq = regime_seq[-window:]
        trans = np.zeros((3, 3))
        for i in range(len(seq) - 1):
            trans[seq[i], seq[i+1]] += 1
        row_sums = trans.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return trans / row_sums

    agent = DQNAgent(state_size=state_size, action_size=NUM_ACTIONS)

    # Training episodes
    total_rewards = []

    for ep in range(num_episodes):
        # Random start point — leave room for episode_months of trading days (~21 per month)
        max_start = len(returns_df) - episode_months * 21 - 1
        if max_start < 60:
            max_start = 60
        start_idx = np.random.randint(60, max_start)

        portfolio_val = 100000.0
        peak_val = portfolio_val
        days_since_rebalance = 0
        cash_ratio = 1.0
        current_weights = np.ones(len(available)) / len(available)

        episode_reward = 0.0

        for month in range(episode_months):
            month_start = start_idx + month * 21
            month_end = min(month_start + 21, len(returns_df))

            if month_end >= len(returns_df):
                break

            # Build state
            lookback_returns = returns_df.iloc[max(0, month_start-20):month_start].mean().values
            regime = regimes[min(month_start, len(regimes)-1)]
            trans_matrix = estimate_transition_matrix(regimes[:month_start+1])

            drawdown = (portfolio_val / peak_val) - 1.0

            state = build_dqn_state(
                predicted_returns=lookback_returns,
                regime_label=regime,
                transition_matrix=trans_matrix,
                cash_ratio=cash_ratio,
                drawdown=drawdown,
                days_since_rebalance=days_since_rebalance,
                num_assets=num_assets,
            )

            # DQN selects action
            action = agent.act(state)
            strategy = decode_action(action)

            # Execute strategy for the month
            month_returns = returns_df.iloc[month_start:month_end]

            if strategy["rebalance"] or month == 0:
                # Simple weight allocation based on risk level
                if strategy["risk_level"] == "Aggressive":
                    # Overweight top predicted returns
                    scores = lookback_returns.copy()
                    scores[scores < 0] = 0
                    if scores.sum() > 0:
                        current_weights = scores / scores.sum()
                    else:
                        current_weights = np.ones(len(available)) / len(available)
                elif strategy["risk_level"] == "Conservative":
                    # More equal, slight tilt to lower vol
                    current_weights = np.ones(len(available)) / len(available)
                else:
                    # Moderate — use Markowitz
                    try:
                        hist = returns_df.iloc[max(0, month_start-252):month_start]
                        w, _, _ = optimize_portfolio(hist, risk_free_rate=0.07)
                        current_weights = np.array(w)
                    except Exception:
                        current_weights = np.ones(len(available)) / len(available)

                # Limit to max_assets by zeroing out smallest weights
                k = min(strategy["max_assets"], len(available))
                if k < len(available):
                    sorted_idx = np.argsort(current_weights)
                    current_weights[sorted_idx[:len(available) - k]] = 0
                    if current_weights.sum() > 0:
                        current_weights = current_weights / current_weights.sum()

                days_since_rebalance = 0
            else:
                days_since_rebalance += 21

            # Simulate month
            daily_returns = month_returns.values @ current_weights
            month_portfolio_return = np.prod(1 + daily_returns) - 1
            month_vol = np.std(daily_returns) * np.sqrt(252)

            portfolio_val *= (1 + month_portfolio_return)
            peak_val = max(peak_val, portfolio_val)
            month_drawdown = (portfolio_val / peak_val) - 1.0

            cash_ratio = 0.0  # fully invested

            # Compute reward
            reward = compute_reward(month_portfolio_return, month_vol, month_drawdown)
            episode_reward += reward

            # Build next state
            next_lookback = returns_df.iloc[max(0, month_end-20):month_end].mean().values
            next_regime = regimes[min(month_end, len(regimes)-1)]
            next_trans = estimate_transition_matrix(regimes[:month_end+1])
            next_drawdown = (portfolio_val / peak_val) - 1.0

            next_state = build_dqn_state(
                predicted_returns=next_lookback,
                regime_label=next_regime,
                transition_matrix=next_trans,
                cash_ratio=cash_ratio,
                drawdown=next_drawdown,
                days_since_rebalance=days_since_rebalance,
                num_assets=num_assets,
            )

            done = (month == episode_months - 1)
            agent.remember(state, action, reward, next_state, done)

            # Learn from replay
            agent.replay(batch_size=64)

        total_rewards.append(episode_reward)

        if (ep + 1) % 50 == 0:
            avg_reward = np.mean(total_rewards[-50:])
            print(f"Episode {ep+1}/{num_episodes} | Avg Reward (last 50): {avg_reward:.4f} | Epsilon: {agent.epsilon:.3f}")

    agent.save()
    print(f"\nDQN training complete. Model saved.")

    return agent


if __name__ == "__main__":
    train_dqn()
