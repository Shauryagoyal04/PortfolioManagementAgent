"""
Train the DQN strategy controller by replaying the real pipeline over the
training years (2005-2020).

Each episode starts at a random month and runs the same monthly loop as the
backtest (app.run_pipeline.PortfolioSim):
  1. Inputs from data before the decision day: LSTM forecasts (from the saved
     per-stock models), NIFTY 50 regime (saved HMM), last-year covariance
  2. DQN picks the strategy (risk level, number of stocks, rebalance or hold)
  3. QUBO selection (simulated annealing by default), Markowitz, blend
  4. Trade until the next month starts
  5. Reward = that month's Sharpe ratio, minus a penalty for drawdowns beyond 5%

The LSTMs were fit on the first part of each stock's history, so their
forecasts there are too good. Those days are blanked (the history mean is used
instead) and episodes only start once most stocks have real forecasts.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from app.config import RISK_FREE_RATE
from models.dqn_agent import DQNAgent, build_dqn_state, decode_action, get_state_size, NUM_ACTIONS


def compute_reward(daily_returns, drawdown, risk_free_rate=RISK_FREE_RATE):
    """Sharpe ratio of one month's daily returns (both sides monthly), with a
    penalty for drawdowns beyond 5%."""
    daily_returns = np.asarray(daily_returns, dtype=float)
    n = len(daily_returns)
    if n == 0:
        return 0.0
    month_return = np.prod(1 + daily_returns) - 1
    month_vol = daily_returns.std() * np.sqrt(n)
    sharpe = (month_return - risk_free_rate * n / 252) / (month_vol + 1e-6)
    drawdown_penalty = max(0.0, -drawdown - 0.05) * 10
    return float(np.clip(sharpe, -5, 5) - drawdown_penalty)


def build_training_market(price_df=None, regime_proxy=None, detector=None):
    """Training-period Market with the same model outputs the backtest uses."""
    from app.config import DEFAULT_ASSETS
    from app.run_pipeline import Market
    from services.data_services import load_train_data, fetch_train_data
    from services.regime_detection import load_regime_detector

    if price_df is None:
        try:
            price_df = load_train_data()
        except FileNotFoundError:
            print("Fetching training data...")
            price_df = fetch_train_data(DEFAULT_ASSETS)
        price_df = price_df[[a for a in DEFAULT_ASSETS if a in price_df.columns]]

    if detector is None:
        detector = load_regime_detector()
        if detector is None or getattr(detector, "format_version", 1) < 2:
            from train_hmm import train as train_hmm
            detector = train_hmm()
    if regime_proxy is None:
        from train_hmm import load_proxy_train_data
        regime_proxy = load_proxy_train_data()["Close"]

    return Market.build(price_df, regime_proxy, detector, out_of_sample_only=True)


def episode_starts(market, episode_months, min_forecast_share=0.5):
    """Month starts that leave room for a full episode, after most stocks
    with a model have out-of-sample forecasts."""
    first = market.first_decision_index()
    if market.lstm_assets:
        share = market.predictions[market.lstm_assets].notna().mean(axis=1)
        ready = share[share >= min_forecast_share]
        if len(ready):
            first = max(first, int(market.dates.searchsorted(ready.index[0])) + 1)
        else:
            print("Warning: no period with enough out-of-sample LSTM forecasts; "
                  "training on history-based expectations.")
    starts, i = [], market.next_month_start(first - 1) if first > 0 else 0
    while i < len(market.dates):
        starts.append(i)
        i = market.next_month_start(i)
    return starts[:max(0, len(starts) - episode_months)]


def train_dqn(num_episodes=300, episode_months=12, selector="sa", market=None, seed=0, save=True):
    """Train the DQN on the training-period pipeline. Returns the agent."""
    from app.run_pipeline import PortfolioSim

    np.random.seed(seed)
    import random, torch
    random.seed(seed)
    torch.manual_seed(seed)

    market = market or build_training_market()
    starts = episode_starts(market, episode_months)
    if not starts:
        raise ValueError("Training data too short for one episode.")
    print(f"\nState size: {get_state_size()}, Action space: {NUM_ACTIONS}")
    print(f"{len(starts)} possible start months from {market.dates[starts[0]].date()}; "
          f"{num_episodes} episodes of {episode_months} months\n")

    agent = DQNAgent(state_size=get_state_size(), action_size=NUM_ACTIONS)
    transmat = market.transition_matrix
    total_rewards = []

    def state_of(inp, sim):
        return build_dqn_state(inp["exp_annual"], inp["regime"], transmat, **sim.portfolio_state())

    for ep in range(num_episodes):
        sim = PortfolioSim(market, starts[np.random.randint(len(starts))], 100000.0,
                           selector=selector, investor_type="Moderate", record=False)
        inp = sim.observe()
        state = state_of(inp, sim)
        episode_reward = 0.0

        for month in range(episode_months):
            action = agent.act(state)
            daily = sim.step(decode_action(action), inp)
            reward = compute_reward(daily, sim.value / sim.peak - 1.0)
            episode_reward += reward

            done = month == episode_months - 1 or sim.done
            if not sim.done:
                inp = sim.observe()
                next_state = state_of(inp, sim)
            else:
                next_state = state
            agent.remember(state, action, reward, next_state, done)
            agent.replay(batch_size=64)
            state = next_state
            if done:
                break

        total_rewards.append(episode_reward)
        if (ep + 1) % 25 == 0:
            print(f"Episode {ep+1}/{num_episodes} | Avg reward (last 25): "
                  f"{np.mean(total_rewards[-25:]):.3f} | Epsilon: {agent.epsilon:.3f}")

    if save:
        agent.save()
        print("\nDQN training complete. Model saved.")
    return agent


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the DQN strategy controller")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--selector", choices=["sa", "qaoa"], default="sa")
    args = parser.parse_args()
    train_dqn(args.episodes, args.months, args.selector)
