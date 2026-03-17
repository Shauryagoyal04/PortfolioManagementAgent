import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from env.portfolio_env import PortfolioEnvironment
from models.dqn_agent import DQNAgent
from services.data_services import fetch_multi_asset_data, load_multi_asset_data, fetch_train_data, load_train_data
from data.raw.asset_universe import ASSETS


def train():
    # Load or fetch training data (2010-2020)
    try:
        price_df = load_train_data()
    except FileNotFoundError:
        price_df = fetch_train_data(ASSETS)

    env = PortfolioEnvironment(price_df)

    state_size = len(env.reset())
    action_size = 4

    agent = DQNAgent(state_size, action_size)

    from app.config import RL_EPISODES
    episodes = RL_EPISODES
    target_update_freq = 5

    for e in range(episodes):

        state = env.reset()
        done = False
        total_reward = 0

        while not done:

            action = agent.act(state)

            next_state, reward, done, info = env.step(action)

            agent.remember(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            agent.replay()

        # Update target network periodically
        if (e + 1) % target_update_freq == 0:
            agent.update_target()

        print(f"Episode {e+1}/{episodes} | Portfolio Value: {env.portfolio_value:.2f} | "
              f"Total Reward: {total_reward:.4f} | Epsilon: {agent.epsilon:.4f}")

    agent.save()
    print("\nRL agent training complete.")


if __name__ == "__main__":
    train()