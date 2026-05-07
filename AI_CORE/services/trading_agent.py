"""
Trading Agent — wraps DQN for live/inference use.
"""

import numpy as np

from services.data_services import fetch_stock_data
from services.feature_engineering import add_features
from services.regime_detection import detect_market_regime

from models.lstm_model import load_lstm_model
from models.regime_model import load_hmm_model
from models.dqn_agent import DQNAgent, build_dqn_state, decode_action, DQN_MODEL_PATH

import os
import torch


class TradingAgent:

    def __init__(self):
        self.lstm = load_lstm_model()

        if os.path.exists(DQN_MODEL_PATH):
            self.rl = DQNAgent.load()
            self.rl.epsilon = 0.0  # no exploration in live mode
        else:
            self.rl = None

    def get_state(self, df):
        """Build a state vector from the latest data."""

        df = add_features(df)
        df = detect_market_regime(df)

        latest = df.iloc[-1]

        state = np.array([
            latest.get("Close", 0),
            latest.get("Return", 0),
            latest.get("MA_10", 0),
            latest.get("MA_50", 0),
            latest.get("Volatility", 0),
            latest.get("RSI", 50),
            latest.get("MACD", 0),
            latest.get("Momentum", 0),
            latest.get("regime", 0),
        ], dtype=np.float32)

        return state

    def decide_action(self, state):
        """Use RL agent to decide action."""

        if self.rl is None:
            return 0, "hold"

        action = self.rl.act_greedy(state)
        strategy = decode_action(action)

        action_label = f"{strategy['risk_level']}_k{strategy['max_assets']}"
        if strategy["rebalance"]:
            action_label += "_rebal"

        return action, action_label
