"""
DQN Strategy Controller

Takes upstream signals (LSTM predicted returns, HMM regime + transition probs,
portfolio state) and outputs a discrete action encoding strategy parameters:
  - risk_level: conservative (0), moderate (1), aggressive (2)
  - max_assets: 5, 8, 10, or 12
  - rebalance: yes / no

Action space: 3 risk levels x 4 asset counts x 2 rebalance = 24 discrete actions

State vector (23 floats, the same for any number of stocks):
  - Summary of the expected annual returns across the stocks that can be
    bought (8 floats): mean, median, spread, share positive, and the average
    of the best 5 / 8 / 10 / 12, i.e. what each choice of k would hold
  - Regime one-hot (3 floats)
  - Regime transition probs (flattened 3x3 = 9 floats)
  - Portfolio metrics: cash_ratio, drawdown_from_peak, days_since_rebalance (3 floats)

The old state held one raw daily return per stock, so a model trained on one
universe could not be used on another, and it was trained on trailing returns
while it was fed LSTM forecasts live.

Reward: monthly Sharpe = (month return - risk-free) / month volatility,
        with a penalty for drawdowns beyond 5%.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import joblib

from app.config import MODELS_DIR
DQN_MODEL_PATH = os.path.join(MODELS_DIR, "dqn_agent.pt")
STATE_VERSION = 2

# ── Action decoding table ─────────────────────────────────────────
RISK_LEVELS = ["Conservative", "Moderate", "Aggressive"]
MAX_ASSET_OPTIONS = [5, 8, 10, 12]
REBALANCE_OPTIONS = [False, True]

NUM_ACTIONS = len(RISK_LEVELS) * len(MAX_ASSET_OPTIONS) * len(REBALANCE_OPTIONS)  # 24


def decode_action(action_idx: int) -> dict:
    """Decode a flat action index into strategy parameters."""
    rebalance_idx = action_idx % len(REBALANCE_OPTIONS)
    remainder = action_idx // len(REBALANCE_OPTIONS)
    max_asset_idx = remainder % len(MAX_ASSET_OPTIONS)
    risk_idx = remainder // len(MAX_ASSET_OPTIONS)

    return {
        "risk_level": RISK_LEVELS[min(risk_idx, len(RISK_LEVELS) - 1)],
        "max_assets": MAX_ASSET_OPTIONS[min(max_asset_idx, len(MAX_ASSET_OPTIONS) - 1)],
        "rebalance": REBALANCE_OPTIONS[min(rebalance_idx, len(REBALANCE_OPTIONS) - 1)],
    }


def encode_action(risk_level: str, max_assets: int, rebalance: bool) -> int:
    """Encode strategy parameters into a flat action index."""
    risk_idx = RISK_LEVELS.index(risk_level)
    max_asset_idx = MAX_ASSET_OPTIONS.index(max_assets)
    rebalance_idx = REBALANCE_OPTIONS.index(rebalance)
    return (risk_idx * len(MAX_ASSET_OPTIONS) + max_asset_idx) * len(REBALANCE_OPTIONS) + rebalance_idx


# ── Q-Network ─────────────────────────────────────────────────────

class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=128):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, x):
        return self.net(x)


# ── Replay Buffer ─────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ── DQN Agent ─────────────────────────────────────────────────────

class DQNAgent:
    def __init__(self, state_size, action_size=NUM_ACTIONS, hidden_size=128,
                 lr=1e-3, gamma=0.99, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.q_network = QNetwork(state_size, action_size, hidden_size)
        self.target_network = QNetwork(state_size, action_size, hidden_size)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = ReplayBuffer()
        self.steps = 0

    def act(self, state):
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)

        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state_t)
        return q_values.argmax(dim=1).item()

    def act_greedy(self, state):
        """Greedy action (no exploration) — use at inference."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state_t)
        return q_values.argmax(dim=1).item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def replay(self, batch_size=64):
        """Train on a mini-batch from replay buffer."""
        if len(self.memory) < batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)

        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions)
        rewards_t = torch.FloatTensor(rewards)
        next_states_t = torch.FloatTensor(next_states)
        dones_t = torch.FloatTensor(dones)

        # Current Q values
        q_values = self.q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q values (double DQN: use online net to select action, target net to evaluate)
        with torch.no_grad():
            best_actions = self.q_network(next_states_t).argmax(dim=1)
            next_q = self.target_network(next_states_t).gather(1, best_actions.unsqueeze(1)).squeeze(1)
            targets = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = nn.MSELoss()(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Periodic target network sync
        self.steps += 1
        if self.steps % 100 == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def save(self, path=DQN_MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "state_size": self.state_size,
            "action_size": self.action_size,
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "epsilon": self.epsilon,
            "state_version": STATE_VERSION,
        }, path)
        print(f"DQN agent saved to {path}")

    @classmethod
    def load(cls, path=DQN_MODEL_PATH):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(
            state_size=checkpoint["state_size"],
            action_size=checkpoint["action_size"],
        )
        agent.q_network.load_state_dict(checkpoint["q_network"])
        agent.target_network.load_state_dict(checkpoint["target_network"])
        agent.epsilon = checkpoint.get("epsilon", 0.0)
        agent.state_version = checkpoint.get("state_version", 1)
        return agent


# ── State builder ─────────────────────────────────────────────────

RETURN_SUMMARY_SIZE = 4 + len(MAX_ASSET_OPTIONS)


def summarize_expected_returns(expected_returns):
    """Fixed-size summary of annual expected returns (any number of stocks)."""
    r = np.asarray(expected_returns, dtype=float)
    r = np.sort(r[np.isfinite(r)])[::-1]
    if len(r) == 0:
        return np.zeros(RETURN_SUMMARY_SIZE)
    top = [r[:k].mean() for k in MAX_ASSET_OPTIONS]
    summary = np.array([r.mean(), np.median(r), r.std(), (r > 0).mean()] + top)
    return np.clip(summary, -3.0, 3.0)


def build_dqn_state(expected_returns, regime_label, transition_matrix,
                     cash_ratio=1.0, drawdown=0.0, days_since_rebalance=0):
    """
    Build a flat state vector for the DQN from upstream outputs.

    expected_returns: annual expected return per buyable stock (LSTM based)
    regime_label: int in {0 Bull, 1 Bear, 2 Sideways}
    transition_matrix: (3, 3) HMM transition probs in label order
    cash_ratio: float 0-1
    drawdown: float (negative)
    days_since_rebalance: trading days
    """
    regime_oh = np.zeros(3)
    regime_oh[min(int(regime_label), 2)] = 1.0

    trans = np.zeros(9)
    if transition_matrix is not None:
        flat = np.array(transition_matrix).flatten()
        trans[:len(flat)] = flat[:9]

    portfolio_state = np.array([cash_ratio, drawdown, min(days_since_rebalance, 252) / 21.0])

    state = np.concatenate([summarize_expected_returns(expected_returns), regime_oh, trans, portfolio_state])
    return state.astype(np.float32)


def get_state_size(num_assets=None):
    """Length of the state vector. It no longer depends on the number of stocks;
    the argument is accepted for old callers."""
    return RETURN_SUMMARY_SIZE + 3 + 9 + 3
