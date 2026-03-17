import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
from collections import deque

MODEL_PATH = "models/saved/dqn_model.pt"


class DQN(nn.Module):

    def __init__(self, state_size, action_size):

        super(DQN, self).__init__()

        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_size)

    def forward(self, x):

        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)

        return x


class DQNAgent:

    def __init__(self, state_size, action_size):

        self.state_size = state_size
        self.action_size = action_size

        self.memory = deque(maxlen=5000)

        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        self.model = DQN(state_size, action_size)
        self.target_model = DQN(state_size, action_size)
        self.update_target()

        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

        self.criterion = nn.MSELoss()

    def update_target(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def remember(self, state, action, reward, next_state, done):

        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):

        if np.random.rand() < self.epsilon:
            return random.randrange(self.action_size)

        state = torch.FloatTensor(state).unsqueeze(0)

        self.model.eval()
        with torch.no_grad():
            q_values = self.model(state)
        self.model.train()

        return torch.argmax(q_values).item()

    def replay(self, batch_size=32):

        if len(self.memory) < batch_size:
            return

        batch = random.sample(self.memory, batch_size)

        states = torch.FloatTensor(np.array([s for s, _, _, _, _ in batch]))
        actions = torch.LongTensor([a for _, a, _, _, _ in batch])
        rewards = torch.FloatTensor([r for _, _, r, _, _ in batch])
        next_states = torch.FloatTensor(np.array([ns for _, _, _, ns, _ in batch]))
        dones = torch.FloatTensor([float(d) for _, _, _, _, d in batch])

        # Current Q values
        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q values
        with torch.no_grad():
            next_q = self.target_model(next_states).max(1)[0]
        target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, path=MODEL_PATH):

        os.makedirs(os.path.dirname(path), exist_ok=True)

        torch.save({
            "state_size": self.state_size,
            "action_size": self.action_size,
            "model_state_dict": self.model.state_dict(),
            "target_model_state_dict": self.target_model.state_dict(),
            "epsilon": self.epsilon,
        }, path)

        print(f"DQN agent saved to {path}")

    @classmethod
    def load(cls, path=MODEL_PATH):

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        agent = cls(checkpoint["state_size"], checkpoint["action_size"])
        agent.model.load_state_dict(checkpoint["model_state_dict"])
        agent.target_model.load_state_dict(checkpoint["target_model_state_dict"])
        agent.epsilon = checkpoint.get("epsilon", 0.01)

        return agent