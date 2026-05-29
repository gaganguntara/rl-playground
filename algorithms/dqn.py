"""
Deep Q-Network (DQN) with Double DQN support.
Supports discrete action spaces (CartPole, LunarLander, Atari).
"""

import random
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DQNConfig:
    learning_rate: float = 3e-4
    buffer_size: int = 100_000
    learning_starts: int = 10_000
    batch_size: int = 64
    tau: float = 0.005  # target network update rate
    gamma: float = 0.99
    train_freq: int = 4
    target_update_interval: int = 1000
    exploration_initial: float = 1.0
    exploration_final: float = 0.02
    exploration_decay_steps: int = 100_000
    max_grad_norm: float = 10.0
    double_dqn: bool = True


class ReplayBuffer:
    """Circular replay buffer for off-policy RL algorithms."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    """Q-value network with configurable architecture."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] = (256, 256)):
        super().__init__()
        layers = []
        prev_dim = obs_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, action_dim))
        self.net = nn.Sequential(*layers)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class DQN:
    """Deep Q-Network agent with Double DQN support."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        device: str = "auto",
        config: Optional[DQNConfig] = None,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.config = config or DQNConfig()
        self.action_dim = action_dim

        self.q_net = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.config.learning_rate)

        self.replay_buffer = ReplayBuffer(self.config.buffer_size)
        self.step_count = 0

    def _get_epsilon(self):
        """Linear annealing of epsilon from initial to final."""
        fraction = min(1.0, self.step_count / self.config.exploration_decay_steps)
        epsilon = self.config.exploration_initial + fraction * (
            self.config.exploration_final - self.config.exploration_initial
        )
        return epsilon

    def act(self, observation, deterministic: bool = False):
        """Select action using epsilon-greedy."""
        if not deterministic and random.random() < self._get_epsilon():
            return random.randint(0, self.action_dim - 1)

        obs_t = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_net(obs_t)
        return q_values.argmax(dim=1).item()

    def update(self) -> Optional[dict]:
        """Perform one gradient update step. Returns loss dict or None."""
        if len(self.replay_buffer) < self.config.learning_starts:
            return None

        if self.step_count % self.config.train_freq != 0:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size
        )

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Current Q values
        q_values = self.q_net(states).gather(1, actions)

        # Target Q values with Double DQN
        with torch.no_grad():
            if self.config.double_dqn:
                next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions)
            else:
                next_q = self.target_net(next_states).max(dim=1, keepdim=True).values

            target_q = rewards + self.config.gamma * next_q * (1 - dones)

        loss = F.mse_loss(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.config.max_grad_norm)
        self.optimizer.step()

        # Soft target update
        if self.step_count % self.config.target_update_interval == 0:
            for target_param, param in zip(
                self.target_net.parameters(), self.q_net.parameters()
            ):
                target_param.data.copy_(
                    self.config.tau * param.data + (1 - self.config.tau) * target_param.data
                )

        return {"loss": loss.item(), "q_value": q_values.mean().item(), "epsilon": self._get_epsilon()}

    def save(self, path: str):
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": self.config,
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(checkpoint["q_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])


def train_dqn(env_fn, config: Optional[DQNConfig] = None, **kwargs):
    """Minimal training loop for DQN."""
    import tqdm
    from utils.train_loop import train_loop, Config

    cfg = Config(
        algorithm="dqn",
        total_timesteps=kwargs.get("total_timesteps", 200_000),
        **kwargs
    )
    if config:
        cfg.dqn_config = config

    def make_agent(env):
        return DQN(
            obs_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            config=config or DQNConfig(),
        )

    return train_loop(env_fn, make_agent, cfg)


if __name__ == "__main__":
    import gymnasium as gym
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="CartPole-v1")
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    args = parser.parse_args()

    train_dqn(lambda: gym.make(args.env), total_timesteps=args.total_timesteps)
