"""
Soft Actor-Critic (SAC) for continuous action spaces.
Implements automatic entropy tuning.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np
import random
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


@dataclass
class SACConfig:
    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    learning_starts: int = 5_000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    train_freq: int = 1
    gradient_steps: int = 1
    policy_freq: int = 2
    target_entropy_ratio: float = 0.98  # -dim(A) for automatic tuning
    alpha: float = 0.2  # initial entropy coefficient
    log_std_min: float = -20
    log_std_max: float = 2


class ReplayBuffer:
    """Replay buffer for SAC (continuous actions)."""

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
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class SoftQNetwork(nn.Module):
    """Soft Q-function network."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] = (256, 256)):
        super().__init__()
        layers = []
        prev_dim = obs_dim + action_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.zeros_(m.bias)

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


class GaussianPolicy(nn.Module):
    """Gaussian policy for continuous actions."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] = (256, 256)):
        super().__init__()
        layers = []
        prev_dim = obs_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        self.shared = nn.Sequential(*layers)

        self.mean = nn.Linear(prev_dim, action_dim)
        self.log_std = nn.Linear(prev_dim, action_dim)

        self.action_dim = action_dim
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.zeros_(m.bias)

    def forward(self, obs):
        x = self.shared(obs)
        mean = self.mean(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, -20, 2)
        return mean, log_std

    def sample(self, obs):
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        normal = Normal(mean, std)
        x_t = normal.rsample()  # reparameterization trick
        action = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t)

        # Enforce action bounds correction
        log_prob = log_prob - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, mean

    def get_action(self, obs, deterministic=False):
        mean, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mean)
        std = log_std.exp()
        normal = Normal(mean, std)
        x_t = normal.rsample()
        return torch.tanh(x_t)


class SAC:
    """Soft Actor-Critic agent for continuous action spaces."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        device: str = "auto",
        config: Optional[SACConfig] = None,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.config = config or SACConfig()
        self.action_dim = action_dim

        # Q networks (two for clipped double Q)
        self.qf1 = SoftQNetwork(obs_dim, action_dim).to(self.device)
        self.qf2 = SoftQNetwork(obs_dim, action_dim).to(self.device)
        self.qf1_target = SoftQNetwork(obs_dim, action_dim).to(self.device)
        self.qf2_target = SoftQNetwork(obs_dim, action_dim).to(self.device)
        self.qf1_target.load_state_dict(self.qf1.state_dict())
        self.qf2_target.load_state_dict(self.qf2.state_dict())

        # Policy network
        self.policy = GaussianPolicy(obs_dim, action_dim).to(self.device)

        # Optimizers
        self.q_optimizer = torch.optim.Adam(
            list(self.qf1.parameters()) + list(self.qf2.parameters()),
            lr=self.config.learning_rate,
        )
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.config.learning_rate
        )

        # Automatic entropy tuning
        self.target_entropy = -self.config.target_entropy_ratio * action_dim
        self.log_alpha = torch.log(torch.tensor([self.config.alpha], device=self.device))
        self.log_alpha.requires_grad = True
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.config.learning_rate)

        self.replay_buffer = ReplayBuffer(self.config.buffer_size)
        self.step_count = 0

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, observation, deterministic: bool = False):
        """Select action."""
        obs_t = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action = self.policy.get_action(obs_t, deterministic=deterministic)
        return action.cpu().numpy().squeeze()

    def update(self) -> Optional[dict]:
        """Perform one gradient update. Returns loss dict or None."""
        if len(self.replay_buffer) < self.config.learning_starts:
            return None

        if self.step_count % self.config.train_freq != 0:
            return None

        metrics = {"loss/qf1": 0, "loss/qf2": 0, "loss/policy": 0, "loss/alpha": 0, "alpha": 0}
        n_updates = 0

        for _ in range(self.config.gradient_steps):
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(
                self.config.batch_size
            )

            states = torch.FloatTensor(states).to(self.device)
            actions = torch.FloatTensor(actions).to(self.device)
            rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
            next_states = torch.FloatTensor(next_states).to(self.device)
            dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

            # Update Q networks
            with torch.no_grad():
                next_actions, next_log_probs, _ = self.policy.sample(next_states)
                qf1_next = self.qf1_target(next_states, next_actions)
                qf2_next = self.qf2_target(next_states, next_actions)
                min_qf_next = torch.min(qf1_next, qf2_next) - self.alpha * next_log_probs
                target_q = rewards + self.config.gamma * min_qf_next * (1 - dones)

            qf1_pred = self.qf1(states, actions)
            qf2_pred = self.qf2(states, actions)
            qf1_loss = F.mse_loss(qf1_pred, target_q)
            qf2_loss = F.mse_loss(qf2_pred, target_q)
            q_loss = qf1_loss + qf2_loss

            self.q_optimizer.zero_grad()
            q_loss.backward()
            self.q_optimizer.step()

            # Update policy (delayed)
            if self.step_count % self.config.policy_freq == 0:
                new_actions, log_probs, _ = self.policy.sample(states)
                qf1_pi = self.qf1(states, new_actions)
                qf2_pi = self.qf2(states, new_actions)
                min_qf_pi = torch.min(qf1_pi, qf2_pi)

                policy_loss = ((self.alpha * log_probs) - min_qf_pi).mean()

                self.policy_optimizer.zero_grad()
                policy_loss.backward()
                self.policy_optimizer.step()

                # Entropy tuning
                alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()

                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()

                metrics["loss/policy"] = policy_loss.item()
                metrics["loss/alpha"] = alpha_loss.item()
                metrics["alpha"] = self.alpha.item()

            metrics["loss/qf1"] += qf1_loss.item()
            metrics["loss/qf2"] += qf2_loss.item()
            n_updates += 1

            # Soft update target networks
            for target_param, param in zip(
                self.qf1_target.parameters(), self.qf1.parameters()
            ):
                target_param.data.copy_(
                    self.config.tau * param.data + (1 - self.config.tau) * target_param.data
                )
            for target_param, param in zip(
                self.qf2_target.parameters(), self.qf2.parameters()
            ):
                target_param.data.copy_(
                    self.config.tau * param.data + (1 - self.config.tau) * target_param.data
                )

        if n_updates > 0:
            for k in ["loss/qf1", "loss/qf2"]:
                metrics[k] /= n_updates

        return metrics

    def save(self, path: str):
        torch.save(
            {
                "qf1": self.qf1.state_dict(),
                "qf2": self.qf2.state_dict(),
                "qf1_target": self.qf1_target.state_dict(),
                "qf2_target": self.qf2_target.state_dict(),
                "policy": self.policy.state_dict(),
                "q_optimizer": self.q_optimizer.state_dict(),
                "policy_optimizer": self.policy_optimizer.state_dict(),
                "log_alpha": self.log_alpha,
                "config": self.config,
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.qf1.load_state_dict(checkpoint["qf1"])
        self.qf2.load_state_dict(checkpoint["qf2"])
        self.qf1_target.load_state_dict(checkpoint["qf1_target"])
        self.qf2_target.load_state_dict(checkpoint["qf2_target"])
        self.policy.load_state_dict(checkpoint["policy"])
        self.q_optimizer.load_state_dict(checkpoint["q_optimizer"])
        self.policy_optimizer.load_state_dict(checkpoint["policy_optimizer"])
        self.log_alpha = checkpoint["log_alpha"]


if __name__ == "__main__":
    import gymnasium as gym
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="HalfCheetah-v4")
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    args = parser.parse_args()

    from utils.train_loop import train_loop, Config

    env_fn = lambda: gym.make(args.env)
    cfg = Config(algorithm="sac", total_timesteps=args.total_timesteps)

    def make_agent(env):
        return SAC(
            obs_dim=env.observation_space.shape[0],
            action_dim=env.action_space.shape[0],
        )

    train_loop(env_fn, make_agent, cfg)
