"""
Advantage Actor-Critic (A2C).
Shared feature extractor with value and policy heads.
N-step returns for training.
"""

from dataclasses import dataclass
from typing import Optional, List, Tuple, Union
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


@dataclass
class A2CConfig:
    learning_rate: float = 3e-4
    n_steps: int = 5  # N-step returns
    gamma: float = 0.99
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    gae_lambda: float = 0.95  # set to 0 for standard A2C, >0 for GAE


def layer_init(m, gain=np.sqrt(2)):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        nn.init.zeros_(m.bias)
    return m


class A2CNetwork(nn.Module):
    """A2C network with shared feature extractor."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        continuous: bool = False,
        hidden_dims: List[int] = (64, 64),
    ):
        super().__init__()
        self.continuous = continuous

        feature_layers = []
        prev_dim = obs_dim
        for h_dim in hidden_dims:
            feature_layers.append(layer_init(nn.Linear(prev_dim, h_dim)))
            feature_layers.append(nn.Tanh())
            prev_dim = h_dim
        self.features = nn.Sequential(*feature_layers)

        if continuous:
            self.mean = layer_init(nn.Linear(prev_dim, action_dim), gain=0.01)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
        else:
            self.policy = layer_init(nn.Linear(prev_dim, action_dim), gain=0.01)

        self.value = layer_init(nn.Linear(prev_dim, 1), gain=1.0)

    def forward(self, x):
        features = self.features(x)
        if self.continuous:
            mean = self.mean(features)
            std = self.log_std.exp()
            dist = Normal(mean, std)
        else:
            logits = self.policy(features)
            dist = Categorical(logits=logits)
        value = self.value(features)
        return dist, value

    def get_value(self, x):
        features = self.features(x)
        return self.value(features)


class A2C:
    """Advantage Actor-Critic agent."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        continuous: bool = False,
        device: str = "auto",
        config: Optional[A2CConfig] = None,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.config = config or A2CConfig()
        self.continuous = continuous

        self.net = A2CNetwork(obs_dim, action_dim, continuous).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.config.learning_rate)

    def act(self, observation, deterministic: bool = False):
        """Select action, return action and info."""
        obs_t = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dist, value = self.net(obs_t)

        if deterministic:
            if self.continuous:
                action = dist.mean
            else:
                action = dist.probs.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        if self.continuous:
            log_prob = log_prob.sum(dim=-1)

        action_np = action.cpu().numpy().squeeze()
        return action_np, {
            "log_prob": log_prob.cpu().numpy().squeeze(),
            "value": value.cpu().numpy().squeeze(),
        }

    def compute_nstep_returns(self, rewards: list, dones: list, values: list, last_value: float):
        """Compute N-step returns and advantages."""
        returns = []
        gae = 0
        advs = []

        for step in reversed(range(len(rewards))):
            if step == len(rewards) - 1:
                next_value = last_value
            else:
                next_value = values[step + 1]

            # N-step return
            ret = rewards[step] + self.config.gamma * (1 - dones[step]) * next_value
            returns.insert(0, ret)

            # Advantage
            if self.config.gae_lambda > 0:
                delta = rewards[step] + self.config.gamma * next_value * (1 - dones[step]) - values[step]
                gae = delta + self.config.gamma * self.config.gae_lambda * (1 - dones[step]) * gae
                advs.insert(0, gae)
            else:
                advs.insert(0, ret - values[step])

        if self.config.gae_lambda > 0:
            return advs, returns
        return advs, returns

    def update(self, experiences: dict) -> dict:
        """Update using collected experiences."""
        obs = torch.FloatTensor(np.array(experiences["observations"])).to(self.device)
        actions = torch.FloatTensor(np.array(experiences["actions"])).to(self.device)
        log_probs_old = torch.FloatTensor(np.array(experiences["log_probs"])).to(self.device)
        advantages = torch.FloatTensor(np.array(experiences["advantages"])).to(self.device)
        returns = torch.FloatTensor(np.array(experiences["returns"])).to(self.device)

        # Normalize advantages
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dist, values = self.net(obs)
        new_log_probs = dist.log_prob(actions)
        if self.continuous:
            new_log_probs = new_log_probs.sum(dim=-1)

        entropy = dist.entropy().mean()

        # Policy loss
        policy_loss = -(new_log_probs * advantages).mean()

        # Value loss
        value_loss = F.mse_loss(values.squeeze(), returns)

        # Entropy bonus
        entropy_loss = -self.config.ent_coef * entropy

        loss = policy_loss + self.config.vf_coef * value_loss + entropy_loss

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.config.max_grad_norm)
        self.optimizer.step()

        return {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
        }

    def save(self, path: str):
        torch.save(
            {
                "model": self.net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": self.config,
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.net.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])


if __name__ == "__main__":
    import gymnasium as gym
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="CartPole-v1")
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    args = parser.parse_args()

    from utils.train_loop import train_loop, Config

    env_fn = lambda: gym.make(args.env)
    cfg = Config(algorithm="a2c", total_timesteps=args.total_timesteps)

    def make_agent(env):
        continuous = isinstance(env.action_space, gym.spaces.Box)
        return A2C(
            obs_dim=env.observation_space.shape[0],
            action_dim=env.action_space.shape[0] if continuous else env.action_space.n,
            continuous=continuous,
        )

    train_loop(env_fn, make_agent, cfg)
