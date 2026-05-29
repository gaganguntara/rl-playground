"""
Proximal Policy Optimization (PPO) with clipped objective.
Supports both discrete and continuous action spaces.
Uses Generalized Advantage Estimation (GAE).
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union, List
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: float = None
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = None


def layer_init(m, gain=np.sqrt(2)):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        nn.init.zeros_(m.bias)
    return m


class ActorCritic(nn.Module):
    """Actor-Critic network for discrete or continuous action spaces."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        continuous: bool = False,
        hidden_dims: List[int] = (64, 64),
    ):
        super().__init__()
        self.continuous = continuous

        # Shared feature extractor
        feature_layers = []
        prev_dim = obs_dim
        for h_dim in hidden_dims:
            feature_layers.append(layer_init(nn.Linear(prev_dim, h_dim)))
            feature_layers.append(nn.Tanh())
            prev_dim = h_dim
        self.features = nn.Sequential(*feature_layers)

        # Policy head
        if continuous:
            self.mean = layer_init(nn.Linear(prev_dim, action_dim), gain=0.01)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
        else:
            self.action_head = layer_init(nn.Linear(prev_dim, action_dim), gain=0.01)

        # Value head
        self.value_head = layer_init(nn.Linear(prev_dim, 1), gain=1.0)

    def forward(self, x):
        features = self.features(x)
        if self.continuous:
            action_mean = self.mean(features)
            action_std = self.log_std.exp()
            dist = Normal(action_mean, action_std)
        else:
            logits = self.action_head(features)
            dist = Categorical(logits=logits)
        value = self.value_head(features)
        return dist, value

    def get_value(self, x):
        features = self.features(x)
        return self.value_head(features)


class PPO:
    """Proximal Policy Optimization agent."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        continuous: bool = False,
        device: str = "auto",
        config: Optional[PPOConfig] = None,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.config = config or PPOConfig()
        self.continuous = continuous
        self.action_dim = action_dim

        self.net = ActorCritic(obs_dim, action_dim, continuous).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.config.learning_rate)

    def act(self, observation, deterministic: bool = False) -> Tuple[Union[int, np.ndarray], dict]:
        """Select action, return action and info dict with log_prob and value."""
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

    def update(self, experiences: dict) -> dict:
        """Update policy using collected experiences.

        Args:
            experiences: dict with keys 'observations', 'actions', 'log_probs',
                        'values', 'advantages', 'returns'

        Returns:
            dict of training metrics
        """
        obs = torch.FloatTensor(np.array(experiences["observations"])).to(self.device)
        actions = torch.FloatTensor(np.array(experiences["actions"])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(experiences["log_probs"])).to(self.device)
        old_values = torch.FloatTensor(np.array(experiences["values"])).to(self.device)
        advantages = torch.FloatTensor(np.array(experiences["advantages"])).to(self.device)
        returns = torch.FloatTensor(np.array(experiences["returns"])).to(self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        approx_kl = 0
        n_updates = 0

        dataset_size = len(obs)
        indices = np.arange(dataset_size)

        for _ in range(self.config.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, self.config.batch_size):
                end = start + self.config.batch_size
                batch_indices = indices[start:end]

                batch_obs = obs[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_old_values = old_values[batch_indices]

                dist, values = self.net(batch_obs)
                new_log_probs = dist.log_prob(batch_actions)
                if self.continuous:
                    new_log_probs = new_log_probs.sum(dim=-1)

                entropy = dist.entropy().mean()

                # Ratio clipping
                log_ratio = new_log_probs - batch_old_log_probs
                ratio = log_ratio.exp()

                # Approximate KL divergence (early stopping)
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    if self.config.target_kl is not None and approx_kl > self.config.target_kl:
                        return {
                            "loss": total_loss / max(n_updates, 1),
                            "policy_loss": total_policy_loss / max(n_updates, 1),
                            "value_loss": total_value_loss / max(n_updates, 1),
                            "entropy": total_entropy / max(n_updates, 1),
                            "approx_kl": approx_kl,
                            "early_stopped": True,
                        }

                # Policy loss
                pg_loss1 = -batch_advantages * ratio
                pg_loss2 = -batch_advantages * torch.clamp(
                    ratio, 1 - self.config.clip_range, 1 + self.config.clip_range
                )
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                if self.config.clip_range_vf is not None:
                    values_clipped = batch_old_values + torch.clamp(
                        values - batch_old_values,
                        -self.config.clip_range_vf,
                        self.config.clip_range_vf,
                    )
                    v_loss1 = F.mse_loss(values, batch_returns)
                    v_loss2 = F.mse_loss(values_clipped, batch_returns)
                    value_loss = 0.5 * torch.max(v_loss1, v_loss2).mean()
                else:
                    value_loss = 0.5 * F.mse_loss(values.squeeze(), batch_returns)

                # Entropy bonus
                entropy_loss = -self.config.ent_coef * entropy

                loss = policy_loss + self.config.vf_coef * value_loss + entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                n_updates += 1

        return {
            "loss": total_loss / max(n_updates, 1),
            "policy_loss": total_policy_loss / max(n_updates, 1),
            "value_loss": total_value_loss / max(n_updates, 1),
            "entropy": total_entropy / max(n_updates, 1),
            "approx_kl": approx_kl,
            "early_stopped": False,
        }

    def compute_gae(self, rewards: list, dones: list, values: list, last_value: float):
        """Compute Generalized Advantage Estimation."""
        advantages = []
        gae = 0
        for step in reversed(range(len(rewards))):
            if step == len(rewards) - 1:
                next_value = last_value
            else:
                next_value = values[step + 1]
            delta = rewards[step] + self.config.gamma * next_value * (1 - dones[step]) - values[step]
            gae = delta + self.config.gamma * self.config.gae_lambda * (1 - dones[step]) * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values)]
        return advantages, returns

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
    cfg = Config(algorithm="ppo", total_timesteps=args.total_timesteps)

    def make_agent(env):
        continuous = isinstance(env.action_space, gym.spaces.Box)
        return PPO(
            obs_dim=env.observation_space.shape[0],
            action_dim=env.action_space.shape[0] if continuous else env.action_space.n,
            continuous=continuous,
        )

    train_loop(env_fn, make_agent, cfg)
