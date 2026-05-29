"""
Training utilities: config, progress tracking, logging, checkpointing.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Callable, Any, Dict
import os
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from algorithms.dqn import DQN, DQNConfig
from algorithms.ppo import PPO, PPOConfig
from algorithms.sac import SAC, SACConfig
from algorithms.a2c import A2C, A2CConfig


@dataclass
class Config:
    """Master configuration for training runs."""
    algorithm: str  # 'dqn', 'ppo', 'sac', 'a2c'
    total_timesteps: int = 100_000
    learning_rate: float = 3e-4
    seed: int = 42
    eval_every: int = 10_000
    eval_episodes: int = 10
    log_every: int = 1_000
    save_every: int = 50_000
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: str = "rl-playground"
    render: bool = False
    normalize_obs: bool = False

    # Algorithm-specific config overrides
    dqn_config: Optional[DQNConfig] = None
    ppo_config: Optional[PPOConfig] = None
    sac_config: Optional[SACConfig] = None
    a2c_config: Optional[A2CConfig] = None

    def __post_init__(self):
        if self.dqn_config is None:
            self.dqn_config = DQNConfig(learning_rate=self.learning_rate)
        if self.ppo_config is None:
            self.ppo_config = PPOConfig(learning_rate=self.learning_rate)
        if self.sac_config is None:
            self.sac_config = SACConfig(learning_rate=self.learning_rate)
        if self.a2c_config is None:
            self.a2c_config = A2CConfig(learning_rate=self.learning_rate)


class TensorBoardLogger:
    """Simple TensorBoard logging wrapper."""

    def __init__(self, log_dir: str, enabled: bool = True):
        self.enabled = enabled
        if enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter
                os.makedirs(log_dir, exist_ok=True)
                self.writer = SummaryWriter(log_dir)
            except ImportError:
                print("TensorBoard not available. Install with: pip install tensorboard")
                self.enabled = False

    def log(self, metrics: dict, step: int):
        if not self.enabled:
            return
        for key, value in metrics.items():
            # Normalize key names: replace '/' with '_' for TB
            tb_key = key.replace("/", "_")
            self.writer.add_scalar(tb_key, value, step)

    def log_histogram(self, name: str, values, step: int):
        if self.enabled and hasattr(self, "writer"):
            self.writer.add_histogram(name, values, step)

    def close(self):
        if self.enabled and hasattr(self, "writer"):
            self.writer.close()


class WandBLogger:
    """Weights & Biases logging wrapper."""

    def __init__(self, enabled: bool = False, project: str = "rl-playground", config: dict = None):
        self.enabled = enabled
        if enabled:
            try:
                import wandb
                wandb.init(project=project, config=config)
                self.run = wandb
            except ImportError:
                print("WandB not available. Install with: pip install wandb")
                self.enabled = False

    def log(self, metrics: dict, step: int):
        if self.enabled:
            self.run.log(metrics, step=step)

    def close(self):
        if self.enabled:
            self.run.finish()


class ProgressTracker:
    """Tracks training progress and displays with tqdm."""

    def __init__(self, total_timesteps: int, desc: str = "Training"):
        self.pbar = tqdm(total=total_timesteps, desc=desc, dynamic_ncols=True)
        self.start_time = time.time()
        self.last_time = time.time()
        self.total_timesteps = total_timesteps

    def update(self, n: int = 1, metrics: dict = None):
        self.pbar.update(n)
        if metrics:
            postfix = {}
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    short_k = k.split("/")[-1][:10]
                    postfix[short_k] = f"{v:.3f}" if isinstance(v, float) else str(v)
            self.pbar.set_postfix(**postfix)

    def close(self):
        self.pbar.close()

    @property
    def elapsed(self):
        return time.time() - self.start_time


def evaluate_policy(agent, env_fn, n_episodes: int = 10, render: bool = False):
    """Evaluate agent over multiple episodes."""
    env = env_fn()
    if render:
        env = gym.make(env.spec.id, render_mode="human")

    episode_returns = []
    episode_lengths = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_return = 0
        ep_length = 0

        while not done:
            action = agent.act(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            ep_length += 1
            done = terminated or truncated

        episode_returns.append(ep_return)
        episode_lengths.append(ep_length)

    env.close()
    return {
        "eval/mean_return": np.mean(episode_returns),
        "eval/std_return": np.std(episode_returns),
        "eval/mean_length": np.mean(episode_lengths),
        "eval/episode_returns": episode_returns,
    }


def train_loop(env_fn, agent_fn, config: Config):
    """Generic training loop compatible with all algorithms.

    Args:
        env_fn: Callable that returns a Gymnasium environment
        agent_fn: Callable that takes an environment and returns an agent
        config: Training configuration

    Returns:
        Trained agent
    """
    # Create directories
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    # Setup logging
    tb_logger = TensorBoardLogger(config.log_dir, enabled=config.use_tensorboard)
    wandb_logger = WandBLogger(
        enabled=config.use_wandb,
        project=config.wandb_project,
        config=asdict(config),
    )

    # Create environment and agent
    env = env_fn()
    agent = agent_fn(env)

    # Setup progress tracking
    progress = ProgressTracker(config.total_timesteps, desc=f"{config.algorithm.upper()}")

    obs, _ = env.reset(seed=config.seed)
    episode_reward = 0
    episode_length = 0
    episode_num = 0
    best_mean_return = -np.inf

    # On-policy rollout storage
    if config.algorithm in ("ppo", "a2c"):
        rollout = {k: [] for k in ["observations", "actions", "rewards", "dones", "log_probs", "values"]}

    global_step = 0

    while global_step < config.total_timesteps:
        # Act
        if config.algorithm in ("dqn", "sac"):
            agent.step_count = global_step
            action = agent.act(obs)
        elif config.algorithm in ("ppo", "a2c"):
            agent.step_count = global_step
            action, info = agent.act(obs)

        # Step environment
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Store in replay buffer (off-policy)
        if config.algorithm in ("dqn", "sac"):
            agent.replay_buffer.push(obs, action, reward, next_obs, done)

        # Store rollout (on-policy)
        if config.algorithm in ("ppo", "a2c"):
            rollout["observations"].append(obs)
            rollout["actions"].append(action)
            rollout["rewards"].append(reward)
            rollout["dones"].append(done)
            rollout["log_probs"].append(info["log_prob"])
            rollout["values"].append(info["value"])

        episode_reward += reward
        episode_length += 1
        global_step += 1

        # Update agent
        if config.algorithm == "dqn":
            metrics = agent.update()
            agent.step_count = global_step
        elif config.algorithm == "sac":
            metrics = agent.update()
            agent.step_count = global_step
        elif config.algorithm == "ppo":
            metrics = None
            if done or len(rollout["observations"]) >= agent.config.n_steps:
                # Bootstrap value
                with torch.no_grad():
                    obs_t = torch.FloatTensor(next_obs).unsqueeze(0).to(agent.device)
                    last_value = agent.net.get_value(obs_t).cpu().numpy().squeeze()

                advantages, returns = agent.compute_gae(
                    rollout["rewards"],
                    rollout["dones"],
                    rollout["values"],
                    last_value,
                )
                rollout["advantages"] = advantages
                rollout["returns"] = returns
                metrics = agent.update(rollout)
                rollout = {k: [] for k in ["observations", "actions", "rewards", "dones", "log_probs", "values"]}
        elif config.algorithm == "a2c":
            metrics = None
            if done or len(rollout["observations"]) >= agent.config.n_steps:
                with torch.no_grad():
                    obs_t = torch.FloatTensor(next_obs).unsqueeze(0).to(agent.device)
                    last_value = agent.net.get_value(obs_t).cpu().numpy().squeeze()

                advantages, returns = agent.compute_nstep_returns(
                    rollout["rewards"],
                    rollout["dones"],
                    rollout["values"],
                    last_value,
                )
                rollout["advantages"] = advantages
                rollout["returns"] = returns
                metrics = agent.update(rollout)
                rollout = {k: [] for k in ["observations", "actions", "rewards", "dones", "log_probs", "values"]}

        obs = next_obs

        # Episode end
        if done:
            obs, _ = env.reset()
            episode_num += 1

            # Log episode metrics
            ep_metrics = {
                "train/episode_return": episode_reward,
                "train/episode_length": episode_length,
                "train/episode": episode_num,
            }
            tb_logger.log(ep_metrics, global_step)
            wandb_logger.log(ep_metrics, global_step)

            episode_reward = 0
            episode_length = 0

        # Log training metrics
        if metrics and global_step % config.log_every == 0:
            tb_logger.log(metrics, global_step)
            wandb_logger.log(metrics, global_step)

        # Update progress
        if global_step % max(1, config.total_timesteps // 100) == 0:
            progress.update(
                n=max(1, config.total_timesteps // 100),
                metrics={"return": episode_reward if not done else 0, **({} if not metrics else {k: v for k, v in metrics.items() if isinstance(v, (int, float))})},
            )

        # Evaluation
        if global_step % config.eval_every == 0:
            eval_results = evaluate_policy(agent, env_fn, n_episodes=config.eval_episodes)
            tb_logger.log({k: v for k, v in eval_results.items() if isinstance(v, (int, float))}, global_step)
            wandb_logger.log(eval_results, global_step)

            mean_return = eval_results["eval/mean_return"]
            if mean_return > best_mean_return:
                best_mean_return = mean_return
                agent.save(os.path.join(config.checkpoint_dir, "best_model.pt"))
                print(f"\nNew best model! Mean return: {mean_return:.2f}")

        # Checkpoint
        if global_step % config.save_every == 0:
            agent.save(os.path.join(config.checkpoint_dir, f"model_step_{global_step}.pt"))

    # Cleanup
    progress.close()
    tb_logger.close()
    wandb_logger.close()
    env.close()

    # Save final model
    agent.save(os.path.join(config.checkpoint_dir, "final_model.pt"))
    print(f"\nTraining completed in {progress.elapsed:.2f}s")

    return agent
