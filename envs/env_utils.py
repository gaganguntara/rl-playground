"""
Environment utilities and wrappers.
"""

import gymnasium as gym
from gymnasium.wrappers import RecordEpisodeStatistics, NormalizeObservation, FrameStack
import numpy as np


def make_env(
    env_id: str,
    seed: int = 0,
    normalize_obs: bool = False,
    frame_stack: int = 1,
    record_episode: bool = True,
    render_mode: str = None,
):
    """Create a Gymnasium environment with optional wrappers.

    Args:
        env_id: Gymnasium environment ID (e.g., 'CartPole-v1', 'LunarLander-v2')
        seed: Random seed
        normalize_obs: Whether to normalize observations
        frame_stack: Number of frames to stack (for Atari)
        record_episode: Whether to record episode statistics
        render_mode: Render mode (None, 'human', 'rgb_array')

    Returns:
        Wrapped Gymnasium environment
    """
    env = gym.make(env_id, render_mode=render_mode)

    if record_episode:
        env = RecordEpisodeStatistics(env)

    if normalize_obs:
        env = NormalizeObservation(env)

    if frame_stack > 1:
        env = FrameStack(env, frame_stack)

    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


class RecordEpisode:
    """Wrapper that records episode return and length."""
    def __init__(self, env):
        self.env = env
        self.episode_return = 0
        self.episode_length = 0
        self.episode_returns = []
        self.episode_lengths = []
        self._current_return = 0
        self._current_length = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._current_return = 0
        self._current_length = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._current_return += reward
        self._current_length += 1

        if terminated or truncated:
            self.episode_returns.append(self._current_return)
            self.episode_lengths.append(self._current_length)
            info["episode"] = {
                "r": self._current_return,
                "l": self._current_length,
            }
            self._current_return = 0
            self._current_length = 0

        return obs, reward, terminated, truncated, info

    @property
    def mean_return(self):
        return np.mean(self.episode_returns[-100:]) if self.episode_returns else 0

    @property
    def mean_length(self):
        return np.mean(self.episode_lengths[-100:]) if self.episode_lengths else 0

    def __getattr__(self, name):
        return getattr(self.env, name)


class NormalizeObsWrapper(gym.ObservationWrapper):
    """Normalize observations to have zero mean and unit variance."""
    def __init__(self, env, epsilon=1e-8, clip=10.0):
        super().__init__(env)
        self.mean = 0
        self.var = 1
        self.count = 0
        self.epsilon = epsilon
        self.clip = clip

    def observation(self, obs):
        if self.count > 0:
            obs = (obs - self.mean) / (np.sqrt(self.var) + self.epsilon)
            obs = np.clip(obs, -self.clip, self.clip)
        return obs

    def update(self, obs):
        """Update running statistics with new observation."""
        self.count += 1
        if self.count == 1:
            self.mean = obs
            self.var = 0
        else:
            prev_mean = self.mean.copy()
            self.mean += (obs - self.mean) / self.count
            self.var += (obs - prev_mean) * (obs - self.mean)


class ActionRepeat(gym.Wrapper):
    """Repeat actions for a fixed number of frames (for Atari)."""
    def __init__(self, env, repeat: int = 4):
        super().__init__(env)
        self.repeat = repeat

    def step(self, action):
        total_reward = 0
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class NoopReset(gym.Wrapper):
    """Perform no-ops at the start of an episode (for Atari)."""
    def __init__(self, env, noop_max: int = 30):
        super().__init__(env)
        self.noop_max = noop_max
        self.noop_action = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        noops = np.random.randint(1, self.noop_max + 1)
        for _ in range(noops):
            obs, _, terminated, truncated, _ = self.env.step(self.noop_action)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
                break
        return obs, info


class FireReset(gym.Wrapper):
    """Take fire action on reset for Atari games that require it."""
    def __init__(self, env):
        super().__init__(env)
        assert env.unwrapped.get_action_meanings()[1] == "FIRE"

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs, _, terminated, truncated, _ = self.env.step(1)
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
        return obs, info


def make_atari_env(env_id: str, seed: int = 0, frame_stack: int = 4):
    """Create an Atari environment with standard preprocessing."""
    try:
        import ale_py
        gym.register_envs(ale_py)
    except ImportError:
        pass

    env = gym.make(env_id, render_mode=None)

    # Apply Atari wrappers
    env = NoopReset(env, noop_max=30)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireReset(env)
    env = ActionRepeat(env, repeat=4)

    # Frame stacking
    if frame_stack > 1:
        env = FrameStack(env, frame_stack)

    env.reset(seed=seed)
    return env
