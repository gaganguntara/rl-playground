# RL Playground

Deep Reinforcement Learning algorithms implemented in PyTorch with Gymnasium environments.

## Algorithms

| Algorithm | Type | Support |
|-----------|------|---------|
| PPO | On-policy | Discrete & Continuous |
| DQN | Off-policy | Discrete |
| SAC | Off-policy | Continuous |
| A2C | On-policy | Discrete & Continuous |

## Quick Start

```bash
pip install -r requirements.txt
python -m algorithms.ppo --env CartPole-v1 --total-timesteps 100000
python -m algorithms.dqn --env LunarLander-v2 --total-timesteps 200000
python -m algorithms.sac --env HalfCheetah-v4 --total-timesteps 500000
```

## Features

- TensorBoard logging (loss, reward, entropy)
- Checkpoint save/load
- WandB integration
- Atari support with frame stacking
- Multi-environment vectorization

## GPU Support

| Accelerator | Status |
|-------------|--------|
| NVIDIA CUDA | ✅ Full |
| AMD ROCm | ✅ via HIP |
| CPU | ✅ Fallback |

## Project Structure

```
rl-playground/
├── algorithms/     # Algorithm implementations
│   ├── dqn.py      # Deep Q-Network
│   ├── ppo.py      # Proximal Policy Optimization
│   ├── sac.py      # Soft Actor-Critic
│   └── a2c.py      # Advantage Actor-Critic
├── envs/           # Environment utilities
├── utils/          # Training utilities + logging
└── requirements.txt
```

## License

MIT
