"""Paper equations and explicit policies used by the independent reconstruction."""
import numpy as np

ENVS = ("Acrobot-v1", "CartPole-v1", "MountainCar-v0")
METHODS = ("ICR-RL", "DQN", "PPO", "TRPO")

def finite(x, name):
    x = np.asarray(x)
    if not np.isfinite(x).all():
        raise FloatingPointError(f"Nonfinite values in {name}")
    return x

def reward(env, obs):
    s = finite(obs, "observation")
    if env == ENVS[0]:
        c1, s1, c2, s2 = map(float, s[:4])
        return -c1 - (c1 * c2 - s1 * s2)
    if env == ENVS[1]:
        return 2 - abs(float(s[0])) / 2.4 - abs(float(s[2])) / np.deg2rad(12)
    if env == ENVS[2]:
        return (float(s[0]) + 1.2) / 1.8 + 10 * abs(float(s[1])) - 1
    raise ValueError(env)

def epsilon(env, episode):
    if episode == 1:
        return 1.0
    initial, decay = (0.95, 0.9955) if env == ENVS[0] else (0.7, 0.99)
    return max(0.1, initial * decay ** (episode - 2))

