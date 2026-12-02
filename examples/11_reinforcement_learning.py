"""Policy-gradient reinforcement learning (REINFORCE with a baseline) on cart-pole.

The environment is the classic cart-pole balancing benchmark (Barto, Sutton &
Anderson, 1983) implemented here in a few lines of NumPy.  Acting uses a
jit-compiled policy under ``no_grad``; learning recomputes log-probabilities
for a batch of episodes in one forward/backward pass.
Run: python examples/11_reinforcement_learning.py
"""

import math

import numpy as np

import axyvora as ax
import axyvora.nn as nn


class CartPole:
    """Cart-pole dynamics with Euler integration; reward 1 per step, max 500 steps."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self) -> np.ndarray:
        self.state = self.rng.uniform(-0.05, 0.05, 4)
        self.t = 0
        return self.state.astype(np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        x, x_dot, th, th_dot = self.state
        force = 10.0 if action == 1 else -10.0
        cos, sin = math.cos(th), math.sin(th)
        temp = (force + 0.05 * th_dot ** 2 * sin) / 1.1
        th_acc = (9.8 * sin - cos * temp) / (0.5 * (4.0 / 3.0 - 0.1 * cos ** 2 / 1.1))
        x_acc = temp - 0.05 * th_acc * cos / 1.1
        self.state = np.array([x + 0.02 * x_dot, x_dot + 0.02 * x_acc, th + 0.02 * th_dot, th_dot + 0.02 * th_acc])
        self.t += 1
        done = abs(self.state[0]) > 2.4 or abs(self.state[2]) > 12 * math.pi / 180 or self.t >= 500
        return self.state.astype(np.float32), 1.0, done


ax.manual_seed(0)
rng = np.random.default_rng(0)
env = CartPole(seed=0)
policy = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
act_probs = ax.jit(lambda obs: ax.softmax(policy(obs), -1))
opt = ax.optim.Adam(policy.parameters(), lr=1e-2)
gamma, episodes_per_update = 0.99, 8
lengths: list[int] = []

for update in range(80):
    obs_buf, act_buf, ret_buf = [], [], []
    for _ in range(episodes_per_update):
        obs, rewards, done = env.reset(), [], False
        while not done:
            with ax.no_grad():
                p = act_probs(ax.tensor(obs[None])).numpy()[0].astype(np.float64)
            action = int(rng.random() < p[1] / p.sum())
            obs_buf.append(obs)
            act_buf.append(action)
            obs, r, done = env.step(action)
            rewards.append(r)
        g, returns = 0.0, []
        for r in reversed(rewards):
            g = r + gamma * g
            returns.append(g)
        ret_buf.extend(reversed(returns))
        lengths.append(len(rewards))
    returns = np.array(ret_buf, dtype=np.float32)
    advantages = (returns - returns.mean()) / (returns.std() + 1e-8)
    logp = ax.log_softmax(policy(ax.tensor(np.stack(obs_buf))), -1)
    chosen = ax.take_along_axis(logp, ax.tensor(np.array(act_buf))[:, None], 1)[:, 0]
    loss = -(chosen * ax.tensor(advantages)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if update % 10 == 0:
        print(f"update {update:3d}  mean episode length (last 40) {np.mean(lengths[-40:]):6.1f}")
    if np.mean(lengths[-40:]) >= 450:
        break

final = float(np.mean(lengths[-40:]))
print(f"solved-ness: mean episode length over the last 40 episodes = {final:.1f} (max 500)")
assert final > 195
