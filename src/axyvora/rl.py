"""Reinforcement learning: environments, replay buffer, DQN and PPO.

::

    from axyvora import rl

    env = rl.CartPole(seed=0)                                    # Gymnasium-style API
    agent = rl.PPO(obs_dim=4, n_actions=2)
    agent.learn(lambda i: rl.CartPole(seed=i), total_steps=60_000, n_envs=8)
    rl.evaluate(env, agent.act, episodes=10)                     # mean return

    dqn = rl.DQN(obs_dim=4, n_actions=2)
    dqn.learn(rl.CartPole(seed=0), total_steps=30_000)

* Environments follow the Gymnasium API: ``reset(seed=None) -> (obs, info)`` and
  ``step(action) -> (obs, reward, terminated, truncated, info)``. :class:`CartPole` implements the
  classic control dynamics (Barto, Sutton & Anderson 1983, as in Gymnasium ``CartPole-v1``: 500
  step limit, reward 1 per step); :class:`GridWorld` is a small deterministic maze. Any
  Gymnasium environment with discrete actions and vector observations works with the agents
  (``pip install gymnasium``); wrap others to flatten images or one-hot encode discrete states.
* :class:`DQN` (Mnih et al. 2015) with double-Q targets (van Hasselt et al. 2016), a target
  network, Huber loss and linearly decaying epsilon-greedy exploration.
* :class:`PPO` (Schulman et al. 2017): clipped surrogate objective, generalised advantage
  estimation (GAE-λ), value loss, entropy bonus, minibatch epochs over synchronous
  vectorised rollouts (:class:`SyncVectorEnv`).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ._state import no_grad
from ._tensor import _make
from .nn import functional as F
from .nn.modules.layers import Linear, Tanh
from .nn.modules.module import Module, Sequential

__all__ = ["CartPole", "GridWorld", "SyncVectorEnv", "ReplayBuffer", "DQN", "PPO", "evaluate", "mlp"]


# --------------------------------------------------------------------------- #
# environments
# --------------------------------------------------------------------------- #
class CartPole:
    """Cart-pole balancing (Gymnasium ``CartPole-v1`` dynamics and termination)."""

    gravity, masscart, masspole, length, force_mag, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    theta_threshold = 12 * 2 * math.pi / 360
    x_threshold = 2.4
    n_actions, obs_dim = 2, 4

    def __init__(self, max_steps: int = 500, seed: Optional[int] = None) -> None:
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(4)
        self.steps = 0

    def reset(self, seed: Optional[int] = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.rng.uniform(-0.05, 0.05, 4)
        self.steps = 0
        return self.state.astype(np.float32), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if int(action) == 1 else -self.force_mag
        cos, sin = math.cos(theta), math.sin(theta)
        total = self.masspole + self.masscart
        pml = self.masspole * self.length
        temp = (force + pml * theta_dot ** 2 * sin) / total
        theta_acc = (self.gravity * sin - cos * temp) / (self.length * (4.0 / 3.0 - self.masspole * cos ** 2 / total))
        x_acc = temp - pml * theta_acc * cos / total
        x, x_dot = x + self.tau * x_dot, x_dot + self.tau * x_acc  # explicit Euler, as Gymnasium
        theta, theta_dot = theta + self.tau * theta_dot, theta_dot + self.tau * theta_acc
        self.state = np.array([x, x_dot, theta, theta_dot])
        self.steps += 1
        terminated = bool(abs(x) > self.x_threshold or abs(theta) > self.theta_threshold)
        truncated = self.steps >= self.max_steps
        return self.state.astype(np.float32), 1.0, terminated, truncated and not terminated, {}


class GridWorld:
    """``size x size`` grid, start top-left, goal bottom-right, optional walls; reward -0.01 per step, +1 at goal.

    Observation: one-hot position (``size*size``). Actions: 0 up, 1 right, 2 down, 3 left.
    """

    n_actions = 4

    def __init__(self, size: int = 5, walls: Sequence[tuple[int, int]] = (), max_steps: int = 100,
                 seed: Optional[int] = None) -> None:
        self.size, self.walls, self.max_steps = size, set(walls), max_steps
        self.obs_dim = size * size
        self.pos = (0, 0)
        self.steps = 0

    def _obs(self) -> np.ndarray:
        o = np.zeros(self.obs_dim, np.float32)
        o[self.pos[0] * self.size + self.pos[1]] = 1
        return o

    def reset(self, seed: Optional[int] = None) -> tuple[np.ndarray, dict]:
        self.pos, self.steps = (0, 0), 0
        return self._obs(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][int(action)]
        r, c = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= r < self.size and 0 <= c < self.size and (r, c) not in self.walls:
            self.pos = (r, c)
        self.steps += 1
        done = self.pos == (self.size - 1, self.size - 1)
        return self._obs(), (1.0 if done else -0.01), done, self.steps >= self.max_steps and not done, {}


class SyncVectorEnv:
    """``n`` environments stepped together; finished ones reset automatically (Gymnasium autoreset).

    ``step`` returns the first observation of the next episode for them; ``final_obs`` has the
    observations that the last ``step`` reached.
    """

    def __init__(self, env_fns: Sequence[Callable[[], Any]]) -> None:
        self.envs = [fn() for fn in env_fns]
        self.n = len(self.envs)
        self.episode_returns = np.zeros(self.n)
        self.completed: list[float] = []
        self.final_obs: Optional[np.ndarray] = None

    def reset(self) -> np.ndarray:
        return np.stack([e.reset()[0] for e in self.envs])

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs, final, rew, term, trunc = [], [], [], [], []
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            o, r, te, tr, _ = e.step(int(a))
            self.episode_returns[i] += r
            final.append(o)
            if te or tr:
                self.completed.append(float(self.episode_returns[i]))
                self.episode_returns[i] = 0
                o, _ = e.reset()
            obs.append(o)
            rew.append(r)
            term.append(te)
            trunc.append(tr)
        self.final_obs = np.stack(final)
        return np.stack(obs), np.asarray(rew, np.float32), np.asarray(term), np.asarray(trunc)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _vectors(obs: Any, dim: int, ndim: int = 1) -> np.ndarray:
    """Observations as float32 vectors of the length that the network was made for."""
    o = np.asarray(obs, np.float32)
    if o.ndim != ndim or o.shape[-1] != dim:
        raise ValueError(f"expected an observation of {dim} numbers (obs_dim), got shape {o.shape[ndim - 1:]}; "
                         "flatten images and one-hot encode discrete observations")
    return o


def mlp(sizes: Sequence[int], activation: Callable[[], Module] = Tanh, out_gain: float = 1.0) -> Sequential:
    layers: list[Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(activation())
    if out_gain != 1.0:
        with no_grad():
            layers[-1].weight.data *= out_gain
    return Sequential(*layers)


class ReplayBuffer:
    """Fixed-size ring buffer of ``(obs, action, reward, next_obs, done)`` transitions."""

    def __init__(self, capacity: int, obs_dim: int, seed: Optional[int] = None) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.dones = np.zeros(capacity, np.float32)
        self.size = self.ptr = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs: Any, action: int, reward: float, next_obs: Any, done: bool) -> None:
        i = self.ptr
        self.obs[i], self.actions[i], self.rewards[i], self.next_obs[i], self.dones[i] = obs, action, reward, \
            next_obs, float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        idx = self.rng.integers(0, self.size, batch_size)
        return self.obs[idx], self.actions[idx], self.rewards[idx], self.next_obs[idx], self.dones[idx]

    def __len__(self) -> int:
        return self.size


def evaluate(env: Any, policy: Callable[[np.ndarray], int], episodes: int = 10, seed: int = 1000) -> float:
    """Mean undiscounted return of ``policy`` (greedy) over ``episodes``."""
    total = 0.0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            total += r
            done = term or trunc
    return total / episodes


# --------------------------------------------------------------------------- #
# DQN
# --------------------------------------------------------------------------- #
class DQN:
    def __init__(self, obs_dim: int, n_actions: int, hidden: Sequence[int] = (128, 128), lr: float = 5e-4,
                 gamma: float = 0.99, buffer_size: int = 50_000, batch_size: int = 64, learning_starts: int = 1000,
                 train_freq: int = 1, target_update: int = 500, eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_fraction: float = 0.3, double: bool = True, seed: int = 0) -> None:
        from .nn.modules.layers import ReLU
        from .optim import Adam
        from .random import manual_seed

        manual_seed(seed)
        self.q = mlp([obs_dim, *hidden, n_actions], ReLU)
        self.target = copy.deepcopy(self.q)
        self.opt = Adam(self.q.parameters(), lr=lr)
        self.obs_dim = obs_dim
        self.n_actions, self.gamma, self.batch_size = n_actions, gamma, batch_size
        self.learning_starts, self.train_freq, self.target_update = learning_starts, train_freq, target_update
        self.eps_start, self.eps_end, self.eps_fraction, self.double = eps_start, eps_end, eps_fraction, double
        self.buffer = ReplayBuffer(buffer_size, obs_dim, seed)
        self.rng = np.random.default_rng(seed)
        self.episode_returns: list[float] = []

    def act(self, obs: np.ndarray, eps: float = 0.0) -> int:
        obs = _vectors(obs, self.obs_dim)
        if eps > 0 and self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        with no_grad():
            return int(self.q(_make(obs[None])).numpy()[0].argmax())

    def _update(self) -> float:
        o, a, r, o2, d = self.buffer.sample(self.batch_size)
        with no_grad():
            q_next_t = self.target(_make(o2)).numpy()
            if self.double:
                best = self.q(_make(o2)).numpy().argmax(1)
                q_next = q_next_t[np.arange(len(best)), best]
            else:
                q_next = q_next_t.max(1)
            y = r + self.gamma * (1 - d) * q_next
        q = self.q(_make(o))
        q_a = (q * _make(np.eye(self.n_actions, dtype=np.float32)[a])).sum(axis=1)
        loss = F.huber_loss(q_a, _make(y.astype(np.float32)))
        self.opt.zero_grad()
        loss.backward()
        from .nn.utils import clip_grad_norm_

        clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        return float(loss.item())

    def learn(self, env: Any, total_steps: int) -> "DQN":
        obs, _ = env.reset()
        ret = 0.0
        for t in range(int(total_steps)):
            frac = min(1.0, t / max(1, self.eps_fraction * total_steps))
            eps = self.eps_start + frac * (self.eps_end - self.eps_start)
            a = self.act(obs, eps)
            o2, r, term, trunc, _ = env.step(a)
            self.buffer.add(obs, a, r, o2, term)  # truncation is not a terminal state for bootstrapping
            ret += r
            obs = o2
            if term or trunc:
                self.episode_returns.append(ret)
                ret = 0.0
                obs, _ = env.reset()
            if t >= self.learning_starts and t % self.train_freq == 0:
                self._update()
            if t % self.target_update == 0:
                self.target.load_state_dict(self.q.state_dict())
        return self


# --------------------------------------------------------------------------- #
# PPO
# --------------------------------------------------------------------------- #
class PPO:
    def __init__(self, obs_dim: int, n_actions: int, hidden: Sequence[int] = (64, 64), lr: float = 3e-4,
                 gamma: float = 0.99, gae_lambda: float = 0.95, clip: float = 0.2, epochs: int = 10,
                 minibatch_size: int = 256, n_steps: int = 256, value_coef: float = 0.5, entropy_coef: float = 0.0,
                 max_grad_norm: float = 0.5, seed: int = 0) -> None:
        from .optim import Adam
        from .random import manual_seed

        manual_seed(seed)
        self.actor = mlp([obs_dim, *hidden, n_actions], out_gain=0.01)
        self.critic = mlp([obs_dim, *hidden, 1])
        self.opt = Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr, eps=1e-5)
        self.obs_dim = obs_dim
        self.gamma, self.lam, self.clip, self.epochs = gamma, gae_lambda, clip, epochs
        self.minibatch_size, self.n_steps = minibatch_size, n_steps
        self.value_coef, self.entropy_coef, self.max_grad_norm = value_coef, entropy_coef, max_grad_norm
        self.rng = np.random.default_rng(seed)
        self.history: list[dict] = []

    def act(self, obs: np.ndarray, deterministic: bool = True) -> int:
        with no_grad():
            logits = self.actor(_make(_vectors(obs, self.obs_dim)[None])).numpy()[0]
        if deterministic:
            return int(logits.argmax())
        p = np.exp(logits - logits.max())
        return int(self.rng.choice(len(p), p=p / p.sum()))

    def _policy(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with no_grad():
            logits = self.actor(_make(obs)).numpy()
            values = self.critic(_make(obs)).numpy()[:, 0]
        logp_all = logits - logits.max(1, keepdims=True)
        logp_all = logp_all - np.log(np.exp(logp_all).sum(1, keepdims=True))
        p = np.exp(logp_all)
        u = self.rng.random((len(p), 1))
        actions = np.minimum((np.cumsum(p, 1) < u).sum(1), p.shape[1] - 1)
        return actions, logp_all[np.arange(len(actions)), actions], values

    def learn(self, env_fn: Callable[[int], Any], total_steps: int, n_envs: int = 8) -> "PPO":
        rates = [g["lr"] for g in self.opt.param_groups]
        try:
            return self._learn(env_fn, total_steps, n_envs)
        finally:  # the rate is annealed during a call; the next call starts from the full rate again
            for g, lr in zip(self.opt.param_groups, rates):
                g["lr"] = lr

    def _learn(self, env_fn: Callable[[int], Any], total_steps: int, n_envs: int) -> "PPO":
        venv = SyncVectorEnv([lambda i=i: env_fn(i) for i in range(n_envs)])
        obs = _vectors(venv.reset(), self.obs_dim, 2)
        steps_done = 0
        n_updates = max(1, total_steps // (self.n_steps * n_envs))
        lr0 = self.opt.param_groups[0]["lr"]
        for update in range(n_updates):
            for g in self.opt.param_groups:  # linear learning-rate annealing
                g["lr"] = lr0 * (1 - update / n_updates)
            T, N = self.n_steps, n_envs
            b_obs = np.zeros((T, N, obs.shape[1]), np.float32)
            b_act, b_logp = np.zeros((T, N), np.int64), np.zeros((T, N), np.float32)
            b_rew, b_val, b_done = np.zeros((T, N), np.float32), np.zeros((T, N), np.float32), np.zeros((T, N))
            for t in range(T):
                a, lp, v = self._policy(obs)
                b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, a, lp, v
                obs, r, term, trunc = venv.step(a)
                obs = _vectors(obs, self.obs_dim, 2)
                b_rew[t], b_done[t] = r, term | trunc
                if trunc.any():  # bootstrap truncated episodes with the value of the state they reached
                    with no_grad():
                        reached = _make(_vectors(venv.final_obs, self.obs_dim, 2))
                        b_rew[t] += self.gamma * trunc * self.critic(reached).numpy()[:, 0] * ~term
            steps_done += T * N
            with no_grad():
                last_v = self.critic(_make(obs)).numpy()[:, 0]
            adv = np.zeros((T, N), np.float32)
            gae = np.zeros(N, np.float32)
            for t in reversed(range(T)):
                nxt = last_v if t == T - 1 else b_val[t + 1]
                nonterm = 1.0 - b_done[t]
                delta = b_rew[t] + self.gamma * nxt * nonterm - b_val[t]
                gae = delta + self.gamma * self.lam * nonterm * gae
                adv[t] = gae
            ret = adv + b_val
            fo, fa, flp, fadv, fret = (b_obs.reshape(T * N, -1), b_act.reshape(-1), b_logp.reshape(-1),
                                       adv.reshape(-1), ret.reshape(-1))
            stats = []
            for _ in range(self.epochs):
                order = self.rng.permutation(T * N)
                for s in range(0, T * N, self.minibatch_size):
                    i = order[s:s + self.minibatch_size]
                    a_mb = fadv[i]
                    a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                    logits = self.actor(_make(fo[i]))
                    logp_all = F.log_softmax(logits, axis=-1)
                    onehot = _make(np.eye(logits.shape[1], dtype=np.float32)[fa[i]])
                    logp = (logp_all * onehot).sum(axis=1)
                    ratio = (logp - _make(flp[i])).exp()
                    adv_t = _make(a_mb.astype(np.float32))
                    pg = -(ratio * adv_t).minimum(ratio.clip(1 - self.clip, 1 + self.clip) * adv_t).mean()
                    v = self.critic(_make(fo[i]))[:, 0]
                    vloss = ((v - _make(fret[i])) ** 2).mean()
                    entropy = -(logp_all.exp() * logp_all).sum(axis=1).mean()
                    loss = pg + self.value_coef * vloss - self.entropy_coef * entropy
                    self.opt.zero_grad()
                    loss.backward()
                    from .nn.utils import clip_grad_norm_

                    clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()),
                                    self.max_grad_norm)
                    self.opt.step()
                    stats.append((float(pg.item()), float(vloss.item()), float(entropy.item())))
            recent = venv.completed[-20:]
            self.history.append({"steps": steps_done, "mean_return": float(np.mean(recent)) if recent else float("nan"),
                                 "policy_loss": float(np.mean([s[0] for s in stats])),
                                 "value_loss": float(np.mean([s[1] for s in stats])),
                                 "entropy": float(np.mean([s[2] for s in stats]))})
        return self
