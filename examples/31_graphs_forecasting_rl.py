"""Graphs, time series and reinforcement learning with the built-in modules.

1. node classification on a planted-partition graph: GCN vs an MLP that ignores the edges;
2. forecasting a seasonal series: DLinear and N-BEATS vs seasonal-naive, rolling-origin backtest (MASE);
3. PPO on cart-pole (Gymnasium-compatible environment) in a few seconds.
Run: python examples/31_graphs_forecasting_rl.py

Expected output (Apple M2, ~6 s):
    GCN 0.99 vs MLP 0.45 node accuracy (30 labelled nodes)
    MASE (lower is better; < 1 beats seasonal naive): DLinear 0.77, N-BEATS 0.48, seasonal naive 0.98
    PPO cart-pole return 425 (random policy about 20)
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora import gnn, rl
from axyvora import timeseries as ts

# 1. GNN ------------------------------------------------------------------------- #
g = gnn.stochastic_block_model([60, 60, 60], 0.15, 0.01, n_features=16, feature_noise=1.5, seed=0)
idx = np.random.default_rng(0).permutation(g.num_nodes)
train, test = ax.tensor(idx[:30]), idx[30:]


class GCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.c2 = gnn.GCNConv(16, 16), gnn.GCNConv(16, 3)

    def forward(self, x, graph):
        return self.c2(nn.functional.relu(self.c1(x, graph)), graph)


def fit(model, use_graph):
    opt = ax.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(150):
        out = model(g.x, g) if use_graph else model(g.x)
        loss = nn.functional.cross_entropy(out[train], ax.tensor(g.y)[train])
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = model(g.x, g) if use_graph else model(g.x)
    return float((out.numpy().argmax(1)[test] == g.y[test]).mean())


ax.manual_seed(1)
a_gcn = fit(GCN(), True)
ax.manual_seed(1)
a_mlp = fit(nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3)), False)
print(f"GCN {a_gcn:.2f} vs MLP {a_mlp:.2f} node accuracy (30 labelled nodes)")
assert a_gcn > a_mlp + 0.2

# 2. forecasting -------------------------------------------------------------------- #
rng = np.random.default_rng(0)
t = np.arange(3000)
series = 10 + 0.003 * t + 2 * np.sin(2 * np.pi * t / 24) + np.sin(2 * np.pi * t / 168) + 0.4 * rng.standard_normal(3000)
L, H = 168, 24
X, Y = ts.make_windows(series[:2400], L, H)
mase = {}
for name, model in (("DLinear", ts.DLinear(L, H)), ("N-BEATS", ts.NBeats(L, H, n_blocks=2, width=128, layers=2))):
    ax.manual_seed(0)
    ax.Trainer(model, ax.optim.Adam(model.parameters(), lr=1e-3), nn.MSELoss(), verbose=0).fit((X, Y), epochs=10,
                                                                                                batch_size=64)
    model.eval()

    def forecast(hist, m=model):
        with ax.no_grad():
            return m(ax.tensor(hist[-L:][None].astype(np.float32))).numpy()[0]

    mase[name] = ts.backtest(forecast, series, L, H, n_windows=25, season=24).metrics["mase"]
snaive = ts.backtest(lambda h: ts.seasonal_naive_forecast(h, H, 24), series, L, H, 25, 24)
mase["seasonal naive"] = snaive.metrics["mase"]
print("MASE (lower is better; < 1 beats seasonal naive): " + ", ".join(f"{k} {v:.2f}" for k, v in mase.items()))
assert mase["N-BEATS"] < mase["seasonal naive"] and mase["DLinear"] < mase["seasonal naive"]

# 3. PPO ----------------------------------------------------------------------------- #
agent = rl.PPO(4, 2, seed=0).learn(lambda i: rl.CartPole(seed=i), total_steps=60_000, n_envs=8)
ret = rl.evaluate(rl.CartPole(), agent.act, episodes=10)
rand = rl.evaluate(rl.CartPole(), lambda o: int(np.random.default_rng().integers(2)), episodes=10)
print(f"PPO cart-pole return {ret:.0f} (random policy {rand:.0f})")
assert ret > 200
