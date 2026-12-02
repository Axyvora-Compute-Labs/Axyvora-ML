"""Semi-supervised node classification with a graph convolutional network (GCN).

A stochastic block model graph with 3 communities; node features are only
weakly informative and just 5% of node labels are known.  A 2-layer GCN
(Kipf & Welling, 2017) propagates information along edges and clearly beats
an MLP that ignores the graph.
Run: python examples/13_graph_neural_network.py
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F

rng = np.random.default_rng(0)
ax.manual_seed(0)
N_PER, K, FEAT = 150, 3, 16
n = N_PER * K
labels = np.repeat(np.arange(K), N_PER)
p = np.where(labels[:, None] == labels[None, :], 0.06, 0.004)
upper = np.triu(rng.random((n, n)) < p, 1)
adj = (upper | upper.T).astype(np.float32)
centers = rng.standard_normal((K, FEAT)) * 0.35
features = (centers[labels] + rng.standard_normal((n, FEAT))).astype(np.float32)
train_mask = np.zeros(n, dtype=bool)
for c in range(K):
    train_mask[rng.choice(np.flatnonzero(labels == c), int(0.05 * N_PER), replace=False)] = True

a_hat = adj + np.eye(n, dtype=np.float32)
d_inv_sqrt = 1.0 / np.sqrt(a_hat.sum(1))
A = ax.tensor(a_hat * d_inv_sqrt[:, None] * d_inv_sqrt[None, :])  # D^-1/2 (A + I) D^-1/2


class GCNLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, a, h):
        return a @ self.lin(h)


class GCN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.g1, self.g2 = GCNLayer(FEAT, 32), GCNLayer(32, K)
        self.drop = nn.Dropout(0.5)

    def forward(self, a, h):
        return self.g2(a, self.drop(F.relu(self.g1(a, h))))


def train(model: nn.Module, use_graph: bool) -> float:
    opt = ax.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    x, y = ax.tensor(features), ax.tensor(labels)
    idx = ax.tensor(np.flatnonzero(train_mask))
    for _ in range(200):
        model.train()
        out = model(A, x) if use_graph else model(x)
        loss = F.cross_entropy(out[idx], y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with ax.no_grad():
        pred = (model(A, x) if use_graph else model(x)).argmax(-1).numpy()
    return float((pred[~train_mask] == labels[~train_mask]).mean())


mlp_acc = train(nn.MLP(FEAT, [32], K, dropout=0.5), use_graph=False)
gcn_acc = train(GCN(), use_graph=True)
print(f"{n} nodes, {int(adj.sum() // 2)} edges, {train_mask.sum()} labelled nodes")
print(f"accuracy on unlabelled nodes:  MLP (features only) {mlp_acc:.3f}   GCN (features + graph) {gcn_acc:.3f}")
assert gcn_acc > mlp_acc + 0.15
