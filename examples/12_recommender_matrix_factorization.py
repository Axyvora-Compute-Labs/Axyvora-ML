"""Recommender system: biased matrix factorisation with embeddings.

Synthetic ratings come from a hidden low-rank preference model; 15% of the
user-item matrix is observed.  The model learns user/item embeddings + biases
and is evaluated with RMSE on held-out ratings, then makes top-5 recommendations.
Run: python examples/12_recommender_matrix_factorization.py
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora.data import DataLoader, TensorDataset

rng = np.random.default_rng(0)
ax.manual_seed(0)
N_USERS, N_ITEMS, RANK = 400, 300, 6
U = rng.standard_normal((N_USERS, RANK)) / np.sqrt(RANK)
V = rng.standard_normal((N_ITEMS, RANK)) / np.sqrt(RANK)
user_bias = rng.normal(0, 0.3, N_USERS)
item_bias = rng.normal(0, 0.3, N_ITEMS)
mask = rng.random((N_USERS, N_ITEMS)) < 0.15
users, items = np.nonzero(mask)
ratings = 3.5 + user_bias[users] + item_bias[items] + (U[users] * V[items]).sum(1) * 1.5
ratings = np.clip(ratings + rng.normal(0, 0.25, len(ratings)), 1, 5).astype(np.float32)
perm = rng.permutation(len(ratings))
test, train = perm[:4000], perm[4000:]


class MatrixFactorization(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 16) -> None:
        super().__init__()
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items, dim)
        self.user_b = nn.Embedding(n_users, 1)
        self.item_b = nn.Embedding(n_items, 1)
        for e in (self.user, self.item):
            nn.init.normal_(e.weight, 0, 0.05)
        for e in (self.user_b, self.item_b):
            nn.init.zeros_(e.weight)
        self.mu = nn.Parameter(np.array([3.5], dtype=np.float32))

    def forward(self, u, i):
        dot = (self.user(u) * self.item(i)).sum(-1)
        return dot + self.user_b(u)[:, 0] + self.item_b(i)[:, 0] + self.mu


model = MatrixFactorization(N_USERS, N_ITEMS)
opt = ax.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.05)
loader = DataLoader(TensorDataset(users[train], items[train], ratings[train]), batch_size=512, shuffle=True)


def rmse(idx: np.ndarray) -> float:
    with ax.no_grad():
        pred = model(ax.tensor(users[idx]), ax.tensor(items[idx])).numpy()
    return float(np.sqrt(((pred - ratings[idx]) ** 2).mean()))


for epoch in range(30):
    for u, i, r in loader:
        loss = ((model(u, i) - r) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch % 5 == 0 or epoch == 29:
        print(f"epoch {epoch + 1:2d}  train rmse {rmse(train):.3f}  test rmse {rmse(test):.3f}")

baseline = float(np.sqrt(((ratings[train].mean() - ratings[test]) ** 2).mean()))
final = rmse(test)
print(f"test RMSE: model {final:.3f} vs global-mean baseline {baseline:.3f}")

user_id = 7
with ax.no_grad():
    scores = model(ax.tensor(np.full(N_ITEMS, user_id)), ax.arange(N_ITEMS)).numpy()
scores[mask[user_id]] = -np.inf  # only recommend unseen items
print(f"top-5 recommendations for user {user_id}: {np.argsort(-scores)[:5].tolist()}")
assert final < 0.7 * baseline
