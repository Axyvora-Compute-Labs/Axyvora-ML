"""Recommendation and tabular prediction with sparse embeddings and feature columns.

1. ratings: matrix factorisation on a synthetic 500-user x 300-item low-rank rating matrix,
   trained with lazy sparse Adam (only the embedding rows in each batch are touched);
2. retrieval: a two-tower model trained with in-batch softmax; held-out interactions
   (leave-last-out) are ranked against all items (precision / recall / NDCG / MRR at 10);
3. tabular click prediction: feature columns (numeric, categorical, hashed, bucketized,
   crossed) feed a factorisation machine; evaluated with ROC-AUC.
Run: python examples/28_recommender_and_tabular.py

Expected output (Apple M-series laptop, ~20 s):
    MF test RMSE 0.457 (predicting the mean: 1.998)
    two-tower @10: precision 0.063  recall 0.627  ndcg 0.382  map 0.307  hit_rate 0.627  mrr 0.307
        (random hit rate 0.042)
    tabular CTR: test ROC-AUC 0.721 (logistic regression on raw numeric features: 0.587)
    (the true click model would score 0.744: clicks are noisy by construction)
"""

import numpy as np

import axyvora as ax
from axyvora import metrics
from axyvora import recommender as rs

rng = np.random.default_rng(0)

# 1. matrix factorisation ------------------------------------------------------ #
n_users, n_items, rank = 500, 300, 4
P, Q = rng.standard_normal((n_users, rank)), rng.standard_normal((n_items, rank))
mask = rng.random((n_users, n_items)) < 0.1
users, items = np.nonzero(mask)
ratings = ((P @ Q.T)[mask] + rng.normal(0, 0.3, mask.sum())).astype(np.float32)
train, test = rs.leave_last_out(users, items, timestamps=rng.random(len(users)))
mf = rs.MatrixFactorization(n_users, n_items, dim=8, global_mean=float(ratings[train].mean()))
opt = rs.SparseAdam(mf, lr=0.02)
tr_idx = np.flatnonzero(train)
for _ in range(30):
    for b in np.array_split(rng.permutation(tr_idx), 20):
        loss = ((mf(users[b], items[b]) - ax.tensor(ratings[b])) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
with ax.no_grad():
    pred = mf(users[test], items[test]).numpy()
rmse = float(np.sqrt(((pred - ratings[test]) ** 2).mean()))
base = float(np.sqrt(((ratings[train].mean() - ratings[test]) ** 2).mean()))
print(f"MF test RMSE {rmse:.3f} (predicting the mean: {base:.3f})")

# 2. two-tower retrieval ------------------------------------------------------- #
liked = (P @ Q.T) > 1.5  # implicit feedback: strongly positive affinities
u_pos, i_pos = np.nonzero(liked)
tr, te = rs.leave_last_out(u_pos, i_pos, timestamps=rng.random(len(u_pos)))
tower = rs.TwoTower(n_users, n_items, dim=16, hidden=32, temperature=0.1)
dense, sparse = ax.optim.Adam(rs.dense_parameters(tower), lr=5e-3), rs.SparseAdam(tower, lr=5e-3)
pairs = np.stack([u_pos[tr], i_pos[tr]], 1)
for _ in range(600):
    b = pairs[rng.integers(0, len(pairs), 256)]
    loss = tower.in_batch_loss(b[:, 0], b[:, 1])
    dense.zero_grad()
    sparse.zero_grad()
    loss.backward()
    dense.step()
    sparse.step()
test_users = u_pos[te]
seen = [set(i_pos[tr][u_pos[tr] == u]) for u in test_users]
top = rs.recommend_top_k(tower.score_all(test_users), 10, exclude=seen)
report = rs.ranking_report(top, [{i} for i in i_pos[te]], k=10)
random_hit = float(np.mean([10 / (n_items - len(s)) for s in seen]))
print("two-tower @10: " + "  ".join(f"{k.split('@')[0]} {v:.3f}" for k, v in report.items())
      + f"  (random hit rate {random_hit:.3f})")

# 3. tabular click prediction with feature columns ----------------------------- #
n = 20000
data = {"age": rng.integers(18, 70, n).astype(float), "country": rng.choice(["in", "us", "de", "br", "jp"], n),
        "device": rng.choice(["ios", "android", "web"], n), "hour": rng.integers(0, 24, n).astype(float),
        "item_id": rng.integers(0, 200, n).astype(str)}
logit = (0.8 * ((data["country"] == "in") & (data["device"] == "android")) - 0.6 * (data["device"] == "web")
         + 0.7 * ((data["hour"] >= 18) & (data["hour"] <= 22)) + 0.02 * (data["age"] - 40)
         + rng.normal(0, 0.8, 200)[data["item_id"].astype(int)])
clicks = (rng.random(n) < 1 / (1 + np.exp(-(logit - 0.5)))).astype(np.float32)
space = rs.FeatureSpace([rs.NumericColumn("age"), rs.CategoricalColumn("country"), rs.CategoricalColumn("device"),
                         rs.BucketizedColumn("hour", boundaries=[6, 12, 18, 23]), rs.HashedColumn("item_id", 4096),
                         rs.CrossedColumn(["country", "device"], 64)])
split = 16000
space.fit({k: v[:split] for k, v in data.items()})
feats = space.transform(data)
cat_cols = space.categorical
fm = rs.FactorizationMachine([c.cardinality for c in cat_cols], dim=8)
field_ids = fm.offsets(np.stack([feats[c.name] for c in cat_cols], 1))
w_age = ax.Parameter(np.zeros(1, np.float32))
dense = ax.optim.Adam(rs.dense_parameters(fm) + [w_age], lr=1e-2)
sparse = rs.SparseAdam(fm, lr=1e-2)
for _ in range(5):
    for b in np.array_split(rng.permutation(split), 80):
        logits = fm(field_ids[b]) + ax.tensor(feats["numeric"][b, 0]) * w_age
        loss = ax.nn.functional.binary_cross_entropy_with_logits(logits, ax.tensor(clicks[b]))
        dense.zero_grad()
        sparse.zero_grad()
        loss.backward()
        dense.step()
        sparse.step()
with ax.no_grad():
    scores = (fm(field_ids[split:]) + ax.tensor(feats["numeric"][split:, 0]) * w_age).numpy()
auc = metrics.roc_auc_score(clicks[split:], scores)
raw = np.stack([data["age"], data["hour"]], 1)
lr = ax.ml.LogisticRegression().fit((raw[:split] - raw[:split].mean(0)) / raw[:split].std(0), clicks[:split])
auc_raw = metrics.roc_auc_score(clicks[split:], lr.predict_proba((raw[split:] - raw[:split].mean(0))
                                                                 / raw[:split].std(0))[:, 1])
print(f"tabular CTR: test ROC-AUC {auc:.3f} (logistic regression on raw numeric features: {auc_raw:.3f})")

oracle = metrics.roc_auc_score(clicks[split:], logit[split:])
print(f"(the true click model would score {oracle:.3f}: clicks are noisy by construction)")
assert rmse < 0.6 * base and report["hit_rate@10"] > 5 * random_hit and auc > auc_raw + 0.05
