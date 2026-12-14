"""Card-fraud scoring: an imbalanced, cost-sensitive classifier shipped behind an HTTP endpoint.

The situation: a payments team scores every card transaction in real time. About 1.5% are
fraudulent; a missed fraud costs its amount, a false alarm costs a manual review. The pipeline:

1. **Data.** A transaction generator with realistic marginals (log-normal amounts, daily cycle,
   merchant categories with different risk, velocity, device changes, card-not-present, travel)
   and a ground-truth fraud model with the interactions real fraud shows (card-not-present at
   night, a new device with a burst of transactions, a new account spending far above its
   average). Splits are by time: train on the first days, choose thresholds on the next, test on
   the last ones.
2. **Baseline.** Logistic regression on the same features (``ax.ml``).
3. **Model.** An MLP with a merchant-category embedding; feature standardisation lives *inside*
   the model, so the exported file takes raw features (no training/serving skew). Trained with
   ``ax.Trainer`` and early stopping.
4. **Calibration and decision.** Temperature scaling on the validation days, then the alert
   threshold that minimises expected cost (missed amount + review cost) on validation.
5. **Ship.** Export to ``.axm`` with the threshold and feature contract in its metadata; check the
   exported graph against the eager model; register it in the model registry; serve it with
   micro-batching and measure latency from 8 concurrent clients.
6. **Monitor.** A drift detector on the input features must stay quiet on a normal week and fire
   on a week where the merchant mix and amounts shift.

Run: ``python -m axyvora.usecases.fraud_detection [--quick]``, or in Python
``axyvora.usecases.run("fraud_detection", quick=True)``. Every number it prints is measured.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.metrics import average_precision_score, roc_auc_score
from axyvora.usecases import Report, expected_calibration_error, fit_temperature, load_test, main, parity, workdir_for

NUMERIC = ["log_amount", "hour_sin", "hour_cos", "log_distance_km", "card_present", "new_device",
           "txn_last_hour", "log_account_age_days", "log_amount_vs_avg", "foreign"]
N_CATEGORIES = 20
REVIEW_COST = 5.0  # dollars per manual review (a false alarm)

# per-category fraud risk (e.g. electronics, gift cards and travel are riskier)
_CATEGORY_RISK = np.array([0.0, 0.1, 0.0, 0.2, 1.6, 0.3, 0.0, 1.2, 0.1, 0.0,
                           0.4, 2.0, 0.0, 0.2, 0.9, 0.0, 0.3, 0.1, 1.4, 0.0])
_CATEGORY_FREQ = np.array([12, 10, 9, 8, 3, 7, 9, 2, 6, 8, 5, 1, 7, 4, 2, 6, 3, 5, 1, 2], dtype=float)


def generate(n: int, seed: int, shift: bool = False) -> dict:
    """``n`` transactions in time order. ``shift=True`` changes the merchant mix and inflates amounts."""
    rng = np.random.default_rng(seed)
    freq = _CATEGORY_FREQ.copy()
    if shift:
        freq[[4, 7, 11, 18]] *= 4.0  # a promotion pushes electronics / gift cards / travel
    cat = rng.choice(N_CATEGORIES, size=n, p=freq / freq.sum())
    amount = rng.lognormal(3.4 + (0.35 if shift else 0.0), 1.1, n)
    hour = (rng.normal(14, 5, n) % 24).astype(np.int64)
    distance = rng.exponential(12, n) * np.where(rng.random(n) < 0.04, 40, 1)
    card_present = (rng.random(n) < 0.62).astype(np.float64)
    new_device = (rng.random(n) < 0.05).astype(np.float64)
    velocity = rng.poisson(0.35, n).astype(np.float64)
    account_age = rng.exponential(700, n) + 1
    amount_vs_avg = rng.lognormal(0.0, 0.6, n)
    foreign = (rng.random(n) < 0.03).astype(np.float64)

    night = ((hour <= 5) | (hour >= 23)).astype(np.float64)
    logit = (-6.7 + 1.8 * _CATEGORY_RISK[cat]
             + 3.8 * (1 - card_present) * night
             + 5.0 * new_device * (velocity >= 2)
             + 1.2 * np.log1p(distance / 50)
             + 4.5 * (amount_vs_avg > 2.5) * (account_age < 120)
             + 3.5 * foreign * (1 - card_present)
             + 0.35 * np.clip(np.log(amount / 30), -2, 3))
    true_p = 1 / (1 + np.exp(-logit))
    fraud = (rng.random(n) < true_p).astype(np.int64)

    x_num = np.stack([np.log(amount), np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                      np.log1p(distance), card_present, new_device, velocity, np.log1p(account_age),
                      np.log(amount_vs_avg), foreign], axis=1).astype(np.float32)
    return {"x_num": x_num, "x_cat": cat.astype(np.int64), "y": fraud, "amount": amount, "true_p": true_p}


class FraudNet(nn.Module):
    """Standardise raw features in-graph, embed the merchant category, MLP to one fraud logit."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, hidden: int = 64) -> None:
        super().__init__()
        self.register_buffer("mean", ax.tensor(mean.astype(np.float32)))
        self.register_buffer("inv_std", ax.tensor((1.0 / std).astype(np.float32)))
        self.category = nn.Embedding(N_CATEGORIES, 6)
        self.mlp = nn.Sequential(nn.Linear(len(NUMERIC) + 6, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x_num: Any, x_cat: Any) -> Any:
        z = (x_num - self.mean) * self.inv_std
        return self.mlp(ax.concatenate([z, self.category(x_cat)], axis=-1)).squeeze(-1)


class Calibrated(nn.Module):
    """The served model: fraud probability = sigmoid(logit / T)."""

    def __init__(self, net: FraudNet, temperature: float) -> None:
        super().__init__()
        self.net, self.temperature = net, float(temperature)

    def forward(self, x_num: Any, x_cat: Any) -> Any:
        return ax.sigmoid(self.net(x_num, x_cat) / self.temperature)


def _logits(model: FraudNet, d: dict, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    with ax.no_grad():
        for s in range(0, len(d["y"]), batch):
            out.append(model(ax.tensor(d["x_num"][s:s + batch]), ax.tensor(d["x_cat"][s:s + batch])).numpy())
    return np.concatenate(out).astype(np.float64)


def expected_cost(y: np.ndarray, amount: np.ndarray, alert: np.ndarray) -> float:
    """Missed fraud costs its amount; every alert costs a review."""
    return float(np.sum(amount * (y == 1) * (~alert)) + REVIEW_COST * np.sum(alert))


def best_threshold(y: np.ndarray, amount: np.ndarray, p: np.ndarray) -> float:
    candidates = np.unique(np.quantile(p, np.linspace(0.80, 0.9995, 400)))
    costs = [expected_cost(y, amount, p >= t) for t in candidates]
    return float(candidates[int(np.argmin(costs))])


def _one_hot_features(d: dict, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.concatenate([(d["x_num"] - mean) / std, np.eye(N_CATEGORIES)[d["x_cat"]]], axis=1)


def run(quick: bool = False, workdir: Optional[str] = None) -> Report:
    rep = Report("fraud_detection", "Card-fraud scoring (imbalanced, cost-sensitive, served)", quick)
    rep.describe(
        intended_use="Scoring card transactions in real time and ranking them for fraud review; the alert threshold "
                     "minimises the expected cost (missed fraud plus review cost) on validation data.",
        users="Payments risk teams and the analysts who review alerts.",
        out_of_scope="Declining transactions without a person reviewing them; populations or merchant mixes it was "
                     "not trained on; credit, eligibility or any other decision about a person.",
        data="Synthetic transactions from axyvora.usecases.fraud_detection.generate (log-normal amounts, daily "
             "cycle, merchant categories with different risk, about 1.4% fraud), split by time into train, "
             "validation and test days.",
        limitations="The data are synthetic: the numbers show what the pipeline does, not what it would score on "
                    "real transactions. Retrain and validate on your own data, and watch the drift monitor.")
    work = workdir_for("fraud", workdir)
    n = 40_000 if quick else 120_000
    with rep.timed("generate"):
        data = generate(n, seed=rep.seed("transactions", 7))
        normal_week = generate(8_000, seed=rep.seed("normal_week", 8))
        shifted_week = generate(8_000, seed=rep.seed("shifted_week", 9), shift=True)
    i_tr, i_va = int(0.7 * n), int(0.85 * n)
    split = {k: {f: v[a:b] for f, v in data.items()} for k, (a, b) in
             {"train": (0, i_tr), "val": (i_tr, i_va), "test": (i_va, n)}.items()}
    tr, va, te = split["train"], split["val"], split["test"]
    rep.metric("transactions", n)
    rep.metric("fraud_rate_train", tr["y"].mean())

    mean, std = tr["x_num"].mean(0), tr["x_num"].std(0) + 1e-6

    # -- baseline: logistic regression on standardised features + one-hot merchant category
    with rep.timed("baseline_fit"):
        sub = np.random.default_rng(rep.seed("baseline_sample", 0)).choice(len(tr["y"]), min(len(tr["y"]), 30_000),
                                                                           replace=False)
        lr = ax.ml.LogisticRegression(C=1.0, max_iter=200).fit(_one_hot_features({k: v[sub] for k, v in tr.items()},
                                                                                 mean, std), tr["y"][sub])
        p_base = lr.predict_proba(_one_hot_features(te, mean, std))[:, 1]
    rep.metric("baseline_pr_auc", average_precision_score(te["y"], p_base))
    rep.metric("oracle_pr_auc", average_precision_score(te["y"], te["true_p"]))  # true fraud probability: the ceiling

    # -- model
    ax.manual_seed(rep.seed("training", 0))
    net = FraudNet(mean, std)
    trainer = ax.Trainer(net, ax.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4),
                         loss_fn=lambda logit, y: F.binary_cross_entropy_with_logits(logit, y.astype(np.float32)),
                         callbacks=[ax.train.EarlyStopping(monitor="val_loss", patience=4, verbose=False)],
                         verbose=0)
    with rep.timed("train"):
        trainer.fit(ax.data.DataLoader(ax.data.TensorDataset(tr["x_num"], tr["x_cat"], tr["y"]), batch_size=512,
                                       shuffle=True, seed=rep.seed("batches", 0)),
                    val_data=(va["x_num"], va["x_cat"], va["y"]), epochs=20, batch_size=4096)
    rep.metric("epochs_trained", trainer.epoch + 1)

    # -- calibration + decision threshold, on validation days only
    temperature = fit_temperature(_logits(net, va), va["y"])
    p_val = 1 / (1 + np.exp(-_logits(net, va) / temperature))
    threshold = best_threshold(va["y"], va["amount"], p_val)
    p_test = 1 / (1 + np.exp(-_logits(net, te) / temperature))
    alert = p_test >= threshold
    rep.metric("temperature", temperature)
    rep.metric("model_pr_auc", average_precision_score(te["y"], p_test))
    rep.metric("model_roc_auc", roc_auc_score(te["y"], p_test))
    rep.metric("ece_calibrated", expected_calibration_error(te["y"], p_test))
    rep.metric("alert_rate", alert.mean())
    rep.metric("fraud_caught_share", alert[te["y"] == 1].mean())
    no_model = expected_cost(te["y"], te["amount"], np.zeros_like(alert))
    with_model = expected_cost(te["y"], te["amount"], alert)
    rep.metric("cost_without_model", no_model)
    rep.metric("cost_with_model", with_model)
    rep.metric("cost_saved_share", 1 - with_model / no_model)

    # -- ship: export with the decision contract in the metadata, verify, register
    served = Calibrated(net, temperature).eval()
    path = os.path.join(work, "fraud.axm")
    example = (te["x_num"][:1], te["x_cat"][:1])
    with rep.timed("export"):
        ax.export(served, example, path, dynamic_batch=True, input_names=["features", "merchant_category"],
                  output_names=["fraud_probability"],
                  metadata={"threshold": threshold, "features": NUMERIC, "review_cost": REVIEW_COST,
                            "temperature": temperature})
    session = ax.load_model(path)
    max_diff = parity(session, served, (te["x_num"][:512], te["x_cat"][:512]))
    rep.metric("export_parity_max_abs", max_diff)
    rep.metric("model_file_kb", os.path.getsize(path) / 1024)
    rep.artifact(path, "model (.axm)")
    rep.audit(path)
    registry = ax.tracking.ModelRegistry(os.path.join(work, "registry"))
    version = registry.register("fraud", path, metrics={k: rep.metrics[k] for k in ("model_pr_auc",
                                                                                     "cost_saved_share")},
                                stage="production", description="calibrated fraud MLP")
    rep.metric("registry_version", version)

    # -- serve: micro-batching server, 8 concurrent clients sending single transactions
    from axyvora.serving import ModelClient, ModelServer

    xs, cs = te["x_num"], te["x_cat"]
    with ModelServer({"fraud": registry.model_path("fraud", stage="production")}, port=0, access_log=False,
                     max_batch_size=32, batch_timeout_ms=1.0) as server:

        def call(i: int) -> Any:
            j = i % len(xs)
            out = _thread_client(server.url).predict("fraud", {"features": xs[j:j + 1],
                                                               "merchant_category": cs[j:j + 1]})
            return out["fraud_probability"]

        with rep.timed("load_test"):
            stats = load_test(call, clients=8, per_client=40 if quick else 150)
        sample = ModelClient(server.url).predict("fraud", {"features": xs[:64], "merchant_category": cs[:64]})
    served_diff = float(np.max(np.abs(sample["fraud_probability"] - session.run(xs[:64], cs[:64]))))
    rep.metric("serve_req_per_s", stats["req_per_s"])
    rep.metric("serve_p50_ms", stats["p50_ms"])
    rep.metric("serve_p99_ms", stats["p99_ms"])
    rep.metric("serve_errors", stats["errors"])

    # -- monitor: drift on the input features
    ref = {name: tr["x_num"][:20_000, i] for i, name in enumerate(NUMERIC)}
    ref["merchant_category"] = tr["x_cat"][:20_000]
    det = ax.tracking.DriftDetector(ref, categorical=["merchant_category", "card_present", "new_device", "foreign"])

    def cols(d: dict) -> dict:
        out = {name: d["x_num"][:, i] for i, name in enumerate(NUMERIC)}
        out["merchant_category"] = d["x_cat"]
        return out

    quiet, fired = det.detect(cols(normal_week)), det.detect(cols(shifted_week))
    rep.metric("drift_normal_week_features", len(quiet.drifted))
    rep.metric("drift_shifted_week_features", len(fired.drifted))

    # -- gates
    m = rep.metrics
    rep.gate("beats baseline", m["model_pr_auc"] >= m["baseline_pr_auc"] + 0.05,
             f"PR-AUC {m['model_pr_auc']:.3f} vs logistic regression {m['baseline_pr_auc']:.3f} (need +0.05; "
             f"oracle {m['oracle_pr_auc']:.3f})")
    rep.gate("saves money", m["cost_saved_share"] >= 0.15,
             f"{100 * m['cost_saved_share']:.1f}% of fraud + review cost saved on the test days (need 15%)")
    rep.gate("calibrated", m["ece_calibrated"] <= 0.01, f"ECE {m['ece_calibrated']:.4f} (need <= 0.01)")
    rep.gate("export parity", max_diff <= 1e-5, f"max |exported - eager| = {max_diff:.2e}")
    rep.gate("served = exported", served_diff <= 1e-5, f"max |HTTP - session| = {served_diff:.2e}")
    rep.gate("no serving errors", stats["errors"] == 0, f"{stats['errors']} errors in {stats['requests']} requests"
             + (f" (first: {stats['first_error']})" if stats["errors"] else ""))
    rep.gate("drift: quiet week", not quiet.dataset_drift and len(quiet.drifted) == 0,
             f"{len(quiet.drifted)} features flagged on a normal week")
    rep.gate("drift: shifted week", fired.dataset_drift or {"log_amount", "merchant_category"} <= set(fired.drifted),
             f"flagged {fired.drifted}")
    return rep


_LOCAL = __import__("threading").local()


def _thread_client(url: str) -> Any:
    """One client (one keep-alive connection) per load-test thread, as a real service would hold."""
    from axyvora.serving import ModelClient

    c = getattr(_LOCAL, "client", None)
    if c is None or c.base_url != url:
        c = _LOCAL.client = ModelClient(url)
    return c


if __name__ == "__main__":
    main(run)
