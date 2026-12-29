"""Multi-agency federated learning: a shared readmission model without sharing patient records.

The situation: regional health agencies each hold the records of their own patients and may not
pool them. Each wants a model of 30-day readmission risk to plan follow-up calls; the small ones
have too few patients to learn a good model alone. The pipeline:

1. **Data.** Synthetic patients for each agency, with different case mixes (older or younger
   populations, more or fewer chronic conditions) and very different sizes, but the same risk
   relationships. Each agency keeps a held-out test set.
2. **Baselines.** Every agency trains alone on its own records; and, as an upper bound a real
   deployment would not have, one model on all records pooled.
3. **Federated averaging.** Agencies train locally and send only weight updates, with secure
   aggregation: pairwise masks hide each agency's update from the server and cancel in the sum.
4. **Robustness.** One agency sends corrupted updates; trimmed-mean aggregation must keep the model.
5. **Privacy.** Records never leave an agency, and a membership-inference attack (does the model
   reveal whether a patient was in training?) measures what the shared model still leaks. Client-level
   differential privacy (DP-FedAvg) is run and reported with its epsilon: with a dozen agencies it
   costs accuracy, which is a decision for the agencies, not a default.
6. **Ship.** The federated model exported to ``.axm``, parity, a parameter audit, a model card.

Run: ``python -m axyvora.usecases.federated_agencies [--quick]``, or in Python
``axyvora.usecases.run("federated_agencies", quick=True)``. Every number it prints is measured.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora.metrics import roc_auc_score
from axyvora.usecases import Report, main, parity, workdir_for

FEATURES = ["age", "comorbidity_index", "prior_admissions", "log_length_of_stay", "creatinine", "hemoglobin",
            "sodium", "medications", "discharged_to_facility", "follow_up_scheduled"]
DELTA = 1e-5


def agency(n: int, seed: int, older: float, sicker: float) -> tuple:
    """``(x, y)`` for one agency's ``n`` patients; ``older`` and ``sicker`` shift its case mix."""
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(62 + 10 * older, 14, n), 18, 98)
    comorb = rng.poisson(np.clip(1.5 + 1.2 * sicker + 0.02 * (age - 60), 0.2, None))
    prior = rng.poisson(max(0.4 + 0.5 * sicker, 0.05), n)
    los = rng.lognormal(1.3 + 0.1 * sicker, 0.5, n)
    creat = rng.lognormal(0.0 + 0.1 * sicker, 0.3, n)
    hgb = rng.normal(13 - 0.6 * sicker, 1.6, n)
    sodium = rng.normal(139, 3, n)
    meds = rng.poisson(np.maximum(4 + 2 * sicker + 0.05 * (age - 60), 0.05))
    facility = rng.random(n) < 0.15 + 0.004 * np.maximum(age - 60, 0)
    follow = rng.random(n) < 0.5
    z = (age - 62) / 14
    logit = (-2.0 + 0.45 * comorb + 0.55 * prior + 0.6 * np.log(los) + 0.8 * (creat > 1.5) + 0.5 * (hgb < 11)
             + 0.4 * (np.abs(sodium - 139) > 5) + 0.05 * meds + 0.4 * facility - 0.9 * follow + 0.25 * z * comorb
             + rng.normal(0, 0.4, n))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    x = np.stack([age, comorb, prior, np.log(los), creat, hgb, sodium, meds, facility, follow], axis=1)
    return x.astype(np.float32), y


def make_model(mean: np.ndarray, std: np.ndarray):
    """A factory for the shared model: standardisation (fixed, public reference values) then an MLP."""
    def build():
        return nn.Sequential(Scale(mean, std), nn.Linear(len(FEATURES), 32), nn.ReLU(), nn.Linear(32, 2))
    return build


class Scale(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("mean", ax.tensor(mean.astype(np.float32)))
        self.register_buffer("std", ax.tensor(std.astype(np.float32)))

    def forward(self, x):
        return (x - self.mean) / self.std


def _probs(model, x: np.ndarray) -> np.ndarray:
    model.eval()
    with ax.no_grad():
        p = ax.nn.functional.softmax(model(ax.tensor(x)), axis=-1).numpy()[:, 1]
    model.train()
    return p


def _train_alone(build, x: np.ndarray, y: np.ndarray, epochs: int, seed: int):
    """Plain local SGD with the same settings the federated clients use."""
    ax.manual_seed(seed)
    server = ax.federated.FederatedServer(build, seed=seed)  # one client: plain local training
    server.fit([ax.federated.Client(0, (x, y))], rounds=epochs // 2, local_epochs=2, lr=0.05, batch_size=32)
    return server.model


def run(quick: bool = False, workdir: Optional[str] = None) -> Report:
    rep = Report("federated_agencies", "Multi-agency federated learning (readmission risk, no records shared)", quick)
    rep.describe(
        intended_use="Estimating each discharged patient's risk of readmission within 30 days, so agencies can "
                     "prioritise follow-up calls; trained jointly without any agency sharing patient records.",
        users="Care-coordination teams of the participating agencies; their data-protection officers.",
        out_of_scope="Decisions to refuse, ration or delay care; use for patients of agencies that did not take "
                     "part without validating it there first.",
        data="Synthetic patients from axyvora.usecases.federated_agencies.agency: agencies differ in size and "
             "case mix but share the same risk relationships; each keeps a held-out test set.",
        limitations="The data are synthetic. Secure aggregation is simulated in one process, without the key "
                    "agreement between agencies that a deployment needs; it hides individual updates from the "
                    "server but not the final model. Client-level differential privacy with this few agencies "
                    "costs accuracy (see the DP-FedAvg metrics) and is not enabled in the shipped model.",
        ethics="Small agencies have the most to gain from a shared model; a gate checks that the smallest one "
               "benefits, and the membership-inference test measures what the model reveals about patients.")
    work = workdir_for("federated", workdir)
    sizes = [2400, 1600, 1000, 700, 500, 300, 200, 120] if quick else [6000, 4000, 3000, 2000, 1500, 1000, 700, 500,
                                                                        350, 250, 180, 120]
    rounds = 14 if quick else 30
    mixes = np.random.default_rng(rep.seed("case_mix", 0)).uniform(-1, 1, (len(sizes), 2))
    parts = []
    for k, (n, (older, sicker)) in enumerate(zip(sizes, mixes)):
        x, y = agency(int(n * 1.25), seed=rep.seed(f"agency_{k}", 100 + k), older=older, sicker=sicker)
        cut = n
        parts.append(((x[:cut], y[:cut]), (x[cut:], y[cut:])))
    rep.metric("agencies", len(sizes))
    rep.metric("patients", int(sum(len(p[0][1]) + len(p[1][1]) for p in parts)))
    rep.metric("smallest_agency_patients", min(sizes))
    # public reference values for standardisation (in practice: published population statistics)
    build = make_model(np.array([62, 2, 0.6, 1.4, 1.1, 12.5, 139, 5, 0.2, 0.5]),
                       np.array([14, 1.5, 0.8, 0.5, 0.35, 1.8, 3, 2.5, 0.4, 0.5]))

    def aucs(model) -> np.ndarray:
        return np.array([roc_auc_score(te[1], _probs(model, te[0])) for _, te in parts])

    epochs = 2 * rounds
    with rep.timed("alone"):
        alone = np.array([roc_auc_score(te[1], _probs(_train_alone(build, tr[0], tr[1], epochs,
                                                                   rep.seed(f"alone_{k}", 7 + k)), te[0]))
                          for k, (tr, te) in enumerate(parts)])
    with rep.timed("pooled"):
        x_all = np.concatenate([tr[0] for tr, _ in parts])
        y_all = np.concatenate([tr[1] for tr, _ in parts])
        pooled = aucs(_train_alone(build, x_all, y_all, epochs // 2, rep.seed("pooled", 11)))
    clients = [ax.federated.Client(k, tr) for k, (tr, _) in enumerate(parts)]

    def federate(secure: bool, aggregator: str = "fedavg", byzantine: int = -1, rounds: int = rounds, **dp):
        ax.manual_seed(rep.seed("federated", 21))
        cl = [ax.federated.Client(c.client_id, c.data, byzantine=(c.client_id == byzantine)) for c in clients]
        server = ax.federated.FederatedServer(build, aggregator=aggregator, seed=rep.seeds["federated"])
        history = server.fit(cl, rounds=rounds, local_epochs=2, lr=0.05, batch_size=32, secure_aggregation=secure,
                             **dp)
        return server, history

    with rep.timed("federated"):
        fed, history = federate(secure=True)
        plain, _ = federate(secure=False)
    fed_auc = aucs(fed.model)
    rep.metric("alone_mean_auc", alone.mean())
    rep.metric("pooled_mean_auc", pooled.mean())
    rep.metric("federated_mean_auc", fed_auc.mean())
    small = int(np.argmin(sizes))
    rep.metric("smallest_agency_auc_alone", alone[small])
    rep.metric("smallest_agency_auc_federated", fed_auc[small])
    mb = sum(h["bytes_up"] + h["bytes_down"] for h in history) / 1e6
    rep.metric("communication_mb", mb)
    rep.gate("better than training alone (mean AUC +0.02)", fed_auc.mean() >= alone.mean() + 0.02,
             f"federated {fed_auc.mean():.3f} vs alone {alone.mean():.3f} (per agency: "
             + ", ".join(f"{a:.2f}->{f:.2f}" for a, f in zip(alone, fed_auc)) + ")")
    rep.gate("close to pooling every record (within 0.03 AUC)", fed_auc.mean() >= pooled.mean() - 0.03,
             f"federated {fed_auc.mean():.3f} vs pooled {pooled.mean():.3f} (pooling is not allowed: an upper bound)")
    rep.gate("the smallest agency benefits (+0.05 AUC)", fed_auc[small] >= alone[small] + 0.05,
             f"{sizes[small]} patients: {alone[small]:.3f} alone, {fed_auc[small]:.3f} federated")
    diff = max(float(np.abs(fed.global_state[k] - plain.global_state[k]).max()) for k in fed.global_state)
    rep.metric("secure_aggregation_max_weight_change", diff)
    one, same = (federate(secure=s, rounds=1)[0].global_state for s in (True, False))
    step = max(float(np.abs(one[k] - same[k]).max()) for k in one)
    # judged after one round: later ones train on, which magnifies a last-digit difference of any origin
    rep.gate("secure aggregation leaves the average unchanged (the masks cancel)", step < 1e-6,
             f"max |w(secure) - w(plain)| = {step:.1e} after one round, {diff:.1e} after all; the server "
             f"only ever saw masked updates ({mb:.1f} MB exchanged over {rounds} rounds)")

    # -- robustness: one agency sends corrupted updates
    with rep.timed("robustness"), np.errstate(over="ignore", invalid="ignore"):  # plain averaging diverges here
        bad = sizes.index(sorted(sizes)[len(sizes) // 2])  # a mid-sized agency
        broken_avg, _ = federate(secure=False, byzantine=bad)
        robust, _ = federate(secure=False, aggregator="trimmed_mean", byzantine=bad)
        robust_auc, broken_auc = aucs(robust.model).mean(), aucs(broken_avg.model).mean()
    rep.metric("fedavg_mean_auc_one_corrupt_agency", broken_auc)
    rep.metric("trimmed_mean_auc_one_corrupt_agency", robust_auc)
    rep.gate("trimmed-mean aggregation withstands a corrupted agency (within 0.03 AUC)",
             robust_auc >= fed_auc.mean() - 0.03,
             f"{robust_auc:.3f} with trimmed mean vs {broken_auc:.3f} with plain averaging (clean: "
             f"{fed_auc.mean():.3f})")

    # -- privacy: membership inference on the shared model, and what client-level DP would cost
    with rep.timed("privacy"):
        def loss(model, x, y):
            p = np.clip(_probs(model, x), 1e-7, 1 - 1e-7)
            return -(y * np.log(p) + (1 - y) * np.log(1 - p))
        members = np.concatenate([loss(fed.model, tr[0], tr[1]) for tr, _ in parts])
        outsiders = np.concatenate([loss(fed.model, te[0], te[1]) for _, te in parts])
        attack = roc_auc_score(np.r_[np.ones(len(members)), np.zeros(len(outsiders))], -np.r_[members, outsiders])
        dp_noise = 1.0
        with np.errstate(over="ignore", invalid="ignore"):  # this much noise can make the weights diverge
            dp_server, _ = federate(secure=False, dp_clip=1.0, dp_noise=dp_noise)
            dp_auc = float(aucs(dp_server.model).mean())
        eps = float(ax.privacy.rdp_to_epsilon(ax.privacy.compute_rdp(1.0, dp_noise, rounds), DELTA)[0])
    rep.metric("membership_inference_auc", attack)
    rep.gate("the shared model reveals little about who was in training (membership-inference AUC <= 0.60)",
             attack <= 0.60, f"a loss-threshold attack separates training patients from others with AUC {attack:.3f} "
                             "(0.5 is a coin toss)")
    rep.metric("dp_fedavg_epsilon", eps)
    rep.metric("dp_fedavg_mean_auc", dp_auc)
    rep.note(f"client-level DP-FedAvg (noise multiplier {dp_noise}, every agency every round): epsilon {eps:.1f} at "
             f"delta {DELTA:g}, mean AUC {rep.metrics['dp_fedavg_mean_auc']:.3f} vs {fed_auc.mean():.3f} without; "
             "with this few agencies a small epsilon needs more noise than the model can absorb")

    # -- ship
    path = os.path.join(work, "readmission.axm")
    model = fed.model.eval()
    x_te = np.concatenate([te[0] for _, te in parts])
    with rep.timed("export"):
        ax.export(model, (x_te[:1],), path, dynamic_batch=True, input_names=["patient"], output_names=["logits"],
                  metadata={"features": FEATURES, "classes": ["not readmitted", "readmitted within 30 days"],
                            "training": f"federated averaging over {len(sizes)} agencies, secure aggregation"})
    session = ax.load_model(path)
    max_diff = parity(session, model, (x_te[:1024],))
    rep.metric("export_parity_max_abs", max_diff)
    rep.gate("export parity", max_diff < 1e-4, f"max |exported - eager| = {max_diff:.2e}")
    rep.artifact(path, "model (.axm)")
    rep.audit(path)
    return rep


if __name__ == "__main__":
    main(run)
