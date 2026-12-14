"""Network intrusion detection: known attacks, a held-out "zero-day", and explained alerts.

The situation: a security operations centre scores every network flow. Analysts can triage a small
number of alerts, so false alarms on normal traffic must stay near 1%; known attacks must be caught
almost always; and a new kind of attack, never seen in training, should still raise alerts. The
pipeline:

1. **Data.** Synthetic flows: normal traffic from six services (web, DNS, mail, file transfer,
   streaming, VoIP and peer-to-peer on high ports), a tenth of it at any hour, and five attack
   families (port scans, brute force, exfiltration, denial of service, and C2 *beaconing*).
   Beaconing is kept out of training and validation entirely: it is the zero-day.
2. **Baseline.** Signature rules a SOC would write: many failed logins, many ports, a large
   one-way upload, a packet flood.
3. **Models.** A classifier for benign versus the four known families, and an autoencoder trained
   on normal traffic only, whose reconstruction error scores how unusual a flow is. Standardisation
   lives inside both models, so the exported files take raw flow features.
4. **Alerts.** A flow alerts when the classifier calls it an attack or the autoencoder calls it
   unusual; both thresholds are set on validation traffic for about 1% false alarms in total.
5. **Explain.** Each alert says which stage fired, and for the autoencoder which features were least
   like normal traffic.
6. **Ship.** Both models exported to ``.axm``, parity, parameter audits, throughput, model card.

Run: ``python -m axyvora.usecases.network_intrusion [--quick]``, or in Python
``axyvora.usecases.run("network_intrusion", quick=True)``. Every number it prints is measured.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.usecases import Report, batch_latency, main, parity, workdir_for

FEATURES = ["log_bytes_out", "log_bytes_in", "log_packets", "log_duration_s", "port_well_known",
            "port_registered", "port_ephemeral", "proto_tcp", "proto_udp", "proto_icmp", "syn_ratio",
            "log_unique_dst_ports", "log_failed_auth", "iat_cv", "payload_entropy", "hour_sin", "hour_cos"]
KNOWN = ["benign", "port_scan", "brute_force", "exfiltration", "dos"]
ZERO_DAY = "beaconing"


def _flows(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` flows of one kind as raw features (see :data:`FEATURES`)."""
    x = np.zeros((n, len(FEATURES)), dtype=np.float64)
    col = {f: i for i, f in enumerate(FEATURES)}

    def put(name, values):
        x[:, col[name]] = values

    day = rng.normal(14, 4, n) % 24
    anytime = rng.uniform(0, 24, n)
    night = rng.normal(3, 1.5, n) % 24
    port = np.zeros((n, 3))
    proto = np.zeros((n, 3))
    if kind == "benign":  # web, DNS, mail, file transfer, streaming, VoIP / peer-to-peer
        svc = rng.choice(6, n, p=[0.40, 0.22, 0.10, 0.10, 0.10, 0.08])
        out = np.choose(svc, [rng.normal(7.0, 0.8, n), rng.normal(4.2, 0.3, n), rng.normal(8.5, 1.0, n),
                              rng.normal(12.0, 1.5, n), rng.normal(7.5, 0.7, n), rng.normal(9.5, 1.0, n)])
        inn = np.choose(svc, [rng.normal(10.5, 1.2, n), rng.normal(4.8, 0.3, n), rng.normal(6.5, 0.8, n),
                              rng.normal(9.0, 1.5, n), rng.normal(15.0, 1.0, n), rng.normal(9.5, 1.0, n)])
        pk = np.choose(svc, [rng.normal(3.3, 0.6, n), rng.normal(0.7, 0.2, n), rng.normal(2.8, 0.5, n),
                             rng.normal(6.5, 1.0, n), rng.normal(8.0, 0.8, n), rng.normal(6.0, 0.8, n)])
        dur = np.choose(svc, [rng.normal(0.8, 0.6, n), rng.normal(-3.0, 0.5, n), rng.normal(0.5, 0.5, n),
                              rng.normal(3.5, 1.0, n), rng.normal(5.5, 0.8, n), rng.normal(4.0, 1.0, n)])
        port[np.arange(n), np.select([svc <= 2, svc <= 4], [0, 1], 2)] = 1
        udp = (svc == 1) | (svc == 5) | ((svc == 4) & (rng.random(n) < 0.5))
        proto[np.arange(n), udp.astype(int)] = 1
        put("syn_ratio", rng.uniform(0.02, 0.15, n))
        put("log_unique_dst_ports", np.log1p(rng.integers(1, 4, n)))
        put("log_failed_auth", np.log1p(rng.poisson(0.05, n)))
        put("iat_cv", np.where(svc == 5, rng.lognormal(-1.0, 0.3, n), rng.lognormal(0.0, 0.45, n)))
        put("payload_entropy", np.choose(svc, [rng.normal(7.6, 0.2, n), rng.normal(4.5, 0.4, n),
                                               rng.normal(6.0, 0.5, n), rng.normal(7.0, 0.6, n),
                                               rng.normal(7.8, 0.1, n), rng.normal(7.4, 0.3, n)]))
        hour = np.where(rng.random(n) < 0.1, anytime, day)  # backups and updates run at night too
    elif kind == "port_scan":  # fast sweeps and slow ones
        out, inn = rng.normal(4.0, 0.5, n), rng.normal(3.0, 0.7, n)
        pk, dur = rng.normal(0.8, 0.4, n), rng.normal(-3.5, 1.0, n)
        port[np.arange(n), rng.choice([1, 2], n)] = 1
        proto[:, 0] = 1
        put("syn_ratio", rng.uniform(0.6, 1.0, n))
        put("log_unique_dst_ports", np.log1p(rng.integers(20, 1500, n)))
        put("log_failed_auth", 0.0)
        put("iat_cv", rng.lognormal(-0.7, 0.5, n))
        put("payload_entropy", rng.normal(1.5, 0.8, n))
        hour = anytime
    elif kind == "brute_force":  # including slow, stealthy attempts below the rule's 10 failures
        out, inn = rng.normal(7.5, 0.6, n), rng.normal(7.8, 0.6, n)
        pk, dur = rng.normal(3.0, 0.5, n), rng.normal(1.5, 0.8, n)
        port[:, 0] = 1
        proto[:, 0] = 1
        put("syn_ratio", rng.uniform(0.05, 0.3, n))
        put("log_unique_dst_ports", np.log1p(rng.integers(1, 3, n)))
        put("log_failed_auth", np.log1p(rng.integers(5, 300, n)))
        put("iat_cv", rng.lognormal(-0.9, 0.4, n))
        put("payload_entropy", rng.normal(6.8, 0.4, n))
        hour = anytime
    elif kind == "exfiltration":  # big one-way uploads, mostly at night
        out, inn = rng.normal(15.0, 1.5, n), rng.normal(7.5, 1.0, n)
        pk, dur = rng.normal(8.0, 1.0, n), rng.normal(4.0, 1.0, n)
        port[np.arange(n), rng.choice([0, 1, 2], n)] = 1
        proto[:, 0] = 1
        put("syn_ratio", rng.uniform(0.01, 0.08, n))
        put("log_unique_dst_ports", np.log1p(rng.integers(1, 3, n)))
        put("log_failed_auth", 0.0)
        put("iat_cv", rng.lognormal(-0.3, 0.4, n))
        put("payload_entropy", rng.normal(7.9, 0.08, n))
        hour = np.where(rng.random(n) < 0.7, night, day)
    elif kind == "dos":
        out, inn = rng.normal(12.5, 1.5, n), rng.normal(3.5, 1.2, n)
        pk, dur = rng.normal(10.5, 1.2, n), rng.normal(2.5, 1.0, n)
        port[:, 0] = 1
        proto[np.arange(n), rng.choice([0, 1], n)] = 1
        put("syn_ratio", rng.uniform(0.5, 1.0, n))
        put("log_unique_dst_ports", np.log1p(rng.integers(1, 2, n)))
        put("log_failed_auth", 0.0)
        put("iat_cv", rng.lognormal(-1.6, 0.4, n))
        put("payload_entropy", rng.normal(1.2, 0.8, n))
        hour = anytime
    elif kind == ZERO_DAY:  # looks like small HTTPS requests; its timing (with jitter) and hours stand out
        out, inn = rng.normal(7.0, 0.4, n), rng.normal(9.6, 0.6, n)
        pk, dur = rng.normal(2.6, 0.3, n), rng.normal(0.1, 0.4, n)
        port[np.arange(n), rng.choice([1, 2], n)] = 1
        proto[:, 0] = 1
        put("syn_ratio", rng.uniform(0.02, 0.15, n))
        put("log_unique_dst_ports", np.log1p(rng.integers(1, 3, n)))
        put("log_failed_auth", 0.0)
        put("iat_cv", rng.uniform(0.01, 0.25, n))  # C2 tools add up to ~25% jitter to their check-ins
        put("payload_entropy", rng.normal(7.6, 0.2, n))
        hour = anytime
    else:
        raise ValueError(kind)
    put("log_bytes_out", out)
    put("log_bytes_in", inn)
    put("log_packets", pk)
    put("log_duration_s", dur)
    x[:, col["port_well_known"]:col["port_well_known"] + 3] = port
    x[:, col["proto_tcp"]:col["proto_tcp"] + 3] = proto
    put("hour_sin", np.sin(2 * np.pi * hour / 24))
    put("hour_cos", np.cos(2 * np.pi * hour / 24))
    return x


def generate(n_benign: int, n_per_attack: int, seed: int, kinds: tuple = tuple(KNOWN[1:])) -> tuple:
    """``(x, label)`` with ``label`` the index of the flow's kind in ``("benign",) + kinds``, shuffled."""
    rng = np.random.default_rng(seed)
    parts = [_flows("benign", n_benign, rng)] + [_flows(k, n_per_attack, rng) for k in kinds]
    x = np.concatenate(parts).astype(np.float32)
    y = np.concatenate([np.full(len(p), i) for i, p in enumerate(parts)])
    order = rng.permutation(len(y))
    return x[order], y[order]


def rules(x: np.ndarray) -> np.ndarray:
    """Signature rules: many failed logins, a port sweep, a large one-way upload, or a packet flood."""
    c = {f: i for i, f in enumerate(FEATURES)}
    return ((x[:, c["log_failed_auth"]] >= np.log1p(10)) | (x[:, c["log_unique_dst_ports"]] >= np.log1p(50))
            | ((x[:, c["log_bytes_out"]] - x[:, c["log_bytes_in"]] >= np.log(20)) & (x[:, c["log_bytes_out"]] >= 14))
            | (x[:, c["log_packets"]] >= np.log(5e4)))


class Standardised(nn.Module):
    """``(x - mean) / std`` inside the model, so the exported file takes raw flow features."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, body: nn.Module) -> None:
        super().__init__()
        self.register_buffer("mean", ax.tensor(mean.astype(np.float32)))
        self.register_buffer("std", ax.tensor(std.astype(np.float32)))
        self.body = body

    def forward(self, x):
        return self.body((x - self.mean) / self.std)


class AnomalyScore(nn.Module):
    """Per-feature squared reconstruction error of the autoencoder (standardised units)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", ax.tensor(mean.astype(np.float32)))
        self.register_buffer("std", ax.tensor(std.astype(np.float32)))
        self.ae = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 6), nn.ReLU(), nn.Linear(6, 32),
                                nn.ReLU(), nn.Linear(32, dim))

    def forward(self, x):
        z = (x - self.mean) / self.std
        return (self.ae(z) - z) ** 2


def _fit(model: nn.Module, loss_fn, x: np.ndarray, y, epochs: int, seed: int, lr: float = 2e-3) -> None:
    """Adam on shuffled batches of 256; ``seed`` fixes the batch order (seed the model's initial weights
    with ``ax.manual_seed`` before building it)."""
    opt = ax.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for s in range(0, len(order), 256):
            i = order[s:s + 256]
            loss = loss_fn(model, ax.tensor(x[i]), None if y is None else ax.tensor(y[i]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()


def run(quick: bool = False, workdir: Optional[str] = None) -> Report:
    rep = Report("network_intrusion", "Network intrusion detection (known attacks, a zero-day, explained alerts)",
                 quick)
    rep.describe(
        intended_use="Scoring network flows in a security operations centre and raising alerts for analysts: "
                     "known attack families by a classifier, unusual traffic by an autoencoder.",
        users="Security analysts and the SOC engineers who tune alert thresholds.",
        out_of_scope="Blocking traffic or isolating hosts automatically without an analyst; networks whose "
                     "normal traffic differs from what it was trained on (retrain the autoencoder first).",
        data="Synthetic flows from axyvora.usecases.network_intrusion.generate: six normal services and five "
             "attack families; one family (beaconing) is never used in training or validation.",
        limitations="The data are synthetic. Zero-day detection depends on how unlike normal traffic a new attack "
                    "is; a slow, carefully mimicking attacker can stay under both thresholds.")
    work = workdir_for("intrusion", workdir)
    nb, na, nz = (20_000, 1_000, 600) if quick else (100_000, 4_000, 3_000)
    with rep.timed("generate"):
        x_tr, y_tr = generate(nb, na, seed=rep.seed("train", 1))
        x_va, y_va = generate(nb // 2, na // 2, seed=rep.seed("validation", 2))
        x_te, y_te = generate(nb // 2, na // 2, seed=rep.seed("test", 3), kinds=tuple(KNOWN[1:]) + (ZERO_DAY,))
    zero = len(KNOWN)  # label of the zero-day family in the test set
    rep.metric("train_flows", len(y_tr))
    rep.metric("test_flows", len(y_te))
    rep.metric("zero_day_test_flows", int((y_te == zero).sum()))
    # floor of 0.1: a feature that never varies in normal traffic must not turn a small change into a huge one
    mean, std = x_tr[y_tr == 0].mean(axis=0), np.maximum(x_tr[y_tr == 0].std(axis=0), 0.1)

    with rep.timed("train"):  # each seed fixes a model's initial weights and its batch order
        ax.manual_seed(rep.seed("clf", 4))
        clf = Standardised(mean, std, nn.Sequential(nn.Linear(len(FEATURES), 64), nn.ReLU(), nn.Linear(64, 64),
                                                     nn.ReLU(), nn.Linear(64, len(KNOWN))))
        _fit(clf, lambda m, xb, yb: F.cross_entropy(m(xb), yb), x_tr, y_tr, 6 if quick else 10, rep.seeds["clf"])
        ax.manual_seed(rep.seed("ae", 5))
        ae = AnomalyScore(mean, std, len(FEATURES))
        normal = x_tr[y_tr == 0]
        _fit(ae, lambda m, xb, _: m(xb).mean(), normal, None, 15 if quick else 25, rep.seeds["ae"])

    def scores(x: np.ndarray) -> tuple:
        with ax.no_grad():
            p_attack = 1 - F.softmax(clf(ax.tensor(x)), axis=-1).numpy()[:, 0]
            err = ae(ax.tensor(x)).numpy()
        return p_attack, err.mean(axis=1), err

    with rep.timed("thresholds"):  # validation: ~1% false alarms in total, half the budget per stage
        pa_va, an_va, _ = scores(x_va)
        benign_va = y_va == 0
        t_an = float(np.quantile(an_va[benign_va], 0.995))
        t_c = float(np.quantile(pa_va[benign_va], 0.995))
    pa, an, err = scores(x_te)
    by_clf, by_ae = pa >= t_c, an >= t_an
    alert = by_clf | by_ae
    benign, known, zd = y_te == 0, (y_te > 0) & (y_te < zero), y_te == zero
    fpr, known_rec, zd_rec = float(alert[benign].mean()), float(alert[known].mean()), float(alert[zd].mean())
    rep.metric("false_alarm_rate", fpr)
    rep.metric("known_attack_recall", known_rec)
    rep.metric("zero_day_recall", zd_rec)
    rep.metric("zero_day_recall_classifier_only", by_clf[zd].mean())
    for k in range(1, zero):
        rep.metric(f"recall_{KNOWN[k]}", alert[y_te == k].mean())
    base = rules(x_te)
    base_fpr, base_rec = float(base[benign].mean()), float(base[~benign].mean())
    rep.metric("rules_false_alarm_rate", base_fpr)
    rep.metric("rules_attack_recall", base_rec)
    rep.gate("false alarms stay near 1% (<= 1.5% of normal flows)", fpr <= 0.015,
             f"{100 * fpr:.2f}% of {int(benign.sum()):,} normal flows")
    rep.gate("known attacks are caught (>= 97%)", known_rec >= 0.97,
             f"{100 * known_rec:.1f}% of {int(known.sum()):,}: " + ", ".join(
                 f"{KNOWN[k]} {100 * alert[y_te == k].mean():.1f}%" for k in range(1, zero)))
    rep.gate("the zero-day is caught (>= 80%)", zd_rec >= 0.80,
             f"{100 * zd_rec:.1f}% of {int(zd.sum()):,} beaconing flows, a family never seen in training")
    rep.gate("the anomaly stage catches what the classifier cannot (>= 30 points more on the zero-day)",
             zd_rec >= by_clf[zd].mean() + 0.30,
             f"{100 * zd_rec:.1f}% with both stages vs {100 * by_clf[zd].mean():.1f}% for the classifier alone")
    all_rec = float(alert[~benign].mean())
    rep.gate("beats the signature rules", all_rec >= base_rec + 0.10 and fpr <= base_fpr + 0.005,
             f"{100 * all_rec:.1f}% of attacks at {100 * fpr:.2f}% false alarms vs {100 * base_rec:.1f}% at "
             f"{100 * base_fpr:.2f}% for the rules")

    # -- explain an anomaly alert: the features least like normal traffic
    i = int(np.where(zd & by_ae)[0][0]) if (zd & by_ae).any() else int(np.argmax(an))
    top = np.argsort(-err[i])[:3]
    rep.note(f"why flow {i} alerted ({'anomaly' if by_ae[i] else 'classifier'} stage): largest reconstruction errors "
             + ", ".join(f"{FEATURES[k]} ({err[i, k]:.1f})" for k in top))

    # -- ship: both models, parity, audits, throughput
    paths = {}
    with rep.timed("export"):
        for name, model in (("classifier", clf), ("anomaly", ae)):
            paths[name] = os.path.join(work, f"intrusion_{name}.axm")
            ax.export(model, (x_te[:1],), paths[name], dynamic_batch=True, input_names=["flow"],
                      output_names=["logits" if name == "classifier" else "squared_error"],
                      metadata={"features": FEATURES, "classes": KNOWN, "threshold": t_c if name == "classifier"
                                else t_an, "stage": name})
    worst = 0.0
    for name, model in (("classifier", clf), ("anomaly", ae)):
        session = ax.load_model(paths[name])
        worst = max(worst, parity(session, model, (x_te[:2048],)))
        rep.artifact(paths[name], f"{name} model (.axm)")
        rep.audit(paths[name], "classifier" if name == "classifier" else "autoencoder")
    rep.metric("export_parity_max_abs", worst)
    rep.gate("export parity (both models)", worst < 1e-4, f"max |exported - eager| = {worst:.2e}")
    batch = x_te[:4096]
    lat = [batch_latency(ax.load_model(paths[n]), (batch,), repeats=20 if quick else 60) for n in paths]
    p50 = sum(r["p50_ms"] for r in lat)
    rep.metric("flows_per_second", len(batch) / (p50 / 1e3))
    rep.gate("scores at least 50,000 flows a second (both stages, one core's worth)", len(batch) / (p50 / 1e3) >= 5e4,
             f"{len(batch) / (p50 / 1e3):,.0f} flows/s (p50 {p50:.2f} ms for {len(batch):,} flows)")
    return rep


if __name__ == "__main__":
    main(run)
