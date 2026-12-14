"""Public-benefits claims triage: fair, explained routing of claims to human review.

The situation: a public agency processes benefit claims. Caseworkers' time is the bottleneck: claims
they do not review are fast-tracked. Today a rule routes a claim to review when a document is missing
or the applicant had an earlier overpayment (in this data, about 40% of claims). Rural offices have
long scanning backlogs, so their documents often look missing when they are only late, and applicants
from a protected group, who live mostly in rural areas, are sent to review far more often without
cause. The pipeline:

1. **Data.** Synthetic claims with income checks, household data, documents, address changes,
   earlier overpayments and the office's backlog. A claim has an *issue* (it needs a correction)
   through its own facts only, never through the applicant's group, which is used for the fairness
   checks alone and is not an input of any model.
2. **Baseline.** The caseworkers' rule.
3. **Model.** An MLP on the claim's facts, trained on audited outcomes, with standardisation inside
   the model. It sees the office backlog, so it can learn that a missing document means less in a
   backlogged office; it sees neither the group nor whether the office is rural (a proxy for it).
4. **Fairness-aware training and selection.** Claims from backlogged offices are noisier, so a model
   can still send the group's correct claims to review more often. A second model is trained with a
   penalty on the gap between the groups' mean scores within each true outcome (equalised odds,
   relaxed). Of the two, the one with the smaller worst gap on the *validation* claims is shipped
   (the group is used in training and selection only); the test claims then check that choice.
5. **Decision.** The model only *routes*: the same number of reviews as the rule sends, given to the
   claims it ranks highest; everything else is fast-tracked. It never denies a claim. At that
   operating point the share of unneeded reviews (false positive rate) and the share of issues
   caught (true positive rate) must be close across the two groups.
6. **Reasons.** Every routed claim gets its three main reasons among the applicant's own facts
   (integrated gradients against the average claim; the office backlog is context, not a reason), and
   a deletion test checks that the reasons are the features that move the score.
7. **Ship.** Export to ``.axm`` with the routing policy in its metadata, parity, a parameter audit,
   latency, and a model card.

Run: ``python -m axyvora.usecases.benefits_triage [--quick]``, or in Python
``axyvora.usecases.run("benefits_triage", quick=True)``. Every number it prints is measured.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.metrics import roc_auc_score
from axyvora.usecases import Report, batch_latency, main, parity, workdir_for

FEATURES = ["log_reported_income", "income_mismatch", "household_size", "recent_job_loss", "months_unemployed",
            "documents_missing", "office_backlog_days", "earlier_overpayment", "address_changes_12m",
            "log_claim_amount", "age_band"]
CONTEXT = {"office_backlog_days"}  # about the office, not the applicant: never given as a reason
FAIRNESS = 4.0  # weight of the training penalty on the groups' score gaps (equalised odds, relaxed)
REASONS = {"log_reported_income": "reported income", "income_mismatch": "income differs from employer records",
           "household_size": "household size", "recent_job_loss": "recent job loss",
           "months_unemployed": "months unemployed", "documents_missing": "missing documents",
           "office_backlog_days": "office backlog", "earlier_overpayment": "earlier overpayment",
           "address_changes_12m": "address changes in 12 months", "log_claim_amount": "claim amount",
           "age_band": "age band"}


def generate(n: int, seed: int) -> dict:
    """``n`` claims: features ``x`` (see :data:`FEATURES`), the audited ``issue`` (0/1), the applicant's
    protected ``group`` (0/1) and whether the office is ``rural``; no model sees the last two."""
    rng = np.random.default_rng(seed)
    rural = rng.random(n) < 0.35
    group = (rng.random(n) < np.where(rural, 0.7, 0.2)).astype(np.int64)
    backlog = np.where(rural, rng.gamma(4.0, 7.0, n), rng.gamma(2.0, 3.0, n))  # days of scanning backlog
    income = rng.lognormal(7.6, 0.45, n)
    mismatch = np.clip(rng.normal(1.0, 0.08, n) + (rng.random(n) < 0.12) * rng.uniform(0.15, 0.6, n), 0.5, 2.5)
    household = rng.integers(1, 7, n)
    job_loss = rng.random(n) < 0.45
    months = np.where(job_loss, rng.integers(0, 4, n), rng.integers(0, 24, n))
    truly_missing = rng.poisson(0.12, n)
    late = rng.poisson(backlog / 40.0)  # documents still in the scanning queue: not an issue
    docs = truly_missing + late
    overpay = rng.random(n) < 0.1
    moves = rng.poisson(0.7, n)
    amount = rng.lognormal(6.3, 0.5, n) * (1 + 0.15 * household)
    age_band = rng.integers(0, 5, n)
    logit = (-3.3 + 3.2 * (mismatch > 1.15) + 1.4 * overpay + 0.9 * (moves >= 3) + 1.6 * truly_missing
             - 0.5 * job_loss + 0.25 * (months > 12) + rng.normal(0, 0.6, n))
    issue = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    x = np.stack([np.log(income), mismatch, household, job_loss, months, docs, backlog, overpay, moves,
                  np.log(amount), age_band], axis=1).astype(np.float32)
    return {"x": x, "issue": issue, "group": group, "rural": rural}


def rule(x: np.ndarray) -> np.ndarray:
    """Today's routing rule: review a claim with a missing document or an earlier overpayment."""
    return (x[:, FEATURES.index("documents_missing")] >= 1) | (x[:, FEATURES.index("earlier_overpayment")] > 0)


class TriageNet(nn.Module):
    """Standardisation inside the model (the exported file takes raw claim facts), then an MLP."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, hidden: int = 32) -> None:
        super().__init__()
        self.register_buffer("mean", ax.tensor(mean.astype(np.float32)))
        self.register_buffer("std", ax.tensor(std.astype(np.float32)))
        self.net = nn.Sequential(nn.Linear(len(mean), hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std).reshape(-1)


def rates(route: np.ndarray, issue: np.ndarray, group: np.ndarray) -> dict:
    """Per group: false positive rate (unneeded reviews) and true positive rate (issues caught)."""
    out = {}
    for g in (0, 1):
        m = group == g
        out[g] = {"fpr": float(route[m & (issue == 0)].mean()), "tpr": float(route[m & (issue == 1)].mean())}
    return out


def run(quick: bool = False, workdir: Optional[str] = None) -> Report:
    rep = Report("benefits_triage", "Public-benefits claims triage (fair, explained routing to review)", quick)
    rep.describe(
        intended_use="Ranking benefit claims so caseworkers review the ones most likely to need a correction, "
                     "at the agency's review capacity, with three reasons for every claim sent to review.",
        users="Benefit agencies' review teams and their supervisors; auditors of the routing.",
        out_of_scope="Denying, reducing or delaying any benefit: the model only chooses which claims a person "
                     "reviews first. Use on programmes, regions or populations it was not validated on.",
        data="Synthetic claims from axyvora.usecases.benefits_triage.generate; the audited issue depends on the "
             "claim's facts only. The protected group is used to measure fairness, never as an input.",
        limitations="The data are synthetic. Fairness was measured for one protected attribute at one operating "
                    "point; re-measure it on real outcomes for every attribute the agency must protect.",
        ethics="Routing decides who waits for a review, so its burden is checked per group (false positive "
               "rates) as well as its benefit (issues caught). Every routed claim carries its reasons.")
    work = workdir_for("benefits", workdir)
    n = 12_000 if quick else 60_000
    with rep.timed("generate"):
        data = generate(n, seed=rep.seed("claims", 11))
    i_tr, i_va = int(0.6 * n), int(0.8 * n)
    x, y, grp = data["x"], data["issue"], data["group"]
    x_tr, y_tr, g_tr = x[:i_tr], y[:i_tr], grp[:i_tr]
    x_va, y_va, g_va = x[i_tr:i_va], y[i_tr:i_va], grp[i_tr:i_va]  # threshold and model selection
    x_te, y_te, g_te = x[i_va:], y[i_va:], grp[i_va:]
    rep.metric("claims", n)
    rep.metric("issue_rate", y.mean())

    # -- baseline: the caseworkers' rule, and the review workload it creates
    base = rule(x_te)
    workload = float(base.mean())
    base_rates = rates(base, y_te, g_te)
    rep.metric("review_workload_share", workload)
    rep.metric("rule_issues_caught", base[y_te == 1].mean())
    rep.metric("rule_fpr_gap", abs(base_rates[1]["fpr"] - base_rates[0]["fpr"]))

    # -- models: a plain one, and one trained with a fairness penalty (the group is used in training only)
    def train(fairness: float) -> TriageNet:
        ax.manual_seed(rep.seed("training", 0))
        model = TriageNet(x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-6)
        opt = ax.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
        rng = np.random.default_rng(rep.seed("batches", 1))
        pos_weight = float((1 - y_tr.mean()) / y_tr.mean())
        for _ in range(12 if quick else 25):
            order = rng.permutation(len(x_tr))
            for s in range(0, len(order), 256):
                i = order[s:s + 256]
                logits = model(ax.tensor(x_tr[i]))
                target = ax.tensor(y_tr[i].astype(np.float32))
                weight = ax.tensor(np.where(y_tr[i] == 1, pos_weight, 1.0).astype(np.float32))
                loss = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).mean()
                if fairness:  # equalised odds, relaxed: the groups' mean scores within each true outcome
                    p = ax.sigmoid(logits)
                    for outcome in (0, 1):
                        m1 = (y_tr[i] == outcome) & (g_tr[i] == 1)
                        m0 = (y_tr[i] == outcome) & (g_tr[i] == 0)
                        if m1.any() and m0.any():
                            w1 = ax.tensor((m1 / m1.sum()).astype(np.float32))
                            w0 = ax.tensor((m0 / m0.sum()).astype(np.float32))
                            loss = loss + fairness * ((p * w1).sum() - (p * w0).sum()) ** 2
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model.eval()

    def evaluate(model: TriageNet) -> dict:
        with ax.no_grad():
            s_va, s_te = model(ax.tensor(x_va)).numpy(), model(ax.tensor(x_te)).numpy()
        threshold = float(np.quantile(s_va, 1 - workload))  # the rule's workload, set on validation
        r_va = rates(s_va >= threshold, y_va, g_va)
        val_gap = max(abs(r_va[1]["fpr"] - r_va[0]["fpr"]), abs(r_va[1]["tpr"] - r_va[0]["tpr"]))
        route = s_te >= threshold
        r = rates(route, y_te, g_te)
        return {"scores": s_te, "threshold": threshold, "route": route, "auc": roc_auc_score(y_te, s_te),
                "caught": float(route[y_te == 1].mean()), "fpr_gap": abs(r[1]["fpr"] - r[0]["fpr"]),
                "tpr_gap": abs(r[1]["tpr"] - r[0]["tpr"]), "rates": r, "leak": float(y_te[~route].mean()),
                "val_gap": val_gap, "val_auc": roc_auc_score(y_va, s_va)}

    with rep.timed("train"):
        plain, fair = train(0.0), train(FAIRNESS)
    e_plain, e_fair = evaluate(plain), evaluate(fair)
    # ship the model whose worst gap on the validation claims is smaller (AUC breaks a tie of 0.5 points)
    pick_fair = e_fair["val_gap"] < e_plain["val_gap"] - 0.005 or (
        abs(e_fair["val_gap"] - e_plain["val_gap"]) <= 0.005 and e_fair["val_auc"] > e_plain["val_auc"])
    model, e = (fair, e_fair) if pick_fair else (plain, e_plain)
    rep.metric("shipped_model", "fairness-penalised" if pick_fair else "plain")
    rep.metric("plain_model_auc", e_plain["auc"])
    rep.metric("plain_model_fpr_gap", e_plain["fpr_gap"])
    rep.metric("penalised_model_auc", e_fair["auc"])
    rep.metric("penalised_model_fpr_gap", e_fair["fpr_gap"])
    rep.metric("model_auc", e["auc"])
    rep.metric("model_issues_caught", e["caught"])
    rep.metric("model_fpr_gap", e["fpr_gap"])
    rep.metric("model_tpr_gap", e["tpr_gap"])
    rep.metric("model_review_share", e["route"].mean())
    rep.note(f"fairness (test claims): the rule's gap in unneeded reviews is {100 * rep.metrics['rule_fpr_gap']:.1f} "
             f"points; the plain model (no rural flag, but the office backlog) has {100 * e_plain['fpr_gap']:.1f} "
             f"(AUC {e_plain['auc']:.3f}), the fairness-penalised one {100 * e_fair['fpr_gap']:.1f} "
             f"(AUC {e_fair['auc']:.3f}); chosen on validation: the {rep.metrics['shipped_model']} model")
    route, s_te, threshold, r = e["route"], e["scores"], e["threshold"], e["rates"]
    base_leak = float(y_te[~base].mean())
    rep.metric("fast_track_issue_rate", e["leak"])
    rep.metric("rule_fast_track_issue_rate", base_leak)
    base_caught = float(base[y_te == 1].mean())
    rep.gate("catches more issues than the rule at the same workload", e["caught"] > base_caught + 0.05,
             f"{100 * e['caught']:.1f}% of issues vs {100 * base_caught:.1f}% for the rule, both reviewing "
             f"{100 * workload:.1f}% of claims (model: {100 * route.mean():.1f}%)")
    rep.gate("unneeded reviews are shared fairly (FPR gap <= 3 points)", e["fpr_gap"] <= 0.03,
             f"group 0 {100 * r[0]['fpr']:.1f}%, group 1 {100 * r[1]['fpr']:.1f}% (the rule: "
             f"{100 * base_rates[0]['fpr']:.1f}% vs {100 * base_rates[1]['fpr']:.1f}%; the "
             f"{'plain' if pick_fair else 'fairness-penalised'} model, not shipped: a "
             f"{100 * (e_plain if pick_fair else e_fair)['fpr_gap']:.1f}-point gap)")
    rep.gate("issues are caught equally across groups (TPR gap <= 5 points)", e["tpr_gap"] <= 0.05,
             f"group 0 {100 * r[0]['tpr']:.1f}%, group 1 {100 * r[1]['tpr']:.1f}%")
    rep.gate("fast-tracked claims carry fewer issues than under the rule", e["leak"] < base_leak,
             f"{100 * e['leak']:.2f}% of {int((~route).sum())} fast-tracked claims vs {100 * base_leak:.2f}% of "
             f"the {int((~base).sum())} the rule lets through")
    rep.gate("no protected attribute or proxy flag among the inputs",
             not {"group", "rural"} & set(FEATURES) and len(FEATURES) == x.shape[1],
             f"inputs: {', '.join(FEATURES)}")

    # -- reasons: integrated gradients against the average claim, applicant facts only, deletion test
    applicant = np.array([k for k, f in enumerate(FEATURES) if f not in CONTEXT])
    with rep.timed("explain"):
        flagged = np.where(route)[0][: (200 if quick else 1000)]
        baseline = ax.tensor(np.repeat(x_tr.mean(axis=0, keepdims=True), len(flagged), axis=0))
        attr = ax.explain.integrated_gradients(lambda t: model(t).reshape(-1, 1), ax.tensor(x_te[flagged]),
                                               target=0, baseline=baseline, steps=32, return_delta=False).numpy()
        top = applicant[np.argsort(-attr[:, applicant], axis=1)[:, :3]]
        rng2 = np.random.default_rng(rep.seed("deletion_test", 5))
        rand = np.stack([rng2.choice(applicant, 3, replace=False) for _ in flagged])

        def drop(cols: np.ndarray) -> float:
            xx = x_te[flagged].copy()
            for row, c in enumerate(cols):
                xx[row, c] = x_tr.mean(axis=0)[c]
            with ax.no_grad():
                return float((s_te[flagged] - model(ax.tensor(xx)).numpy()).mean())

        drop_top, drop_rand = drop(top), drop(rand)
    rep.metric("score_drop_top3_reasons", drop_top)
    rep.metric("score_drop_3_random_features", drop_rand)
    rep.gate("reasons are faithful (removing them lowers the score 2x more than 3 random facts)",
             drop_top > 2 * max(drop_rand, 1e-6),
             f"logit drops by {drop_top:.2f} without the 3 stated reasons, {drop_rand:.2f} without 3 random facts")
    rep.note("reasons for the first claim sent to review: " + "; ".join(
        f"{REASONS[FEATURES[c]]} ({attr[0, c]:+.2f})" for c in top[0]) + f" (claim {i_va + int(flagged[0])})")

    # -- ship: export with the routing policy, parity, audit, latency
    path = os.path.join(work, "triage.axm")
    with rep.timed("export"):
        ax.export(model, (x_te[:1],), path, dynamic_batch=True, input_names=["claim"], output_names=["review_score"],
                  metadata={"features": FEATURES, "threshold": threshold, "actions": ["fast_track", "review"],
                            "policy": "routes claims to human review; never denies, reduces or delays a benefit"})
    session = ax.load_model(path)
    max_diff = parity(session, model, (x_te[:1024],))
    rep.metric("export_parity_max_abs", max_diff)
    rep.gate("export parity", max_diff < 1e-4, f"max |exported - eager| = {max_diff:.2e}")
    meta = session.metadata
    rep.gate("the model only routes (its actions are fast-track and review)",
             meta.get("actions") == ["fast_track", "review"] and "never denies" in meta.get("policy", ""),
             f"metadata actions {meta.get('actions')}")
    rep.artifact(path, "model (.axm)")
    rep.audit(path)
    lat = batch_latency(session, (x_te[:1024],), repeats=30 if quick else 100)
    rep.metric("p50_ms_per_1024_claims", lat["p50_ms"])
    rep.gate("scores a day's claims quickly (p50 < 50 ms per 1,024)", lat["p50_ms"] < 50,
             f"p50 {lat['p50_ms']:.2f} ms, p99 {lat['p99_ms']:.2f} ms")
    return rep


if __name__ == "__main__":
    main(run)
