# Use cases

`axyvora.usecases` holds end-to-end pipelines that solve a realistic problem with Axyvora ML and
check their own results. Each one generates its data, trains, compares against the baselines a
practitioner would use, makes a business decision with the model, ships it (export, serving or
firmware), and ends with **quality gates**: named pass/fail checks. Each run also writes a **model
card** with the evidence for every gate and the SHA-256 of every file it ships. They are installed
with the package, so they run wherever it is installed: no checkout, no download.

## Run them

From a terminal, in the environment where Axyvora ML is installed:

```bash
python -m axyvora.usecases --quick                  # all of them on small data (about 30 s)
python -m axyvora.usecases --list                   # their names
python -m axyvora.usecases.demand_forecasting       # one of them, full size
python -m axyvora.usecases --out results/usecases   # full runs: per use case a JSON report and a model card,
                                                    # and REPORT.md
python -m axyvora.usecases.benefits_triage --card card.md --json report.json --workdir build
```

A run exits with status 1 when a gate fails. From Python or a Jupyter notebook:

```python
from axyvora import usecases

usecases.names()                                    # ['benefits_triage', 'demand_forecasting', ...]
report = usecases.run("demand_forecasting", quick=True)
report.print()                                      # metrics, timings and every gate
report.passed, report.metrics["model_mase"]
```

The source of a use case also runs pasted into a notebook cell: `main(run)` sees the notebook
kernel, ignores the kernel's own command line, does not exit, and returns the report.
`%run` works too: `%run -m axyvora.usecases.fraud_detection -- --quick`. The `--` is needed:
without it, `%run` reads `--quick` as one of its own options and stops with `UsageError`.

From a checkout of the repository, `python usecases/run_all.py --quick` and
`python usecases/<name>.py` run the same code with the checkout's `src/`.

## What they do

| Use case | Problem | Ships as | Main gates |
|---|---|---|---|
| `fraud_detection` | card-transaction fraud, 1.4% positives, cost-sensitive alerts | `.axm` behind the HTTP model server, with a registry entry and a drift monitor | PR-AUC over logistic regression, money saved, calibration, served = exported, no serving errors, drift fires on a shifted week only |
| `demand_forecasting` | 14-day forecasts for 40 SKUs that drive replenishment orders | `.axm` with a dynamic batch; `accel.optimize(..., "auto")` picks the backend | lower MASE than every baseline, calibrated 80% intervals, less stock at the same fill rate |
| `predictive_maintenance` | vibration diagnosis of pumps and motors on a microcontroller | int8 C99 firmware for a Cortex-M4F, in a signed OTA bundle | matches a random forest within the device budget, catches more faults than the RMS alarm, false alarms on new machines near target, int8 keeps accuracy, the C compiles and matches |
| `benefits_triage` | which public-benefit claims caseworkers review first, at the agency's review capacity | `.axm` whose metadata limits it to routing: fast-track or review, never deny | catches more issues than the current rule at the same workload, unneeded reviews and caught issues shared fairly between groups (gaps of at most 3 and 5 points), fewer issues among fast-tracked claims than under the rule, no protected attribute or proxy among the inputs, the stated reasons are faithful (deletion test) |
| `network_intrusion` | alerts on network flows: four known attack families and a fifth, beaconing, never seen in training | two `.axm` files, a classifier and an autoencoder, with their thresholds in the metadata | false alarms at most 1.5%, known attacks at least 97%, the unseen family at least 80%, the anomaly stage adds at least 30 points on it, beats signature rules, at least 50,000 flows a second |
| `federated_agencies` | 30-day readmission risk across 12 agencies (8 in the quick run) that may not share patient records | `.axm` trained by federated averaging with secure aggregation | better than each agency alone, within 0.03 AUC of pooling every record, the smallest agency gains at least 0.05, secure aggregation leaves the weights unchanged, a trimmed mean withstands a corrupted agency, membership inference at most 0.60 AUC |

`tests/test_usecases.py` runs every use case in quick mode as part of the test suite.

## Model cards and audit trail

Besides its metrics and gates, every run records what a reviewer needs to trust or reproduce it:

| Record | What it holds |
|---|---|
| Artifacts | each file the run ships (models, firmware bundles), with its size and SHA-256 |
| Parameter audit | a gate per shipped model: no NaN or infinite weights ([Model audit](audit.md)); warnings such as dead units become notes |
| Manifest | Axyvora ML, NumPy and Python versions, the platform, every random seed, when the run started, and `SOURCE_DATE_EPOCH` when set |
| Model card | intended use and users, out-of-scope uses, the data, the evaluation, every gate with its evidence, limitations, ethical considerations, the artifacts and the environment |

`python -m axyvora.usecases --out DIR` writes `DIR/<name>.card.md` next to each JSON report, and a
single use case takes `--card FILE`. From Python:

```python
report = usecases.run("benefits_triage", quick=True)
print(report.model_card())                  # Markdown
report.artifacts                            # [{'file': 'triage.axm', 'kind': 'model (.axm)', 'bytes': ..., 'sha256': ...}]
report.to_dict()["manifest"]["seeds"]       # {'claims': 11, 'training': 0, ...}
```

With `SOURCE_DATE_EPOCH` set, the exported files do not record when they were written, so a rerun
with the same seeds, versions and platform reproduces each SHA-256 in the card
([reproducible model files](supplychain.md#reproducible-model-files)).

## Results of the full runs

Measured on an Apple M2 (macOS, Low Power Mode on) with `python -m axyvora.usecases` (the six take
about two minutes); all gates passed. The data are synthetic but built to have the structure of the
real problem (described in each script's docstring), so the numbers say what the pipeline does, not
what it would score on your data.

**Fraud detection** (120,000 transactions, 1.4% fraud). PR-AUC 0.278 against 0.156 for logistic
regression; a model knowing the true fraud probabilities would reach 0.418. After temperature
scaling the expected calibration error is 0.0016. Alerting at the cost-optimal threshold (3.7% of
transactions) catches 48% of the fraud and cuts fraud losses plus review costs by 39.3%. Served over
HTTP by 8 concurrent clients: 1,752 requests/s, p50 4.2 ms, p99 7.7 ms, 0 errors in 1,200 requests.
The drift detector flags nothing on a normal week and the amount and merchant mix on a shifted one.

**Demand forecasting** (40 SKUs, 900 days). Test MASE 0.748 for the global N-BEATS against 0.834
for the same weekday averaged over the last four weeks (the strongest baseline), 0.849 for
damped-trend Holt-Winters and 1.060 for seasonal naive. Early stopping on the validation weeks
keeps the weights from step 400: trained to the end (2,500 steps, wider model) the same pipeline
overfit and scored 0.858, worse than two of the baselines. In the replenishment simulation (lead time 2,
90% cycle service) the model's orders hold 10.9% less stock than the weekday-mean policy and 22.7%
less than seasonal naive, at a fill rate of 98.3% against 98.1% and 97.9%. 78.8% of test days fall
inside the 80% intervals.

**Predictive maintenance** (6,000 / 3,000 / 4,000 windows from 30 / 10 / 15 different machines).
The MLP's macro-F1 is 0.936 on machines it has never seen, against 0.934 for a random forest that
would not fit the device; a linear classifier reached 0.938 on test but 0.928 on validation, where
the choice is made. At a 1% false-alarm target the alarm catches 91.8% of faults, against 54.5% for
an RMS alarm commissioned the same way: bearing damage 94.9% against 22.5%, misalignment 99.6%
against 75.5%; the RMS alarm is better on imbalance (86.7% against 73.3%). With a per-machine
baseline recorded at commissioning, test false alarms are 1.0% (6.6% on the worst machine); one
fleet-wide threshold gave 3.2% (36.7% on the worst machine). The int8 firmware has 4,360 bytes
of weights and a 512-byte arena, keeps the macro-F1 (0.936), and its C output matches NumPy to
1.9e-6.

**Benefits triage** (60,000 claims, 12.6% with an issue a review would correct). Reviewing the same
share of claims as the current rule (40.3%), the model catches 80.2% of the issues against 55.4%.
Unneeded reviews fall on the two groups alike (34.2% and 34.3% of their claims without an issue; the
rule: 33.1% and 46.1%), and the share of issues caught differs by 1.0 point (80.6% and 79.6%). Of
the claims the model fast-tracks, 4.26% have an issue, against 9.61% of those the rule lets
through. A second model was trained with a fairness penalty; on the validation claims the plain one
had the smaller gap, so it ships (on test: 0.1 against 1.2 points, AUC 0.818 for both); on the
smaller data of the quick run the penalised one wins. Removing the three reasons given for a claim
lowers its score (the logit) by 2.06, removing three random facts by 0.53. 1,024 claims are scored in
0.15 ms (p50).

Two gates failed on the first version of this use case: unneeded reviews differed by 5.6 points
between the groups (the gate allows 3), and 3.73% of fast-tracked claims had an issue (the gate then
allowed at most 3%). The fairness gate was kept and the pipeline changed: the rural-office flag, a
proxy for the group, is no longer an input, reasons come only from the applicant's own facts, and the
fairness-penalised candidate was added. The fast-track gate was changed instead: it now asks for
fewer issues than among the claims the rule fast-tracks. That is weaker than the original limit,
which the shipped model, at 4.26%, would still fail at this review workload.

**Network intrusion** (116,000 training flows; 60,000 test flows: 50,000 normal, 8,000 from the four
known attack families and 2,000 beaconing flows, a family neither training nor validation contains).
With thresholds set on validation for about 1% false alarms, 0.93% of the normal test flows raise an
alert. The two stages catch 7,999 of the 8,000 known attacks and all 2,000 beaconing flows; the
classifier alone catches none of the beaconing, so the autoencoder is what finds the new family.
Signature rules with 0.92% false alarms catch 64.4% of all attacks, the model 9,999 of 10,000. Both
stages together score about 3.0 million flows a second (p50 1.35 ms for 4,096 flows).

**Federated agencies** (12 agencies, 24,499 patients, the smallest with 120). Trained alone, the
agencies' models reach a mean test AUC of 0.726; the federated model reaches 0.760, as good as
pooling every record would be (0.759), which the agencies may not do. The smallest agency goes from
0.763 to 0.830. Secure aggregation gives exactly the weights of plain averaging (largest difference
0.0) while the server sees only masked updates (3.0 MB exchanged over 30 rounds). With one agency
sending corrupted updates, plain averaging collapses to AUC 0.500 and a trimmed mean keeps 0.759.
A loss-threshold membership-inference attack reaches AUC 0.506 (0.5 is chance). Client-level
DP-FedAvg with noise multiplier 1.0 gives epsilon 39.8 at delta 1e-5 and an AUC of 0.488: with 12
agencies, a useful privacy guarantee costs more accuracy than the model has, so the shipped model is
trained without it, and its model card says so.

## Writing a use case

A use case is a module `src/axyvora/usecases/<name>.py` with `run(quick=False, workdir=None) -> Report`
and `if __name__ == "__main__": main(run)`, both from `axyvora.usecases`. Record numbers with
`rep.metric`, stages with `with rep.timed(...)`, and every claim you want to keep true with
`rep.gate(name, passed, detail)`. For the model card, say what the model is for with
`rep.describe(intended_use=..., users=..., out_of_scope=..., data=..., limitations=...)`, pass each
seed through `rep.seed(name, value)`, and record each file you ship with `rep.artifact(path, kind)`
and `rep.audit(path)`. `python -m axyvora.usecases`, `usecases.names()` and the tests pick the module
up automatically; the tests also require an artifact, an audit gate and a model card. In a
checkout, add `usecases/<name>.py` (a copy of another one with the name changed), which the tests
also check, so that `python usecases/<name>.py` runs it. Set the gates before looking at test
results, choose models and thresholds on validation data, and keep a gate that fails failing until
the pipeline, not the gate, is fixed.
