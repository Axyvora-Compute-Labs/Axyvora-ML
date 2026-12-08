# Production use cases

End-to-end pipelines that solve a realistic problem with Axyvora ML, and that check their own
results. Each one generates its data, trains, compares against the baselines a practitioner would
use, makes a business decision with the model, ships it (export, serving or firmware), and ends
with **quality gates**: named pass/fail checks. A script exits with status 1 when a gate fails.

```bash
python usecases/run_all.py --quick                 # all use cases, small data (about 15 s)
python usecases/run_all.py --out results/usecases  # full runs: one JSON report per use case + REPORT.md
python usecases/fraud_detection.py --json fraud.json
```

`tests/test_usecases.py` runs every use case in quick mode as part of the test suite.

| Use case | Problem | Ships as | Main gates |
|---|---|---|---|
| [`fraud_detection.py`](fraud_detection.py) | card-transaction fraud, 1.4% positives, cost-sensitive alerts | `.axm` behind the HTTP model server, with a registry entry and a drift monitor | PR-AUC over logistic regression, money saved, calibration, served = exported, no serving errors, drift fires on a shifted week only |
| [`demand_forecasting.py`](demand_forecasting.py) | 14-day forecasts for 40 SKUs that drive replenishment orders | `.axm` with a dynamic batch; `accel.optimize(..., "auto")` picks the backend | lower MASE than every baseline, calibrated 80% intervals, less stock at the same fill rate |
| [`predictive_maintenance.py`](predictive_maintenance.py) | vibration diagnosis of pumps and motors on a microcontroller | int8 C99 firmware for a Cortex-M4F, in a signed OTA bundle | matches a random forest within the device budget, catches more faults than the RMS alarm, false alarms on new machines near target, int8 keeps accuracy, the C compiles and matches |

## Results of the full runs

Measured on an Apple M2 (macOS, Low Power Mode on) with `python usecases/run_all.py`; all gates
passed. The data are synthetic but built to have the structure of the real problem (described in
each script's docstring), so the numbers say what the pipeline does, not what it would score on
your data.

**Fraud detection** (120,000 transactions, 1.4% fraud). PR-AUC 0.278 against 0.156 for logistic
regression; a model knowing the true fraud probabilities would reach 0.418. After temperature
scaling the expected calibration error is 0.0016. Alerting at the cost-optimal threshold (3.7% of
transactions) catches 48% of the fraud and cuts fraud losses plus review costs by 39.3%. Served over
HTTP by 8 concurrent clients: 1,845 requests/s, p50 4.0 ms, p99 6.8 ms, 0 errors in 1,200 requests.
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

## Writing a use case

A use case is `usecases/<name>.py` with `run(quick=False, workdir=None) -> Report` and
`if __name__ == "__main__": main(run)` (both from [`_common.py`](_common.py)). Record numbers with
`rep.metric`, stages with `with rep.timed(...)`, and every claim you want to keep true with
`rep.gate(name, passed, detail)`. `run_all.py` and the tests pick the file up automatically. Set the
gates before looking at test results, choose models and thresholds on validation data, and keep a
gate that fails failing until the pipeline, not the gate, is fixed.
