"""Predictive maintenance on the edge: diagnose machine faults from vibration, on a microcontroller.

The situation: a plant fits pumps and motors with a vibration sensor and a Cortex-M4F class
microcontroller. Every half second the device turns an accelerometer window into features and
classifies the machine's condition; only alarms leave the device. Today the plant uses the
classic overall-vibration alarm (a threshold on RMS acceleration, as in ISO 10816-style
monitoring), which catches gross faults but misses early bearing damage and misalignment. The
pipeline:

1. **Data.** Accelerometer windows (0.5 s at 8192 Hz) from simulated machines running at 900-3600
   rpm: a healthy machine and four faults with their textbook signatures (imbalance: 1x; shaft
   misalignment: 2x and 3x; bearing outer-race damage: resonance bursts at the ball-pass frequency;
   mechanical looseness: many harmonics, half orders and clipping), each from barely visible to
   severe. Machines differ in mounting gain, noise floor, structural resonance and bearing
   geometry. Training, validation and test windows come from three disjoint sets of machines.
2. **Features** a microcontroller can compute with its DSP library: RMS, peak, crest factor,
   kurtosis and skewness; amplitudes at 0.5x, 1x, 2x, 3x and 4-10x of the running speed (from a
   tachometer); energies in 8 frequency bands; and the envelope spectrum's peak near the bearing
   frequencies.
3. **Baselines.** The overall-RMS alarm (detection only) and a random forest on the same features
   (``ax.ml``). The forest is strong but too large for the device's flash; the target is to match it
   within the budget.
4. **Models.** Two candidates that fit the device: a linear classifier and a 21-64-32-5 MLP, both
   trained with ``ax.Trainer`` and early stopping. The MLP ships only if it beats the linear model
   by at least 0.005 macro-F1 on the validation machines.
5. **Alarm.** Machines differ, so a fleet-wide threshold gives some machines far more false alarms
   than others. As in practice, each device records a healthy baseline when it is commissioned
   (32 windows) and alarms on the rise of its fault score (log-odds of any fault) above that
   baseline. The threshold is set for a 1% false-alarm rate on the validation machines; the RMS
   alarm is commissioned the same way.
6. **Firmware.** The feature standardisation is folded into the first layer, and the model is
   compiled to dependency-free C99 with int8 weights (``ax.firmware``) for a Cortex-M4F budget
   (512 KB flash, 96 KB RAM). The int8 model's accuracy is measured on the test set, the generated
   C is compiled with this machine's C compiler and checked against NumPy, and the build is packed
   into a signed over-the-air bundle that must verify, while a tampered copy must not.

Run: ``python -m axyvora.usecases.predictive_maintenance [--quick]``, or in Python
``axyvora.usecases.run("predictive_maintenance", quick=True)``. Every number it prints is measured.
"""

from __future__ import annotations

import os
import shutil
import zipfile
from typing import Any, Optional

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora.metrics import f1_score
from axyvora.usecases import Report, main, workdir_for

FS, N = 8192, 4096  # sample rate (Hz) and window length: 0.5 s, 2 Hz resolution
CLASSES = ("healthy", "imbalance", "misalignment", "bearing", "looseness")
FEATURES = ["log_rms", "log_peak", "crest", "log_kurtosis", "skewness", "rel_0.5x", "rel_1x", "rel_2x", "rel_3x",
            "rel_4-10x"] + [f"log_band_{i}" for i in range(8)] + ["env_peak", "log_env_kurtosis", "speed"]
BAND_EDGES = [5, 20, 50, 120, 300, 700, 1500, 2500, 4096]
FALSE_ALARM_RATE = 0.01
COMMISSIONING_WINDOWS = 32  # healthy windows each device records after installation or maintenance
OTA_KEY = b"demo-key-for-this-script-only"  # a real deployment keeps its signing key in a secrets store


# --------------------------------------------------------------------------- #
# vibration data
# --------------------------------------------------------------------------- #
def machines(n: int, seed: int) -> list[dict]:
    """Per-machine properties: what differs between two pumps of the same model."""
    rng = np.random.default_rng(seed)
    return [{"gain": rng.uniform(0.7, 1.4), "noise": rng.uniform(0.02, 0.06), "a1": rng.uniform(0.12, 0.35),
             "r2": rng.uniform(0.05, 0.2), "f_res": rng.uniform(1800, 3400), "decay": rng.uniform(400, 900),
             "bpfo": rng.uniform(3.0, 4.2)} for _ in range(n)]


def _tone(t: np.ndarray, f: float, a: float, rng: np.random.Generator) -> np.ndarray:
    return a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))


def window(m: dict, cls: int, severity: float, rpm: float, rng: np.random.Generator) -> np.ndarray:
    """One accelerometer window (in g) for machine ``m`` in condition ``cls``."""
    t = np.arange(N) / FS
    fr = rpm / 60.0
    a1 = m["a1"] * (1 + 0.1 * rng.standard_normal())
    x = _tone(t, fr, a1, rng) + _tone(t, 2 * fr, a1 * m["r2"], rng) + _tone(t, 3 * fr, 0.3 * a1 * m["r2"], rng)
    # broadband noise, part of it shaped by the structure's resonance
    white = rng.standard_normal(N)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(N, 1 / FS)
    spec *= 1 + 3.0 / (1 + ((f - m["f_res"]) / 250) ** 2)
    x += m["noise"] * np.fft.irfft(spec, N) / 2
    if cls == 1:  # imbalance: the once-per-revolution component grows
        x += _tone(t, fr, a1 * (0.8 + 3.2 * severity), rng)
    elif cls == 2:  # misalignment: 2x and 3x
        x += _tone(t, 2 * fr, a1 * (0.3 + 1.5 * severity), rng) + _tone(t, 3 * fr, a1 * (0.1 + 0.6 * severity), rng)
    elif cls == 3:  # outer-race defect: a resonance burst at every ball pass, with slip
        period = FS / (m["bpfo"] * fr)
        starts = np.cumsum(period * (1 + 0.015 * rng.standard_normal(int(N / period) + 2)))
        starts = starts[starts < N].astype(int) - int(rng.uniform(0, period))
        kernel_t = np.arange(int(0.02 * FS)) / FS
        kernel = np.exp(-m["decay"] * kernel_t) * np.sin(2 * np.pi * m["f_res"] * kernel_t)
        impulses = np.zeros(N + len(kernel))
        impulses[starts[starts >= 0]] = (0.04 + 0.5 * severity) * (1 + 0.2 * rng.standard_normal((starts >= 0).sum()))
        x += np.convolve(impulses, kernel)[:N]
    elif cls == 4:  # looseness: rich harmonics, half orders, and clipping where parts knock
        for k in range(1, 11):
            x += _tone(t, k * fr, a1 * (0.15 + 0.6 * severity) * 0.75 ** k, rng)
        x += _tone(t, 0.5 * fr, a1 * (0.1 + 0.4 * severity), rng) + _tone(t, 1.5 * fr, a1 * 0.2 * severity, rng)
        lim = np.quantile(np.abs(x), 0.97 - 0.12 * severity)
        x = np.clip(x, -lim, lim)
    return m["gain"] * x


def dataset(fleet: list[dict], n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``n`` windows (features, label, raw RMS, machine index) from random machines, conditions,
    severities and speeds: half healthy, the rest spread over the four faults."""
    rng = np.random.default_rng(seed)
    labels = np.where(rng.random(n) < 0.5, 0, rng.integers(1, 5, n))
    machine = rng.integers(len(fleet), size=n)
    severity = rng.uniform(0, 1, n)
    feats, rms = [], []
    for start in range(0, n, 256):
        idx = range(start, min(n, start + 256))
        rpm = rng.uniform(900, 3600, len(idx))
        x = np.stack([window(fleet[machine[i]], int(labels[i]), severity[i], r, rng) for i, r in zip(idx, rpm)])
        f, r = features(x, rpm)
        feats.append(f)
        rms.append(r)
    return np.concatenate(feats).astype(np.float32), labels.astype(np.int64), np.concatenate(rms), machine


def commissioning(fleet: list[dict], seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per machine, ``COMMISSIONING_WINDOWS`` healthy windows (features, RMS): what a device records
    after it is installed, or after maintenance, while the machine is known to be healthy."""
    rng = np.random.default_rng(seed)
    out = []
    for m in fleet:
        rpm = rng.uniform(900, 3600, COMMISSIONING_WINDOWS)
        f, r = features(np.stack([window(m, 0, 0.0, v, rng) for v in rpm]), rpm)
        out.append((f.astype(np.float32), r))
    return out


def features(x: np.ndarray, rpm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(B, N)`` windows -> ``(B, 21)`` features (and the raw RMS for the baseline alarm)."""
    x = x - x.mean(axis=1, keepdims=True)
    rms = np.sqrt((x ** 2).mean(axis=1)) + 1e-9
    peak = np.abs(x).max(axis=1)
    z = x / rms[:, None]
    kurt, skew = (z ** 4).mean(axis=1), (z ** 3).mean(axis=1)
    win = np.hanning(N)
    spec = np.abs(np.fft.rfft(x * win, axis=1)) * 2 / win.sum()
    df = FS / N
    fr = rpm / 60.0

    def order(k: float) -> np.ndarray:
        idx = np.rint(k * fr / df).astype(int)
        return np.max(np.stack([spec[np.arange(len(x)), idx + d] for d in (-1, 0, 1)]), axis=0)

    orders = [order(k) for k in (0.5, 1, 2, 3)] + [sum(order(k) for k in range(4, 11))]
    rel = [np.log(o / rms + 1e-6) for o in orders]
    freqs = np.fft.rfftfreq(N, 1 / FS)
    bands = [np.log((spec[:, (freqs >= lo) & (freqs < hi)] ** 2).sum(axis=1) + 1e-9)
             for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:])]
    # envelope analysis: band-pass 1-4 kHz, Hilbert envelope, its spectrum near the bearing orders
    full = np.fft.fft(x, axis=1)
    f2 = np.fft.fftfreq(N, 1 / FS)
    analytic = np.where((f2 >= 1000) & (f2 <= 4000), 2 * full, 0)
    env = np.abs(np.fft.ifft(analytic, axis=1))
    env_c = env - env.mean(axis=1, keepdims=True)
    env_spec = np.abs(np.fft.rfft(env_c * win, axis=1))
    lo, hi = np.rint(2.8 * fr / df).astype(int), np.rint(4.4 * fr / df).astype(int)
    env_peak = np.array([env_spec[i, lo[i]:hi[i] + 1].max() / (np.median(env_spec[i, 1:]) + 1e-9)
                         for i in range(len(x))])
    env_kurt = ((env_c / (env_c.std(axis=1, keepdims=True) + 1e-12)) ** 4).mean(axis=1)
    cols = [np.log(rms), np.log(peak + 1e-9), peak / rms, np.log(kurt), skew] + rel + bands + \
        [np.log(env_peak), np.log(env_kurt), rpm / 3600.0]
    return np.stack(cols, axis=1), rms


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class VibrationNet(nn.Module):
    """Standardisation buffers + an MLP with ReLU (``hidden=()``: a linear classifier)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, hidden: tuple = (64, 32)) -> None:
        super().__init__()
        self.register_buffer("mean", ax.tensor(mean.astype(np.float32)))
        self.register_buffer("std", ax.tensor(std.astype(np.float32)))
        self.net = _mlp(len(mean), hidden)

    def forward(self, x: Any) -> Any:
        return self.net((x - self.mean) / self.std)


def _mlp(n_in: int, hidden: tuple) -> nn.Sequential:
    layers, width = [], n_in
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    return nn.Sequential(*layers, nn.Linear(width, len(CLASSES)))


def folded(model: VibrationNet, hidden: tuple) -> nn.Sequential:
    """The same function as ``model`` with the standardisation folded into the first layer, so the
    device feeds raw features to a plain Linear/ReLU chain: ``W' = W / std``, ``b' = b - W' @ mean``."""
    state = {k: np.array(v.numpy()) for k, v in model.net.state_dict().items()}
    w = state["0.weight"] / model.std.numpy()[None, :]
    state["0.weight"], state["0.bias"] = w.astype(np.float32), (state["0.bias"] - w @ model.mean.numpy()).astype(
        np.float32)
    out = _mlp(len(FEATURES), hidden)
    out.load_state_dict(state)
    return out.eval()


def fault_score(logits: np.ndarray) -> np.ndarray:
    """Log-odds of "any fault" against "healthy" from the classifier's logits."""
    z = np.asarray(logits, dtype=np.float64)
    top = z.max(axis=1)
    return np.log(np.exp(z[:, 1:] - top[:, None]).sum(axis=1)) + top - z[:, 0]


def relative(score: np.ndarray, machine: np.ndarray, baselines: list) -> np.ndarray:
    """``score`` minus the median score of each window's machine during commissioning."""
    return score - np.array([np.median(b) for b in baselines])[machine]


def detection(score_val: np.ndarray, y_val: np.ndarray, score_test: np.ndarray, y_test: np.ndarray,
              machine_test: np.ndarray) -> dict:
    """Threshold for ``FALSE_ALARM_RATE`` on healthy validation windows; recall and false-alarm rate on
    test, overall and for the worst test machine."""
    thr = float(np.quantile(score_val[y_val == 0], 1 - FALSE_ALARM_RATE))
    alarm = score_test > thr
    healthy = y_test == 0
    out = {"threshold": thr, "far": float(alarm[healthy].mean()), "recall": float(alarm[~healthy].mean()),
           "worst_machine_far": float(max(alarm[healthy & (machine_test == k)].mean()
                                          for k in np.unique(machine_test[healthy])))}
    for c in range(1, len(CLASSES)):
        out[f"recall_{CLASSES[c]}"] = float(alarm[y_test == c].mean())
    return out


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro"))


# --------------------------------------------------------------------------- #
# the pipeline
# --------------------------------------------------------------------------- #
def run(quick: bool = False, workdir: Optional[str] = None) -> Report:
    rep = Report("predictive_maintenance", "Predictive maintenance: vibration diagnosis on a microcontroller", quick)
    rep.describe(
        intended_use="Diagnosing pump and motor faults from vibration features on a microcontroller and raising "
                     "an alarm at about 1% false alarms per machine, so maintenance can be scheduled.",
        users="Maintenance engineers and plant operators.",
        out_of_scope="Automatic safety shutdowns without a person confirming; machine types, mountings or speeds "
                     "not represented in training.",
        data="Synthetic vibration windows from simulated machines (healthy and four fault types); the test "
             "machines never appear in training, and each machine records a commissioning baseline.",
        limitations="The data are synthetic. Performance on a new kind of machine must be validated before the "
                    "alarm is trusted; the int8 firmware is checked against NumPy only where a C compiler exists.")
    work = workdir_for("pdm", workdir)
    n_train, n_val, n_test = (2000, 1200, 1500) if quick else (6000, 3000, 4000)
    with rep.timed("generate"):
        # three disjoint fleets: thresholds and model choice are calibrated on machines the model was
        # not trained on, and the test is on machines nothing has seen
        fleet_train = machines(30, seed=rep.seed("train_fleet", 1))
        fleet_val = machines(10, seed=rep.seed("val_fleet", 3))
        fleet_test = machines(15, seed=rep.seed("test_fleet", 2))
        x_tr, y_tr, _, _ = dataset(fleet_train, n_train, seed=rep.seed("train_windows", 10))
        x_va, y_va, rms_va, m_va = dataset(fleet_val, n_val, seed=rep.seed("val_windows", 11))
        x_te, y_te, rms_te, m_te = dataset(fleet_test, n_test, seed=rep.seed("test_windows", 12))
        comm_va = commissioning(fleet_val, seed=rep.seed("val_commissioning", 21))
        comm_te = commissioning(fleet_test, seed=rep.seed("test_commissioning", 22))
    rep.metric("windows_train_val_test", f"{n_train}/{n_val}/{n_test}")
    rep.metric("features", len(FEATURES))

    # -- baselines
    with rep.timed("baselines"):
        # the incumbent: an alarm when RMS rises above the machine's own commissioning level
        rms_alarm = detection(relative(np.log(rms_va), m_va, [np.log(r) for _, r in comm_va]), y_va,
                              relative(np.log(rms_te), m_te, [np.log(r) for _, r in comm_te]), y_te, m_te)
        rf = ax.ml.RandomForestClassifier(n_estimators=60 if quick else 150, max_depth=12,
                                          random_state=rep.seed("random_forest", 0))
        rf.fit(x_tr, y_tr)
        rf_f1 = macro_f1(y_te, rf.predict(x_te))
    rep.metric("rms_alarm_recall_at_1pct_far", rms_alarm["recall"])
    rep.metric("rms_alarm_false_alarm_rate_test", rms_alarm["far"])
    rep.metric("random_forest_macro_f1", rf_f1)

    # -- models: every candidate fits the device; ship the smaller one unless the larger is clearly better
    mean, std = x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-6
    candidates = {}
    with rep.timed("train"):
        for name, hidden in (("linear", ()), ("mlp", (64, 32))):
            ax.manual_seed(rep.seed("training", 0))
            net = VibrationNet(mean, std, hidden)
            trainer = ax.Trainer(net, ax.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4),
                                 nn.CrossEntropyLoss(), verbose=0,
                                 callbacks=[ax.train.EarlyStopping(monitor="val_loss", patience=6, verbose=False)])
            trainer.fit(ax.data.DataLoader(ax.data.TensorDataset(x_tr, y_tr), batch_size=128, shuffle=True,
                                           seed=rep.seed("batches", 0)),
                        val_data=ax.data.DataLoader(ax.data.TensorDataset(x_va, y_va), batch_size=1024),
                        epochs=30 if quick else 60)
            net.eval()
            with ax.no_grad():
                z_va, z_te = net(ax.tensor(x_va)).numpy(), net(ax.tensor(x_te)).numpy()
            candidates[name] = {"model": net, "hidden": hidden, "z_va": z_va, "z_te": z_te,
                                "val_f1": macro_f1(y_va, z_va.argmax(axis=1)),
                                "test_f1": macro_f1(y_te, z_te.argmax(axis=1))}
            rep.metric(f"{name}_macro_f1_val_test", f"{candidates[name]['val_f1']:.3f} / "
                       f"{candidates[name]['test_f1']:.3f}")
    chosen = "mlp" if candidates["mlp"]["val_f1"] >= candidates["linear"]["val_f1"] + 0.005 else "linear"
    c = candidates[chosen]
    model, hidden, model_f1 = c["model"], c["hidden"], c["test_f1"]

    def commissioned(logits_of: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fault scores relative to each machine's commissioning baseline (validation, test), and the
        test logits, from one call of ``logits_of`` on every window involved."""
        blocks = [x_va, x_te] + [f for f, _ in comm_va] + [f for f, _ in comm_te]
        parts = np.split(logits_of(np.concatenate(blocks)), np.cumsum([len(b) for b in blocks])[:-1])
        scores = [fault_score(z) for z in parts]
        k = 2 + len(comm_va)
        return relative(scores[0], m_va, scores[2:k]), relative(scores[1], m_te, scores[k:]), parts[1]

    def float_logits(x: np.ndarray) -> np.ndarray:
        with ax.no_grad():
            return model(ax.tensor(x)).numpy()

    s_va, s_te, _ = commissioned(float_logits)
    det = detection(s_va, y_va, s_te, y_te, m_te)
    fleet = detection(fault_score(c["z_va"]), y_va, fault_score(c["z_te"]), y_te, m_te)
    rep.metric("shipped_model", chosen)
    rep.metric("shipped_macro_f1", model_f1)
    rep.metric("alarm_recall_at_1pct_far", det["recall"])
    rep.metric("alarm_false_alarm_rate_test", det["far"])
    rep.metric("alarm_worst_machine_far", det["worst_machine_far"])
    rep.metric("fleet_threshold_far_test", fleet["far"])
    rep.metric("fleet_threshold_worst_machine_far", fleet["worst_machine_far"])
    for cls in CLASSES[1:]:
        rep.metric(f"recall_{cls}_model_vs_rms", f"{det['recall_' + cls]:.3f} vs {rms_alarm['recall_' + cls]:.3f}")

    # -- firmware: fold, quantise, compile, verify, sign
    dev = folded(model, hidden)
    with ax.no_grad():
        fold_diff = float(np.abs(dev(ax.tensor(x_te)).numpy() - model(ax.tensor(x_te)).numpy()).max())
    fw_dir = os.path.join(work, "firmware")
    shutil.rmtree(fw_dir, ignore_errors=True)
    with rep.timed("firmware_build"):
        fw = ax.firmware.build(dev, fw_dir, example_inputs=x_te[:1], target="cortex-m4f", quantize="int8",
                               name="vibration", test_inputs=x_te[:64])
        small = ax.firmware.build(dev, os.path.join(work, "firmware_m0"), example_inputs=x_te[:1],
                                  target="cortex-m0plus", quantize="int8", name="vibration")
    s8_va, s8_te, int8_logits = commissioned(
        lambda x: ax.firmware.simulate(dev, x, quantize="int8", example_inputs=x_te[:1]))
    int8_f1 = macro_f1(y_te, int8_logits.argmax(axis=1))
    int8_det = detection(s8_va, y_va, s8_te, y_te, m_te)
    rep.metric("fold_max_abs_diff", fold_diff)
    rep.metric("int8_macro_f1", int8_f1)
    rep.metric("int8_alarm_recall_at_1pct_far", int8_det["recall"])
    rep.metric("flash_bytes_int8", fw.flash_bytes)
    rep.metric("ram_bytes", fw.ram_bytes)
    rep.metric("fits_cortex_m4f", fw.fits)
    rep.metric("fits_cortex_m0plus", small.fits)
    verified = None
    if ax.firmware.find_compiler():
        with rep.timed("firmware_verify"):
            verified = ax.firmware.verify(fw)
        rep.metric("c_vs_numpy_max_abs_error", verified["max_abs_error"])
        rep.metric("c_us_per_inference_on_this_machine", verified["us_per_inference"])
    else:
        rep.note("no C compiler on this machine: the generated C was not compiled (install cc, gcc or clang)")
    bundle = ax.firmware.bundle(fw, os.path.join(work, "vibration-1.0.0.axfw"), key=OTA_KEY, version="1.0.0")
    manifest = ax.firmware.verify_bundle(bundle, key=OTA_KEY)
    rep.artifact(bundle, "signed firmware bundle (.axfw)")
    rep.audit(dev)
    tampered = os.path.join(work, "tampered.axfw")
    with zipfile.ZipFile(bundle) as src, zipfile.ZipFile(tampered, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.endswith(".c"):
                data = data.replace(b"static const", b"static  const", 1)  # one changed byte of source
            dst.writestr(item, data)
    try:
        ax.firmware.verify_bundle(tampered, key=OTA_KEY)
        tamper_rejected = False
    except ax.firmware.FirmwareError:
        tamper_rejected = True
    rep.metric("bundle_bytes", os.path.getsize(bundle))

    # -- gates
    m = rep.metrics
    rep.gate("matches the random forest within the device budget", model_f1 >= rf_f1 - 0.02,
             f"{chosen}: macro-F1 {model_f1:.3f} vs random forest {rf_f1:.3f} (need >= -0.02)")
    rep.gate("catches more faults than the RMS alarm", det["recall"] >= rms_alarm["recall"] + 0.10,
             f"recall at 1% false alarms {det['recall']:.3f} vs {rms_alarm['recall']:.3f} (need +0.10)")
    rep.gate("false alarms on new machines stay near the target", det["far"] <= 2 * FALSE_ALARM_RATE,
             f"test false-alarm rate {det['far']:.3f} for a {FALSE_ALARM_RATE:.0%} target (need <= "
             f"{2 * FALSE_ALARM_RATE:.0%})")
    rep.gate("folding is exact", fold_diff <= 1e-4, f"max |folded - model| = {fold_diff:.1e}")
    rep.gate("int8 keeps the accuracy", int8_f1 >= model_f1 - 0.01 and int8_det["recall"] >= det["recall"] - 0.01,
             f"macro-F1 {int8_f1:.3f} vs float {model_f1:.3f}; recall {int8_det['recall']:.3f} vs "
             f"{det['recall']:.3f} (need >= -0.01)")
    rep.gate("fits a Cortex-M4F", fw.fits, f"{fw.flash_bytes:,} B weights of 512 KB flash, {fw.ram_bytes:,} B of "
             "96 KB RAM")
    if verified is not None:
        rep.gate("generated C agrees with NumPy", verified["ok"] and verified["max_abs_error"] <= 1e-4,
                 f"max |C - reference| = {verified['max_abs_error']:.1e} over {verified['cases']} cases")
    rep.gate("signed bundle verifies, tampered one does not", manifest["name"] == "vibration" and tamper_rejected,
             f"verify_bundle ok; tampered copy rejected: {tamper_rejected}")
    rep.note("the firmware covers the classifier; the feature extraction (FFT, envelope) runs on the device's "
             "DSP library and is not generated here")
    rep.note(f"without commissioning (one fleet-wide threshold) the test false-alarm rate was {fleet['far']:.3f}, "
             f"and {fleet['worst_machine_far']:.3f} on the worst machine (with it: {det['far']:.3f} and "
             f"{det['worst_machine_far']:.3f})")
    rep.note("per-fault recall at 1% false alarms, shipped model vs RMS alarm: " + ", ".join(
        f"{k} {m[f'recall_{k}_model_vs_rms']}" for k in CLASSES[1:]))
    return rep


if __name__ == "__main__":
    main(run)
