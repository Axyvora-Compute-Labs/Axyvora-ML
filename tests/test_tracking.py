"""MLOps: TensorBoard event files, experiment tracking, model registry, drift detection, monitoring, reports."""

import json
import os
import struct
import zlib

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora.data import DataLoader, TensorDataset
from axyvora.tracking import (
    DriftDetector,
    InferenceMonitor,
    ModelRegistry,
    SummaryWriter,
    TensorBoardCallback,
    Tracker,
    TrackingCallback,
    evaluate_classification,
    evaluate_regression,
    expected_calibration_error,
)
from axyvora.tracking import drift as drift_mod
from axyvora.tracking.tensorboard import crc32c, encode_png
from axyvora.train import Trainer

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:  # pragma: no cover
    EventAccumulator = None
try:
    import scipy.stats as st
except ImportError:  # pragma: no cover
    st = None
needs_tb = pytest.mark.skipif(EventAccumulator is None, reason="needs the tensorboard package (reference reader)")
needs_scipy = pytest.mark.skipif(st is None, reason="needs scipy (reference implementation)")

R = np.random.default_rng(0)


def _accumulator(path):
    ea = EventAccumulator(path, size_guidance={"tensors": 0, "images": 0, "histograms": 0, "scalars": 0})
    ea.Reload()
    return ea


def _decode_png(data):
    """Minimal PNG decoder (filter type 0 rows) to check encode_png independently of TensorBoard."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, w, h, c = 8, b"", 0, 0, 1
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        assert struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0] == zlib.crc32(kind + body) & 0xFFFFFFFF
        if kind == b"IHDR":
            w, h, _, color = struct.unpack(">IIBB", body[:10])
            c = {0: 1, 2: 3, 6: 4}[color]
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    rows = [raw[y * (w * c + 1) + 1:(y + 1) * (w * c + 1)] for y in range(h)]
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(h, w, c)


# --------------------------------------------------------------------------- #
# TensorBoard
# --------------------------------------------------------------------------- #
def test_crc32c_and_png():
    assert crc32c(b"123456789") == 0xE3069283  # standard check value
    img = R.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    np.testing.assert_array_equal(_decode_png(encode_png(img)), img)
    np.testing.assert_array_equal(_decode_png(encode_png(img.transpose(2, 0, 1))), img)  # CHW input
    grey = _decode_png(encode_png(np.full((2, 3), 0.5)))
    assert grey.shape == (2, 3, 1) and grey[0, 0, 0] == 128


@needs_tb
def test_summary_writer_is_readable_by_tensorboard(tmp_path):
    with SummaryWriter(str(tmp_path)) as w:
        for s in range(4):
            w.add_scalar("loss/train", 1.0 / (s + 1), s)
        w.add_scalars({"acc": 0.5, "f1": 0.25}, step=2, prefix="val/")
        w.add_histogram("w", R.standard_normal(500), 1)
        w.add_text("notes", "multi\nline **md**", 1)
        w.add_image("img", R.random((3, 6, 9)), 2)
    with pytest.raises(ValueError):
        w.add_scalar("x", 1.0)
    ea = _accumulator(str(tmp_path))
    assert [(e.step, round(e.value, 6)) for e in ea.Scalars("loss/train")] == [(0, 1.0), (1, 0.5), (2, 0.333333),
                                                                             (3, 0.25)]
    assert ea.Scalars("val/f1")[0].value == 0.25
    h = ea.Histograms("w")[0].histogram_value
    assert h.num == 500 and sum(h.bucket) == 500
    assert ea.Tensors("notes")[0].tensor_proto.string_val == [b"multi\nline **md**"]
    im = ea.Images("img")[0]
    assert (im.width, im.height) == (9, 6)


# --------------------------------------------------------------------------- #
# experiment tracking
# --------------------------------------------------------------------------- #
def _fit_toy(callbacks, epochs=3):
    ax.manual_seed(0)
    x = R.standard_normal((64, 3)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    model = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 2))
    trainer = Trainer(model, ax.optim.Adam(model.parameters(), lr=1e-2), nn.CrossEntropyLoss(), metrics=["accuracy"],
                      callbacks=callbacks, verbose=0)
    trainer.fit(DataLoader(TensorDataset(x, y), batch_size=16), epochs=epochs)
    return model, x


def test_tracker_runs_metrics_artifacts_and_queries(tmp_path):
    tracker = Tracker(str(tmp_path / "exp"))
    for lr in (0.1, 0.01):
        with tracker.start_run("toy", name=f"lr={lr}", params={"lr": lr, "arr": np.float32(2.0)}, tags={"a": 1}) as run:
            model, x = _fit_toy([TrackingCallback(run, log_batches_every=2)])
            run.log_metric("final", lr * 10)
            path = run.log_model(model, x[:1], dynamic_batch=True)
            run.log_artifact(b"notes", "notes.txt")
    assert ax.load_model(path).run(x[:3]).shape == (3, 2)
    runs = tracker.list_runs("toy")
    assert len(runs) == 2 and all(r["status"] == "FINISHED" for r in runs)
    assert runs[0]["params"]["arr"] == 2.0 and runs[0]["environment"]["numpy"] == np.__version__
    assert {"loss", "accuracy", "batch_loss", "final"} <= set(runs[0]["metrics"])
    assert len(Tracker.read_metrics(runs[0]["path"], "loss")) == 3
    assert tracker.best_run("toy", "final", mode="max")["params"]["lr"] == 0.1
    table = tracker.compare("toy", ["final"], params=["lr"])
    assert "| lr=0.1 | FINISHED | 0.1 | 1 |" in table
    with pytest.raises(RuntimeError):
        with tracker.start_run("toy", name="broken"):
            raise RuntimeError("boom")
    assert {r["name"]: r["status"] for r in tracker.list_runs("toy")}["broken"] == "FAILED"
    with pytest.raises(ValueError):
        tracker.start_run("../escape")
    assert tracker.get_run(runs[0]["run_id"])["name"] == runs[0]["name"]


@needs_tb
def test_tensorboard_callback_and_run_mirror(tmp_path):
    _fit_toy([TensorBoardCallback(str(tmp_path / "tb"), histograms=True)])
    ea = _accumulator(str(tmp_path / "tb"))
    assert len(ea.Scalars("loss")) == 3 and "0.weight" in ea.Tags()["histograms"]
    run = Tracker(str(tmp_path / "exp")).start_run("x", params={"p": 1}, tensorboard=True)
    run.log_metric("m", 0.5, 0)
    run.end()
    ea = _accumulator(os.path.join(run.path, "tensorboard"))
    assert ea.Scalars("m")[0].value == 0.5 and "hparams" in ea.Tags()["tensors"]


# --------------------------------------------------------------------------- #
# model registry
# --------------------------------------------------------------------------- #
def test_registry_versions_stages_history_and_integrity(tmp_path):
    model, x = _fit_toy([], epochs=1)
    reg = ModelRegistry(str(tmp_path / "reg"))
    v1 = reg.register("clf", model, example_inputs=x[:1], metrics={"acc": 0.8}, run_id="r1", description="first")
    onnx_path = str(tmp_path / "m.onnx")
    ax.onnx.export(model, x[:1], onnx_path, dynamic_batch=True)
    v2 = reg.register("clf", onnx_path, metrics={"acc": 0.9}, stage="staging")
    v3 = reg.register("clf", ax.export(model, x[:1], dynamic_batch=True), metrics={"acc": 0.85})
    assert (v1, v2, v3) == (1, 2, 3) and reg.list_models() == ["clf"]
    assert reg.get("clf")["version"] == 3 and reg.get("clf", stage="staging")["artifact"] == "model.onnx"
    reg.transition("clf", 1, "production")
    reg.transition("clf", 2, "production")  # archives version 1
    stages = {m["version"]: m["stage"] for m in reg.list_versions("clf")}
    assert stages == {1: "archived", 2: "production", 3: "none"}
    sess = reg.load("clf", stage="production")
    np.testing.assert_allclose(sess.run(x[:4]), reg.load("clf", version=1).run(x[:4]), rtol=1e-5, atol=1e-6)
    assert reg.best_version("clf", "acc")["version"] == 2
    reg.update_metadata("clf", 3, metrics={"latency_ms": 1.5}, tags={"owner": "me"})
    assert reg.get("clf", 3)["metrics"] == {"acc": 0.85, "latency_ms": 1.5}
    events = [(e["event"], e["version"]) for e in reg.history("clf")]
    assert events[:3] == [("registered", 1), ("registered", 2), ("stage", 2)] and ("stage", 1) in events
    with pytest.raises(RuntimeError, match="production"):
        reg.delete_version("clf", 2)
    reg.delete_version("clf", 3)
    assert [m["version"] for m in reg.list_versions("clf")] == [1, 2]
    with open(reg.model_path("clf", 1), "ab") as f:  # tampering is detected
        f.write(b"x")
    with pytest.raises(RuntimeError, match="SHA-256"):
        reg.load("clf", version=1)
    with pytest.raises(KeyError):
        reg.get("clf", stage="staging")
    with pytest.raises(ValueError):
        reg.register("../x", onnx_path)


def test_registry_serves_through_model_repository(tmp_path):
    from axyvora.serving import ModelClient, ModelServer

    model, x = _fit_toy([], epochs=1)
    reg = ModelRegistry(str(tmp_path / "reg"))
    reg.register("clf", model, example_inputs=x[:1])
    reg.register("clf", model, example_inputs=x[:1], stage="production")
    with ModelServer(repository=reg.root, port=0) as server:  # the registry is a valid serving repository
        assert sorted(server.models["clf"].versions) == ["1", "2"]
    target = reg.export_serving_repository(str(tmp_path / "serve"))
    with ModelServer(repository=target, port=0) as server:
        assert list(server.models["clf"].versions) == ["2"]
        out = ModelClient(server.url).predict("clf", x[:3])["output"]
    with ax.no_grad():
        np.testing.assert_allclose(out, model(ax.tensor(x[:3])).numpy(), rtol=1e-5, atol=1e-5)


def test_best_run_and_best_version_skip_diverged_models(tmp_path):
    """NaN compares false with everything, so min() and max() returned it whenever it came first."""
    tracker = Tracker(str(tmp_path / "exp"))
    for name, losses in (("diverged", [0.1, np.nan]), ("good", [0.5, 0.2]), ("ok", [0.9, 0.4]), ("inf", [np.inf])):
        with tracker.start_run("toy", name=name) as run:
            for step, v in enumerate(losses):
                run.log_metric("loss", v, step)
    assert tracker.best_run("toy", "loss")["name"] == "good"
    assert tracker.best_run("toy", "loss", mode="max")["name"] == "inf"
    with tracker.start_run("bad") as run:
        run.log_metric("loss", np.nan)
    assert tracker.best_run("bad", "loss") is None
    reg = ModelRegistry(str(tmp_path / "reg"))
    program = ax.export(nn.Linear(2, 1), ax.ones((1, 2)))
    for acc in (np.nan, 0.9, 0.5):
        reg.register("m", program, metrics={"acc": acc, "nan": np.nan})
    assert reg.best_version("m", "acc")["version"] == 2
    assert reg.best_version("m", "acc", mode="min")["version"] == 3
    with pytest.raises(ValueError, match="mode"):  # any other text used to mean "min"
        reg.best_version("m", "acc", mode="maximum")
    with pytest.raises(KeyError, match="no version"):
        reg.best_version("m", "nan")


def test_a_damaged_file_does_not_hide_the_other_runs(tmp_path):
    tracker = Tracker(str(tmp_path))
    for name in ("a", "b", "c"):
        with tracker.start_run("toy", name=name) as run:
            run.log_metric("loss", 1.0, 0)
            run.log_histogram("w", np.arange(4.0), 0)
    a, b, c = (r["path"] for r in sorted(tracker.list_runs("toy"), key=lambda r: r["name"]))
    for file in ("metrics.jsonl", "histograms.jsonl"):  # the process was killed while it wrote its last line
        with open(os.path.join(a, file), "a", encoding="utf-8") as f:
            f.write('{"key": "loss", "val')
    assert [r["metrics"] for r in tracker.list_runs("toy")] == [{"loss": 1.0}] * 3  # no warning either
    assert len(Tracker.read_histograms(a, "w")) == 1
    with open(os.path.join(b, "metrics.jsonl"), "ab") as f:  # damage in the middle of the file is worth a warning
        f.write(b'\xff\xfe{"key"\n17\n{"key": "loss", "value": 0.5, "step": 1, "time": 0.0}\n')
    with pytest.warns(UserWarning, match=r"metrics\.jsonl: skipped 2 damaged line"):
        assert Tracker.read_metrics(b, "loss") == [(0, 1.0), (1, 0.5)]
    with open(os.path.join(c, "meta.json"), "w", encoding="utf-8"):
        pass  # empty after a power cut
    with pytest.warns(UserWarning) as caught:
        assert sorted(r["name"] for r in tracker.list_runs("toy")) == ["a", "b"]
    assert sorted("meta.json is damaged" in str(w.message) for w in caught) == [False, True]  # and b's metrics


def test_logging_steps_from_numpy_and_after_the_end(tmp_path):
    run = Tracker(str(tmp_path)).start_run("toy")
    for step in np.arange(2):
        run.log_metric("loss", np.float32(0.5), step)
        run.log_histogram("w", np.arange(4.0), step)
    run.end()
    assert run.metric_history("loss") == [(0, 0.5), (1, 0.5)]
    for log in (lambda: run.log_metric("loss", 1.0), lambda: run.log_histogram("w", np.ones(3))):
        with pytest.raises(ValueError, match="has ended"):
            log()


def test_a_metric_above_the_float32_range_does_not_stop_training(tmp_path):
    """TensorBoard files hold float32, so packing 1e39 raised OverflowError in the middle of a fit."""
    from axyvora.onnx._proto import decode

    with Tracker(str(tmp_path)).start_run("toy", tensorboard=True) as run:
        for step, v in enumerate((1e39, -1e39, 3e38, float("nan"))):
            run.log_metric("loss", v, step)
    assert [v for _, v in run.metric_history("loss")][:3] == [1e39, -1e39, 3e38]
    data, pos, values = open(run.writer.path, "rb").read(), 0, []
    while pos < len(data):
        n = struct.unpack("<Q", data[pos:pos + 8])[0]
        summary = decode("tb.Event", data[pos + 12:pos + 12 + n]).get("summary")
        values += [v["simple_value"] for v in summary["value"]] if summary else []
        pos += 16 + n
    np.testing.assert_array_equal(values, np.array([np.inf, -np.inf, 3e38, np.nan], dtype=np.float32))


@pytest.mark.skipif(os.name == "nt", reason="Windows has no permission bits")
def test_registered_versions_are_readable_by_other_accounts(tmp_path):
    """A model server often runs under its own account; folders used to be 0700 whatever the umask."""
    old = os.umask(0o022)
    try:
        reg = ModelRegistry(str(tmp_path / "reg"))
        v = reg.register("m", ax.export(nn.Linear(2, 1), ax.ones((1, 2))))
    finally:
        os.umask(old)
    folder = os.path.dirname(reg.model_path("m", v))
    assert os.stat(folder).st_mode & 0o777 == 0o755
    assert all(os.stat(os.path.join(folder, f)).st_mode & 0o777 == 0o644 for f in os.listdir(folder))


def test_two_processes_register_at_once(tmp_path, monkeypatch):
    """The other process takes the version number between this one's look at the folder and its rename."""
    program = ax.export(nn.Linear(2, 1), ax.ones((1, 2)))
    mine, other = ModelRegistry(str(tmp_path)), ModelRegistry(str(tmp_path))
    rename = os.rename

    def late(src, dst):
        monkeypatch.setattr(os, "rename", rename)
        assert other.register("m", program, metrics={"who": 1}) == 1
        rename(src, dst)

    monkeypatch.setattr(os, "rename", late)
    assert mine.register("m", program, metrics={"who": 2}, params={"lr": np.float32(0.5)}) == 2
    assert [(m["version"], m["metrics"]["who"]) for m in mine.list_versions("m")] == [(1, 1.0), (2, 2.0)]
    assert mine.get("m", 2)["params"] == {"lr": 0.5}
    assert not [f for f in os.listdir(str(tmp_path / "m")) if f.startswith(".")]  # nothing left behind


def test_registry_with_foreign_folders_and_damaged_metadata(tmp_path):
    reg = ModelRegistry(str(tmp_path / "reg"))
    reg.register("m", ax.export(nn.Linear(2, 1), ax.ones((1, 2))), stage="production")
    os.makedirs(str(tmp_path / "reg" / ".git"))
    assert reg.list_models() == ["m"]
    assert os.listdir(reg.export_serving_repository(str(tmp_path / "serve"))) == ["m"]
    with open(str(tmp_path / "reg" / "m" / "1" / "meta.json"), "w", encoding="utf-8") as f:
        f.write('{"name": "m", "ver')
    with pytest.raises(RuntimeError, match=r"meta\.json is damaged"):  # never skipped: it may be the production one
        reg.get("m", stage="production")


# --------------------------------------------------------------------------- #
# drift detection
# --------------------------------------------------------------------------- #
@needs_scipy
def test_drift_statistics_match_scipy():
    for x in (0.3, 0.8, 1.2, 2.0):
        assert abs(drift_mod.kolmogorov_sf(x) - st.kstwobign.sf(x)) < 1e-12
    for df in (1, 4, 30):
        for x in (0.1, 2.0, 25.0, 120.0):
            assert abs(drift_mod.chi2_sf(x, df) - st.chi2.sf(x, df)) < 1e-12
    for n, m, shift in ((300, 200, 0.0), (1000, 1500, 0.2)):
        a, b = R.standard_normal(n), R.standard_normal(m) + shift
        d, p = drift_mod.ks_2samp(a, b)
        ref = st.ks_2samp(a, b, method="exact")
        assert abs(d - ref.statistic) < 1e-12 and abs(p - ref.pvalue) < 0.01


@needs_scipy
def test_chi2_test_matches_scipy_contingency_table():
    rng = np.random.default_rng(5)
    for k, n, m in ((2, 50, 70), (4, 2000, 800), (6, 300, 1200)):
        a, b = rng.integers(0, k, n), rng.integers(0, k, m)
        table = np.stack([np.bincount(a, minlength=k), np.bincount(b, minlength=k)])
        ref = st.chi2_contingency(table, correction=False)
        stat, p = drift_mod.chi2_test(a, b)
        assert abs(stat - ref.statistic) < 1e-9 and abs(p - ref.pvalue) < 1e-9


def test_categorical_drift_false_alarm_rate_is_nominal():
    """Both samples from one distribution: drift is flagged at about the significance level (5%).

    Testing against the reference *proportions* as if exact (the earlier implementation) flagged
    13.7% of such pairs at these sample sizes (2000 reference rows, 800 current rows)."""
    flagged = 0
    for seed in range(400):
        rng = np.random.default_rng(seed)
        det = DriftDetector({"cat": rng.integers(0, 4, 2000)})
        flagged += bool(det.detect({"cat": rng.integers(0, 4, 800)}).drifted)
    assert flagged / 400 < 0.09  # Binomial(400, 0.05): mean 20, sd 4.4
    stat, p = drift_mod.chi2_test(np.array(["x", "y", "x"]), np.array(["y", "z", "z", "y"]))  # unseen category
    assert stat > 0 and 0 < p < 1


def test_psi_and_detector():
    # own generator: the shared one's state depends on which earlier tests ran (SciPy-gated ones skip)
    rng = np.random.default_rng(2024)
    ref = rng.standard_normal(5000)
    assert drift_mod.psi(ref, rng.standard_normal(5000)) < 0.02
    assert drift_mod.psi(ref, rng.standard_normal(5000) + 1.0) > 0.2
    reference = {"a": rng.standard_normal(2000), "b": rng.uniform(0, 1, 2000), "cat": rng.integers(0, 4, 2000)}
    det = DriftDetector(reference)
    assert det.categorical == {"cat"}
    same = det.detect({"a": rng.standard_normal(800), "b": rng.uniform(0, 1, 800), "cat": rng.integers(0, 4, 800)})
    assert same.drifted == [] and not same.dataset_drift
    moved = det.detect({"a": rng.standard_normal(800) + 0.5, "b": rng.uniform(0, 1, 800),
                        "cat": rng.choice(4, 800, p=[0.7, 0.1, 0.1, 0.1])})
    assert moved.drifted == ["a", "cat"] and moved.dataset_drift
    assert moved.features["cat"]["test"] == "chi2" and moved.features["a"]["test"] == "ks"
    md = moved.to_markdown()
    assert "Dataset drift: yes" in md and "| a | numerical | ks |" in md
    det2 = DriftDetector(rng.standard_normal((100, 2)), feature_names=["x", "y"])
    assert set(det2.detect(rng.standard_normal((50, 2))).features) == {"x", "y"}
    with pytest.raises(ValueError):
        det.detect({"a": [1.0]})
    with pytest.raises(ValueError):
        DriftDetector(rng.standard_normal((5, 2, 2)))


def test_inference_monitor_on_live_server(tmp_path):
    from axyvora.serving import ModelClient, ModelServer

    model, x = _fit_toy([], epochs=1)
    path = str(tmp_path / "m.axm")
    ax.export(model, x[:1], path, dynamic_batch=True)
    ref_x = R.standard_normal((1000, 3)).astype(np.float32)
    with ax.no_grad():
        ref_out = {"output": model(ax.tensor(ref_x)).numpy()}
    mon = InferenceMonitor(ref_x, reference_outputs=ref_out, window=300, min_samples=200, report_interval=0)
    with ModelServer({"clf": path}, port=0, monitors={"clf": mon}) as server:
        c = ModelClient(server.url)
        assert c._request("GET", "/v1/models/clf/monitoring")["report"] is None  # too few samples yet
        for _ in range(10):
            c.predict("clf", R.standard_normal((30, 3)).astype(np.float32))
        rep = c._request("GET", "/v1/models/clf/monitoring")["report"]
        assert rep["dataset_drift"] is False and rep["n_current"] == 300
        for _ in range(10):
            c.predict("clf", (R.standard_normal((30, 3)) + [2.0, 0, 0]).astype(np.float32))
        rep = c._request("GET", "/v1/models/clf/monitoring")["report"]
        assert "input[0]" in rep["drifted_features"] and "input[1]" not in rep["drifted_features"]
        metrics = c.metrics()
        assert 'axyvora_drift_psi{model="clf",feature="input[0]"}' in metrics
        assert 'axyvora_monitor_samples_total{model="clf"} 600' in metrics
        with pytest.raises(Exception):
            c._request("GET", "/v1/models/missing/monitoring")


def test_features_that_go_missing_are_drift():
    """An all-NaN live feature made the whole report fail, and half of the values missing went unnoticed."""
    rng = np.random.default_rng(7)
    det = DriftDetector({"a": rng.standard_normal(500), "b": rng.standard_normal(500)})
    b = rng.standard_normal(200)
    half = np.where(np.arange(200) % 2, np.nan, rng.standard_normal(200))
    for a, missing in ((np.full(200, np.nan), 1.0), (half, 0.5)):
        rep = det.detect({"a": a, "b": b})
        assert rep.drifted == ["a"]
        assert rep.features["a"]["current_missing"] == missing and rep.features["b"]["current_missing"] == 0
        json.dumps(rep.to_dict(), allow_nan=False)  # GET .../monitoring sends it to JSON clients
        rep.to_markdown()
    # the same share of missing values on both sides is no drift, and neither is a column that never had values
    gaps = np.where(rng.random(2000) < 0.3, np.nan, rng.standard_normal(2000))
    det = DriftDetector({"gaps": gaps[:1000], "never": np.full(1000, np.nan)})
    assert det.detect({"gaps": gaps[1000:], "never": np.full(300, np.nan)}).drifted == []
    assert det.detect({"gaps": gaps[1000:], "never": np.zeros(300)}).drifted == ["never"]
    with pytest.raises(ValueError, match="no rows for feature 'gaps'"):
        det.detect({"gaps": [], "never": []})


def test_psi_of_discrete_features_counts_every_level():
    """The highest level shared a bin with the one below it, so a shift between the two gave a PSI of 0."""
    ref = np.repeat([0.0, 1.0, 2.0], 300)
    cur = np.concatenate([np.zeros(300), np.ones(500), np.full(100, 2.0)])
    expected = sum((q - 1 / 3) * np.log(q * 3) for q in (3 / 9, 5 / 9, 1 / 9))
    assert drift_mod.psi(ref, cur) == pytest.approx(expected)
    assert drift_mod.psi(ref, cur, categorical=True) == pytest.approx(expected)


def test_small_live_samples_are_not_drift():
    """The PSI of 100 rows is above 0.2 by chance alone in one of five features (reference of 200 rows)."""
    rng = np.random.default_rng(5)
    flagged = [DriftDetector(rng.standard_normal((200, 5))).detect(rng.standard_normal((100, 5))).drifted
               for _ in range(200)]
    # nominal: at most 5% of the reports have a false alarm (KS), at most 10% with the PSI rule on top;
    # 200 reports, so 3 standard deviations are 6.4 points. It was 64%.
    assert np.mean([bool(f) for f in flagged]) < 0.10 + 0.064
    moved = DriftDetector(rng.standard_normal((200, 5))).detect(rng.standard_normal((100, 5)) + [1, 0, 0, 0, 0])
    assert moved.drifted == ["f0"]


def test_columns_with_none(tmp_path):
    """pandas gives object arrays for text and nullable columns with missing values."""
    det = DriftDetector({"city": np.array(["x", "y", None, "x"] * 50, dtype=object),
                         "age": np.array([31.0, None, 45, 28.5] * 50, dtype=object)})
    assert det.categorical == {"city"}  # numbers with gaps are measurements, not 200 categories
    same = det.detect({"city": np.array(["x", None, "y", "x"] * 20, dtype=object),
                       "age": np.array([28.5, 31.0, None, 45] * 20, dtype=object)})
    assert same.drifted == [] and same.features["age"]["reference_missing"] == 0.25
    gone = det.detect({"city": np.array([None] * 80, dtype=object), "age": np.array([31.0] * 80)})
    assert gone.drifted == ["city", "age"]
    # float categories: NaN is one category and has its share
    a, b = np.array([1.0, np.nan] * 50), np.array([1.0, 1.0, 1.0, np.nan] * 25)
    assert drift_mod.psi(a, b, categorical=True) == pytest.approx(0.25 * np.log(1.5) - 0.25 * np.log(0.5))
    assert drift_mod.js_distance(a, a) == 0 and 0 < drift_mod.js_distance(a, b) < 1


def test_monitor_reports_and_metrics_survive_missing_features():
    rng = np.random.default_rng(3)
    mon = InferenceMonitor(rng.standard_normal((300, 2)), window=200, min_samples=20, report_interval=0)
    live = rng.standard_normal((200, 2))
    live[:, 1] = np.nan
    mon.observe({"input": live})
    assert mon.report().drifted == ["input[1]"]
    lines = mon.prometheus('a"b')
    assert 'axyvora_drift_p_value{model="a\\"b",feature="input[1]"} 0' in lines
    assert not any("nan" in line.rsplit(" ", 1)[1] for line in lines)


def test_a_monitor_that_can_never_report_says_so():
    ref = np.random.default_rng(0).standard_normal((300, 2))
    with pytest.raises(ValueError, match="larger than window"):
        InferenceMonitor(ref, window=50)
    mon = InferenceMonitor(ref)
    with pytest.warns(UserWarning, match="Name the reference data like the model's inputs"):
        mon.observe({"features": ref[:5]})


# --------------------------------------------------------------------------- #
# evaluation reports
# --------------------------------------------------------------------------- #
def test_classification_report_and_calibration(tmp_path):
    y = np.array([0, 0, 1, 1, 2, 2, 2, 1])
    pred = np.array([0, 1, 1, 1, 2, 0, 2, 1])
    rep = evaluate_classification(y, pred, class_names=["a", "b", "c"], name="toy")
    assert rep.metrics["accuracy"] == 6 / 8
    pc = {c["class"]: c for c in rep.details["per_class"]}
    assert pc["b"]["precision"] == 3 / 4 and pc["b"]["recall"] == 1.0 and pc["c"]["recall"] == 2 / 3
    assert rep.details["confusion_matrix"][2] == [1, 0, 2]
    md, page = rep.to_markdown(), rep.to_html(str(tmp_path / "r.html"))
    assert "| **c** | 1 | 0 | 2 |" in md and "<table>" in page and os.path.exists(tmp_path / "r.html")
    assert json.loads(rep.to_json())["metrics"]["accuracy"] == 0.75
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.3, 0.7]])
    yb = np.array([0, 1, 1, 1])
    rb = evaluate_classification(yb, probs)
    assert rb.metrics["roc_auc"] == 1.0 and "ece" in rb.metrics and "log_loss" in rb.metrics
    # 2 samples at confidence 0.9 (1 correct) -> |0.5 - 0.9| = 0.4
    assert abs(expected_calibration_error([0, 1], [[0.9, 0.1], [0.9, 0.1]]) - 0.4) < 1e-12


def test_regression_report():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.5, 2.0, 2.5, 4.0])
    rep = evaluate_regression(y, p)
    assert rep.metrics["mae"] == 0.25 and abs(rep.metrics["rmse"] - np.sqrt(0.125)) < 1e-12
    assert rep.details["residuals"]["max_abs"] == 0.5
    assert "## Residuals" in rep.to_markdown()
