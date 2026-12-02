"""Trainer & callbacks, utilities, HTTP model server and CLI."""

import json
import os
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import cli
from axyvora.data import DataLoader, TensorDataset, datasets
from axyvora.serving import ModelClient, ModelServer
from axyvora.train import CSVLogger, EarlyStopping, ModelCheckpoint, Trainer


def moons_loaders(n=400):
    x, y = datasets.make_moons(n, noise=0.1, seed=0)
    tr = DataLoader(TensorDataset(x[:300], y[:300]), batch_size=32, shuffle=True)
    va = DataLoader(TensorDataset(x[300:], y[300:]), batch_size=64)
    return tr, va


def test_trainer_fit_evaluate_predict(tmp_path):
    ax.manual_seed(0)
    model = nn.MLP(2, [32, 32], 2)
    opt = ax.optim.Adam(model.parameters(), lr=0.01)
    sched = ax.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    ckpt = ModelCheckpoint(str(tmp_path / "best.axw"), monitor="val_accuracy")
    csv_path = str(tmp_path / "log.csv")
    trainer = Trainer(model, opt, nn.CrossEntropyLoss(), metrics=["accuracy"], scheduler=sched,
                      callbacks=[ckpt, CSVLogger(csv_path)], verbose=0, grad_clip_norm=5.0)
    tr, va = moons_loaders()
    hist = trainer.fit(tr, va, epochs=25)
    assert hist["val_accuracy"][-1] > 0.95
    assert hist["loss"][-1] < hist["loss"][0]
    assert opt.param_groups[0]["lr"] == pytest.approx(0.01 * 0.25)
    assert os.path.exists(ckpt.last_path)
    with open(csv_path) as f:
        assert len(f.readlines()) == 26
    res = trainer.evaluate(va)
    assert set(res) == {"loss", "accuracy"}
    preds = trainer.predict(ax.tensor(datasets.make_moons(10, seed=1)[0]))
    assert preds.shape == (10, 2)
    path = str(tmp_path / "trainer.axw")
    trainer.save(path)
    t2 = Trainer(nn.MLP(2, [32, 32], 2), ax.optim.Adam(nn.MLP(2, [32, 32], 2).parameters()), nn.CrossEntropyLoss(),
                 verbose=0)
    t2.optimizer = ax.optim.Adam(t2.model.parameters(), lr=0.5)
    t2.load(path)
    np.testing.assert_allclose(t2.predict(ax.tensor(datasets.make_moons(10, seed=1)[0])), preds, rtol=1e-6)


def test_early_stopping_restores_best_weights():
    model = nn.Linear(2, 2)
    opt = ax.optim.SGD(model.parameters(), lr=0.0)  # nothing improves
    es = EarlyStopping(monitor="val_loss", patience=2, verbose=False)
    trainer = Trainer(model, opt, nn.CrossEntropyLoss(), callbacks=[es], verbose=0)
    tr, va = moons_loaders()
    hist = trainer.fit(tr, va, epochs=50)
    assert len(hist["loss"]) == 3 and es.stopped_epoch == 2


def test_gradient_accumulation_matches_large_batch():
    x, y = datasets.make_moons(16, seed=0)
    ax.manual_seed(0)
    m1 = nn.Linear(2, 2)
    m2 = nn.Linear(2, 2)
    m2.load_state_dict(m1.state_dict())
    t1 = Trainer(m1, ax.optim.SGD(m1.parameters(), lr=0.5), nn.CrossEntropyLoss(), verbose=0)
    t2 = Trainer(m2, ax.optim.SGD(m2.parameters(), lr=0.5), nn.CrossEntropyLoss(), verbose=0, accumulation_steps=2)
    t1.fit((x, y), epochs=1, batch_size=16, shuffle=False)
    t2.fit((x, y), epochs=1, batch_size=8, shuffle=False)
    np.testing.assert_allclose(m1.weight.numpy(), m2.weight.numpy(), rtol=1e-5)


def test_summary_and_profiler():
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 8 * 8, 10))
    text = ax.utils.summary(model, input_size=(2, 1, 8, 8), print_fn=None)
    assert "Conv2d" in text and "[2, 10]" in text and f"{model.num_parameters():,}" in text
    with ax.utils.profile() as prof:
        model(ax.randn(2, 1, 8, 8)).sum().backward()
    assert "Conv2d" in prof.stats and "ConvTranspose2d" not in prof.stats  # input needs no grad
    assert "Conv2dWeightGrad" in prof.stats
    assert "calls" in prof.table()
    with ax.utils.Timer() as t:
        sum(range(1000))
    assert t.elapsed >= 0


@pytest.fixture()
def served(tmp_path):
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
    path = str(tmp_path / "m.axm")
    ax.export(model, ax.randn(2, 4), path, dynamic_batch=True, metadata={"task": "demo"})
    server = ModelServer({"demo": path}, port=0, max_batch_size=16, batch_timeout_ms=30,
                         max_body_bytes=4096).start()
    yield server, model, path
    server.shutdown()


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.read().decode()


def _post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_server_endpoints_and_errors(served):
    server, model, _ = served
    base = server.url
    assert _get(base + "/healthz") == (200, json.dumps({"status": "ok"}))
    assert _get(base + "/readyz")[0] == 200
    models = json.loads(_get(base + "/v1/models")[1])["models"]
    assert models[0]["name"] == "demo" and models[0]["inputs"][0]["shape"] == ["batch", 4]
    x = np.random.default_rng(0).standard_normal((3, 4)).astype(np.float32)
    code, res = _post(base + "/v1/models/demo:predict", {"inputs": x.tolist()})
    assert code == 200
    with ax.no_grad():
        ref = model(ax.tensor(x)).numpy()
    np.testing.assert_allclose(np.array(res["outputs"]["output"]), ref, rtol=1e-5, atol=1e-6)
    code, res = _post(base + "/v1/models/demo/predict", {"instances": x.tolist()})
    assert code == 200 and len(res["predictions"]) == 3
    code, res = _post(base + "/v1/models/demo:predict", {"inputs": [[1.0, 2.0]]})
    assert code == 400 and "axis 1" in res["error"]["message"]
    code, res = _post(base + "/v1/models/missing:predict", {"inputs": [[1.0] * 4]})
    assert code == 404
    code, res = _post(base + "/v1/models/demo:predict", {"wrong": 1})
    assert code == 400
    code, res = _post(base + "/v1/models/demo:predict", {"inputs": np.zeros((200, 4)).tolist()})
    assert code == 413
    req = urllib.request.Request(base + "/v1/models/demo:predict", data=b"{not json", method="POST")
    with pytest.raises(urllib.error.HTTPError) as ei:
        urllib.request.urlopen(req, timeout=10)
    assert ei.value.code == 400
    metrics = _get(base + "/metrics")[1]
    assert 'axyvora_requests_total{model="demo",code="200"} 2' in metrics
    assert "axyvora_request_latency_seconds_bucket" in metrics


def test_server_micro_batches_concurrent_requests(served):
    server, model, _ = served
    client = ModelClient(server.url)
    assert client.health() and client.metadata("demo")["metadata"] == {"task": "demo"}
    rng = np.random.default_rng(1)
    xs = [rng.standard_normal((1 + i % 3, 4)).astype(np.float32) for i in range(24)]
    results = [None] * len(xs)
    barrier = threading.Barrier(len(xs))

    def worker(i):
        barrier.wait()
        results[i] = client.predict("demo", xs[i])["output"]

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(xs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with ax.no_grad():
        for x, r in zip(xs, results):
            np.testing.assert_allclose(r, model(ax.tensor(x)).numpy(), rtol=1e-5, atol=1e-6)
    hist = server.metrics.batch["demo"]
    assert hist.n < len(xs)  # requests were merged into fewer batches
    assert hist.total == sum(len(x) for x in xs)


def test_cli_commands(served, tmp_path, capsys):
    _, model, path = served
    assert cli.main(["info"]) == 0
    assert json.loads(capsys.readouterr().out)["axyvora"] == ax.__version__
    assert cli.main(["inspect", path]) == 0
    out = capsys.readouterr().out
    assert "inputs:" in out and "Linear" in out
    x = np.ones((2, 4), dtype=np.float32)
    np.save(tmp_path / "x.npy", x)
    assert cli.main(["predict", path, "--input", str(tmp_path / "x.npy")]) == 0
    pred = json.loads(capsys.readouterr().out)["output"]
    with ax.no_grad():
        np.testing.assert_allclose(pred, model(ax.tensor(x)).numpy(), rtol=1e-5)
    assert cli.main(["benchmark", path, "--iters", "5", "--warmup", "1", "--batch-size", "8"]) == 0
    bench = json.loads(capsys.readouterr().out)
    assert bench["batch_size"] == 8 and bench["p50_ms"] > 0
    assert cli.main([]) == 1
