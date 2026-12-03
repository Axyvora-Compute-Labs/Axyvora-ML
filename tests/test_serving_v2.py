"""Serving: versions, traffic splitting, hot reload, auth, KServe v2 REST + gRPC, access logs."""

import json
import logging
import os
import shutil
import threading
import time

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora.serving import APIKeyAuth, ModelClient, ModelRepository, ModelServer, ServerError

try:
    import grpc  # noqa: F401
except ImportError:  # pragma: no cover
    grpc = None
try:
    import tritonclient.grpc as tgrpc
    import tritonclient.http as thttp
except ImportError:  # pragma: no cover
    tgrpc = thttp = None
needs_grpc = pytest.mark.skipif(grpc is None, reason="needs grpcio (pip install axyvora-ml[grpc])")
needs_triton = pytest.mark.skipif(thttp is None or grpc is None,
                                  reason="needs tritonclient[grpc,http] (reference KServe v2 client)")

X = np.random.default_rng(0).standard_normal((3, 4)).astype(np.float32)


def _model(seed):
    ax.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).eval()


def _expected(m, x=X):
    with ax.no_grad():
        return m(ax.tensor(x)).numpy()


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    models = {v: _model(v) for v in (1, 2, 3)}
    paths = {}
    for v, m in models.items():
        p = str(d / f"m{v}.axm")
        ax.export(m, X[:1], p, dynamic_batch=True)
        paths[v] = p
    return models, paths


def _repo(tmp_path, paths, versions=(1,)):
    root = tmp_path / "repo"
    for v in versions:
        os.makedirs(root / "clf" / str(v), exist_ok=True)
        shutil.copy(paths[v], root / "clf" / str(v) / "model.axm")
    return root


# --------------------------------------------------------------------------- #
# versions and routing
# --------------------------------------------------------------------------- #
def test_versions_pinning_default_and_metadata(artifacts):
    models, paths = artifacts
    with ModelServer({"clf": {"1": paths[1], "2": paths[2]}}, port=0) as server:
        c = ModelClient(server.url)
        np.testing.assert_allclose(c.predict("clf", X)["output"], _expected(models[2]), rtol=1e-5, atol=1e-6)
        assert c.last_model_version == "2"  # default = highest version
        np.testing.assert_allclose(c.predict("clf", X, version="1")["output"], _expected(models[1]), rtol=1e-5,
                                   atol=1e-6)
        assert c.last_model_version == "1"
        meta = c.metadata("clf")
        assert [v["version"] for v in meta["versions"]] == ["1", "2"] and meta["default_version"] == "2"
        assert c.metadata("clf/versions/1")["version"] == "1"
        with pytest.raises(ServerError) as e:
            c.predict("clf", X, version="9")
        assert e.value.status == 404
        server.models["clf"].set_default("1")
        c.predict("clf", X)
        assert c.last_model_version == "1"


def test_weighted_traffic_split_and_sticky_routing(artifacts):
    _, paths = artifacts
    with ModelServer({"clf": {"1": paths[1], "2": paths[2]}}, port=0) as server:
        server.set_traffic("clf", {"1": 0.75, "2": 0.25})
        c = ModelClient(server.url)
        counts = {"1": 0, "2": 0}
        for _ in range(400):
            c.predict("clf", X[:1])
            counts[c.last_model_version] += 1
        assert 0.65 < counts["1"] / 400 < 0.85
        seen = set()
        for _ in range(20):
            c.predict("clf", X[:1], routing_key="user-42")
            seen.add(c.last_model_version)
        assert len(seen) == 1  # sticky
        keys = {f"user-{i}": None for i in range(200)}
        for k in keys:
            c.predict("clf", X[:1], routing_key=k)
            keys[k] = c.last_model_version
        assert 0.6 < sum(v == "1" for v in keys.values()) / 200 < 0.9
        with pytest.raises((KeyError, ValueError)):
            server.set_traffic("clf", {"7": 1.0})
        with pytest.raises(ValueError):
            server.set_traffic("clf", {"1": -1})
        server.set_traffic("clf", None)
        c.predict("clf", X[:1])
        assert c.last_model_version == "2"


def test_remove_version_drains_inflight_requests():
    started, release = threading.Event(), threading.Event()

    def slow(feed):
        started.set()
        release.wait(5)
        return {"output": feed["input"] * 2}

    with ModelServer({"m": {"1": slow, "2": lambda f: {"output": f["input"]}}}, port=0) as server:
        c = ModelClient(server.url)
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("y", c.predict("m", [[1.0]], version="1")["output"]))
        t.start()
        assert started.wait(5)
        remover = threading.Thread(target=server.remove_version, args=("m", "1"))
        remover.start()
        time.sleep(0.1)
        assert remover.is_alive()  # waiting for the in-flight request
        release.set()
        t.join(5)
        remover.join(5)
        np.testing.assert_allclose(result["y"], [[2.0]])
        assert list(server.models["m"].versions) == ["2"]


# --------------------------------------------------------------------------- #
# hot reload
# --------------------------------------------------------------------------- #
def test_repository_hot_reload_without_downtime(artifacts, tmp_path):
    models, paths = artifacts
    root = _repo(tmp_path, paths, versions=(1,))
    with ModelServer(repository=str(root), port=0, poll_interval=None) as server:
        c = ModelClient(server.url)
        np.testing.assert_allclose(c.predict("clf", X)["output"], _expected(models[1]), rtol=1e-5, atol=1e-6)
        errors, stop = [], threading.Event()

        def hammer():
            cl = ModelClient(server.url)
            while not stop.is_set():
                try:
                    cl.predict("clf", X[:1])
                except Exception as e:  # noqa: BLE001
                    errors.append(e)

        threads = [threading.Thread(target=hammer) for _ in range(4)]
        for t in threads:
            t.start()
        # add version 2
        os.makedirs(root / "clf" / "2")
        shutil.copy(paths[2], root / "clf" / "2" / "model.axm")
        assert server.reload()["loaded"] == ["clf/2"]
        c.predict("clf", X)
        assert c.last_model_version == "2"
        # replace version 2's file in place -> reloaded
        time.sleep(0.01)
        shutil.copy(paths[3], root / "clf" / "2" / "model.axm")
        os.utime(root / "clf" / "2" / "model.axm", (time.time() + 5, time.time() + 5))
        assert server.reload()["reloaded"] == ["clf/2"]
        np.testing.assert_allclose(c.predict("clf", X)["output"], _expected(models[3]), rtol=1e-5, atol=1e-6)
        # a broken new version does not take the endpoint down
        os.makedirs(root / "clf" / "3")
        (root / "clf" / "3" / "model.axm").write_bytes(b"not a model")
        rep = server.reload()
        assert rep["failed"] == ["clf/3"] and "clf/3" in server.repository.failures
        c.predict("clf", X)
        assert c.last_model_version == "2"
        shutil.rmtree(root / "clf" / "3")
        # remove version 2 -> traffic falls back to version 1
        shutil.rmtree(root / "clf" / "2")
        assert server.reload()["unloaded"] == ["clf/2"]
        c.predict("clf", X)
        assert c.last_model_version == "1"
        stop.set()
        for t in threads:
            t.join(5)
        assert errors == []
        assert "axyvora_model_reloads_total 1" in server.metrics.render()


def test_repository_traffic_file_and_polling(artifacts, tmp_path):
    _, paths = artifacts
    root = _repo(tmp_path, paths, versions=(1, 2))
    (root / "clf" / "traffic.json").write_text(json.dumps({"1": 1.0}))
    with ModelServer(repository=str(root), port=0, poll_interval=0.05) as server:
        c = ModelClient(server.url)
        c.predict("clf", X)
        assert c.last_model_version == "1" and server.models["clf"].traffic == {"1": 1.0}
        server.set_traffic("clf", {"2": 1.0})  # an API change survives later polls ...
        time.sleep(0.2)
        assert server.models["clf"].traffic == {"2": 1.0}
        (root / "clf" / "traffic.json").write_text(json.dumps({"1": 0.5, "2": 0.5}))  # ... until the file changes
        os.utime(root / "clf" / "traffic.json", (time.time() + 5, time.time() + 5))
        deadline = time.time() + 5
        while server.models["clf"].traffic != {"1": 0.5, "2": 0.5} and time.time() < deadline:
            time.sleep(0.02)
        assert server.models["clf"].traffic == {"1": 0.5, "2": 0.5}
        os.makedirs(root / "other" / "5")
        shutil.copy(paths[3], root / "other" / "5" / "model.axm")
        deadline = time.time() + 5
        while "other" not in server.models and time.time() < deadline:
            time.sleep(0.02)
        assert "other" in server.models
        c.predict("other", X)
        assert c.last_model_version == "5"


def test_repository_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        ModelRepository(str(tmp_path / "missing"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no models"):
        ModelServer(repository=str(tmp_path / "empty"), port=0)


# --------------------------------------------------------------------------- #
# authentication, admin API, access logs
# --------------------------------------------------------------------------- #
KEYS = {"predict-key-123": ["predict"], "admin-key-456": ["predict", "admin"]}


def test_api_key_auth_roles_and_public_probes(artifacts):
    _, paths = artifacts
    with ModelServer({"clf": {"1": paths[1], "2": paths[2]}}, port=0, auth=APIKeyAuth(KEYS)) as server:
        anon, user, admin = (ModelClient(server.url, api_key=k) for k in (None, "predict-key-123", "admin-key-456"))
        assert anon.health()  # probes are public
        for client, code in ((anon, 401), (ModelClient(server.url, api_key="wrong-key-000"), 401)):
            with pytest.raises(ServerError) as e:
                client.predict("clf", X)
            assert e.value.status == code
        user.predict("clf", X)
        with pytest.raises(ServerError) as e:
            user.set_traffic("clf", {"1": 1})
        assert e.value.status == 403
        admin.set_traffic("clf", {"1": 1})
        user.predict("clf", X)
        assert user.last_model_version == "1"
        admin.set_default_version("clf", "1")
        admin.unload_version("clf", "2")
        assert list(server.models["clf"].versions) == ["1"]
        with pytest.raises(ServerError) as e:
            admin.reload()
        assert e.value.status == 400  # no repository configured
        assert "axyvora_auth_failures_total 3" in server.metrics.render()


def test_api_key_validation():
    with pytest.raises(ValueError):
        APIKeyAuth({"short": ["predict"]})
    with pytest.raises(ValueError):
        APIKeyAuth({"long-enough-key": ["root"]})
    with pytest.raises(ValueError):
        APIKeyAuth({})


def test_access_log_and_version_metrics(artifacts, caplog):
    _, paths = artifacts
    def access_records():
        return [json.loads(r.getMessage()) for r in caplog.records if r.name == "axyvora.serving.access"]

    with ModelServer({"clf": paths[1]}, port=0, auth=APIKeyAuth(KEYS)) as server:
        with caplog.at_level(logging.INFO, logger="axyvora.serving.access"):
            ModelClient(server.url, api_key="predict-key-123").predict("clf", X)
            # the server writes the access log after sending the response, from its own thread
            deadline = time.monotonic() + 5.0
            while not access_records() and time.monotonic() < deadline:
                time.sleep(0.01)
        rec = access_records()[-1]
        assert rec["status"] == 200 and rec["model"] == "clf" and rec["version"] == "1" and rec["rows"] == 3
        assert rec["principal"] == "key-1" and "predict-key-123" not in json.dumps(rec)
        m = server.metrics.render()
        assert 'axyvora_requests_total{model="clf",code="200"} 1' in m
        assert 'axyvora_version_requests_total{model="clf",version="1",code="200"} 1' in m
        assert 'axyvora_model_versions_loaded{model="clf"} 1' in m


# --------------------------------------------------------------------------- #
# KServe v2 protocol: REST and gRPC (validated with Triton's official clients)
# --------------------------------------------------------------------------- #
@needs_triton
def test_kserve_v2_rest_with_tritonclient(artifacts):
    models, paths = artifacts
    with ModelServer({"clf": {"1": paths[1], "2": paths[2]}}, port=0) as server:
        host = server.url[len("http://"):]
        client = thttp.InferenceServerClient(host)
        assert client.is_server_live() and client.is_server_ready() and client.is_model_ready("clf")
        meta = client.get_model_metadata("clf")
        assert meta["inputs"][0] == {"name": "input", "datatype": "FP32", "shape": [-1, 4]}
        inp = thttp.InferInput("input", list(X.shape), "FP32")
        inp.set_data_from_numpy(X)
        res = client.infer("clf", [inp], model_version="1")
        np.testing.assert_allclose(res.as_numpy("output"), _expected(models[1]), rtol=1e-5, atol=1e-6)
        inp.set_data_from_numpy(X, binary_data=False)
        res = client.infer("clf", [inp])
        np.testing.assert_allclose(res.as_numpy("output"), _expected(models[2]), rtol=1e-5, atol=1e-6)
        assert res.get_response()["model_version"] == "2"
        out = thttp.InferRequestedOutput("output", binary_data=True)  # binary response tensors
        res = client.infer("clf", [inp], outputs=[out])
        np.testing.assert_allclose(res.as_numpy("output"), _expected(models[2]), rtol=1e-5, atol=1e-6)
        bad = thttp.InferInput("input", [2, 4], "FP32")
        bad.set_data_from_numpy(X[:2], binary_data=False)
        bad._raw_data = None
        bad._parameters.pop("binary_data_size", None)
        bad._data = [1.0, 2.0]  # wrong number of values
        with pytest.raises(Exception, match="do not match shape"):
            client.infer("clf", [bad])
        with pytest.raises(Exception, match="not found"):
            client.infer("missing", [inp])


@needs_triton
def test_kserve_v2_grpc_with_tritonclient(artifacts):
    models, paths = artifacts
    with ModelServer({"clf": {"1": paths[1], "2": paths[2]}}, port=0, grpc_port=0,
                     auth=APIKeyAuth(KEYS)) as server:
        md = {"authorization": "Bearer predict-key-123"}
        client = tgrpc.InferenceServerClient(server.grpc.address)
        assert client.is_server_live() and client.is_server_ready()
        assert client.is_model_ready("clf", headers=md)
        meta = client.get_model_metadata("clf", headers=md, as_json=True)
        assert meta["versions"] == ["1", "2"] and meta["inputs"][0]["datatype"] == "FP32"
        inp = tgrpc.InferInput("input", list(X.shape), "FP32")
        inp.set_data_from_numpy(X)
        for version, model in (("1", models[1]), ("", models[2])):
            res = client.infer("clf", [inp], model_version=version, headers=md)
            np.testing.assert_allclose(res.as_numpy("output"), _expected(model), rtol=1e-5, atol=1e-6)
        with pytest.raises(Exception) as e:
            client.infer("clf", [inp])  # no credentials
        assert "UNAUTHENTICATED" in str(e.value) or "unauth" in str(e.value).lower()
        with pytest.raises(Exception) as e:
            client.infer("nope", [inp], headers=md)
        assert "not found" in str(e.value)
        assert 'axyvora_version_requests_total{model="clf",version="2",code="200"} 1' in server.metrics.render()


@needs_grpc
def test_builtin_grpc_client_and_shared_batching(artifacts):
    from axyvora.serving import GrpcClient

    models, paths = artifacts
    with ModelServer({"clf": paths[1]}, port=0, grpc_port=0, batch_timeout_ms=20) as server:
        c = GrpcClient(server.grpc.address)
        assert c.is_server_live() and c.is_model_ready("clf")
        results = [None] * 12

        def call(i):
            results[i] = c.infer("clf", {"input": X[i % 3:i % 3 + 1]})["output"]

        threads = [threading.Thread(target=call, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        exp = _expected(models[1])
        for i, r in enumerate(results):
            np.testing.assert_allclose(r, exp[i % 3:i % 3 + 1], rtol=1e-5, atol=1e-6)
        assert server.metrics.batch["clf"].n < 12  # gRPC requests were micro-batched too
        out, version = c.infer("clf", {"input": X}, return_version=True)
        assert version == "1"
        c.close()


def test_cli_model_specs_with_versions(tmp_path):
    from axyvora.cli import _parse_models

    assert _parse_models(["a.axm", "clf=x.onnx", "clf:2=y.axm"]) == {"a": {"1": "a.axm"},
                                                                    "clf": {"1": "x.onnx", "2": "y.axm"}}
