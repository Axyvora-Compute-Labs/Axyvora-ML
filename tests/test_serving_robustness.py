"""What ordinary and hostile clients do to a production server: concurrency, bad requests, overload, shutdown."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import axyvora as ax
from axyvora import nn
from axyvora.deploy import InferenceSession, export
from axyvora.serving import ModelClient, ModelServer
from axyvora.serving import _http as http_limits
from axyvora.serving.registry import Unavailable
from axyvora.serving.server import ServedModel


class _Net(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.lin, self.head = nn.Linear(4, 3), head

    def forward(self, x):
        return self.head(self.lin(x))


class _Ids(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(10, 4)

    def forward(self, ids):
        return self.emb(ids).mean(1)


def _session(head=lambda y: y):
    return InferenceSession(export(_Net(head).eval(), np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32),
                                   dynamic_batch=True))


HEADS = {
    "rows": (lambda y: ax.softmax(y, axis=-1), True),
    "scalar": (lambda y: (y, (y * y).mean()), False),
    "similarity": (lambda y: y @ y.transpose(1, 0), False),
    "centred": (lambda y: y - y.mean(0, keepdims=True), False),
    "in-batch rank": (lambda y: ax.softmax(y, axis=0), False),
}


def _parallel(calls):
    """Run the calls at the same moment; returns their results or exceptions."""
    out, gate = [None] * len(calls), threading.Barrier(len(calls))

    def run(i):
        gate.wait()
        try:
            out[i] = calls[i]()
        except Exception as e:  # noqa: BLE001
            out[i] = e

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(calls))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out


def _request(server, method, path, body=None, headers=None, timeout=10):
    conn = http.client.HTTPConnection(*server.address, timeout=timeout)
    try:
        conn.request(method, path, body if isinstance(body, (bytes, type(None))) else json.dumps(body), headers or {})
        r = conn.getresponse()
        return r.status, r.read(), {k.lower(): v for k, v in r.getheaders()}
    finally:
        conn.close()


def _raw(server, data, timeout=5.0):
    with socket.create_connection(server.address, timeout=timeout) as s:
        s.sendall(data)
        out = b""
        while True:
            piece = s.recv(65536)
            if not piece:
                return out
            out += piece


BODY = b'{"inputs": [[1, 2, 3, 4]]}'


def _post(extra, body=BODY, path=b"/v1/models/m:predict"):
    return b"POST " + path + b" HTTP/1.1\r\nHost: x\r\n" + extra + b"\r\n" + body


@pytest.fixture(scope="module")
def server():
    ids = InferenceSession(export(_Ids().eval(), np.zeros((2, 5), np.int64), dynamic_batch=True))
    with ModelServer({"m": _session(), "ids": ids}, port=0, batch_timeout_ms=30, access_log=False) as srv:
        yield srv


# -- batching ---------------------------------------------------------------- #
@pytest.mark.parametrize("head", HEADS)
def test_concurrent_requests_get_the_answers_they_get_alone(head):
    fn, independent = HEADS[head]
    sess = _session(fn)
    assert sess.rows_independent() is independent
    model = ServedModel("m", sess, batch_timeout_ms=30)
    xs = [np.random.default_rng(i).normal(size=(1 + i % 2, 4)).astype(np.float32) for i in range(6)]
    try:
        for x, got in zip(xs, _parallel([lambda x=x: model.predict({"input": x}) for x in xs])):
            for name, want in sess.run_dict({"input": x}).items():
                assert got[name].shape == want.shape
                np.testing.assert_allclose(got[name], want, rtol=1e-4, atol=1e-5)
    finally:
        model.close()


class _With(nn.Module):
    def __init__(self, fn, **modules):
        super().__init__()
        self.fn = fn
        for name, module in modules.items():
            setattr(self, name, module)

    def forward(self, *args):
        return self.fn(self, *args)


def _encoder(batch_first):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(16, 2, 32, batch_first=batch_first), 1)


ARCHITECTURES = {
    "transformer": (lambda: _encoder(True), (2, 6, 16), True),
    "transformer, sequence first": (lambda: _encoder(False), (2, 6, 16), False),  # axis 0 is not the batch
    "cnn": (lambda: nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                                  nn.Linear(36, 5)), (2, 3, 8, 8), True),
    "lstm": (lambda: _With(lambda s, x: s.rnn(x)[0], rnn=nn.LSTM(4, 6, batch_first=True)), (2, 5, 4), True),
    "class index": (lambda: _With(lambda s, x: s.lin(x).argmax(-1), lin=nn.Linear(4, 5)), (2, 4), True),
    "running total": (lambda: _With(lambda s, x: ax.cumsum(x, axis=0)), (2, 4), False),
}


@pytest.mark.parametrize("name", ARCHITECTURES)
@pytest.mark.parametrize("optimize", [False, True])
def test_batching_is_kept_for_ordinary_architectures(name, optimize):
    build, shape, independent = ARCHITECTURES[name]
    x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    sess = InferenceSession(export(build().eval(), x, dynamic_batch=True), optimize=optimize)
    assert sess.rows_independent() is independent


def test_batchable_model_is_still_batched():
    model = ServedModel("m", _session(), batch_timeout_ms=100)
    x = np.ones((1, 4), np.float32)
    try:
        _parallel([lambda: model.predict({"input": x}) for _ in range(8)])
        assert model.metrics.batch["m"].n < 8
    finally:
        model.close()


def test_callable_without_a_row_axis_is_not_split():
    model = ServedModel("f", lambda feed: {"total": np.asarray(feed["input"]).sum()}, batch_timeout_ms=30)
    try:
        out = _parallel([lambda i=i: model.predict({"input": np.full((1, 2), i)}) for i in range(6)])
        assert [int(o["total"]) for o in out] == [0, 2, 4, 6, 8, 10]
    finally:
        model.close()


@pytest.mark.parametrize("wrong", [99, -1])
def test_a_bad_request_fails_alone(server, wrong):
    c = ModelClient(server.url)
    good, bad = [[1, 2, 3, 4, 5]], [[1, 2, 3, 4, wrong]]
    want = c.predict("ids", good)["output"]
    out = _parallel([lambda x=x: c.predict("ids", x) for x in (good, bad, good, good)])
    assert out[1].status == 400 and str(wrong) in str(out[1])
    tensor = {"name": "input", "shape": [1, 5], "datatype": "INT64", "data": bad[0]}
    assert _request(server, "POST", "/v2/models/ids/infer", {"inputs": [tensor]})[0] == 400
    for i in (0, 2, 3):
        np.testing.assert_allclose(out[i]["output"], want, rtol=1e-5)


def test_requests_with_inconsistent_rows_are_refused_not_merged():
    class Two(nn.Module):
        def forward(self, a, b):
            return a + b

    x = np.ones((2, 3), np.float32)
    model = ServedModel("two", InferenceSession(export(Two(), (x, x), dynamic_batch=True)), batch_timeout_ms=50)
    ones = {n: np.ones((n, 3), np.float32) for n in (2, 3)}
    try:
        out = _parallel([lambda a=a, b=b: model.predict({"input_0": ones[a], "input_1": ones[b]})
                         for a, b in ((2, 3), (3, 2))])
        assert all(isinstance(e, ValueError) for e in out), out
    finally:
        model.close()


def test_out_of_range_integers_are_refused():
    sess = InferenceSession(export(lambda x: x + x, np.zeros((2, 2), np.uint8)))
    with pytest.raises(ValueError, match="do not fit uint8"):
        sess.run(np.array([[1, 300], [0, 0]]))
    assert sess.run(np.array([[1, 100], [0, 0]]))[0, 1] == 200


# -- malformed requests -------------------------------------------------------- #
T = {"name": "input", "shape": [1, 4], "datatype": "FP32", "data": [1, 2, 3, 4]}


@pytest.mark.parametrize("body", [
    {"inputs": [{**T, "name": 5}, {**T, "name": "a"}]}, {"inputs": [{**T, "name": "zz"}]}, {"inputs": [5]},
    {"inputs": [{**T, "shape": [-1, -4]}]}, {"inputs": [{**T, "shape": [10 ** 30]}]}, {"inputs": [{**T, "shape": 4}]},
    {"inputs": [{**T, "data": [[1, 2], [3]]}]}, {"inputs": [{**T, "data": ["a", "b", "c", "d"]}]},
    {"inputs": [{**T, "datatype": "UINT8", "data": [1, 2, 3, 400]}]}, {"inputs": [{**T, "parameters": "x"}]},
    {"inputs": [T], "parameters": [1]}, {"inputs": [T], "outputs": [{}]}, {"inputs": [T, T]}, [], 7,
    b'{"inputs": ' + b"[" * 100_000 + b"]" * 100_000 + b"}", b"\xff\xfe", b"{",
], ids=lambda b: str(b)[:50])
def test_malformed_v2_requests_get_400_and_the_model_lives_on(server, body, caplog):
    status, data, _ = _request(server, "POST", "/v2/models/m/infer", body)
    assert status == 400 and json.loads(data)["error"]
    assert not caplog.records  # no traceback either
    assert _request(server, "POST", "/v1/models/m:predict", BODY)[0] == 200


def test_asking_for_an_output_the_model_lacks_is_an_error(server):
    status, data, _ = _request(server, "POST", "/v2/models/m/infer", {"inputs": [T], "outputs": [{"name": "typo"}]})
    assert status == 400 and "no outputs ['typo']; it has ['" in json.loads(data)["error"]


def test_replies_are_valid_json_even_for_nan(server):
    def strict(constant):
        raise AssertionError(constant)

    nan = {"inputs": [{**T, "data": [float("nan")] * 4}]}
    status, data, _ = _request(server, "POST", "/v2/models/m/infer", nan)
    assert status == 200 and json.loads(data, parse_constant=strict)["outputs"][0]["data"] == [None] * 3


@pytest.mark.parametrize("request_bytes, status", [
    (_post(b"Transfer-Encoding: chunked\r\nConnection: close\r\n", b"%x\r\n%s\r\n0\r\n\r\n" % (len(BODY), BODY)), 200),
    (_post(b"Content-Length: 5\r\nTransfer-Encoding: chunked\r\n", b"0\r\n\r\nGET /healthz HTTP/1.1\r\n\r\n"), 400),
    (_post(b"Content-Length: 26\r\nContent-Length: 3\r\n"), 400),
    (_post(b"Content-Length: +26\r\n"), 400),
    (_post(b"Content-Length: 2_6\r\n"), 400),
    (_post(b"Transfer-Encoding: chunked\r\n", b"zz\r\n"), 400),
    (_post(b"Transfer-Encoding: chunked\r\n", b"%x\n%s\r\n0\r\n\r\n" % (len(BODY), BODY)), 400),
    (_post(b"Transfer-Encoding: chunked\r\n", b"%x\r\n%s\n0\r\n\r\n" % (len(BODY), BODY)), 400),
    (_post(b"Transfer-Encoding: chunked\r\n", b"fffffff\r\n"), 413),
    (_post(b"Transfer-Encoding: gzip\r\n"), 400),
])
def test_body_framing(server, request_bytes, status):
    reply = _raw(server, request_bytes)
    assert reply.startswith(b"HTTP/1.1 %d " % status) and reply.count(b"HTTP/1.1 ") == 1  # then closed, not desynced


def test_truncated_body_is_an_error(server):
    with socket.create_connection(server.address, timeout=5) as s:
        s.sendall(_post(b"Content-Length: 500\r\n"))
        s.shutdown(socket.SHUT_WR)
        assert s.recv(65536).startswith(b"HTTP/1.1 400 ")


def test_head_probe_and_encoded_names():
    with ModelServer({"mod\u00e8le 1": {"b\u00eata": lambda f: f}}, port=0, access_log=False) as srv:
        status, data, headers = _request(srv, "HEAD", "/healthz")
        assert status == 200 and data == b"" and int(headers["content-length"]) > 0
        out = ModelClient(srv.url).predict("mod\u00e8le 1", [[1.0]], version="b\u00eata")
        assert out["input"].tolist() == [[1.0]]


def test_ipv6_address_and_escaped_metric_labels():
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        pytest.skip("no IPv6 on this machine")
    with ModelServer({'a"b\\c': lambda f: f}, host="::1", port=0, access_log=False) as srv:
        assert srv.url.startswith("http://[::1]:")
        assert ModelClient(srv.url).health()
        assert 'axyvora_model_versions_loaded{model="a\\"b\\\\c"} 1' in ModelClient(srv.url).metrics()


def test_metrics_do_not_grow_with_made_up_versions(server):
    before = len(_request(server, "GET", "/metrics")[1])
    for i in range(30):
        assert _request(server, "POST", f"/v1/models/m/versions/x{i}:predict", BODY)[0] == 404
    text = _request(server, "GET", "/metrics")[1].decode()
    assert len(text) < before + 4000 and 'version="x' not in text


@pytest.mark.parametrize("body, status", [([1], 400), (3, 400), ({"traffic": 5}, 400), ({"1": float("nan")}, 400),
                                          ({"1": float("inf")}, 400), ({"9": 1}, 400), ({"1": 1}, 200)])
def test_traffic_changes_are_validated(server, body, status):
    server.set_traffic("m", {"1": 0.5})
    assert _request(server, "PUT", "/v1/models/m/traffic", body)[0] == status
    assert server.models["m"].traffic == ({"1": 1.0} if status == 200 else {"1": 0.5})  # a mistake keeps the split


# -- limits -------------------------------------------------------------------- #
def _slow(gate):
    def f(feed):
        gate.wait(20)
        return feed

    return f


def test_overload_is_refused_with_retry_after():
    gate = threading.Event()
    with ModelServer({"f": _slow(gate)}, port=0, max_queue=2, max_batch_size=1, access_log=False) as srv:
        results = []
        threads = [threading.Thread(target=lambda: results.append(_request(srv, "POST", "/v1/models/f:predict",
                                                                           {"inputs": [[1]]}))) for _ in range(8)]
        [t.start() for t in threads]
        deadline = time.monotonic() + 10
        while len(results) < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert _request(srv, "GET", "/healthz")[0] == 200  # still observable
        gate.set()
        [t.join() for t in threads]
    codes = sorted(r[0] for r in results)
    assert codes == [200] * 3 + [503] * 5
    assert all(r[2]["retry-after"] for r in results if r[0] == 503)


def test_timed_out_requests_do_not_run():
    gate, ran = threading.Event(), []

    def f(feed):
        ran.append(int(feed["input"][0, 0]))
        gate.wait(20)
        return feed

    model = ServedModel("f", f, max_batch_size=1, request_timeout_s=0.2)
    out = _parallel([lambda i=i: model.predict({"input": np.array([[i]])}) for i in range(3)])
    assert all(type(e).__name__ == "RequestTimeout" for e in out)
    gate.set()
    model.close()
    assert len(ran) == 1
    with pytest.raises(Unavailable):
        model.predict({"input": np.array([[1]])})


def test_slow_senders_are_cut_off(monkeypatch):
    monkeypatch.setattr(http_limits, "HEADER_TIMEOUT_S", 0.5)
    monkeypatch.setattr("axyvora.serving.server.HEADER_TIMEOUT_S", 0.5)
    with ModelServer({"m": lambda f: f}, port=0, access_log=False) as srv:
        for start, reply in ((b"GET /healthz HT", b""), (_post(b"Content-Length: 400\r\n", b"{"), b"HTTP/1.1 408 ")):
            with socket.create_connection(srv.address, timeout=5) as s:
                s.sendall(start)
                t0, got = time.monotonic(), b""
                s.settimeout(0.1)
                while time.monotonic() - t0 < 5:  # a byte now and then does not extend the deadline
                    try:
                        s.sendall(b" ")
                        piece = s.recv(4096)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    if not piece:
                        break
                    got += piece
                assert time.monotonic() - t0 < 3 and got.startswith(reply)


@pytest.mark.parametrize("windows", [False, True])
def test_idle_connections_make_room_for_new_ones(windows, monkeypatch):
    if windows:  # as there: shutting a socket down does not wake the thread that reads from it
        monkeypatch.setattr(http_limits, "_WAKE_S", 0.25)
        monkeypatch.setattr(http_limits.socket, "SHUT_RDWR", 99)  # an error, which is ignored
    with ModelServer({"f": lambda f: f}, port=0, max_connections=8, access_log=False) as srv:
        idle = [socket.create_connection(srv.address, timeout=5) for _ in range(30)]
        try:
            for _ in range(20):
                assert _request(srv, "GET", "/healthz")[0] == 200
            deadline = time.monotonic() + 3  # their threads close them
            while len(srv.httpd.connections) > 12 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(srv.httpd.connections) <= 12
        finally:
            [s.close() for s in idle]


def test_large_bodies_share_a_memory_budget():
    with ModelServer({"f": lambda f: f}, port=0, access_log=False) as srv:
        srv._max_held = 1000
        assert _request(srv, "POST", "/v1/models/f:predict", b" " * 2000)[0] == 503
        assert _request(srv, "POST", "/v1/models/f:predict", {"inputs": [[1]]})[0] == 200
        deadline = time.monotonic() + 5
        while srv._body_bytes and time.monotonic() < deadline:
            time.sleep(0.01)
        assert srv._body_bytes == 0


# -- shutdown -------------------------------------------------------------------- #
def test_shutdown_answers_everything_accepted():
    def f(feed):
        time.sleep(0.1)
        return feed

    srv = ModelServer({"f": f}, port=0, max_batch_size=1, access_log=False).start()
    results = []
    threads = [threading.Thread(target=lambda: results.append(_request(srv, "POST", "/v1/models/f:predict",
                                                                       {"inputs": [[1]]})[0])) for _ in range(6)]
    [t.start() for t in threads]
    worker = srv.models["f"].versions["1"].worker
    deadline = time.monotonic() + 5
    while len(worker._waiting) + len(results) < 5 and time.monotonic() < deadline:
        time.sleep(0.005)
    srv.shutdown()
    [t.join() for t in threads]
    assert results == [200] * 6


def test_shutdown_does_not_wait_for_a_stuck_model():
    gate = threading.Event()
    models = {name: _slow(gate) for name in ("a", "b")}
    srv = ModelServer(models, port=0, drain_timeout_s=0.3, access_log=False).start()
    results = []
    threads = [threading.Thread(target=lambda n=n: results.append(_parallel([lambda: _request(
        srv, "POST", f"/v1/models/{n}:predict", {"inputs": [[1]]})])[0])) for n in models]
    [t.start() for t in threads]
    deadline = time.monotonic() + 5
    while sum(v.inflight for ep in srv.models.values() for v in ep.versions.values()) < 2 \
            and time.monotonic() < deadline:
        time.sleep(0.005)
    start = time.monotonic()
    srv.shutdown()
    took = time.monotonic() - start
    gate.set()
    [t.join() for t in threads]
    assert took < 5, took  # the time-out, not the time-out plus a wait for each model


def test_shutdown_before_start_returns():
    srv = ModelServer({"f": lambda f: f}, port=0)
    t = threading.Thread(target=srv.shutdown, daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive()


def test_unloading_a_version_never_drops_a_request():
    with ModelServer({"f": {"1": lambda f: f, "2": lambda f: f}}, port=0, access_log=False, batch_timeout_ms=0) as srv:
        ep, stop, errors = srv.models["f"], threading.Event(), []

        def client():
            while not stop.is_set():
                try:
                    ep.predict({"input": np.ones((1, 1))})
                except Exception as e:  # noqa: BLE001
                    errors.append(e)

        threads = [threading.Thread(target=client) for _ in range(4)]
        [t.start() for t in threads]
        for i in range(3, 40):
            srv.add_version("f", i, lambda f: f)
            srv.remove_version("f", i - 1)
        stop.set()
        [t.join() for t in threads]
        assert not errors


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_sigterm_drains_the_cli_server(tmp_path):
    path = str(tmp_path / "m.axm")
    export(_Net(lambda y: y).eval(), np.zeros((2, 4), np.float32), path=path, dynamic_batch=True)
    p = subprocess.Popen([sys.executable, "-m", "axyvora", "serve", f"m={path}", "--port", "0",
                          "--batch-timeout-ms", "700"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        port = int(p.stdout.readline().split("http://127.0.0.1:")[1].split()[0])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/healthz")  # the server is accepting
        conn.getresponse().read()
        conn.request("POST", "/v1/models/m:predict", BODY)  # waits 0.7 s for others to batch with
        time.sleep(0.2)
        p.send_signal(signal.SIGTERM)
        r = conn.getresponse()
        assert r.status == 200 and r.getheader("Connection") == "close"
        assert p.wait(10) == 0
    finally:
        p.kill()
        p.wait()


# -- repository ------------------------------------------------------------------ #
def test_broken_repository_files_do_not_stop_the_others(tmp_path, caplog):
    for name in ("a", "b"):
        os.makedirs(tmp_path / name / "1")
        export(_Net(lambda y: y).eval(), np.zeros((2, 4), np.float32), path=str(tmp_path / name / "1" / "model.axm"),
               dynamic_batch=True)
    (tmp_path / "a" / "traffic.json").write_text("[1]")
    os.makedirs(tmp_path / "a" / "2")
    (tmp_path / "a" / "2" / "model.axm").write_bytes(b"half a file")
    srv = ModelServer(repository=str(tmp_path), port=0)
    try:
        assert sorted(srv.models) == ["a", "b"] and list(srv.models["a"].versions) == ["1"]
        n = len([r for r in caplog.records if r.levelname == "ERROR"])
        for _ in range(3):
            assert srv.reload(retry_failed=False)["failed"] == ["a/2"]
        assert len([r for r in caplog.records if r.levelname == "ERROR"]) == n == 2  # logged once each
        good = (tmp_path / "b" / "1" / "model.axm").read_bytes()
        (tmp_path / "a" / "2" / "model.axm").write_bytes(good)
        assert srv.reload(retry_failed=False)["loaded"] == ["a/2"]
    finally:
        srv.shutdown()


# -- authentication ---------------------------------------------------------------- #
def test_every_route_checks_the_role():
    from axyvora.serving import APIKeyAuth

    auth = APIKeyAuth({"predict-key": ["predict"], "admin-key-1": ["predict", "admin"]})
    predict = [("GET", "/"), ("GET", "/v1/models"), ("GET", "/v1/models/m"), ("GET", "/v1/models/m/versions/1"),
               ("GET", "/v1/models/m/monitoring"), ("GET", "/v2"), ("GET", "/v2/models/m"), ("HEAD", "/v1/models"),
               ("GET", "/v2/models/m/ready"), ("POST", "/v1/models/m:predict"), ("POST", "/v2/models/m/infer"),
               ("POST", "/v1/models/%6d:predict"), ("GET", "/nothing")]
    admin = [("PUT", "/v1/models/m/traffic"), ("PUT", "/v1/models/m/default"), ("DELETE", "/v1/models/m/versions/7"),
             ("POST", "/v1/models/m:reload"), ("POST", "/v1/repository:reload")]
    with ModelServer({"m": lambda f: f}, port=0, auth=auth, access_log=False) as srv:
        def code(key, method, path):
            headers = {"X-API-Key": key} if key else {}
            return _request(srv, method, path, b"{}" if method in ("POST", "PUT") else None, headers)[0]

        for method, path in predict + admin:
            assert code(None, method, path) == 401 and code("wrong-key-1", method, path) == 401, (method, path)
        for method, path in predict:
            assert code("predict-key", method, path) not in (401, 403), (method, path)
        for method, path in admin:
            assert code("predict-key", method, path) == 403, (method, path)
            assert code("admin-key-1", method, path) not in (401, 403), (method, path)
        assert b"key-1" not in _request(srv, "GET", "/metrics")[1]


@pytest.mark.parametrize("option", ["--api-keys-file", "--admin-keys-file"])
def test_key_file_without_keys_does_not_disable_authentication(option, tmp_path, capsys):
    from axyvora.cli import main

    path = str(tmp_path / "m.axm")
    export(lambda x: x + 1, np.zeros((2, 4), np.float32), path=path)
    keys = tmp_path / "keys"
    keys.write_text("# to be filled in\n  # later\n\n")
    assert main(["serve", path, "--port", "0", option, str(keys)]) == 2
    assert "contains no API key" in capsys.readouterr().err


# -- gRPC ---------------------------------------------------------------------------- #
def test_grpc_errors_are_the_clients_or_the_servers():
    grpc = pytest.importorskip("grpc")
    from axyvora.serving import GrpcClient

    def broken(feed):
        raise RuntimeError("secret detail")

    ids = InferenceSession(export(_Ids().eval(), np.zeros((2, 5), np.int64), dynamic_batch=True))
    with ModelServer({"m": _session(), "ids": ids, "broken": broken}, port=0, grpc_port=0, access_log=False) as srv:
        c = GrpcClient(srv.grpc.address)
        x = np.ones((1, 4), np.float32)

        def failure(call):
            with pytest.raises(grpc.RpcError) as e:
                call()
            return e.value.code().name, e.value.details()

        assert failure(lambda: c.infer("nope", {"input": x}))[0] == "NOT_FOUND"
        assert failure(lambda: c.infer("m", {"input": x}, version="9"))[0] == "NOT_FOUND"
        assert failure(lambda: c.infer("m", {"wrong": x}))[0] == "INVALID_ARGUMENT"
        assert failure(lambda: c.infer("m", {"input": x[:, :3]}))[0] == "INVALID_ARGUMENT"
        for bad in (99, -1):
            assert failure(lambda bad=bad: c.infer("ids", {"input": np.full((1, 5), bad)}))[0] == "INVALID_ARGUMENT"
        assert failure(lambda: c.infer("broken", {"input": x})) == ("INTERNAL", "internal server error")
        for raw in (b"\xff" * 20, b"\x0a\xff\xff\xff\xff\x0f", b"\x0a\x01m\x2a\x03\x0a\x01x"):
            call = c.channel.unary_unary("/inference.GRPCInferenceService/ModelInfer")
            assert failure(lambda raw=raw, call=call: call(raw, timeout=5))[0] in ("INVALID_ARGUMENT", "NOT_FOUND")
        assert c.infer("m", {"input": x})["output"].shape == (1, 3)
        c.close()


def test_shutdown_with_a_stuck_grpc_call():
    grpc = pytest.importorskip("grpc")
    from axyvora.serving import GrpcClient

    gate, entered = threading.Event(), threading.Event()

    def stuck(feed):
        entered.set()
        gate.wait(20)
        return feed

    srv = ModelServer({"m": stuck}, port=0, grpc_port=0, drain_timeout_s=0.3, access_log=False).start()
    c = GrpcClient(srv.grpc.address)
    results = []
    thread = threading.Thread(target=lambda: results.extend(_parallel([lambda: c.infer("m", {"input": np.ones(1)})])))
    thread.start()
    assert entered.wait(5)
    start = time.monotonic()
    srv.shutdown()
    took = time.monotonic() - start
    gate.set()
    thread.join()
    c.close()
    assert took < 5, took
    assert isinstance(results[0], grpc.RpcError)
