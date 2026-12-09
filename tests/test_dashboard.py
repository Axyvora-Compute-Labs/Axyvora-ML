"""The live training dashboard: its JSON API (incremental reads, NaN, histograms, safety) and its page."""

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora.cli import build_parser
from axyvora.data import DataLoader, TensorDataset
from axyvora.tracking import Tracker, TrackingCallback, serve_dashboard, system_snapshot
from axyvora.tracking import dashboard as dash
from axyvora.train import Trainer


def _strict_json(raw: bytes):
    """Parse like a browser does: bare NaN / Infinity are errors."""
    def reject(name):
        raise ValueError(f"non-standard JSON constant {name}")
    return json.loads(raw, parse_constant=reject)


def _get(srv, path, **query):
    url = srv.url + path.lstrip("/") + ("?" + urllib.parse.urlencode(query) if query else "")
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def _api(srv, path, **query):
    status, ctype, body = _get(srv, path, **query)
    assert status == 200 and ctype == "application/json"
    return _strict_json(body)


@pytest.fixture
def served(tmp_path):
    tracker = Tracker(str(tmp_path / "exp"))
    srv = serve_dashboard(str(tmp_path / "exp"), port=0, block=False)
    yield tracker, srv
    srv.shutdown()


def test_runs_metrics_are_read_incrementally(served):
    tracker, srv = served
    assert _api(srv, "/api/runs")["runs"] == []  # an empty (even missing) root is fine
    run = tracker.start_run("toy", name="first", params={"lr": 0.1})
    for step in range(3):
        run.log_metric("loss", 1.0 / (step + 1), step)
    runs = _api(srv, "/api/runs")["runs"]
    assert len(runs) == 1 and runs[0]["name"] == "first" and runs[0]["status"] == "RUNNING"
    assert runs[0]["params"] == {"lr": 0.1} and runs[0]["histograms"] == []
    rid = runs[0]["id"]

    first = _api(srv, "/api/metrics", run=rid, offset=0)
    assert [r[:3] for r in first["records"]] == [["loss", 0, 1.0], ["loss", 1, 0.5], ["loss", 2, 1 / 3]]
    assert first["more"] is False and first["reset"] is False
    again = _api(srv, "/api/metrics", run=rid, offset=first["offset"])
    assert again["records"] == [] and again["offset"] == first["offset"]

    run.log_metric("loss", 0.2, 3)
    run.log_metric("acc", 0.9, 3)
    new = _api(srv, "/api/metrics", run=rid, offset=first["offset"])
    assert [r[:3] for r in new["records"]] == [["loss", 3, 0.2], ["acc", 3, 0.9]]  # only what was added
    run.end()
    assert _api(srv, "/api/runs")["runs"][0]["status"] == "FINISHED"


def test_a_line_being_written_waits_for_its_newline(served):
    tracker, srv = served
    run = tracker.start_run("toy")
    run.log_metric("loss", 1.0, 0)
    rid = _api(srv, "/api/runs")["runs"][0]["id"]
    with open(os.path.join(run.path, "metrics.jsonl"), "a", encoding="utf-8") as f:
        f.write('{"key": "loss", "value": 0.5, "st')  # a writer caught mid-line
    part = _api(srv, "/api/metrics", run=rid, offset=0)
    assert len(part["records"]) == 1
    with open(os.path.join(run.path, "metrics.jsonl"), "a", encoding="utf-8") as f:
        f.write('ep": 1, "time": 0}\n')
    rest = _api(srv, "/api/metrics", run=rid, offset=part["offset"])
    assert [r[:3] for r in rest["records"]] == [["loss", 1, 0.5]]


def test_nan_and_infinity_are_sent_as_valid_json(served):
    tracker, srv = served
    run = tracker.start_run("toy", params={"eps": float("inf")})
    run.log_metric("loss", float("nan"), 0)
    run.log_metric("loss", float("-inf"), 1)
    runs = _api(srv, "/api/runs")["runs"]  # strict parsing: a bare NaN would fail here
    assert runs[0]["params"] == {"eps": "Infinity"}
    recs = _api(srv, "/api/metrics", run=runs[0]["id"], offset=0)["records"]
    assert [r[2] for r in recs] == ["NaN", "-Infinity"]


def test_histograms_per_key_and_incremental(served):
    tracker, srv = served
    run = tracker.start_run("toy")
    rng = np.random.default_rng(0)
    for step in range(3):
        run.log_histogram("weights/w", rng.normal(0, 1.0 / (step + 1), 500), step)
        run.log_histogram("grads/w", rng.normal(0, 0.1, 500), step)
    run.log_histogram("empty", np.array([np.nan, np.inf]), 0)  # nothing finite: not recorded
    run.log_histogram("constant", np.zeros(10), 0)  # one value: widened to a unit range
    summary = _api(srv, "/api/runs")["runs"][0]
    assert summary["histograms"] == ["weights/w", "grads/w", "constant"]
    rid = summary["id"]

    w = _api(srv, "/api/histograms", run=rid, key="weights/w", offset=0)
    assert [r["step"] for r in w["records"]] == [0, 1, 2]
    for r in w["records"]:
        assert len(r["edges"]) == 31 and sum(r["counts"]) == 500
    span = [r["edges"][-1] - r["edges"][0] for r in w["records"]]
    assert span[2] < span[0]
    c = _api(srv, "/api/histograms", run=rid, key="constant", offset=0)["records"][0]
    assert c["edges"][0] == -0.5 and c["edges"][-1] == 0.5 and sum(c["counts"]) == 10

    run.log_histogram("weights/w", rng.normal(0, 0.1, 500), 3)
    more = _api(srv, "/api/histograms", run=rid, key="weights/w", offset=w["offset"])
    assert [r["step"] for r in more["records"]] == [3]
    assert Tracker.read_histograms(run.path, "weights/w")[3]["step"] == 3  # the same file, read whole
    assert _api(srv, "/api/runs")["runs"][0]["histograms"] == ["weights/w", "grads/w", "constant"]  # cached keys


def test_tracking_callback_logs_weight_and_gradient_histograms(tmp_path):
    x = np.random.default_rng(0).normal(size=(32, 3)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    with Tracker(str(tmp_path)).start_run("toy") as run:
        trainer = Trainer(model, ax.optim.SGD(model.parameters(), lr=0.1), nn.CrossEntropyLoss(),
                          callbacks=[TrackingCallback(run, histograms=True)], verbose=0)
        trainer.fit(DataLoader(TensorDataset(x, y), batch_size=16), epochs=2)
    hist = Tracker.read_histograms(run.path)
    names = [n for n, _ in model.named_parameters()]
    assert {f"weights/{n}" for n in names} <= set(hist)
    assert all(len(hist[f"weights/{n}"]) == 2 for n in names)  # one per epoch
    assert sum(hist[f"weights/{names[0]}"][0]["counts"]) == 12  # every element of the (4, 3) weight


def test_unknown_runs_bad_queries_and_paths_outside_root(served, tmp_path):
    tracker, srv = served
    run = tracker.start_run("toy")
    run.log_metric("loss", 1.0, 0)
    outside = tmp_path / "secret"
    outside.mkdir()
    (outside / "metrics.jsonl").write_text('{"key": "secret", "value": 1, "step": 0}\n')
    rid = _api(srv, "/api/runs")["runs"][0]["id"]
    for bad in ("../secret", "toy/../../secret", str(outside), "toy", ""):
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(srv, "/api/metrics", run=bad, offset=0)
        assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(srv, "/api/metrics", run=rid, offset="abc")
    assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(srv, "/nope")
    assert e.value.code == 404


def test_crlf_partial_and_empty_files(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b"")
    assert dash._read_lines(str(path), 0) == ([], 0, False, False)
    first, second = b'{"key": "a", "value": 1, "step": 0}\r\n', b'{"key": "b", "value": 2, "step": 1}\r\n'
    path.write_bytes(first + second + b'{"key": "c"')  # written on Windows, last line still being written
    lines, offset, more, reset = dash._read_lines(str(path), 0)
    assert [json.loads(x)["key"] for x in lines] == ["a", "b"] and not more and not reset
    assert offset == len(first + second) and all(not x.endswith(b"\r") for x in lines)
    with open(path, "ab") as f:
        f.write(b', "value": 3, "step": 2}\r\n')
    lines, offset, _, _ = dash._read_lines(str(path), offset)
    assert [json.loads(x)["key"] for x in lines] == ["c"] and offset == path.stat().st_size


def test_long_lines_and_replaced_files(tmp_path, monkeypatch):
    monkeypatch.setattr(dash, "_MAX_CHUNK", 64)
    path = tmp_path / "metrics.jsonl"
    short = '{"key": "a", "value": 1, "step": 0}\n'
    path.write_bytes((short + '{"key": "b", "value": "' + "x" * 200 + '"}\n' + short).encode())  # no CRLF
    lines, offset, more, reset = dash._read_lines(str(path), 0)
    assert len(lines) == 1 and more and not reset
    lines, offset, more, _ = dash._read_lines(str(path), offset)  # the 200-byte line is skipped, not stuck on
    assert lines == [] and more
    lines, offset, more, _ = dash._read_lines(str(path), offset)
    assert [json.loads(x)["key"] for x in lines] == ["a"] and offset == path.stat().st_size
    path.write_bytes(short.encode())  # replaced by a shorter file: start over
    lines, offset, more, reset = dash._read_lines(str(path), offset)
    assert reset and len(lines) == 1 and offset == len(short)
    assert dash._read_lines(str(tmp_path / "missing.jsonl"), 0) == ([], 0, False, False)

    big = dash._read_metrics(str(tmp_path), 0)
    assert big["records"][0][0] == "a"


def test_the_page_is_served_and_its_script_parses(served):
    _, srv = served
    status, ctype, body = _get(srv, "/")
    page = body.decode("utf-8")
    assert status == 200 and ctype.startswith("text/html")
    assert "<title>Axyvora dashboard</title>" in page and "/api/metrics" in page and "/api/histograms" in page
    assert "innerHTML" not in page  # labels come from run files: text nodes only
    assert "http://" not in page.replace('"http://www.w3.org/2000/svg"', "")  # no external assets
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: page script syntax not checked")
    script = re.search(r"<script>\n(.*)</script>", page, re.S).group(1)
    check = subprocess.run([node, "--check", "-"], input=script, capture_output=True, encoding="utf-8",
                           timeout=60)  # not the locale codec: cp1252 on Windows cannot encode the page's ∞
    assert check.returncode == 0, check.stderr


def test_system_snapshot_and_cli():
    snap = system_snapshot()
    assert snap["cpus"] >= 1 and isinstance(snap["gpus"], list)
    assert snap["memory_total"] is None or snap["memory_total"] > 0
    args = build_parser().parse_args(["dashboard", "--root", "runs", "--port", "0", "--no-browser"])
    assert (args.cmd, args.root, args.port, args.no_browser, args.host) == ("dashboard", "runs", 0, True, "127.0.0.1")


def test_server_context_manager_and_immediate_shutdown(tmp_path):
    with dash.DashboardServer(str(tmp_path), port=0) as srv:
        assert _api(srv, "/api/system")["cpus"] >= 1
    serve_dashboard(str(tmp_path), port=0, block=False).shutdown()  # stopping right away does not hang
