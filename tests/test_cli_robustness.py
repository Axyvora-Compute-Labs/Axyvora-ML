"""The command line as users mistype it: one line on stderr and an exit code, never a traceback."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

from axyvora.cli import main
from axyvora.deploy import export

X = np.ones((2, 4), np.float32)


@pytest.fixture
def files(tmp_path):
    export(lambda x: x * 2, X, path=str(tmp_path / "m.axm"), dynamic_batch=True)
    export(lambda a, b: (a + b, a / b), (X, X), path=str(tmp_path / "two.axm"), input_names=["a", "b"])
    (tmp_path / "bad.axm").write_bytes(b"not a zip")
    (tmp_path / "bad.onnx").write_bytes(b"\xff" * 40)
    np.save(tmp_path / "x.npy", X)
    (tmp_path / "bad.npy").write_bytes(b"")
    (tmp_path / "bad.json").write_text("{")
    (tmp_path / "ab.json").write_text(json.dumps({"inputs": {"a": [[1] * 4] * 2, "b": [[0] * 4] * 2}}))
    return tmp_path


BAD = [
    "inspect missing.axm", "inspect bad.axm", "inspect bad.onnx", "view bad.axm --no-browser",
    "view m.axm --dim seq -o v.html", "predict missing.axm --input x.npy", "predict m.axm --input missing.npy",
    "predict m.axm --input bad.npy", "predict m.axm --input bad.json", "predict two.axm --input x.npy",
    "predict two.axm --input ab.json --output y.npy", "benchmark bad.axm", "benchmark m.axm --dim foo",
    "benchmark m.axm --dim a=x", "convert missing.onnx y.axm", "convert bad.onnx y.axm", "convert bad.axm y.onnx",
    "convert m.axm y.txt", "audit missing.axm", "audit bad.axm", "decompile bad.axm -o out",
    "compile missing.py -o y.axm",
    "firmware build missing.axm -o fw", "firmware build bad.axm -o fw", "firmware verify missing",
    "firmware bundle missing -o a.axfw", "firmware check missing.axfw", "firmware check bad.axm",
    "hft latency missing.axm", "hft latency bad.axm", "serve", "serve missing.axm", "serve bad.axm --port 0",
    "serve m.axm x/m.axm", "serve m.axm --port 99999", "serve --repository missing",
    "serve m.axm --port 0 --cors-origin x",
    "serve m.axm --api-keys-file missing", "bundle verify missing", "sbom --bundle missing",
]


@pytest.mark.filterwarnings("ignore:divide by zero")  # one command divides by the zeros in its input
@pytest.mark.parametrize("command", BAD)
def test_mistakes_are_one_line_on_stderr(files, monkeypatch, capsys, command):
    monkeypatch.chdir(files)
    monkeypatch.delenv("AXYVORA_TRACEBACK", raising=False)
    assert main(command.split()) in (1, 2)
    out, err = capsys.readouterr()
    assert err.strip() and "Traceback" not in err and len(err.strip().splitlines()) <= 3, err


@pytest.mark.parametrize("command", ["benchmark m.axm --iters 0", "serve m.axm --log-level loud", "benchmark"])
def test_invalid_options_are_usage_errors(files, monkeypatch, command):
    monkeypatch.chdir(files)
    with pytest.raises(SystemExit) as e:
        main(command.split())
    assert e.value.code == 2


def test_port_in_use(files, monkeypatch, capsys):
    monkeypatch.chdir(files)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert main(["serve", "m.axm", "--port", str(s.getsockname()[1])]) == 2
    assert "in use" in capsys.readouterr().err.lower() or os.name == "nt"


@pytest.mark.filterwarnings("ignore:divide by zero")
def test_predict_with_named_inputs_writes_valid_json(files, monkeypatch, capsys):
    monkeypatch.chdir(files)
    assert main(["predict", "two.axm", "--input", "ab.json"]) == 0
    out = json.loads(capsys.readouterr().out, parse_constant=lambda c: pytest.fail(c))
    assert out["output_0"] == [[1.0] * 4] * 2 and out["output_1"] == [[None] * 4] * 2  # 1 / 0


@pytest.mark.skipif(os.name == "nt", reason="POSIX pipes")
def test_closed_pipe_is_quiet(files):
    p = subprocess.Popen([sys.executable, "-m", "axyvora", "inspect", str(files / "m.axm")], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    p.stdout.close()
    assert p.wait(60) == 141 and p.stderr.read() == b""
    p.stderr.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_ctrl_c_is_quiet(files):
    # A script's background job (`pytest ... &`) starts with SIGINT ignored, and child processes inherit
    # that: set what a terminal gives.
    code = ("import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
            "from axyvora.cli import main; print('ready', flush=True); "
            "sys.exit(main(['benchmark', sys.argv[1], '--iters', '1000000000']))")
    p = subprocess.Popen([sys.executable, "-c", code, str(files / "m.axm")], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline() == "ready\n"
        time.sleep(0.5)
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=30)
        assert p.returncode == 130 and out == err == ""
    finally:
        p.kill()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_second_signal_does_not_wait_for_requests(files):
    p = subprocess.Popen([sys.executable, "-m", "axyvora", "serve", f"m={files / 'm.axm'}", "--port", "0",
                          "--batch-timeout-ms", "20000"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        port = int(p.stdout.readline().split("http://127.0.0.1:")[1].split()[0])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("GET", "/healthz")
        conn.getresponse().read()
        conn.request("POST", "/v1/models/m:predict", json.dumps({"inputs": X.tolist()}))  # waits 20 s for a batch
        time.sleep(0.5)
        start = time.monotonic()
        p.send_signal(signal.SIGTERM)
        time.sleep(0.5)
        assert p.poll() is None  # still answering the request
        p.send_signal(signal.SIGTERM)
        assert p.wait(10) == 128 + signal.SIGTERM and time.monotonic() - start < 10
        conn.close()
    finally:
        p.kill()
        p.communicate()


def test_traceback_on_request(files, monkeypatch):
    monkeypatch.setenv("AXYVORA_TRACEBACK", "1")
    with pytest.raises(ValueError, match="not a valid .axm file"):
        main(["inspect", str(files / "bad.axm")])
