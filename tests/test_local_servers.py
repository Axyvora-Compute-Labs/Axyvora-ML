"""The pages Axyvora serves on this machine (viewer, dashboard): who may ask, disconnects, start and stop."""

import http.client
import json
import socket
import struct
import threading
import time

import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora._localserver import _is_local_name
from axyvora.tracking import Tracker
from axyvora.tracking.dashboard import DashboardServer
from axyvora.viewer import ViewerServer, load_graph


def _viewer(tmp_path, host="127.0.0.1"):
    return ViewerServer(load_graph(nn.Linear(200, 200), ax.ones((1, 200))), host=host, port=0)


def _dashboard(tmp_path, host="127.0.0.1"):
    with Tracker(str(tmp_path / "exp")).start_run("e", params={"secret": "s3cret"}) as run:
        run.log_metric("loss", 1.0, 0)
    return DashboardServer(str(tmp_path / "exp"), host=host, port=0)


SERVERS = {"viewer": (_viewer, "/api/model"), "dashboard": (_dashboard, "/api/runs")}


def _ask(server, method, path, body=None, **headers):
    """One request with exactly these headers (``Host`` included); returns ``(status, JSON or text)``."""
    host, port = server.httpd.server_address[:2]
    host = "127.0.0.1" if host == "0.0.0.0" else host  # Windows cannot connect to "every address"
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for k, v in headers.items():
            conn.putheader(k.replace("_", "-"), v)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        r = conn.getresponse()
        text = r.read().decode("utf-8")
        return r.status, json.loads(text) if r.headers["Content-Type"] == "application/json" else text
    finally:
        conn.close()


@pytest.mark.parametrize("kind", SERVERS)
def test_a_site_cannot_read_a_local_server_through_its_own_name(kind, tmp_path):
    """DNS rebinding: ``evil.example`` resolves to 127.0.0.1, so the browser sends that name as Host."""
    make, api = SERVERS[kind]
    with make(tmp_path) as srv:
        port = srv.httpd.server_address[1]
        for path in ("/", api):
            for name in ("evil.example", "localhost.evil.example", "127.0.0.1.evil.example", "notlocalhost"):
                status, body = _ask(srv, "GET", path, Host=f"{name}:{port}")
                assert status == 403 and name in body["error"] and "--host" in body["error"]
            for name in (f"localhost:{port}", f"127.0.0.1:{port}", f"LOCALHOST:{port}", "localhost", f"[::1]:{port}",
                         f"app.localhost:{port}", f"192.168.1.7:{port}"):  # an address or a tunnel to this machine
                assert _ask(srv, "GET", path, Host=name)[0] == 200, name
            assert _ask(srv, "GET", path)[0] == 200  # HTTP/1.0 tools send no Host; browsers always do


def test_names_are_not_checked_on_an_address_the_user_opened_up(tmp_path):
    with _dashboard(tmp_path, host="0.0.0.0") as srv:
        assert _ask(srv, "GET", "/api/runs", Host="gpu-box.lan:6006")[0] == 200


@pytest.mark.parametrize("header", ["[::1", "", "a b", "[]:1", "%", "localhost,evil.example"])
def test_malformed_host_headers_are_not_local(header):
    assert not _is_local_name(header)


def test_another_site_cannot_replace_the_model_shown(tmp_path):
    """A cross-site POST needs no permission from the browser, so the server has to look where it comes from."""
    model = str(tmp_path / "other.axm")
    ax.export(nn.Linear(3, 1), ax.ones((1, 3)), model)
    data = open(model, "rb").read()
    with _viewer(tmp_path) as srv:
        port = srv.httpd.server_address[1]
        here = f"127.0.0.1:{port}"
        before = _ask(srv, "GET", "/api/model", Host=here)[1]["model"]["name"]
        for headers in ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Sec_Fetch_Site": "cross-site"},
                        {"Origin": f"http://{here}", "Sec_Fetch_Site": "same-site"},
                        {"Origin": f"http://127.0.0.1:{port + 1}"}):
            status, body = _ask(srv, "POST", "/api/open?name=evil.axm", data, Host=here, **headers)
            assert status == 403 and "another web site" in body["error"]
            assert _ask(srv, "GET", "/api/model", Host=here)[1]["model"]["name"] == before
        # the page itself, also behind a proxy that rewrites Host, and scripts without a browser
        for i, headers in enumerate(({"Origin": f"http://{here}"}, {"Sec_Fetch_Site": "same-origin"}, {},
                                     {"Origin": "https://hub.example", "Sec_Fetch_Site": "same-origin"})):
            assert _ask(srv, "POST", f"/api/open?name=mine{i}.axm", data, Host=here, **headers)[0] == 200
            assert _ask(srv, "GET", "/api/model", Host=here)[1]["model"]["name"] == f"mine{i}.axm"


@pytest.mark.parametrize("kind", SERVERS)
def test_a_browser_that_disconnects_leaves_no_traceback(kind, tmp_path, capfd):
    make, _ = SERVERS[kind]
    with make(tmp_path) as srv:
        for i in range(20):
            s = socket.create_connection(srv.httpd.server_address[:2], timeout=30)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # closing resets the connection
            s.sendall(b"GET / HTTP/1.0\r\n\r\n" if i % 2 else b"GET / HT")
            if i % 4 == 1:
                s.recv(1)  # the answer has started
            s.close()
        deadline = time.monotonic() + 30
        while any(t.name.startswith("Thread-") and "process_request" in t.name for t in threading.enumerate()):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert _ask(srv, "GET", "/", Host="localhost")[0] == 200  # and it still answers
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("kind", SERVERS)
def test_a_server_that_never_ran_can_be_shut_down(kind, tmp_path):
    srv = SERVERS[kind][0](tmp_path)
    t = threading.Thread(target=srv.shutdown, daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive()


@pytest.mark.parametrize("kind", SERVERS)
def test_ipv6_addresses(kind, tmp_path):
    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
    except OSError:
        pytest.skip("this machine has no IPv6 loopback address")
    make, api = SERVERS[kind]
    with make(tmp_path, host="::1") as srv:
        assert srv.url == f"http://[::1]:{srv.httpd.server_address[1]}/"
        assert _ask(srv, "GET", api, Host=f"[::1]:{srv.httpd.server_address[1]}")[0] == 200
        assert _ask(srv, "GET", api, Host="evil.example")[0] == 403


def test_the_url_of_a_server_on_every_address_can_be_opened(tmp_path):
    with _dashboard(tmp_path, host="0.0.0.0") as srv:
        assert srv.url.startswith("http://127.0.0.1:")
