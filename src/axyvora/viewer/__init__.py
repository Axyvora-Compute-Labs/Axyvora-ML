"""Interactive model graph viewer for ``.axm`` and ``.onnx`` files (and live models).

::

    axyvora view model.onnx                  # serve on http://127.0.0.1:8090 and open the browser
    axyvora view model.axm -o model.html     # write one self-contained HTML file instead
    axyvora view model.axm --optimize        # the graph after compiler fusion passes
    axyvora view model.axm --profile         # overlay per-node timings

    import axyvora as ax
    ax.viewer.save_html(model, "model.html", example_inputs=x[:1])  # nn.Module, function, file or bytes
    g = ax.viewer.load_graph("model.onnx"); print(g.summary())

The page shows the graph laid out top to bottom with weights listed inside their nodes
and tensor shapes on the edges. Clicking a node shows its attributes, inputs and outputs
(weights with statistics, a histogram and their values); clicking an edge shows the tensor.
It has search, zoom and pan, a light/dark theme, a category legend, model properties and
SVG/PNG export. When served by ``axyvora view`` it can also open other files (button or
drag and drop). Only NumPy is needed; it is part of the runtime-only package.
"""

from __future__ import annotations

import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from .graph import CATEGORIES, ModelGraph, load_graph, op_category
from .render import build_view, payload, to_html

__all__ = ["load_graph", "ModelGraph", "to_html", "save_html", "serve", "ViewerServer", "build_view", "payload",
           "op_category", "CATEGORIES"]

MAX_UPLOAD = 2 << 30  # 2 GiB


def save_html(model: Any, path: str, example_inputs: Any = None, **kwargs: Any) -> str:
    """Write a standalone HTML view of ``model`` (anything :func:`load_graph` accepts); returns ``path``."""
    mg = model if isinstance(model, ModelGraph) else load_graph(model, example_inputs, **kwargs)
    html = to_html(mg)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


class ViewerServer:
    """A local HTTP server showing one model, able to open others uploaded from the page.

    ``GET /`` serves the page, ``GET /api/model`` the current model as JSON and
    ``POST /api/open?name=<file name>`` (body: the file) parses another model.
    Binds to ``127.0.0.1`` by default; the server only reads the files it is given.
    """

    def __init__(self, graph: ModelGraph, host: str = "127.0.0.1", port: int = 8090) -> None:
        self.graph = graph
        self._lock = threading.Lock()
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "AxyvoraViewer"

            def log_message(self, fmt: str, *args: Any) -> None:  # quiet
                return None

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                url = urlparse(self.path)
                with viewer._lock:
                    g = viewer.graph
                if url.path in ("/", "/index.html"):
                    self._send(200, to_html(g, server=True).encode("utf-8"), "text/html; charset=utf-8")
                elif url.path == "/api/model":
                    self._send(200, json.dumps(payload(g), allow_nan=False).encode("utf-8"), "application/json")
                else:
                    self._send(404, b'{"error":"not found"}', "application/json")

            def do_POST(self) -> None:  # noqa: N802
                url = urlparse(self.path)
                if url.path != "/api/open":
                    self._send(404, b'{"error":"not found"}', "application/json")
                    return
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = -1
                if n <= 0 or n > MAX_UPLOAD:
                    self._send(413 if n > MAX_UPLOAD else 400,
                               json.dumps({"error": "send the model file as the request body (at most 2 GiB)"})
                               .encode("utf-8"), "application/json")
                    return
                data = self.rfile.read(n)
                name = os.path.basename(parse_qs(url.query).get("name", ["model"])[0]) or "model"
                try:
                    g = load_graph(data, name=name)
                    body = json.dumps(payload(g), allow_nan=False).encode("utf-8")
                except Exception as e:  # noqa: BLE001 - report parse errors to the page
                    self._send(400, json.dumps({"error": str(e)}).encode("utf-8"), "application/json")
                    return
                with viewer._lock:
                    viewer.graph = g
                self._send(200, body, "application/json")

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}/"

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def start(self) -> "ViewerServer":
        """Serve in a background thread."""
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def shutdown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self) -> "ViewerServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.shutdown()


def serve(model: Any, example_inputs: Any = None, *, host: str = "127.0.0.1", port: int = 8090,
          browse: bool = True, block: bool = True, **kwargs: Any) -> ViewerServer:
    """Serve an interactive view of ``model`` on ``http://host:port/`` (and open a browser).

    With ``block=False`` the server runs in a background thread; call ``.shutdown()`` to stop it.
    """
    mg = model if isinstance(model, ModelGraph) else load_graph(model, example_inputs, **kwargs)
    srv = ViewerServer(mg, host, port)
    if browse:
        threading.Timer(0.3, webbrowser.open, args=(srv.url,)).start()
    if block:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.httpd.server_close()
    else:
        srv.start()
    return srv
