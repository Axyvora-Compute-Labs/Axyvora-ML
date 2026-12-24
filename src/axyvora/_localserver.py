"""The HTTP side shared by the pages Axyvora serves on this machine (``axyvora view``, ``axyvora dashboard``).

These servers have no login: listening on 127.0.0.1 is what keeps others out. A web page open in the same browser
can reach that address too, in two ways, and both are closed here:

* DNS rebinding: a site points its own name at 127.0.0.1, and its scripts may then read the answers. The browser
  still sends the site's name as ``Host``, so a server on a loopback address refuses names that are not local;
* a cross-site POST, which browsers send without asking. They say where it comes from, in ``Sec-Fetch-Site`` or
  ``Origin``, and only the server's own page may change what it shows.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import urlsplit

__all__ = ["LocalHandler", "LocalServer"]


def _ip(host: str) -> Optional[Any]:
    try:
        return ipaddress.ip_address(host.split("%")[0])  # without the zone of fe80::1%en0
    except ValueError:
        return None


def _is_local_name(host_header: str) -> bool:
    """Whether a ``Host`` header names this machine. Any IP address is fine: rebinding needs a DNS name."""
    try:
        name = (urlsplit("//" + host_header).hostname or "").rstrip(".")
    except ValueError:
        return False
    return name == "localhost" or name.endswith(".localhost") or _ip(name) is not None


class LocalServer(ThreadingHTTPServer):
    """One daemon thread per connection, on an IPv4 or IPv6 address."""

    daemon_threads = True

    def __init__(self, address: tuple, handler: Any) -> None:
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, handler)

    @property
    def url(self) -> str:
        """The address to open in a browser on this machine."""
        host, port = self.server_address[:2]
        if host in ("0.0.0.0", "::"):  # every address of the machine: not one that can be opened
            host = "127.0.0.1"
        return f"http://{f'[{host}]' if ':' in host else host}:{port}/"

    def on_loopback(self) -> bool:
        ip = _ip(str(self.server_address[0]))
        return ip is not None and ip.is_loopback

    def handle_error(self, request: Any, client_address: Any) -> None:
        # A browser that reloads or closes the page drops its connections: nothing went wrong here.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class LocalHandler(BaseHTTPRequestHandler):
    """Refuses requests that other web sites make through the user's browser (see the module docstring)."""

    server: LocalServer

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet: pages poll
        pass

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        reason = self._refusal()
        if reason is not None:
            self.send(json.dumps({"error": reason}).encode("utf-8"), "application/json", 403)
        return reason is None

    def _refusal(self) -> Optional[str]:
        host = self.headers.get("Host", "")
        if host and self.server.on_loopback() and not _is_local_name(host):
            return (f"this server listens on {self.server.server_address[0]} and only answers requests for localhost, "
                    f"not for {host!r}; start it with --host <address> to use it under another name")
        if self.command != "GET":
            site, origin = self.headers.get("Sec-Fetch-Site"), self.headers.get("Origin")
            if site is not None:  # as the browser sees it, so it also holds behind a proxy that rewrites Host
                own = site in ("same-origin", "none")
            else:  # no Origin: not a browser
                own = origin is None or urlsplit(origin).netloc.lower() == host.lower()
            if not own:
                return "refused: the request comes from another web site"
        return None

    def send(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)
