"""Connection handling for the model server: limits, read deadlines and draining.

``http.server`` gives every connection a thread and only limits the pause between two packets, so one
client that sends a byte now and then, or opens many connections and says nothing, can take a server
down. Here each connection has a state (idle, sending a request, being answered) and a deadline for
sending; when the connection limit is reached the longest-idle or slowest sender makes room.
"""

from __future__ import annotations

import errno
import io
import logging
import os
import socket
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from typing import Any, Optional

logger = logging.getLogger("axyvora.serving")

IDLE, READING, WORKING, EVICTED = "idle", "reading", "working", "evicted"
HEADER_TIMEOUT_S = 30.0  # for a whole request line and headers
MIN_BODY_RATE = 10_000  # bytes/s a request body may take on average, on top of HEADER_TIMEOUT_S
SLOW_AFTER_S = 5.0  # a client still sending its request after this long may be evicted when the server is full
#: Windows does not wake a thread that waits for data when another one shuts the socket down: look this often
_WAKE_S = 0.25 if os.name == "nt" else None
_BUSY = (b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 1\r\n"
         b"Connection: close\r\nContent-Length: 40\r\n\r\n" b'{"error": "too many connections; retry"}')


class Connection:
    """State of one client connection, shared by its handler thread and the accepting thread."""

    __slots__ = ("sock", "state", "since", "deadline", "_lock")

    def __init__(self, sock: Any) -> None:
        self.sock = sock
        self._lock = threading.Lock()
        self.state, self.since = IDLE, time.monotonic()
        self.deadline = self.since + HEADER_TIMEOUT_S

    def enter(self, state: str, seconds: float = 0.0) -> bool:
        """Change state; ``seconds`` is how long the client has to send. False when it was evicted."""
        with self._lock:
            if self.state == EVICTED:
                return False
            self.state, self.since = state, time.monotonic()
            self.deadline = self.since + seconds
            return True

    def evict(self, states: tuple) -> bool:
        with self._lock:
            if self.state not in states:
                return False
            self.state = EVICTED
        try:
            self.sock.shutdown(socket.SHUT_RDWR)  # wakes the handler thread, which closes the socket
        except OSError:
            pass
        return True


class DeadlineReader(io.RawIOBase):
    """Socket reader that enforces the connection's deadline over all reads, not per read."""

    def __init__(self, conn: Connection) -> None:
        super().__init__()
        self._conn = conn

    def readable(self) -> bool:
        return True

    def readinto(self, buf: Any) -> int:
        conn = self._conn
        while True:
            left = conn.deadline - time.monotonic()
            if left <= 0:
                raise socket.timeout("the client took too long to send its request")
            conn.sock.settimeout(left if _WAKE_S is None else min(left, _WAKE_S))
            try:
                n = conn.sock.recv_into(buf)
                break
            except socket.timeout:
                if conn.state == EVICTED:
                    return 0
        if n and conn.state == IDLE and not conn.enter(READING, HEADER_TIMEOUT_S):
            return 0
        return n


def _connection_limit(wanted: int) -> int:
    """``wanted``, or what the process's file descriptor limit leaves room for."""
    try:
        import resource

        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    except (ImportError, OSError, ValueError):  # Windows
        return wanted
    if soft == resource.RLIM_INFINITY:
        return wanted
    return max(1, min(wanted, soft - min(64, soft // 2)))


class HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 1024  # listen() backlog; socketserver's default of 5 drops bursts

    def __init__(self, address: tuple, handler: Any, max_connections: int) -> None:
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        self.max_connections = _connection_limit(max_connections)
        self.connections: dict[Any, Connection] = {}
        self.draining = False
        self._conn_lock = threading.Lock()
        super().__init__(address, handler)

    # -- accepting --------------------------------------------------------- #
    def get_request(self) -> tuple:
        try:
            return super().get_request()
        except OSError as e:
            if e.errno in (errno.EMFILE, errno.ENFILE):  # out of descriptors: make room instead of spinning
                self._make_room()
                time.sleep(0.05)
            raise

    def _make_room(self) -> bool:
        """Close the connection idle for longest, else the slowest sender; False when all are being answered."""
        with self._conn_lock:
            conns = sorted(self.connections.values(), key=lambda c: c.since)
        slow = time.monotonic() - SLOW_AFTER_S
        return (any(c.evict((IDLE,)) for c in conns)
                or any(c.evict((READING,)) for c in conns if c.since < slow))

    def process_request(self, request: Any, client_address: Any) -> None:
        with self._conn_lock:  # evicted connections are on their way out: their threads only have to close them
            full = sum(c.state != EVICTED for c in list(self.connections.values())) >= self.max_connections
        if full and not self._make_room():
            self._refuse(request)
            return
        with self._conn_lock:
            self.connections[request] = Connection(request)
        super().process_request(request, client_address)

    def _refuse(self, request: Any) -> None:
        try:
            request.setblocking(False)
            try:
                request.recv(65536)  # closing with unread data would reset the client before it sees the reply
            except OSError:
                pass
            request.send(_BUSY)
        except OSError:
            pass
        self.shutdown_request(request)

    def shutdown_request(self, request: Any) -> None:
        with self._conn_lock:
            self.connections.pop(request, None)
        super().shutdown_request(request)

    def handle_error(self, request: Any, client_address: Any) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionError, socket.timeout)):  # clients leave; that is not an error
            logger.debug("connection from %s lost", client_address)
        else:
            logger.exception("connection from %s failed", client_address)

    # -- stopping ---------------------------------------------------------- #
    def drain(self, timeout: float) -> bool:
        """Wait until every accepted request is answered; False if ``timeout`` seconds were not enough."""
        self.draining = True  # responses now carry "Connection: close"
        start = time.monotonic()
        while True:
            with self._conn_lock:
                conns = list(self.connections.values())
            waited = time.monotonic() - start
            for c in conns:
                c.evict((IDLE, READING) if waited > min(SLOW_AFTER_S, timeout) else (IDLE,))
            busy = [c for c in conns if c.state in (READING, WORKING)]
            if not busy or waited > timeout:
                return not busy
            time.sleep(0.01)


def format_host(host: str) -> str:
    """``host`` as it is written in a URL (IPv6 addresses go in brackets)."""
    return f"[{host}]" if ":" in host else host


def content_length(headers: Any) -> Optional[int]:
    """The request's body length, or None when it is chunked. Raises ValueError for anything ambiguous:
    guessing where a body ends lets one request smuggle in another."""
    lengths = {v.strip() for v in headers.get_all("Content-Length", [])}
    codings = ",".join(headers.get_all("Transfer-Encoding", [])).strip().lower()
    if codings:
        if lengths or codings != "chunked":
            raise ValueError("unsupported Transfer-Encoding")
        return None
    if not lengths:
        return 0
    value = lengths.pop()
    if lengths or not (value.isascii() and value.isdigit()) or len(value) > 18:
        raise ValueError("invalid Content-Length")
    return int(value)
