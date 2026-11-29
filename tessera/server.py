"""The map page: a small web server that shows one world. It only reads; nothing here can change the world.

While the world runs in the same process, the latest snapshot arrives in memory (Runner listeners). Otherwise
(a paused or ended world) the page shows the last `now.json` the world wrote.
"""
import csv
import errno
import json
import math
import os
import socket
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import parse_qs, urlparse

from tessera.config import STEPS_PER_HOUR
from tessera.live import Snapshot, WorldPaths, read_json
from tessera.replay import EVERY as REPLAY_EVERY
from tessera.replay import load as load_replay
from tessera.view import name_of, named

CENSUS_COLUMNS = ("hour", "alive", "births", "starved", "thirst", "killed", "old_age", "illness", "burned",
                  "max_generation", "families", "lines", "mean_brain", "mean_diet", "mean_learning", "mean_copying",
                  "food", "fertility", "sick", "raining")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/logo.svg": ("logo.svg", "image/svg+xml"),
    "/apple-touch-icon.png": ("icons/apple-touch-icon.png", "image/png"),
    "/icon-192.png": ("icons/icon-192.png", "image/png"),
    "/icon-512.png": ("icons/icon-512.png", "image/png"),
    "/manifest.webmanifest": ("icons/manifest.webmanifest", "application/manifest+json"),
}
MAX_REPLAY_HOURS = 48.0
MAX_REPLAY_SAMPLES = 3000  # a bigger request gets thinned out instead, so a reply stays a few MB
WINDOWS_PORT_IN_USE = 10048  # WSAEADDRINUSE
LOCAL_NAMES = {"127.0.0.1", "localhost", "[::1]"}
MAX_EVENTS = 2000


def census_rows(paths: WorldPaths, every: int) -> list[dict[str, float]]:
    if not paths.census.exists():
        return []
    with open(paths.census, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    picked = rows[::max(1, every)]
    if rows and picked[-1] is not rows[-1]:
        picked.append(rows[-1])
    return [{k: float(r[k]) for k in CENSUS_COLUMNS if r.get(k) not in (None, "")} for r in picked]


def last_events(paths: WorldPaths, limit: int) -> list[dict[str, Any]]:
    """The newest events, read from the end of the log without loading all of it."""
    if not paths.events.exists():
        return []
    with open(paths.events, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 400 * limit))
        lines = f.read().decode(errors="replace").splitlines()[-limit:]
    out = []
    for line in lines:
        try:
            out.append(named(json.loads(line)))
        except json.JSONDecodeError:
            continue  # the first line may start mid-record
    return out


class Latest:
    """The newest snapshot, handed over by the running world (a Runner listener)."""

    def __init__(self, paths: WorldPaths) -> None:
        self.paths = paths
        self.lock = threading.Lock()
        self.body: bytes | None = None
        self.step = -1

    def __call__(self, now: Snapshot) -> None:
        body = json.dumps(now, separators=(",", ":")).encode()
        with self.lock:
            self.body, self.step = body, int(now["step"])

    def get(self) -> tuple[bytes | None, int]:
        with self.lock:
            if self.body is not None:
                return self.body, self.step
        if self.paths.now.exists():
            body = self.paths.now.read_bytes()
            return body, int(json.loads(body)["step"])
        return None, -1


def _query_int(query: dict[str, list[str]], key: str, fallback: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(query.get(key, [str(fallback)])[0])))
    except ValueError:
        return fallback


def host_name(header: str) -> str:
    """The name in a Host header, without the port: '127.0.0.1:8097' -> '127.0.0.1', '[::1]:8097' -> '[::1]'."""
    if header.startswith("["):
        return header.split("]")[0] + "]"
    return header.rsplit(":", 1)[0]


class PortBusyError(OSError):
    """Another program (often another world) already serves on this port."""


def answers(host: str, port: int) -> bool:
    """Whether something already accepts connections there (a wildcard host is checked on this computer)."""
    probe = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    try:
        with socket.create_connection((probe, port), timeout=0.5):
            return True
    except OSError:
        return False


class MapServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR lets a second program take a port that is in use, so two worlds would answer at
    # random; exclusive use makes the second one fail clearly instead.
    allow_reuse_address = os.name != "nt"

    def server_bind(self) -> None:
        # Elsewhere SO_REUSEADDR stays (a paused world restarts at once), but on macOS and BSD it also lets
        # 127.0.0.1:PORT be taken while another program listens on 0.0.0.0:PORT, silently stealing its local
        # visitors. So a port that already answers counts as busy.
        host, port = self.server_address[:2]
        if port and answers(str(host), int(port)):
            raise OSError(errno.EADDRINUSE, "address already in use")
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_handler(paths: WorldPaths, latest: Latest, host: str) -> type[BaseHTTPRequestHandler]:
    shared = host not in ("127.0.0.1", "localhost", "::1")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - the stdlib's name
            pass  # quiet: the terminal belongs to the world

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: object) -> None:
            self._send(HTTPStatus.OK, json.dumps(data, separators=(",", ":")).encode(), "application/json")

        def _missing(self, what: str) -> None:
            self._send(HTTPStatus.SERVICE_UNAVAILABLE, json.dumps({"error": what}).encode(), "application/json")

        def _host_allowed(self) -> bool:
            """Served only on this computer, the page answers only to local names, so a web page elsewhere can't
            read the world through DNS rebinding. With --host the owner chose to share it."""
            if shared:
                return True
            return host_name(self.headers.get("Host") or "").lower() in LOCAL_NAMES

        def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
            if not self._host_allowed():
                self._send(HTTPStatus.FORBIDDEN, b'{"error":"open the map at http://127.0.0.1"}', "application/json")
                return
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path in STATIC:
                name, kind = STATIC[url.path]
                self._send(HTTPStatus.OK, resources.files("tessera.viewer").joinpath(name).read_bytes(), kind)
            elif url.path == "/api/world":
                info = read_json(paths.info)
                self._json(info) if info else self._missing("no world yet")
            elif url.path == "/api/now":
                body, _ = latest.get()
                self._send(HTTPStatus.OK, body, "application/json") if body else self._missing("no snapshot yet")
            elif url.path == "/api/replay":
                try:
                    hours = max(0.0, min(MAX_REPLAY_HOURS, float(query.get("hours", ["24"])[0])))
                except ValueError:
                    hours = 24.0
                if math.isnan(hours):
                    hours = 24.0
                per_hour = STEPS_PER_HOUR / REPLAY_EVERY
                every = max(_query_int(query, "every", 6, 1, 360), math.ceil(hours * per_hour / MAX_REPLAY_SAMPLES))
                _, step = latest.get()
                samples = load_replay(paths.folder / "replay", max(0, step - int(hours * STEPS_PER_HOUR)), every)
                ids = {c[0] for s in samples for c in s["c"]} | {c[9] for s in samples for c in s["c"]}
                self._json({"samples": samples, "names": {str(i): name_of(i) for i in ids}})
            elif url.path == "/api/graves":
                self._json(read_json(paths.folder / "graves.json") or [])
            elif url.path == "/api/kills":
                self._json(read_json(paths.folder / "kills.json") or {})
            elif url.path == "/api/census":
                self._json(census_rows(paths, _query_int(query, "every", 1, 1, 10_000)))
            elif url.path == "/api/events":
                self._json(last_events(paths, _query_int(query, "limit", 300, 1, MAX_EVENTS)))
            else:
                self._send(HTTPStatus.NOT_FOUND, b'{"error":"not found"}', "application/json")

    return Handler


def serve(paths: WorldPaths, latest: Latest, host: str, port: int) -> ThreadingHTTPServer:
    """Starts the page in a background thread and returns the server (call shutdown() to stop it)."""
    try:
        server = MapServer((host, port), make_handler(paths, latest, host))
    except OSError as error:
        if error.errno in (errno.EADDRINUSE, errno.EACCES, WINDOWS_PORT_IN_USE):
            raise PortBusyError(f"can't serve the map on {host}:{port}: the port is in use (perhaps by another "
                                f"world); try --port {port + 1}, or --no-map") from error
        raise OSError(f"can't serve the map on {host}:{port} ({error.strerror or error}); check --host "
                      "(an IPv4 address of this computer, 127.0.0.1 or 0.0.0.0)") from error
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
