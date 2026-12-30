"""DOKbase v1. Only endpoints explicitly routed by nginx can be reached from TV."""

import json
import os
import pwd
import re
import socket
import socketserver
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .service import Service, encode, require

PREFIX = "/dokbase/v1/"
ENDPOINTS = {
    "enroll": "POST",
    "paired": "GET",
    "edition": "GET",
    "events": "POST",
    "catalog": "POST",
}
LIMIT = 200_000


def unique(pairs):
    data = dict(pairs)
    require(len(pairs) == len(data))
    return data


def parse(raw):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    require(isinstance(data, dict))
    return data


class Handler(BaseHTTPRequestHandler):
    server_version = "DOKbase"
    sys_version = ""

    def log_message(self, *_):
        pass

    def send(self, status, data):
        raw = encode(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def handle_call(self):
        self.close_connection = True
        if self.path == "/readyz" and self.command == "GET":
            return self.send(200, {"service": "dokbase", "version": "2.2.0"})
        if not self.path.startswith(PREFIX):
            return self.send(404, {})
        name = self.path[len(PREFIX) :]
        if ENDPOINTS.get(name) != self.command:
            return self.send(404, {})
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not re.fullmatch("Bearer [a-f0-9]{64}", auth[0]):
            return self.send(401, {})
        try:
            require(
                "Origin" not in self.headers and "Transfer-Encoding" not in self.headers
            )
            data = None
            sizes = self.headers.get_all("Content-Length", [])
            if self.command == "POST":
                require(self.headers.get_all("Content-Type") == ["application/json"])
                require(len(sizes) == 1 and re.fullmatch("[0-9]{1,6}", sizes[0]))
                n = int(sizes[0])
                require(0 < n <= (LIMIT if name == "catalog" else 16384))
                raw = self.rfile.read(n)
                require(len(raw) == n)
                data = parse(raw)
            else:
                require(sizes in ([], ["0"]))
            reply = self.server.service.public(
                name, auth[0][7:], data, int(time.time())
            )
        except PermissionError:
            return self.send(403, {})
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            return self.send(400, {})
        except Exception:  # noqa: BLE001 - do not expose private details to peers
            return self.send(503, {})
        self.send(200, reply)

    do_GET = do_POST = handle_call


class Desk(socketserver.StreamRequestHandler):
    def handle(self):
        _pid, uid, _gid = struct.unpack(
            "3i", self.request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
        if uid != self.server.authorized_uid:
            return
        try:
            raw = self.rfile.readline(LIMIT + 1)
            require(len(raw) <= LIMIT and raw.endswith(b"\n"))
            response = self.server.service.editor(parse(raw), int(time.time()))
            encoded = encode(response)
            require(len(encoded) < 115000)
        except Exception:  # noqa: BLE001 - do not expose private details to peers
            encoded = encode({"ok": False, "reason": "invalid_or_unavailable"})
        self.wfile.write(encoded + b"\n")


class Bounded(socketserver.ThreadingMixIn):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, service):
        self.service = service
        self.slots = threading.BoundedSemaphore(16)
        super().__init__(addr, handler)

    def process_request(self, request, addr):
        if not self.slots.acquire(False):
            return self.shutdown_request(request)
        request.settimeout(6)
        try:
            super().process_request(request, addr)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, addr):
        try:
            super().process_request_thread(request, addr)
        finally:
            self.slots.release()

    def handle_error(self, *_):
        pass


class Public(Bounded, HTTPServer):
    pass


class Private(Bounded, socketserver.UnixStreamServer):
    pass


def run():
    os.umask(0o077)
    app = Service("/var/lib/dokbase/state.sqlite3")
    local = Path("/run/dokbase/editor.sock")
    if local.is_socket():
        local.unlink()
    with (
        Private(str(local), Desk, app) as private,
        Public(("127.0.0.1", 8159), Handler, app) as http,
    ):
        private.authorized_uid = pwd.getpwnam("ai-service").pw_uid
        # Both peers verify kernel-supplied SO_PEERCRED, no shared secret file.
        local.chmod(0o622)
        for srv in (private, http):
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        while True:
            try:
                app.tick(int(time.time()))
            except Exception:  # noqa: BLE001 - do not expose private details to peers
                print("DOKBASE_REFRESH_FAILED", flush=True)
            time.sleep(15)


if __name__ == "__main__":
    run()
