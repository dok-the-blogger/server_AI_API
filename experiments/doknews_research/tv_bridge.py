"""Private DOKbase desktop operations and daily TV delivery. No provider credentials."""
from __future__ import annotations

import asyncio
from datetime import datetime, time as clock
import json
from pathlib import Path
import socket
import struct
from time import monotonic
from uuid import NAMESPACE_DNS, uuid5

from . import tv_edition
from .server_config import ResearchError, SECRET, SnapshotRejected, json_bytes

DESK = "dokbase-desk-v1"
OPS = ("profile", "overview", "library", "channels", "pair", "events")
SOCKET = Path("/run/dokbase/editor.sock")
FRAME = 200_000
TIMEOUT = 5
MCP_LIMIT = 128 * 1024


def _uid():
    import pwd  # Linux only. Never infer the expected UID from a caller or socket file.
    return pwd.getpwnam("dokbase").pw_uid


def _timeout(sock, deadline):
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError()
    sock.settimeout(left)


def _reject(_):
    raise ValueError()


def exchange(message):
    wire = json_bytes(message)
    if len(wire) > FRAME:
        raise ResearchError("snapshot_too_large", "TV data exceeds the size limit.", 413)
    try:
        deadline = monotonic() + TIMEOUT
        uid = _uid()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            _timeout(sock, deadline)
            sock.connect(str(SOCKET))
            creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
            if struct.unpack("iII", creds)[1] != uid:
                raise PermissionError()
            _timeout(sock, deadline)
            sock.sendall(wire)
            data = bytearray()
            while len(data) < FRAME:
                _timeout(sock, deadline)
                chunk = sock.recv(min(16384, FRAME - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
                if b"\n" in chunk:
                    break
        if not data.endswith(b"\n") or data.count(b"\n") != 1:
            raise ValueError()
        reply = json.loads(data.decode("utf-8"), object_pairs_hook=tv_edition._unique,
                           parse_constant=_reject)
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
            raise ValueError()
        return reply
    except Exception:
        # No request/response fields or system exception details in logs or error messages.
        raise ResearchError("tv_unavailable", "DOKbase did not confirm the operation.") from None


def dispatch(request_id, snapshot):
    if (not isinstance(snapshot, dict) or type(snapshot.get("schema_version")) is not int
            or snapshot["schema_version"] != 1 or snapshot.get("op") not in OPS
            or SECRET.search(json_bytes(snapshot).decode())):
        raise SnapshotRejected(DESK, request_id, ResearchError("invalid_snapshot", "Invalid TV operation.", 422))
    # DOKbase validates the specific operation, owns its state and handles request ID replay.
    answer = exchange(dict(op="desk", request_id=request_id, snapshot=snapshot))
    op = snapshot["op"]
    if answer.get("op", op) != op:
        raise ResearchError("tv_unavailable", "Unexpected TV operation result.")
    body = dict(schema_version=1, consumer=DESK, request_id=request_id, status="desk",
                desk=dict(answer, op=op))
    encoded = json_bytes(body)
    if len(encoded) > MCP_LIMIT or SECRET.search(encoded.decode()):
        raise ResearchError("tv_unavailable", "Unexpected TV response.")
    return body


def _now():
    return datetime.now(tv_edition.MSK)


def _window(now):
    return clock(4, 45) <= now.time() < clock(5, 30)


def tick(controller, delivered):
    now = _now()
    day = now.date().isoformat()
    if day == delivered or not SOCKET.is_socket():
        return delivered
    job = tv_edition.blocking_job_id(controller.ledger)
    if job is None:
        if _window(now) and controller.config.api_enabled and controller.worker_status()["ready"]:
            answer = exchange(dict(op="candidates", date=day))
            snapshot = answer.get("snapshot")
            current = _now()
            if (answer["ok"] and isinstance(snapshot, dict) and snapshot.get("date") == day
                    and _window(current) and current.date() == now.date()):
                # The existing controller enforces the single daily SQLite reservation
                # even if two workers race or a manual experiment was just submitted.
                rid = str(uuid5(NAMESPACE_DNS, "dokbase-tv." + day))
                controller.submit(dict(request_id=rid, consumer=tv_edition.CONSUMER, snapshot=snapshot))
        return delivered

    # A previously submitted job may finish after the morning window. Read only a
    # verified same-day result. Re-delivery after a restart never calls a model.
    state = controller.status(job)
    if state["status"] == "completed" and state["consumer"] == tv_edition.CONSUMER:
        plan = json.loads(controller.result(job)["dossier_markdown"])
        if plan.get("date") == day and _now().date() == now.date():
            if exchange(dict(op="plan", date=day, plan=plan))["ok"]:
                return day
    return delivered


async def _run(controller, stop):
    delivered = None
    while not stop.is_set():
        try:
            delivered = await asyncio.to_thread(tick, controller, delivered)
        except Exception:
            # An absent/restarting peer or temporary ledger failure must not stop
            # research. The next tick checks the durable job before any new action.
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=20)
        except asyncio.TimeoutError:
            pass


def start(controller):
    if controller is None:
        return None
    stop = asyncio.Event()
    return stop, asyncio.create_task(_run(controller, stop), name="dokbase-tv")


async def shutdown(handle):
    if handle is not None:
        stop, task = handle
        stop.set()
        await task
