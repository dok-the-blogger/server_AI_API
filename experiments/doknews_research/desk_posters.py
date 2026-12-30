"""Private, immutable poster parts for a versioned editorial draft."""
import base64
from datetime import timedelta
import hashlib
import json
from uuid import uuid4

from .server_config import timestamp, utc_now

MAX_BYTES = 10 * 1024 * 1024
PART = 240000  # base64 characters
PREFIX = "d0c5a1"


def schema(db):
    db.execute("""CREATE TABLE IF NOT EXISTS desk_posters (
        upload_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, version INTEGER NOT NULL,
        operation_id TEXT UNIQUE NOT NULL, total INTEGER NOT NULL,
        expires TEXT NOT NULL, digest TEXT, byte_count INTEGER)""")
    db.execute("""CREATE TABLE IF NOT EXISTS desk_parts (
        upload_id TEXT NOT NULL, part INTEGER NOT NULL, content BLOB NOT NULL,
        PRIMARY KEY(upload_id,part))""")


def prune(db, now):
    # Indexed lookups, no dependence on a separate cleanup scheduler.
    db.execute("""DELETE FROM desk_parts WHERE upload_id IN
                  (SELECT upload_id FROM desk_posters WHERE expires<=?)""", (now,))
    db.execute("DELETE FROM desk_posters WHERE expires<=?", (now,))


def _bytes(db, key):
    return b"".join(row[0] for row in db.execute(
        "SELECT content FROM desk_parts WHERE upload_id=? ORDER BY part", (key,)))


def stage(db, cmd, now):
    from .desk import read_run, identifier, require
    require(set(cmd) == {"op","schema_version","topic","task_id","owner","run_id","rev",
                         "upload_id","part","total","chunk"}, "poster_fields")
    rid, key = identifier(cmd["run_id"]), identifier(cmd["upload_id"])
    run = read_run(db, rid, cmd["topic"], now, True)
    require(run["stage"] == "draft" and run["owner"] == identifier(cmd["owner"]) and
            type(cmd.get("rev")) is int and run["rev"] == cmd["rev"], "claim_current_draft")
    version = run["data"]["version"]
    part, total, encoded = cmd.get("part"), cmd.get("total"), cmd.get("chunk")
    require(type(part) is int and type(total) is int and 0 <= part < total <= 59 and
            isinstance(encoded, str) and 0 < len(encoded) <= PART and
            (part == total - 1 or len(encoded) == PART and "=" not in encoded), "invalid_part")
    raw = base64.b64decode(encoded, validate=True)
    require(base64.b64encode(raw).decode() == encoded and part * (PART // 4 * 3) +
            len(raw) <= MAX_BYTES, "invalid_size_or_encoding")
    row = db.execute("SELECT * FROM desk_posters WHERE upload_id=?", (key,)).fetchone()
    if row is None:
        require(part == 0, "start_with_part_zero")
        require(db.execute("SELECT count(*) FROM desk_posters WHERE run_id=?", (rid,)).fetchone()[0] < 3,
                "poster_attempt_limit")
        require(db.execute("SELECT count(*) FROM desk_posters").fetchone()[0] < 64,
                "poster_buffer_full")
        # The site recognises this prefix only on explicit AI-poster releases.
        operation = PREFIX + str(uuid4())[len(PREFIX):]
        expires = (timestamp(now) + timedelta(hours=6)).isoformat(timespec="microseconds")
        db.execute("INSERT INTO desk_posters VALUES (?,?,?,?,?,?,NULL,NULL)",
                   (key, rid, version, operation, total, expires))
        row = db.execute("SELECT * FROM desk_posters WHERE upload_id=?", (key,)).fetchone()
    require((rid, version, total) == (row["run_id"], row["version"], row["total"]), "upload_conflict")
    old = db.execute("SELECT content FROM desk_parts WHERE upload_id=? AND part=?", (key, part)).fetchone()
    if old:
        require(raw == old[0], "part_conflict")
    else:
        require(db.execute("SELECT count(*) FROM desk_parts WHERE upload_id=?", (key,)).fetchone()[0]
                == part, "part_out_of_order")
        require(db.execute("SELECT coalesce(sum(length(content)),0) FROM desk_parts").fetchone()[0] +
                len(raw) <= 192 * 1024 * 1024, "poster_buffer_full")
        db.execute("INSERT INTO desk_parts VALUES (?,?,?)", (key, part, raw))
    result = dict(upload_id=key, part=part, total=total, complete=part == total-1, expires=row["expires"])
    if result["complete"]:
        image = _bytes(db, key)
        require(image.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")) or
                (image[:4] == b"RIFF" and image[8:12] == b"WEBP"), "invalid_image_header")
        digest = hashlib.sha256(image).hexdigest()
        db.execute("UPDATE desk_posters SET digest=?,byte_count=? WHERE upload_id=?", (digest,len(image),key))
        result.update(operation_id=row["operation_id"], sha256=digest, byte_count=len(image))
    return result


def bind(db, rid, payload, now):
    from .desk import require
    operation = payload["operation_id"]
    row = db.execute("SELECT * FROM desk_posters WHERE operation_id=?", (operation,)).fetchone()
    if not row and not (operation.startswith(PREFIX) and payload.get("poster_meta") == {"ai_generated": True}
                        and not any(payload.get(k) for k in ("poster_url","poster_file","poster_telegram"))):
        return
    require(row and row["run_id"] == rid and row["digest"] and row["expires"] > now and
            row["version"] == payload["expected_version"] and payload.get("save_previous") is True and
            payload.get("poster_meta") == {"ai_generated": True} and not
            any(payload.get(k) for k in ("poster_url","poster_file","poster_telegram")),
            "invalid_staged_poster")


def fetch(controller, operation, article, version):
    if not isinstance(operation, str) or not operation.startswith(PREFIX) or type(version) is not int:
        return None
    with controller.ledger._connect(write=False) as db:
        row = db.execute("""SELECT p.*, r.data, r.stage FROM desk_posters p
          JOIN desk_articles r ON r.run_id=p.run_id JOIN desk_writes w ON w.run_id=r.parent_id
          AND w.operation_id=p.operation_id WHERE p.operation_id=? AND p.version=?
          AND p.expires>? AND p.digest IS NOT NULL""", (operation, version, utc_now())).fetchone()
        if not row:
            return None
        data = json.loads(row["data"])
        if data.get("article_id") != article:
            return None
        if row["stage"] == "publish_pending":
            if data.get("pending", {}).get("operation_id") != operation:
                return None
        elif row["stage"] != "published" or data.get("last_operation_id") != operation:
            return None
        image = _bytes(db, row["upload_id"])
        if len(image) != row["byte_count"] or hashlib.sha256(image).hexdigest() != row["digest"]:
            return None
        return image, row["digest"]
