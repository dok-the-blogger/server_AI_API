"""Private DOKbase edition store. No provider credentials or desktop dependencies."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from uuid import UUID

from . import engine

MSK = timezone(timedelta(hours=3))
CHANNELS = [
    "UCQdPrDypfQeY5euAPbdc11g",
    "UCq7JZ8ATgQWeu6sDM1czjhg",
    "UCI36d5Lz-hQFD9MAIM8YzZQ",
]
UNSAFE = re.compile(
    r"(?i)https?:|://|www\.|[\\<>]|\b[a-z]:/|\S+@\S+|dokagt_|ghp_|github_pat_|\bbearer\s|\b(?:password|token|secret|api[_-]?key)\s*[:=]|BEGIN.*PRIVATE KEY|\bsk-(?:proj-)?[a-z0-9_-]{24,}"
)
ACTIONS = frozenset(
    [
        "resume",
        "page",
        "launch",
        "failed",
        "pin",
        "unpin",
        "scene",
        "weather",
        "wake",
        "portal",
        "settings",
        "update",
        "feed_open",
        "save",
        "unsave",
        "hide",
        "like",
        "unlike",
        "source",
        "restore",
        "impression",
        "focus",
        "detail",
    ]
)
STORY_ACTIONS = frozenset(
    [
        "impression",
        "focus",
        "detail",
        "feed_open",
        "save",
        "unsave",
        "hide",
        "like",
        "unlike",
        "source",
    ]
)
KEY = re.compile(r"youtube\.[A-Za-z0-9_-]{11}|news\.[0-9a-f]{24}|library\.[0-9a-f]{64}")


def encode(v):
    return json.dumps(
        v, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def require(value):
    if not value:
        raise ValueError("invalid request")


def day(ts, hour=0):
    return (datetime.fromtimestamp(ts, MSK) - timedelta(hours=hour)).date().isoformat()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def store(db, name, value):
    db.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (name, encode(value)))


def read(db, name, default=None):
    row = db.execute("SELECT data FROM state WHERE name=?", (name,)).fetchone()
    return json.loads(row[0]) if row else default


def checked_title(t, limit):
    return (
        isinstance(t, str)
        and 0 < len(t) <= limit
        and t.strip()
        and t.isprintable()
        and not UNSAFE.search(t)
    )


def items(rows):
    require(isinstance(rows, list) and 1 <= len(rows) <= 54)
    result = {}
    for row in rows:
        require(
            isinstance(row, dict)
            and set(row) == {"kind", "id", "title", "tag", "summary", "subtitle"}
        )
        card = engine._story(row)
        require(
            card
            and card["kind"] == "library"
            and all(
                not UNSAFE.search(card[k]) for k in ("title", "summary", "subtitle")
            )
        )
        result[card["id"]] = card
    return list(result.values())


def clean(db, now):
    db.execute("DELETE FROM pending WHERE until<=?", (now,))
    db.execute("DELETE FROM receipts WHERE until<=?", (now,))
    db.execute("DELETE FROM events WHERE stamp<?", (now - 30 * 86400,))
    db.execute(
        "DELETE FROM events WHERE rowid IN (SELECT rowid FROM events ORDER BY stamp DESC,rowid DESC LIMIT -1 OFFSET 2000)"
    )


def history(db):
    return list(
        db.execute("SELECT stamp,action,target FROM events ORDER BY stamp,rowid")
    )


def ingest(db, batch, now):
    require(isinstance(batch, str) and 0 < len(batch) <= 10000)
    rows = batch.split("\n")
    require(1 <= len(rows) <= 32)
    for row in rows:
        rid, stamp, action, target = row.split(" ")
        require(
            str(UUID(rid)) == rid
            and UUID(rid).version == 4
            and re.fullmatch("[0-9]{10}", stamp)
        )
        require(action in ACTIONS and re.fullmatch("[a-zA-Z0-9_.-]{1,120}", target))
        if action in STORY_ACTIONS:
            require(KEY.fullmatch(target))
        require(int(stamp) <= now + 300)
        if int(stamp) >= now - 30 * 86400:
            db.execute(
                "INSERT OR IGNORE INTO events VALUES (?,?,?,?)",
                (rid, int(stamp), action, target),
            )
    clean(db, now)
    return {"accepted": len(rows)}


class Service:
    def __init__(self, dbfile):
        self.file = dbfile
        self.fetch_lock = threading.Lock()
        with self.tx() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS state(name TEXT PRIMARY KEY,data BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY,stamp INTEGER,action TEXT,target TEXT);
            CREATE TABLE IF NOT EXISTS pending(code TEXT PRIMARY KEY,role TEXT,digest TEXT UNIQUE,until INTEGER);
            CREATE TABLE IF NOT EXISTS devices(role TEXT PRIMARY KEY,digest TEXT UNIQUE);
            CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY,hash TEXT,reply BLOB,until INTEGER);
            """)

    @contextmanager
    def tx(self):
        db = sqlite3.connect(self.file, timeout=3)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def public(self, path, token, data, now):
        require(re.fullmatch("[0-9a-f]{64}", token))
        key = digest(token.encode())
        with self.tx() as db:
            clean(db, now)
            row = db.execute(
                "SELECT role FROM devices WHERE digest=?", (key,)
            ).fetchone()
            role = row[0] if row else None
            if path == "enroll":
                require(
                    not role
                    and isinstance(data, dict)
                    and set(data) == {"role"}
                    and data["role"] in ("tv", "catalog")
                )
                old = db.execute(
                    "SELECT code,role FROM pending WHERE digest=?", (key,)
                ).fetchone()
                if old:
                    require(old[1] == data["role"])
                    return {"code": old[0]}
                require(db.execute("SELECT count(*) FROM pending").fetchone()[0] < 32)
                for _ in range(5):
                    code = str(10_000_000 + secrets.randbelow(90_000_000))
                    if db.execute(
                        "INSERT OR IGNORE INTO pending VALUES(?,?,?,?)",
                        (code, data["role"], key, now + 600),
                    ).rowcount:
                        return {"code": code}
                raise ValueError()
            if path == "paired":
                return {"paired": role is not None}
            if not role:
                raise PermissionError()
            if role == "catalog" and path == "catalog":
                require(isinstance(data, dict) and set(data) == {"items"})
                return self.library(db, data["items"], now)
            if role != "tv":
                raise PermissionError()
            if path == "edition":
                issue = read(db, "edition")
                if not issue or issue["date"] > day(now, 5):
                    raise LookupError()
                return issue
            if path == "events":
                require(isinstance(data, dict) and set(data) == {"batch"})
                return ingest(db, data["batch"], now)
            raise PermissionError()

    def library(self, db, rows, now):
        rows = items(rows)
        store(db, "library", rows)
        store(db, "library_time", now)
        store(db, "refresh", 0)
        return {"count": len(rows)}

    def snapshot(self, db, now):
        pool = read(db, "pool", {})
        date = day(now, 4)
        if pool.get("date") != date:
            return None
        profile = read(db, "profile", {})
        topics = profile.get("topics", []) if profile.get("date") == date else []
        rows = engine.shortlist(date, pool["cards"], topics, history(db), now)
        rows = [
            r
            for r in rows
            if checked_title(r["title"], 120) and checked_title(r["tag"], 40)
        ]
        if rows:
            return {"schema_version": 1, "date": date, "topics": topics, "items": rows}
        return None

    def overview(self, db, now):
        p = read(db, "pool", {})
        issue = read(db, "edition", {})
        groups = issue.get("groups", [])
        return {
            "date": issue.get("date"),
            "editor": issue.get("editor"),
            "title": issue.get("title"),
            "groups": [
                {"title": g["title"], "layout": g["layout"], "count": len(g["stories"])}
                for g in groups
            ],
            "candidates_date": p.get("date"),
            "candidates": len((self.snapshot(db, now) or {}).get("items", [])),
            "stale": p.get("stale", []),
            "library": len(read(db, "library", [])),
            "library_time": read(db, "library_time"),
            "channels": read(db, "channels", CHANNELS),
            "profile_date": read(db, "profile", {}).get("date"),
            "attached": [r[0] for r in db.execute("SELECT role FROM devices")],
            "event_count": db.execute("SELECT count(*) FROM events").fetchone()[0],
        }

    def desk(self, db, rid, s, now):
        require(
            str(UUID(rid)) == rid
            and isinstance(s, dict)
            and type(s.get("schema_version")) is int
            and s["schema_version"] == 1
        )
        op = s["op"]
        keys = set(s) - {"schema_version", "op"}
        h = digest(json.dumps(s, sort_keys=True).encode())
        receipt = db.execute(
            "SELECT hash,reply FROM receipts WHERE id=?", (rid,)
        ).fetchone()
        if receipt:
            require(receipt[0] == h)
            return {**json.loads(receipt[1]), "replayed": True}
        if op == "overview" and not keys:
            return self.overview(db, now)
        if op == "events" and keys == {"limit"}:
            require(type(s["limit"]) is int and 1 <= s["limit"] <= 100)
            cards = read(db, "pool", {}).get("cards", {})
            return {
                "rows": [
                    [t, a, k, cards.get(k, {}).get("title")]
                    for t, a, k in history(db)[-s["limit"] :]
                ]
            }
        if op == "profile" and keys == {"date", "topics"}:
            require(
                s["date"] == day(now)
                and isinstance(s["topics"], list)
                and len(s["topics"]) <= 6
            )
            require(all(checked_title(t, 48) for t in s["topics"]))
            store(db, "profile", {"date": s["date"], "topics": s["topics"]})
            result = {"date": s["date"], "count": len(s["topics"])}
        elif op == "library" and keys == {"items"}:
            result = self.library(db, s["items"], now)
        elif op == "channels" and keys == {"ids"}:
            ids = s["ids"]
            require(
                isinstance(ids, list)
                and len(ids) <= 12
                and all(engine._CHANNEL.fullmatch(i) for i in ids)
            )
            store(db, "channels", list(dict.fromkeys(ids)))
            store(db, "refresh", 0)
            result = {"ids": ids}
        elif op == "pair" and keys == {"role", "code"}:
            require(
                s["role"] in ("tv", "catalog") and re.fullmatch("[0-9]{8}", s["code"])
            )
            row = db.execute(
                "SELECT digest FROM pending WHERE role=? AND code=? AND until>?",
                (s["role"], s["code"], now),
            ).fetchone()
            if not row:
                return {"ok": False, "reason": "unknown_or_expired"}
            if db.execute(
                "SELECT 1 FROM devices WHERE role=?", (s["role"],)
            ).fetchone():
                return {"ok": False, "reason": "already_paired"}
            db.execute("INSERT INTO devices VALUES (?,?)", (s["role"], row[0]))
            db.execute("DELETE FROM pending WHERE role=?", (s["role"],))
            result = {"paired": s["role"]}
        else:
            raise ValueError()
        db.execute(
            "INSERT INTO receipts VALUES (?,?,?,?)",
            (rid, h, encode(result), now + 86400),
        )
        return result

    def editor(self, msg, now):
        with self.tx() as db:
            clean(db, now)
            if msg["op"] == "desk" and set(msg) == {"op", "request_id", "snapshot"}:
                return {
                    "ok": True,
                    **self.desk(db, msg["request_id"], msg["snapshot"], now),
                }
            require(msg.get("date") == day(now) == day(now, 4))
            if msg["op"] == "candidates":
                s = self.snapshot(db, now)
                return (
                    {"ok": True, "snapshot": s}
                    if s
                    else {"ok": False, "reason": "empty"}
                )
            if msg["op"] == "plan":
                plan = msg["plan"]
                require(
                    isinstance(plan, dict)
                    and plan.get("date") == day(now)
                    and set(plan) == {"date", "title", "groups"}
                )
                require(len(encode(plan)) <= 20000)
                if read(db, "plan") != plan:
                    store(db, "plan", plan)
                    self.publish(db, now)
                return {"ok": True}
            raise ValueError()

    def publish(self, db, now):
        p = read(db, "pool", {})
        if p.get("date") != day(now, 5):
            return
        snap = self.snapshot(db, now)
        if not snap:
            return
        issue = engine.build(
            p["date"],
            p["cards"],
            snap["items"],
            read(db, "plan", {}),
            p["stale"],
            history(db),
            now,
        )
        if issue and len(encode(issue)) <= 65536:
            store(db, "edition", issue)

    def tick(self, now):
        with self.fetch_lock:
            with self.tx() as db:
                clean(db, now)
                date = day(now, 4)
                if read(db, "profile", {}).get("date", "") < date:
                    db.execute("DELETE FROM state WHERE name='profile'")
                if read(db, "pool", {}).get("date") == date and now < read(
                    db, "refresh", 0
                ):
                    if read(db, "edition", {}).get("date") != day(now, 5):
                        self.publish(db, now)
                    return
                ids = read(db, "channels", CHANNELS)
                library = read(db, "library", [])
                cache = read(db, "cache", {})
            cards, stale, cache = engine.collect(date, ids, library, cache, now)
            with self.tx() as db:
                if ids != read(db, "channels", CHANNELS) or library != read(
                    db, "library", []
                ):
                    return
                store(db, "cache", cache)
                store(db, "pool", {"date": date, "stale": stale, "cards": cards})
                store(db, "refresh", now + (900 if stale else 86400))
                self.publish(db, now)
