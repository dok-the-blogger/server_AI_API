"""No PC, model or external network. Test actual loopback HTTP and time boundaries."""

import http.client
import json
import secrets
import tempfile
import threading
import time
import unittest
import uuid
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from . import engine
from .server import PREFIX, Handler, Public
from .service import MSK, Service, encode, read
from .test_engine import CHANNEL, key, story


def stamp(h, m=0):
    return int(datetime(2026, 12, 30, h, m, tzinfo=MSK).timestamp())


class EditionService(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "app.db"
        self.app = Service(self.path)
        self.now = int(time.time())
        self.tv = secrets.token_hex(32)
        self.pc = secrets.token_hex(32)

    def desk(self, op, **kw):
        return self.app.editor(
            {
                "op": "desk",
                "request_id": str(uuid.uuid4()),
                "snapshot": {"schema_version": 1, "op": op, **kw},
            },
            self.now,
        )

    def pair(self, role, token):
        code = self.app.public("enroll", token, {"role": role}, self.now)["code"]
        self.assertRegex(code, "^[0-9]{8}$")
        self.assertTrue(self.desk("pair", code=code, role=role)["ok"])

    def test_pair_expiry_and_roles(self):
        pending = self.app.public("enroll", self.tv, {"role": "tv"}, self.now)
        self.assertFalse(self.desk("pair", role="catalog", **pending)["ok"])
        self.now += 600
        self.assertFalse(self.desk("pair", role="tv", **pending)["ok"])
        self.pair("catalog", self.pc)
        self.pair("tv", self.tv)
        second = self.app.public(
            "enroll", secrets.token_hex(32), {"role": "tv"}, self.now
        )
        self.assertFalse(self.desk("pair", role="tv", **second)["ok"])
        self.assertNotIn(self.tv.encode(), self.path.read_bytes())
        self.assertNotIn(self.pc.encode(), self.path.read_bytes())
        for path, token in [
            ("edition", self.pc),
            ("catalog", self.tv),
            ("events", self.pc),
        ]:
            with self.assertRaises(PermissionError):
                self.app.public(path, token, {}, self.now)
        raw = story("library", 1)
        self.assertEqual(
            self.app.public("catalog", self.pc, {"items": [raw]}, self.now),
            {"count": 1},
        )
        for change in [
            {"path": "private"},
            {"title": "D:\\private"},
            {"summary": "http://127.0.0.1/"},
        ]:
            with self.assertRaises(ValueError):
                self.app.public(
                    "catalog", self.pc, {"items": [{**raw, **change}]}, self.now
                )

    def test_server_only(self):
        self.now = stamp(3, 45)
        self.pair("tv", self.tv)
        self.desk("channels", ids=[CHANNEL])
        with (
            patch.object(engine, "news", return_value=[story("news", 1)]),
            patch.object(engine, "youtube", return_value=[story("youtube", 2)]),
        ):
            self.app.tick(self.now)
            issue = lambda: self.app.public("edition", self.tv, None, self.now)
            self.assertEqual(issue()["date"], "2026-12-29")
            self.now = stamp(4)
            self.app.tick(self.now)
            self.now = stamp(4, 30)
            self.desk("profile", date="2026-12-30", topics=["Космос"])
            self.now = stamp(4, 45)
            snap = self.app.editor(
                {"op": "candidates", "date": "2026-12-30"}, self.now
            )["snapshot"]
            self.assertEqual(len(snap["items"]), 2)
            self.assertEqual(snap["topics"], ["Космос"])
            plan = {
                "date": snap["date"],
                "title": "Полет",
                "groups": [
                    {
                        "title": "Небо",
                        "keys": [snap["items"][0]["key"]],
                        "layout": "hero",
                    }
                ],
            }
            self.app.editor(
                {"op": "plan", "date": snap["date"], "plan": plan}, self.now
            )
            self.now = stamp(4, 59)
            self.app.tick(self.now)
            self.assertEqual(issue()["date"], "2026-12-29")
            self.app = Service(self.path)
            self.now = stamp(5)
            self.app.tick(self.now)
            self.assertEqual(
                (issue()["date"], issue()["editor"]), ("2026-12-30", "openai")
            )
            self.assertNotIn("topics", issue())
            self.now += 86400
            self.app.tick(self.now)
            self.assertEqual(issue()["editor"], "local")
            self.assertEqual(issue()["date"], "2026-12-31")
            self.assertIsNone(self.desk("overview")["profile_date"])

    def test_http_and_events(self):
        srv = Public(("127.0.0.1", 0), Handler, self.app)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        def request(path, token=None, data=None):
            headers = {"Content-Type": "application/json"}
            if token:
                headers["Authorization"] = "Bearer " + token
            c = http.client.HTTPConnection(*srv.server_address, timeout=3)
            try:
                c.request(
                    "POST" if data is not None else "GET",
                    PREFIX + path,
                    encode(data) if data is not None else None,
                    headers,
                )
                r = c.getresponse()
                return r.status, json.loads(r.read())
            finally:
                c.close()

        self.assertEqual(request("edition")[0], 401)
        self.assertEqual(request("events", self.pc, {})[0], 403)
        self.assertEqual(request("profile", self.tv, {})[0], 404)
        status, code = request("enroll", self.tv, {"role": "tv"})
        self.assertEqual(status, 200)
        self.assertFalse(request("paired", self.tv)[1]["paired"])
        self.assertTrue(self.desk("pair", role="tv", **code)["ok"])
        self.assertTrue(request("paired", self.tv)[1]["paired"])
        self.assertEqual(request("edition?debug", self.tv)[0], 404)
        batch = "\n".join(
            f"{uuid.uuid4()} {self.now} {a} {key(story('news', 1))}"
            for a in ["impression", "focus", "feed_open", "detail", "source", "like"]
        )
        for _ in (1, 2):
            self.assertEqual(
                request("events", self.tv, {"batch": batch}), (200, {"accepted": 6})
            )
        self.assertEqual(request("events", self.tv, {"batch": batch + "\nbad"})[0], 400)
        self.assertEqual(len(self.desk("events", limit=10)["rows"]), 6)
        self.now += 31 * 86400
        self.assertEqual(self.desk("events", limit=10)["rows"], [])

    def test_bounded_input(self):
        with self.assertRaises(ValueError):
            self.desk("channels", ids=["http://local"])
        with self.assertRaises(ValueError):
            self.desk(
                "profile",
                date=datetime.now(MSK).date().isoformat(),
                topics=["http://local"],
            )
        with self.app.tx() as db:
            self.assertFalse(read(db, "profile"))
