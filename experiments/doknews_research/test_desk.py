"""Offline end-to-end checks. Uses the same routed TestClient as the Agents fixtures."""
from dataclasses import replace
from datetime import timedelta
from uuid import uuid4
import unittest
from unittest.mock import patch

import test_server as base
from experiments.doknews_research import desk, server_runner as runner


def identifier():
    return str(uuid4())


class Responses:
    def __init__(self):
        self.posts = 0
        self.mode = "completed"

    def create(self, **kwargs):
        self.posts += 1
        self.params = kwargs
        if self.mode == "timeout":
            raise TimeoutError()
        if self.mode == "refused":
            raise ValueError()
        return self.record("queued" if self.mode == "interrupt" else self.mode)

    def retrieve(self, rid):
        if self.mode == "interrupt":
            raise TimeoutError()
        return self.record(self.mode)

    def record(self, status):
        return {"id": "resp_test", "status": status, "metadata": self.params["metadata"],
                "model": "gpt-6-luna", "service_tier": "default",
                "error": {"code": "insufficient_quota"} if status == "failed" else None,
                "usage": {"input_tokens": 100, "output_tokens": 30, "total_tokens": 130,
                          "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2}},
                "tool_usage": {"web_search": {"num_requests": 0}},
                "output": [{"id": "ws_1", "type": "web_search_call", "action": {"type": "open_page"}},
                           {"type": "message", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": "Проверка источника."}]}]}


class DeskTests(unittest.TestCase):
    submit = base.ServerFlowTests.submit
    factory = base.ServerFlowTests.factory
    heartbeat = base.ServerFlowTests.heartbeat

    def setUp(self):
        base.ServerFlowTests.setUp(self)
        self.cfg = self.controller.config = replace(self.cfg, doknews_transport="responses")
        self.r = self.client.responses = Responses()
        self.key, self.owner = identifier(), identifier()
        self.now = base.utc_now()
        self.snapshot["radar_signals"][0]["editorial_event_key"] = "news"
        self.ledger = self.controller.ledger

    def cmd(self, op, topic="videogames", rid=None, **data):
        payload = {"consumer": desk.DESK, "request_id": rid or identifier(),
                   "snapshot": dict(schema_version=1, topic=topic, task_id=desk.TASKS[topic], op=op, **data)}
        response = self.submit(payload)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["desk"]

    def begin(self, topic="videogames", event="news", rid=None):
        self.snapshot["task"]["topic"] = topic
        self.snapshot["radar_signals"][0].update(editorial_event_key=event, signal_id=event)
        return self.cmd("start", topic, rid, packet=self.snapshot, owner=self.owner, scheduled_for=self.now)

    def execute(self, run):
        return runner.execute_job(self.cfg, self.ledger, run["job_id"], client_factory=self.factory)

    def test_snapshot_reservation_and_replay(self):
        self.assertEqual(self.cmd("view", "anime")["transport"], "responses")
        self.snapshot["radar_signals"][0]["version"] = 0
        self.assertFalse(self.begin()["ok"])
        self.assertEqual(self.cmd("view")["runs"], [])
        self.snapshot["radar_signals"][0]["version"] = 1
        first = self.begin(rid=self.key)
        self.assertTrue(self.begin(rid=self.key)["replayed"])
        self.assertEqual(self.begin(event="other", rid=self.key)["reason"], "request_conflict")
        self.assertEqual(self.begin(event="other")["reason"], "slot_used")
        self.assertEqual(self.begin("AI")["reason"], "event_taken")
        self.assertEqual(self.begin("AI", "other")["reason"], "pending_shared_job")
        self.assertEqual(self.cmd("view")["active_job"], first["run"]["job_id"])

    def test_early_start_keeps_the_planned_slot(self):
        self.now = (desk.timestamp(self.now) + timedelta(minutes=5)).isoformat()
        self.assertTrue(self.cmd("watch", scheduled_for=self.now, notes={})["ok"])
        self.assertEqual(self.cmd("watch", scheduled_for=self.now, notes={})["reason"],
                         "watch_already_recorded")
        self.assertTrue(self.begin()["ok"])
        self.assertEqual(self.begin(event="second")["reason"], "slot_used")

    def test_slot_bounds_and_cybersecurity_parity(self):
        cmd = dict(topic="cybersecurity", scheduled_for="2026-12-24T20:00:00+03:00")
        for now in ("2026-12-24T16:54:00Z", "2026-12-24T23:00:00Z"):
            self.assertEqual(desk.slot_for(cmd, now), "2026-12-24T17:00:00+00:00")
        for now in ("2026-12-24T16:53:59Z", "2026-12-24T23:00:01Z"):
            with self.assertRaisesRegex(desk.Invalid, "slot_outside_window"):
                desk.slot_for(cmd, now)
        cmd["scheduled_for"] = "2026-12-24T21:00:00+03:00"
        with self.assertRaisesRegex(desk.Invalid, "cybersecurity_not_scheduled"):
            desk.slot_for(cmd, "2026-12-24T17:55:00Z")

    def test_responses_and_backwards_switch(self):
        run = self.begin()["run"]
        self.cfg = self.controller.config = replace(self.cfg, doknews_transport="agents")
        result = self.execute(run)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.r.posts, 1)
        self.assertEqual(self.r.params["max_tool_calls"], 8)
        self.assertIn("https://example.com/primary", self.r.params["input"])
        self.assertIn("source_url", self.r.params["instructions"])
        self.assertNotIn("environment", self.r.params)
        self.assertEqual(self.controller.status(run["job_id"])["receipt"]["web_requests"], 0)
        self.assertEqual(self.controller.result(run["job_id"])["dossier_markdown"], "Проверка источника.")
        self.assertEqual(self.cmd("view")["recent"][0]["stage"], "ready")
        new = self.begin("AI", "another")["run"]
        self.assertEqual(self.execute(new)["status"], "completed")
        self.assertEqual(self.sessions.creates, 1)
        self.assertEqual(self.r.posts, 1)

    def test_resume_only_follows_persisted_id(self):
        self.r.mode = "interrupt"
        with patch.object(runner.responses_worker.time, "sleep"):
            job = self.execute(self.begin()["run"])
        self.assertNotEqual(job["status"], "completed")
        self.r.mode = "completed"
        result = runner.reconcile_job(self.cfg, self.ledger, job, client_factory=self.factory)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.r.posts, 1)

    def test_ambiguous_create_does_not_retry_or_fallback(self):
        self.r.mode = "timeout"
        job = self.execute(self.begin()["run"])
        self.assertEqual(job["status"], "unknown")
        runner.reconcile_job(self.cfg, self.ledger, job, client_factory=self.factory)
        self.assertEqual(self.r.posts, 1)
        self.assertEqual(self.cmd("view")["route"], "server_api")
        self.assertEqual(self.cmd("view")["active_job"], job["job_id"])
        self.assertEqual(self.cmd("view")["recent"][0]["stage"], "research")

    def invalid_response(self, message):
        run = self.begin(rid=self.key)["run"]
        self.r.mode = "interrupt"
        with patch.object(runner.responses_worker.time, "sleep"):
            job = self.execute(run)
        self.assertNotEqual(job["status"], "completed")
        record = self.r.record("failed")
        record.update(error={"code": "invalid_request_error", "message": message}, usage=None,
                      output=[{"id": "one", "type": "web_search_call", "status": "completed",
                               "action": {"type": "open_page"}},
                              {"id": "two", "type": "web_search_call", "status": "completed",
                               "action": {"type": "search"}},
                              {"id": "three", "type": "web_search_call", "status": "incomplete"}])
        with patch.object(self.r, "retrieve", return_value=record) as retrieve:
            final = runner.reconcile_job(self.cfg, self.ledger, job, client_factory=self.factory)
        retrieve.assert_called_once_with("resp_test")
        self.assertEqual(final["status"], "failed")
        return run, final

    def test_blocked_response_does_not_leave_phantom_research(self):
        run, job = self.invalid_response("Your request was blocked. PRIVATE-DIAGNOSTIC")
        self.assertFalse(job["usage_limit_verified"])
        self.assertTrue(job["response_settled"])
        view = self.cmd("view")
        detail = self.cmd("get", run_id=run["run_id"])["run"]
        self.assertEqual(view["runs"], [])
        self.assertIsNone(view["active_job"])
        self.assertEqual(view["route"], "server_api")
        for card in (view["recent"][0], detail):
            self.assertEqual(card["stage"], "failed")
            self.assertEqual(card["failure_code"], "invalid_request_error")
            self.assertEqual(card["failure_detail"], "request_blocked")
            self.assertEqual(card["retry_advice"], "do_not_repeat")
        self.assertTrue(job["receipt"]["response_proof"]["web_search_incomplete"])
        self.assertNotIn("PRIVATE-DIAGNOSTIC", str((job, view, detail)))
        self.assertTrue(self.begin(rid=self.key)["replayed"])
        self.assertEqual(self.r.posts, 1)
        self.assertEqual(self.begin("AI", "other")["run"]["stage"], "research")

    def test_generic_invalid_request_is_not_a_confirmed_block(self):
        run, job = self.invalid_response("Invalid input. PRIVATE-DIAGNOSTIC")
        detail = self.cmd("get", run_id=run["run_id"])["run"]
        self.assertEqual(detail["failure_code"], "invalid_request_error")
        self.assertNotIn("failure_detail", detail)
        self.assertNotIn("failure_detail", self.cmd("view")["recent"][0])
        self.assertNotIn("PRIVATE-DIAGNOSTIC", str(job))

    def test_verified_quota_switches_and_expires(self):
        self.r.mode = "failed"
        run = self.begin()["run"]
        self.assertTrue(self.execute(run)["usage_limit_verified"])
        self.assertEqual(self.cmd("get", run_id=run["run_id"])["run"]["stage"], "local")
        self.assertEqual(self.cmd("view")["recent"][0]["stage"], "local")
        self.assertEqual(self.begin("anime", "two")["run"]["route"], "chatgpt")
        self.assertEqual(self.cmd("view")["route"], "chatgpt")
        with self.ledger._connect(write=True) as db:
            db.execute("UPDATE jobs SET updated_at='2026-01-01T00:00:00Z'")
        self.assertEqual(self.cmd("view")["route"], "server_api")
        self.assertEqual(self.r.posts, 1)

    def test_non_quota_429_no_fallback(self):
        self.r.mode = "refused"
        with patch.object(runner.pilot, "safe_error", return_value={
                "http_status": 429, "error": {"code": "rate_limit_exceeded"}}):
            self.assertTrue(self.execute(self.begin()["run"])["response_settled"])
        self.assertIsNone(self.cmd("view")["active_job"])
        self.assertEqual(self.cmd("view")["route"], "server_api")

    def test_create_quota_no_job_held(self):
        self.r.mode = "refused"
        with patch.object(runner.pilot, "safe_error", return_value={
                "http_status": 429, "error": {"code": "insufficient_quota"}}):
            self.assertTrue(self.execute(self.begin()["run"])["usage_limit_verified"])
        self.assertIsNone(self.cmd("view")["active_job"])
        self.assertEqual(self.cmd("view")["route"], "chatgpt")

    def test_incomplete_is_not_a_dossier(self):
        self.r.mode = "incomplete"
        self.assertFalse(self.execute(self.begin()["run"])["dossier_sha256"])
        self.assertIsNone(self.cmd("view")["active_job"])
        self.assertEqual(self.cmd("view")["route"], "server_api")

    def legacy_ready(self):
        # Before desk reviews existed these runs had no check_draft marker.
        run = self.begin()["run"]
        self.execute(run)
        with self.ledger._connect(write=True) as db:
            db.execute("UPDATE desk_runs SET data=json_remove(data,'$.check_draft') WHERE run_id=?",
                       (run["run_id"],))
        return run

    def test_unknown_article_write_survives_new_owner_without_locking_newsroom(self):
        run = self.legacy_ready()
        rid = run["run_id"]
        args = dict(owner=self.owner, run_id=rid)
        operation = identifier()
        payload = dict(title="Draft", body_text="Test", operation_id=operation, state="draft")
        self.assertTrue(self.cmd("save", **args, rev=1, stage="draft_pending", payload=payload)["ok"])
        self.assertFalse(self.cmd("save", **args, rev=1, stage="skipped", reason="stale")["ok"])
        self.assertFalse(self.cmd("save", **args, rev=2, stage="ready")["ok"])
        self.assertTrue(self.cmd("save", **args, rev=2, stage="draft_pending",
                                 park=True, reason="inspect")["ok"])
        self.assertTrue(self.begin("bio", "two")["ok"])
        args["owner"] = identifier()
        self.assertTrue(self.cmd("claim", **args, rev=3)["ok"])
        self.assertEqual(self.cmd("get", run_id=rid)["run"]["data"]["pending"], payload)
        self.assertFalse(self.cmd("get", "crypto", run_id=rid)["ok"])
        self.assertTrue(self.cmd("save", **args, rev=4, stage="draft", operation_id=operation,
                                 article_id="slug", short_id=1, version=1, verified_state="draft")["ok"])
        target = dict(article_id="slug", expected_version=1, state="published", operation_id=identifier())
        self.assertTrue(self.cmd("save", **args, rev=5, stage="publish_pending", payload=target)["ok"])
        self.assertFalse(self.cmd("save", **args, rev=6, stage="published", operation_id=target["operation_id"],
                                  article_id="foreign", short_id=1, version=2, verified_state="published")["ok"])
        self.assertTrue(self.cmd("save", **args, rev=6, stage="published", operation_id=target["operation_id"],
                                 article_id="slug", short_id=1, version=2, verified_state="published")["ok"])

    def test_paired_dossier_and_separate_scans(self):
        for topic in ("cinema", "media"):
            self.assertTrue(self.cmd("watch", topic, scheduled_for=self.now, notes={"facts": []})["ok"])
        run = self.begin("cinema")["run"]
        self.execute(run)
        self.snapshot["task"]["topic"] = "media"
        self.snapshot["radar_signals"][0]["editorial_event_key"] = "separate"
        other = self.cmd("start", "media", scheduled_for=self.now, packet=self.snapshot,
                         reuse_from=run["run_id"], owner=self.owner, evidence="second source")
        self.assertEqual(other["run"]["job_id"], run["job_id"])
        self.assertEqual(other["run"]["route"], "paired_dossier")
        self.assertEqual(self.r.posts, 1)

    def test_bounded_rotation_and_incomplete_scan(self):
        ids = sorted(identifier() for _ in range(39))
        old = "2020-01-01T00:00:00Z"
        cards = [[x, old if i < 28 else None, old, False] for i, x in enumerate(ids)]
        self.assertTrue(self.cmd("carry", archive_version=5142, rotation={"due": ids[2]})["ok"])
        partial = self.cmd("overview", cards=cards, complete=False)
        self.assertEqual(partial["rotation"], {"due": ids[2]})
        selected = self.cmd("overview", cards=cards, complete=True)
        self.assertEqual(len(selected["selected"]), 30)
        self.assertEqual(selected["selected"][0], ids[3])
        self.assertEqual(selected["shown"]["other"], 10)
        self.assertNotIn("other", self.cmd("view")["rotation"])
        self.assertTrue(self.cmd("watch", scheduled_for=self.now,
                                 notes={"rotation": selected["rotation"]})["ok"])
        self.assertEqual(self.cmd("view")["rotation"], selected["rotation"])
        self.assertEqual(self.cmd("overview", cards=cards, complete=True)["selected"][0], ids[23])
        self.assertFalse(self.cmd("overview", cards=cards + cards, complete=True)["ok"])

    def test_archive_pointer_protects_one_event_only(self):
        pointer = dict(run_id=identifier(), article_id="old", operation_id=identifier(),
                       event_key="news", start_line=100, max_lines=200)
        self.assertTrue(self.cmd("carry", archive_version=5142, rotation={}, pending=[pointer])["ok"])
        self.assertFalse(self.cmd("carry", archive_version=5142, rotation={})["ok"])
        self.assertEqual(self.cmd("view")["legacy_pending"], [pointer])
        self.assertEqual(self.begin()["reason"], "legacy_event_unresolved")
        self.assertTrue(self.begin(event="independent")["ok"])

    def poster_target(self):
        run = self.legacy_ready()
        args = dict(owner=self.owner, run_id=run["run_id"])
        draft = dict(title="Draft", body_text="Test", operation_id=identifier(), state="draft")
        self.assertTrue(self.cmd("save", **args, rev=1, stage="draft_pending", payload=draft)["ok"])
        self.assertTrue(self.cmd("save", **args, rev=2, stage="draft", operation_id=draft["operation_id"],
                                 article_id="slug", short_id=1, version=1, verified_state="draft")["ok"])
        return dict(**args, rev=3)

    def test_generated_poster_handoff(self):
        import base64
        from experiments.doknews_research import desk_posters
        args = self.poster_target()
        photo = b"\x89PNG\r\n\x1a\n" + b"x" * 180000
        encoded = base64.b64encode(photo).decode()
        key = identifier()
        first = dict(**args, upload_id=key, part=0, total=2, chunk=encoded[:240000])
        last = dict(first, part=1, chunk=encoded[240000:])
        self.assertFalse(self.cmd("poster", **last)["ok"])
        self.assertFalse(self.cmd("poster", **dict(first, owner=identifier()))["ok"])
        self.assertFalse(self.cmd("poster", **dict(first, rev=2))["ok"])
        self.assertFalse(self.cmd("poster", **first)["complete"])
        self.assertEqual(self.cmd("poster", **dict(first, chunk="A"*240000))["reason"], "part_conflict")
        done = self.cmd("poster", rid=self.key, **last)
        operation = done["operation_id"]
        self.assertTrue(done["complete"])
        self.assertEqual(self.cmd("poster", rid=self.key, **last)["operation_id"], operation)
        with self.ledger._connect() as db:
            self.assertLess(db.execute("SELECT max(length(command)) FROM desk_log WHERE op='poster'").fetchone()[0], 1000)
        self.assertIsNone(desk_posters.fetch(self.controller, operation, "slug", 1))
        target = dict(article_id="slug", expected_version=1, operation_id=operation,
                      state="published", save_previous=True, poster_meta={"ai_generated": True})
        self.assertFalse(self.cmd("save", **args, stage="publish_pending", payload=dict(target, poster_url="x"))["ok"])
        self.assertTrue(self.cmd("save", **args, stage="publish_pending", payload=target)["ok"])
        self.assertIsNone(desk_posters.fetch(self.controller, operation, "other", 1))
        self.assertIsNone(desk_posters.fetch(self.controller, operation, "slug", 2))
        async def local(scope, receive, send):
            await self.app(dict(scope, client=("127.0.0.1", 4321)), receive, send)
        with base.TestClient(local, base_url="http://127.0.0.1:9000") as http:
            headers = {"X-Doknews-Poster": "1"}
            body = dict(operation_id=operation, article_id="slug", expected_version=1)
            endpoint = "/research/desk/poster"
            self.assertEqual(self.http.post(endpoint, headers=headers, json=body).status_code, 404)
            self.assertEqual(http.post(endpoint, headers={**headers, "Forwarded":"for=x"}, json=body).status_code, 404)
            result = http.post(endpoint, headers=headers, json=body)
            self.assertEqual(result.content, photo)
            self.assertEqual(result.headers["x-poster-sha256"], done["sha256"])
        self.assertTrue(self.cmd("save", **dict(args, rev=4), stage="published", operation_id=operation,
                                 article_id="slug", short_id=1, version=2, verified_state="published")["ok"])
        self.assertEqual(desk_posters.fetch(self.controller, operation, "slug", 1)[0], photo)
        with self.ledger._connect(write=True) as db:
            desk_posters.prune(db, "2100-01-01T00:00:00+00:00")
            self.assertEqual(db.execute("SELECT count(*) FROM desk_parts").fetchone()[0], 0)
        self.assertIsNone(desk_posters.fetch(self.controller, operation, "slug", 1))

    def test_bad_poster_has_no_effect(self):
        args = self.poster_target()
        rec = dict(**args, upload_id=identifier(), part=0, total=1, chunk="aGVsbG8=")
        self.assertFalse(self.cmd("poster", **rec)["ok"])
        self.assertFalse(self.cmd("poster", **dict(rec, total=60))["ok"])
        self.assertFalse(self.cmd("poster", **dict(rec, chunk="!!!!"))["ok"])
        with self.ledger._connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM desk_parts").fetchone()[0], 0)
        self.assertEqual(self.cmd("get", run_id=args["run_id"])["run"]["rev"], 3)

    def seed_recovery(self):
        # Use actual settled jobs so that stored research and projected stages differ.
        failed, _ = self.invalid_response("Your request was blocked.")
        self.r.mode = "completed"
        complete = self.begin("AI", "other")["run"]
        self.assertEqual(self.execute(complete)["status"], "completed")
        start = desk.timestamp("2026-01-01T00:00:00Z")
        stages = (["research", "ready", "draft_pending", "publish_pending"] +
                  ["research"] * 40 + ["draft"] * 10)
        expected = {}
        with self.ledger._connect(write=True) as db:
            for i, stage in enumerate(stages):
                rid = identifier()
                slot = (start + timedelta(hours=i)).isoformat()
                job = None
                data = dict(events=[rid], signals=[dict(title="fixture")])
                if stage == "research":
                    job = (failed if i else complete)["job_id"]
                if stage == "ready":
                    data["dossier"] = "saved offline"
                if stage == "draft_pending":
                    data["pending"] = dict(operation_id=identifier(), state="draft",
                                           title="fixture", body_text="saved text")
                if stage == "publish_pending":
                    data.update(article_id="slug", version=1, short_id=1)
                    data["pending"] = dict(operation_id=identifier(), state="published",
                                           article_id="slug", expected_version=1)
                db.execute("INSERT INTO desk_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                           (rid, "anime", slot, self.owner, 3, stage, job,
                            "server_api" if job else "chatgpt", desk.json_bytes(data).decode(), slot))
                if i < 4:
                    expected[rid] = (stage if i else "ready", job, data)
                if stage == "draft":
                    db.execute("INSERT INTO desk_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                               (identifier(), "bio", slot, "", 1, stage, None, "chatgpt",
                                desk.json_bytes(data).decode(), slot))
        return expected

    def test_recovery_pages(self):
        expected = self.seed_recovery()
        with self.ledger._connect() as db:
            original = list(db.iterdump())
        posts = self.r.posts
        ordinary = self.cmd("view", "anime")
        self.assertNotIn("next_before_slot", ordinary)
        self.assertEqual([r["stage"] for r in ordinary["runs"]], ["draft"] * 10)
        page = self.cmd("view", "bio", recovery=True)
        self.assertEqual(len(page["runs"]), 10)
        self.assertIsNone(page["next_before_slot"])
        cursors, pointers, sizes = [], {}, []
        for _ in range(7):
            args = {"before_slot": cursors[-1]} if cursors else {}
            page = self.cmd("view", "anime", recovery=True, **args)
            self.assertTrue(page["ok"])
            sizes.append(len(page["runs"]))
            for r in page["runs"]:
                self.assertNotIn(r["run_id"], pointers)
                self.assertEqual(set(r), {"run_id", "job_id", "slot", "stage", "rev", "owner", "claimable"})
                pointers[r["run_id"]] = r
            cursor = page["next_before_slot"]
            if cursor is None:
                break
            self.assertNotIn(cursor, cursors)
            cursors.append(cursor)
        self.assertEqual(sizes, [10, 0, 0, 0, 0, 4])
        self.assertEqual(len(pointers), 14)
        for rid, (stage, job, data) in expected.items():
            self.assertTrue(pointers[rid]["claimable"])
            detail = self.cmd("get", "anime", run_id=rid)["run"]
            self.assertEqual(pointers[rid], {k: detail[k] for k in pointers[rid]})
            self.assertEqual((detail["stage"], detail["job_id"], detail["data"]), (stage, job, data))
            self.assertFalse(self.cmd("get", "bio", run_id=rid)["ok"])
        with self.ledger._connect() as db:
            self.assertEqual(list(db.iterdump()), original)
        self.assertEqual(self.r.posts, posts)
        for rid, (_, job, data) in expected.items():
            result = self.cmd("claim", "anime", run_id=rid, owner=identifier(), rev=3)
            self.assertTrue(result["ok"])
            reread = self.cmd("get", "anime", run_id=rid)["run"]
            self.assertEqual((reread["rev"], reread["job_id"], reread["data"]), (4, job, data))

    def test_recovery_cursor_and_scope(self):
        for bad in (None, 1, "garbage", "2026-02-30T00:00:00+00:00", "2026-01-01T12:30:00+00:00"):
            self.assertEqual(self.cmd("view", recovery=True, before_slot=bad)["reason"],
                             "invalid_before_slot")
        self.assertFalse(self.cmd("view", recovery=1)["ok"])
        self.assertFalse(self.cmd("view", before_slot="ignored")["ok"])
        wrong = dict(schema_version=1, topic="media", task_id=desk.TASKS["AI"], op="view", recovery=True)
        res = self.submit(dict(consumer=desk.DESK, request_id=identifier(), snapshot=wrong))
        self.assertEqual(res.json()["desk"]["reason"], "wrong_task_or_topic")
        self.assertEqual(self.cmd("view", "media", recovery=True)["runs"], [])

    def test_recovery_owner_race(self):
        from concurrent.futures import ThreadPoolExecutor
        run = self.begin()["run"]
        self.execute(run)
        row = self.cmd("view", recovery=True)["runs"][0]
        self.assertFalse(row["claimable"])
        args = dict(run_id=row["run_id"], rev=row["rev"])
        self.assertEqual(self.cmd("claim", owner=identifier(), **args)["reason"], "owner_busy")
        expires = (desk.timestamp(run["updated_at"]) + timedelta(minutes=25)).isoformat()
        with patch.object(desk, "utc_now", return_value=expires):
            self.assertTrue(self.cmd("view", recovery=True)["runs"][0]["claimable"])
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda owner: self.cmd("claim", owner=owner, **args),
                                        [identifier(), identifier()]))
        self.assertEqual(sorted(r.get("reason", "ok") for r in results), ["ok", "stale_revision"])
        self.assertEqual(self.cmd("get", run_id=row["run_id"])["run"]["rev"], row["rev"] + 1)
