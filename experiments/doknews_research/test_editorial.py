"""Offline desk v1 integration. No provider calls, no CMS."""
import base64
from contextlib import nullcontext
from datetime import timedelta
import unittest
from unittest.mock import patch

import test_desk as base
from experiments.doknews_research import desk, desk_reviews, desk_posters, server_runner

uid = base.identifier


class EditorialTests(unittest.TestCase):
    setUp = base.DeskTests.setUp
    submit = base.DeskTests.submit
    factory = base.DeskTests.factory
    heartbeat = base.DeskTests.heartbeat
    cmd = base.DeskTests.cmd
    execute = base.DeskTests.execute
    draft = dict(title="Данные исследования", body_text="Результат.", source_url="https://example.org/")
    keys = ["one", "two", "three"]

    def start(self, topic="AI"):
        self.topic = topic
        self.snapshot["task"]["topic"] = topic
        self.snapshot["radar_signals"] = [
            dict(self.snapshot["radar_signals"][0], signal_id=k, editorial_event_key=k,
                 title=k, source_url="https://example.org/" + k) for k in self.keys]
        reply = self.cmd("start", topic, packet=self.snapshot, scheduled_for=self.now,
                         owner=self.owner)
        self.assertTrue(reply["ok"], reply)
        self.execute(reply["run"])
        return self.get(reply["run"])

    def get(self, run):
        return self.cmd("get", self.topic, run_id=run["run_id"])["run"]

    def action(self, op, run, **fields):
        return self.cmd(op, self.topic, run_id=run["run_id"], owner=self.owner, rev=run["rev"], **fields)

    def review(self, run, **fields):
        return self.action("review", run, event_key=run["events"][0],
                           draft=fields.pop("draft", self.draft), **fields)

    def send(self, result="pass"):
        with patch.object(desk_reviews.luna_critique, "critique",
                          return_value=dict(verdict=result, issues=[] if result == "pass" else ["исправить"],
                                            usage=dict(total_tokens=92))) as check:
            self.assertTrue(desk_reviews.process_next(self.ledger, lambda **kw: nullcontext(None)))
            self.assertEqual(check.call_count, 1)
            self.assertEqual(check.call_args.args[2]["dossier"], "Проверка источника.")

    def reserve(self, run, **changes):
        payload = dict(self.draft, operation_id=uid(), state="draft")
        return self.action("save", run, stage="draft_pending", payload=dict(payload, **changes))

    def test_three_articles_one_job_independent_poster_and_recovery(self):
        root = self.start()
        for keys in (self.keys + ["four"], ["one", "one"], ["one", "false"]):
            self.assertEqual(self.action("split", root, event_keys=keys)["reason"], "invalid_event_keys")
        group = self.action("split", root, event_keys=self.keys, rid=self.key)
        self.assertTrue(self.action("split", root, event_keys=self.keys, rid=self.key)["replayed"])
        first, item, last = group["runs"]
        self.assertEqual({r["job_id"] for r in group["runs"]}, {root["job_id"]})
        self.assertEqual(self.r.posts, 1)
        self.assertEqual(self.action("split", first, event_keys=self.keys)["reason"], "cannot_split")
        self.assertEqual(self.action("split", last, event_keys=self.keys)["reason"], "cannot_split")
        self.assertEqual(len(self.cmd("view", self.topic, recovery=True)["runs"]), 3)
        self.assertEqual(self.review(root)["reason"], "stale_revision")
        self.assertEqual(self.action("review", item, event_key="one", draft=self.draft)["reason"], "wrong_event")
        self.assertTrue(self.action("save", last, stage="skipped", reason="нет факта")["ok"])
        self.assertEqual(self.reserve(item)["reason"], "review_required")
        self.assertEqual(self.review(item)["review"]["status"], "queued")
        self.send()
        self.assertEqual(self.reserve(item, title="другая")["reason"], "review_mismatch")
        op = uid()
        pending = self.reserve(item, operation_id=op)["run"]
        saved = self.action("save", pending, stage="draft", operation_id=op, article_id="article",
                            short_id=52, version=1, verified_state="draft")["run"]
        image = b"\x89PNG\r\n\x1a\ncontent"
        upload = self.action("poster", saved, part=0, total=1, upload_id=uid(),
                             chunk=base64.b64encode(image).decode())
        payload = dict(operation_id=upload["operation_id"], article_id="article", expected_version=1,
                       state="published", save_previous=True, poster_meta={"ai_generated": True})
        self.assertEqual(self.action("save", saved, stage="publish_pending",
                                     payload=dict(payload, body_text="замена"))["reason"], "review_mismatch")
        pub = self.action("save", saved, stage="publish_pending", payload=payload)["run"]
        self.assertTrue(desk_posters.fetch(self.controller, upload["operation_id"], "article", 1))
        self.assertFalse(desk_posters.fetch(self.controller, upload["operation_id"], "other", 1))
        self.assertTrue(self.action("save", pub, stage="published", operation_id=upload["operation_id"],
                                    article_id="article", short_id=52, version=2, verified_state="published")["ok"])
        self.assertEqual(self.get(first)["stage"], "ready")
        self.assertEqual(self.get(last)["stage"], "skipped")
        self.snapshot["task"]["topic"] = "bio"
        self.snapshot["radar_signals"] = [self.snapshot["radar_signals"][1]]
        taken = self.cmd("start", "bio", owner=self.owner, packet=self.snapshot, scheduled_for=self.now)
        self.assertEqual((taken["reason"], taken["run_id"]), ("event_taken", item["run_id"]))
        with self.ledger._connect() as db:
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
            self.assertEqual(db.execute("SELECT count(*) FROM jobs").fetchone()[0], 1)

    def test_only_one_correction_per_article(self):
        run = self.start("politics_laws")
        self.assertEqual(self.action("split", run, event_keys=self.keys)["reason"], "cannot_split")
        first = self.review(run, rid=self.key, local_checked=True)
        self.assertEqual(first["review"]["status"], "queued")
        self.assertTrue(self.review(run, rid=self.key, local_checked=True)["replayed"])
        self.assertEqual(self.review(run)["review"], first["review"])
        changed = dict(self.draft, title="исправлено")
        self.assertEqual(self.review(run, draft=changed)["reason"], "review_closed")
        self.send("revise")
        self.assertEqual(self.get(run)["review"]["issues"], ["исправить"])
        self.assertEqual(self.reserve(run)["reason"], "review_required")
        self.assertEqual(self.review(run, draft=changed)["review"]["attempt"], 2)
        self.send("revise")
        self.assertEqual(self.review(run)["reason"], "review_closed")
        self.assertFalse(desk_reviews.process_next(self.ledger, lambda **kw: self.fail()))

    def test_verified_quota_only(self):
        self.r.mode = "failed"
        run = self.start("bio")
        self.assertEqual(run["stage"], "local")
        ready = self.action("save", run, stage="ready", dossier="проверено")["run"]
        first, other = self.action("split", ready, event_keys=self.keys[:2])["runs"]
        self.assertEqual(self.review(first)["reason"], "manual_check_required")
        self.assertEqual(self.review(other, local_checked=True)["review"]["status"], "manual")
        self.assertTrue(self.reserve(other)["ok"])
        self.assertFalse(desk_reviews.process_next(self.ledger, lambda **kw: self.fail()))

    def test_skipped_timeout_and_restart_do_not_resubmit(self):
        group = self.action("split", self.start(), event_keys=self.keys)["runs"]
        for run in group:
            self.assertTrue(self.review(run)["ok"])
        self.action("save", group[0], stage="skipped", reason="отмена")
        with patch.object(desk_reviews.luna_critique, "critique", side_effect=TimeoutError("private")):
            self.assertTrue(desk_reviews.process_next(self.ledger, lambda **kw: nullcontext(None)))
        self.assertEqual(self.get(group[1])["review"]["status"], "unavailable")
        self.assertEqual(self.reserve(group[1])["reason"], "review_required")
        self.assertEqual(self.get(group[0])["review"]["status"], "cancelled")
        with self.ledger._connect(write=True) as db:
            db.execute("UPDATE desk_reviews SET status='running' WHERE status='queued'")
        desk_reviews.initialize(self.ledger)
        self.assertEqual(self.get(group[2])["review"]["status"], "unavailable")
        self.assertFalse(desk_reviews.process_next(self.ledger, lambda **kw: self.fail()))
        self.assertIsNone(self.cmd("view", self.topic)["active_job"])

    def test_worker_and_hold(self):
        run = self.start("bio")
        self.review(run)
        process = desk_reviews.process_next
        with patch.object(server_runner, "validate_runtime"), patch.object(
                desk_reviews.luna_critique, "critique", return_value=dict(verdict="hold", issues=["нет факта"])), patch.object(
                    desk_reviews, "process_next", wraps=lambda ledger: process(ledger, lambda **kw: nullcontext(None))):
            self.assertEqual(server_runner.worker(self.cfg, once=True), 0)
        self.assertEqual(self.get(run)["review"]["status"], "hold")
        self.assertEqual(self.reserve(run)["reason"], "review_required")

    def test_watch_is_atomic_and_visible(self):
        later = (desk.timestamp(self.now) + timedelta(hours=2)).isoformat()
        card = dict(key="study", rev=0, trigger="новый отчёт", fact="идёт набор",
                    url="https://example.org/", review_at=later)
        self.assertFalse(self.cmd("watch", scheduled_for=self.now, notes={"story_watch_v1": [card, card]})["ok"])
        self.assertTrue(self.cmd("watch", scheduled_for=self.now, notes={"story_watch_v1": [card]})["ok"])
        self.assertFalse(self.cmd("view")["due"])
        with patch.object(desk, "utc_now", return_value=later):
            self.assertEqual(self.cmd("view")["due"], [dict(card, rev=1)])
        self.assertEqual(self.r.posts, 0)
