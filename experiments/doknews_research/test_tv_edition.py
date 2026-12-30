"""Offline tests through the authenticated route, real SQLite and isolated worker logic."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.doknews_research import server_runner, tv_edition as tv
from experiments.doknews_research.server_config import ResearchError, ServerConfig, utc_now
from experiments.doknews_research.server_control import Controller

spec = importlib.util.spec_from_file_location("tv_test_router", ROOT / "routers" / "research.py")
routes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(routes)

KEYS = ["library." + "a"*64, "youtube.AbCd_Ef-Gh1", "news." + "1"*24]
PLAN = {"title": "Утро", "groups": [{"title": "Исследования", "layout": "split", "keys": [3, 1]},
                                   {"title": "С любимого канала", "layout": "hero", "keys": [2]}]}


def response(plan):
    return dict(model=tv.MODEL, service_tier="default", status="completed",
                usage={"input_tokens": 150, "output_tokens": 90, "total_tokens": 240},
                output=[dict(type="message", role="assistant", status="completed",
                             content=[dict(type="output_text", text=json.dumps(plan))])])


class TvTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = ServerConfig(Path(tmp.name), Path(tmp.name), Path(sys.executable), api_enabled=True)
        self.control = Controller(self.cfg)
        self.ledger = self.control.ledger
        (self.cfg.state_dir / "worker-status.json").write_text(
            json.dumps(dict(observed_at=utc_now(), phase="idle")), encoding="utf-8")
        app = FastAPI()
        app.state.research_controller = self.control
        app.state.research_service_token = "mock-service"
        app.include_router(routes.router)
        self.http = TestClient(app)
        self.addCleanup(self.http.close)
        self.auth = {"Authorization": "Bearer mock-service"}
        self.input = dict(schema_version=1, date=tv.today(), topics=["космос"],
                          items=[dict(key=k, kind=k.split(".")[0], title="Космос", tag="Тема", score=10)
                                 for k in KEYS])
        self.body = dict(request_id=str(uuid4()), consumer=tv.CONSUMER, snapshot=self.input)
        self.create = Mock(return_value=response(PLAN))
        self.factory = Mock(return_value=nullcontext(SimpleNamespace(responses=SimpleNamespace(create=self.create))))

    def post(self, body=None):
        return self.http.post("/research/jobs", json=body or self.body, headers=self.auth)

    def step(self):
        return tv.process_next(self.ledger, client_factory=self.factory)

    def test_auth_and_closed_request(self):
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            self.assertEqual(self.http.post("/research/jobs", headers=headers, json=self.body).status_code, 401)
        self.assertEqual(self.post(dict(self.body, model="other")).status_code, 422)
        for change in ({"date": "2000-01-01"}, {"schema_version": True}, {"topics": ["x"]*9},
                       {"topics": ["x"*49]}, {"items": []}, {"items": self.input["items"]*17},
                       {"items": self.input["items"]*2}, {"debug": "x"}):
            res = self.post(dict(self.body, snapshot=dict(self.input, **change)))
            self.assertEqual(res.status_code, 422)
            self.assertEqual(res.json()["detail"]["admission"]["admission"], "rejected_before_enqueue")
        for change in ({"key": "library.ab"}, {"kind": "news"}, {"score": True}, {"tag": "x"*41},
                       {"title": "x"*121}, {"title": "https://example.invalid"}, {"score": -21},
                       {"title": "Bearer private"}, {"url": "x"}, {"score": 21}):
            snapshot = dict(self.input, items=[dict(self.input["items"][0], **change)])
            self.assertEqual(self.post(dict(self.body, snapshot=snapshot)).status_code, 422)
        self.assertIsNone(tv.blocking_job_id(self.ledger))
        self.assertFalse(self.step())
        self.create.assert_not_called()
        (self.cfg.state_dir / "worker-status.json").unlink()
        self.assertEqual(self.post().json()["detail"]["code"], "worker_not_ready")
        self.control.config = replace(self.cfg, api_enabled=False)
        self.assertEqual(self.post().json()["detail"]["code"], "research_disabled")

    def test_route_worker_result_and_exact_replay(self):
        first = self.post()
        self.assertEqual(first.status_code, 202)
        self.assertNotIn("Космос", first.text)
        job = first.json()["job_id"]
        url = "/research/jobs/" + job
        self.assertEqual(self.http.get(url, headers={}).status_code, 401)
        self.assertEqual(self.http.get(url+"/result", headers=self.auth).status_code, 409)
        self.assertEqual(self.control.readiness(tv.CONSUMER)["blocking_job_id"], job)
        self.assertTrue(self.control.readiness("doknews-api-hourly")["ready"])
        self.assertIsNone(self.ledger.next_queued())
        with patch.object(server_runner, "validate_runtime"), patch.object(server_runner.pilot, "make_client", self.factory):
            self.assertEqual(server_runner.worker(self.cfg, once=True), 0)
        self.create.assert_called_once()
        options = self.create.call_args.kwargs
        self.assertEqual(options["model"], tv.MODEL)
        self.assertEqual(options["service_tier"], "default")
        self.assertIs(options["store"], False)
        self.assertNotIn("tools", options)
        self.assertLessEqual(options["max_output_tokens"], 2000)
        for key in KEYS:
            self.assertNotIn(key, options["input"])
        state = self.http.get(url+"?proof=true&with_readiness=true", headers=self.auth).json()
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["receipt"]["submission_attempts"], 1)
        self.assertEqual(state["receipt"]["usage"]["total_tokens"], 240)
        self.assertEqual(self.http.get(url+"/result").status_code, 401)
        delivery = self.http.get(url+"/result", headers=self.auth).json()
        raw = delivery["dossier_markdown"].encode()
        self.assertEqual(delivery["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(delivery["bytes"], len(raw))
        plan = json.loads(raw)
        self.assertEqual(plan["date"], self.input["date"])
        self.assertEqual(plan["groups"][0]["keys"], [KEYS[2], KEYS[0]])
        self.assertEqual(self.post().json()["job_id"], job)
        self.assertEqual(self.post(dict(self.body, request_id=str(uuid4()))).json()["detail"]["code"], "consumer_busy")
        changed = dict(self.body, snapshot=dict(self.input, topics=[]))
        self.assertEqual(self.post(changed).json()["detail"]["code"], "request_conflict")
        with self.ledger._connect(write=True) as db:
            self.assertIsNone(db.execute("SELECT packet FROM tv_editions").fetchone()[0])
            db.execute("UPDATE tv_editions SET result='altered'")
        self.assertEqual(self.http.get(url+"/result", headers=self.auth).json()["detail"]["code"], "result_integrity")

    def test_concurrent_admission_and_claim(self):
        def attempt(_):
            try:
                return self.control.submit(dict(self.body, request_id=str(uuid4())))["job_id"]
            except ResearchError as exc:
                self.assertEqual(exc.code, "consumer_busy")
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = list(filter(None, pool.map(attempt, range(20))))
            self.assertEqual(len(jobs), 1)
            self.assertEqual(sum(pool.map(lambda _: self.step(), range(12))), 1)
        self.create.assert_called_once()
        self.assertEqual(self.control.status(jobs[0])["status"], "completed")

    def test_timeout_and_crash_never_repeat(self):
        job = self.control.submit(self.body)["job_id"]

        observed = []

        def timeout(**kwargs):
            observed.append(Controller(self.cfg).status(job))
            raise TimeoutError("private exception text")

        self.create.side_effect = timeout
        self.assertTrue(self.step())
        self.assertEqual(observed[0]["status"], "running")
        self.assertTrue(observed[0]["new_research_submitted"])
        self.assertEqual(self.control.status(job)["status"], "unknown")
        self.assertNotIn("private exception", str(self.control.status(job)))
        self.assertFalse(self.step())
        self.assertEqual(self.post().json()["job_id"], job)
        tomorrow = "2030-03-25"
        with patch.object(tv, "today", return_value=tomorrow):
            self.assertEqual(self.post().json()["job_id"], job)
            next_body = dict(self.body, request_id=str(uuid4()), snapshot=dict(self.input, date=tomorrow))
            next_job = self.control.submit(next_body)["job_id"]
            self.create.side_effect = KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                self.step()
            tv.initialize(self.ledger)
            self.assertEqual(self.control.status(next_job)["status"], "unknown")
            self.assertFalse(self.step())
            self.assertEqual(self.create.call_count, 2)

    def test_failed_preflight_never_claims_provider_use(self):
        job = self.control.submit(self.body)["job_id"]
        self.factory.side_effect = RuntimeError("No client")
        self.assertTrue(self.step())
        state = self.control.status(job)
        self.assertEqual(state["status"], "failed")
        self.assertFalse(state["new_research_submitted"])
        self.assertFalse(self.step())
        self.create.assert_not_called()

    def test_expired_queue_does_not_spend_tomorrow(self):
        job = self.control.submit(self.body)["job_id"]
        with patch.object(tv, "today", return_value="2030-03-26"):
            self.assertFalse(self.step())
            self.assertEqual(self.control.status(job)["failure_phase"], "expired")
            self.assertTrue(self.control.readiness(tv.CONSUMER)["ready"])
        self.create.assert_not_called()

    def test_untrusted_output_rejected(self):
        for change in ({"layout": "click"}, {"keys": [2]}, {"title": "x"*56}, {"keys": [0]},
                       {"keys": [4]}, {"keys": []}, {"keys": [True]}, {"title": "http://example.invalid"},
                       {"title": "<img>"}, {"keys": [1, 1]}, {"keys": [1, 2, 3, 1, 2]}, {"url": "x"}):
            bad = deepcopy(PLAN)
            bad["groups"][0].update(change)
            with self.assertRaises(ValueError):
                tv._edition(response(bad), self.input)
        job = self.control.submit(self.body)["job_id"]
        self.create.return_value = response(dict(PLAN, groups=[]))
        self.assertTrue(self.step())
        self.assertEqual(self.control.status(job)["status"], "failed")
        self.assertFalse(self.step())
        self.create.assert_called_once()
