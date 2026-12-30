"""Offline TV desk and scheduler. No system service, model or credentials."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
import json
import os
from types import SimpleNamespace
import socket
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import test_tv_edition as base
from experiments.doknews_research import tv_bridge as bridge
from experiments.doknews_research.server_config import ResearchError


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = base.TvTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.controller = self.fixture.control
        self.now = datetime.now(base.tv.MSK).replace(hour=4, minute=45, second=0, microsecond=0)
        self.day = self.now.date().isoformat()
        self.desk = dict(consumer=bridge.DESK, request_id=str(uuid4()),
                         snapshot={"schema_version": 1, "op": "overview"})

    @contextmanager
    def peer(self, response, *, wrong_uid=False):
        """Exercise real framing and kernel peer credentials over a temporary socket."""
        # Use an anonymous Unix pair so this also runs where binding a filesystem
        # socket is forbidden. Only pathname resolution and the expected UID are fakes.
        client, server = socket.socketpair()
        with client, server, ThreadPoolExecutor(1) as pool:
            server.settimeout(2)
            def serve():
                with server, server.makefile("rb") as reader:
                    raw = reader.readline(bridge.FRAME + 1)
                    if raw:
                        try:
                            server.sendall(response)
                        except BrokenPipeError:
                            pass
                    return raw

            endpoint = Mock(wraps=client)
            endpoint.connect = Mock()
            module = SimpleNamespace(AF_UNIX=socket.AF_UNIX, SOCK_STREAM=socket.SOCK_STREAM,
                                     SOL_SOCKET=socket.SOL_SOCKET, SO_PEERCRED=socket.SO_PEERCRED,
                                     socket=Mock(return_value=closing(endpoint)))
            with patch.object(bridge, "socket", module), patch.object(
                    bridge, "_uid", return_value=os.getuid()+int(wrong_uid)):
                yield pool.submit(serve)
            module.socket.assert_called_once_with(socket.AF_UNIX, socket.SOCK_STREAM)
            endpoint.connect.assert_called_once_with("/run/dokbase/editor.sock")
            self.assertTrue(all(0 < call.args[0] <= 5 for call in endpoint.settimeout.call_args_list))

    @unittest.skipUnless(hasattr(socket, "SO_PEERCRED"), "Linux peer identity required")
    def test_authenticated_desk_framing_and_peer(self):
        http = self.fixture.http
        self.assertEqual(http.post("/research/jobs", json=self.desk).status_code, 401)
        with self.peer(b'{"ok":true,"count":7}\n') as received:
            reply = self.fixture.post(self.desk)
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(reply.json(), dict(consumer=bridge.DESK, request_id=self.desk["request_id"],
                             schema_version=1, status="desk", desk={"ok": True, "op": "overview", "count": 7}))
            sent = received.result()
            self.assertTrue(sent.endswith(b"\n"))
            self.assertEqual(json.loads(sent), dict(op="desk", request_id=self.desk["request_id"],
                                                    snapshot=self.desk["snapshot"]))
        with self.peer(b'{"ok":true}\n', wrong_uid=True) as received:
            self.assertEqual(self.fixture.post(self.desk).status_code, 503)
            self.assertEqual(received.result(), b"")  # Nothing leaves before kernel UID verification.

    @unittest.skipUnless(hasattr(socket, "SO_PEERCRED"), "Linux peer identity required")
    def test_wire_limits_and_invalid_reply(self):
        for body in (b'{"ok":false}', b'{"ok":true,"ok":false}\n', b'{"ok":1}\n',
                     b'{"ok":true,"private":"secret-detail","v":NaN}\n', b'x'*bridge.FRAME+b'\n'):
            with self.peer(body):
                reply = self.fixture.post(self.desk)
                self.assertEqual(reply.status_code, 503)
                self.assertNotIn("secret-detail", reply.text)
        with self.assertRaises(ResearchError):
            bridge.exchange({"data": "x"*bridge.FRAME})

    @patch.object(bridge, "exchange")
    def test_only_desk_ops_are_exposed(self, exchange):
        for snapshot in (None, {}, {"schema_version": True, "op": "overview"},
                         {"schema_version": 1, "op": "plan"}, {"schema_version": 1, "op": "candidates"},
                         {"schema_version": 1, "op": "other"}):
            self.assertEqual(self.fixture.post(dict(self.desk, snapshot=snapshot)).status_code, 422)
        exchange.assert_not_called()
        exchange.return_value = {"ok": False, "reason": "denied"}
        for op in ("profile", "overview", "library", "channels", "pair", "events"):
            body = dict(self.desk, snapshot=dict(schema_version=1, op=op))
            self.assertEqual(self.fixture.post(body).json()["desk"], dict(op=op, ok=False, reason="denied"))
        exchange.return_value = {"ok": True, "op": "pair"}
        self.assertEqual(self.fixture.post(self.desk).status_code, 503)
        exchange.return_value = {"ok": True, "data": "x" * bridge.MCP_LIMIT}
        self.assertEqual(self.fixture.post(self.desk).status_code, 503)
        self.assertIsNone(base.tv.blocking_job_id(self.controller.ledger))

    def tick(self, when, delivered=None):
        with patch.object(bridge, "_now", return_value=when), patch.object(bridge, "SOCKET"):
            return bridge.tick(self.controller, delivered)

    @patch.object(bridge, "exchange")
    def test_daily_job_and_retry_only_delivery_after_window(self, exchange):
        exchange.return_value = dict(ok=True, snapshot=self.fixture.input)
        self.tick(self.now - timedelta(seconds=1))
        self.tick(self.now.replace(hour=5, minute=30))
        exchange.assert_not_called()
        self.tick(self.now)
        self.tick(self.now)
        exchange.assert_called_once_with({"op": "candidates", "date": self.day})
        self.assertTrue(self.fixture.step())
        exchange.reset_mock()
        exchange.side_effect = [OSError(), {"ok": False}, {"ok": True}]
        late = self.now.replace(hour=23, minute=59)
        with self.assertRaises(OSError):
            self.tick(late)
        self.assertIsNone(self.tick(late))
        ack = self.tick(late)
        self.assertEqual(ack, self.day)
        self.tick(late, ack)
        self.assertEqual(exchange.call_count, 3)
        for call in exchange.call_args_list:
            payload = call.args[0]
            self.assertEqual(payload["op"], "plan")
            self.assertEqual(payload["plan"]["date"], self.day)
            self.assertEqual(payload["plan"]["groups"][0]["keys"], [base.KEYS[2], base.KEYS[0]])
        self.assertFalse(self.fixture.step())
        self.fixture.create.assert_called_once()

    @patch.object(bridge, "exchange")
    def test_reuse_manual_experiment_without_candidates(self, exchange):
        self.controller.submit(self.fixture.body)
        self.fixture.step()
        exchange.return_value = {"ok": True}
        self.assertEqual(self.tick(self.now), self.day)
        self.assertEqual(exchange.call_args.args[0]["op"], "plan")
        self.tick(self.now + timedelta(days=1))
        exchange.assert_called_once()
        self.fixture.create.assert_called_once()

    @patch.object(bridge, "exchange")
    def test_wrong_day_absent_peer_and_window_close(self, exchange):
        with patch.object(bridge, "SOCKET") as peer:
            peer.is_socket.return_value = False
            bridge.tick(self.controller, None)
        exchange.assert_not_called()
        exchange.return_value = dict(ok=True, snapshot=dict(self.fixture.input, date="2000-01-01"))
        self.tick(self.now)
        exchange.return_value = dict(ok=True, snapshot=self.fixture.input)
        with patch.object(bridge, "SOCKET"), patch.object(
                bridge, "_now", side_effect=[self.now, self.now.replace(hour=5, minute=30)]):
            bridge.tick(self.controller, None)
        self.assertIsNone(base.tv.blocking_job_id(self.controller.ledger))
        self.fixture.create.assert_not_called()

    def test_lifespan_stop_and_recovery(self):
        async def run():
            self.assertIsNone(bridge.start(None))
            await bridge.shutdown(None)
            with patch.object(bridge, "tick", side_effect=OSError()) as tick:
                handle = bridge.start(self.controller)
                for _ in range(100):
                    if tick.called:
                        break
                    await asyncio.sleep(.01)
                await asyncio.wait_for(bridge.shutdown(handle), timeout=1)
                tick.assert_called_once()
                self.assertTrue(handle[1].done())
        asyncio.run(run())
