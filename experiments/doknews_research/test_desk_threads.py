"""Offline tests for topic-scoped follow-ups in a watch transaction."""
from pathlib import Path
import sqlite3
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.doknews_research import desk, desk_threads

NOW = "2026-12-30T12:00:00Z"
NEXT = "2026-12-30T14:00:00Z"


def story(key="study", **changes):
    return dict(dict(key=key, rev=0, fact="Trial announced", url="https://example.org/1",
                     trigger="Results released", review_at=NEXT), **changes)


class ThreadTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        desk.schema(self.db)
        desk_threads.schema(self.db)

    def watch(self, *items, topic="bio", now=NOW):
        with self.db:
            self.db.execute("INSERT INTO desk_watch VALUES (?,?,?)", (topic, now, "{}"))
            notes = {"story_watch_v1": list(items)} if items else {"followups": "legacy"}
            desk_threads.update(self.db, topic, notes, now)

    def due(self, now=NEXT, topic="bio"):
        return desk_threads.due(self.db, topic, now)

    def test_due_reschedule_refresh_and_close(self):
        self.watch(story(review_at="2026-12-30T17:00:00+03:00"))
        self.assertEqual(self.due(NOW), [])
        self.assertEqual(self.due(), [story(rev=1, review_at="2026-12-30T14:00:00+00:00")])
        later, last = "2026-12-31T00:00:00Z", "2027-01-01T00:00:00Z"
        self.watch(dict(key="study", rev=1, review_at=later), now=NEXT)
        self.assertEqual(self.due(), [])
        self.assertEqual(self.due(later)[0]["fact"], "Trial announced")
        self.watch(story(rev=2, fact="Results out", trigger="Independent validation",
                         review_at=last), now=later)
        self.assertEqual(self.due(last)[0]["fact"], "Results out")
        self.watch(dict(key="study", rev=3, close=True), now=last)
        self.assertEqual(self.due(last), [])
        with self.assertRaisesRegex(desk.Invalid, "stale_followup"):
            self.watch(story(), now="2026-12-30T13:00:00Z")

    def test_topic_isolation_expiry_and_atomic_conflicts(self):
        self.watch(story())
        self.assertEqual(self.due(topic="AI"), [])
        self.watch(story(fact="Model launched"), topic="AI")
        self.assertEqual(self.due(topic="AI")[0]["fact"], "Model launched")
        with self.assertRaisesRegex(desk.Invalid, "stale_followup"):
            self.watch(story("other"), dict(key="study", rev=2, close=True), now="2026-12-30T13:00:00Z")
        self.assertEqual(len(self.due()), 1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM desk_watch").fetchone()[0], 2)
        self.assertEqual(self.due("2027-01-06T14:00:00Z"), [])

    def test_legacy_notes_and_bounded_rotation(self):
        self.watch(story("a"), story("b"), story("c"))
        self.watch(story("d"), now="2026-12-30T13:00:00Z")
        first = self.due()
        self.assertEqual(first, self.due())
        self.assertEqual(len(first), 3)
        self.watch(now=NEXT)
        self.assertEqual({r["key"] for r in first + self.due()}, set("abcd"))

    def test_malformed_changes_fail_without_reserving_the_shift(self):
        for items in ([story()] * 4, [story()] * 2, [story(rev=False)], [story(url="file:///tmp/x")],
                      [story(url="https://user:pass@example.org")], [story(review_at=NOW)],
                      [story(review_at="2027-01-30T12:00:00Z")], [story(review_at="2027-01-01")],
                      [story(trigger=" ")], [story(topic="AI")], [story(key=" Other ")], [None]):
            with self.subTest(items=items), self.assertRaisesRegex(desk.Invalid, "invalid_followup"):
                self.watch(*items)
        self.watch(story())
        self.assertEqual(len(self.due()), 1)
