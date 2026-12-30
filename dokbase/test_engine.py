"""No network or PC required. Run python3 -m unittest dokbase.test_engine."""

import hashlib
import json
import unittest
from unittest.mock import patch

from dokbase import engine

DAY = "2026-12-30"
NOW = 1798617600
CHANNEL = "UC" + "Q" * 22


def story(kind, number):
    row = {
        "kind": kind,
        "title": f"История {number}",
        "summary": "Обзор",
        "subtitle": "Источник",
    }
    if kind == "news":
        url = f"https://dok.news/story-{number}-1226news"
        row.update(
            id=hashlib.sha256(url.encode()).hexdigest()[:24],
            tag="Космос",
            url=url,
            date=DAY,
        )
    elif kind == "youtube":
        video = f"z{number:010d}"
        row.update(
            id=video,
            tag=CHANNEL,
            url="https://www.youtube.com/watch?v=" + video,
            date=DAY,
        )
    else:
        row.update(id=f"{number:064x}", tag="anime")
    return row


def key(item):
    return item["kind"] + "." + item["id"]


def all_cards(result):
    return [s for g in result["groups"] for s in g["stories"]]


def plan(keys):
    return {
        "date": DAY,
        "title": "Утро",
        "groups": [
            {"title": "Открытия", "layout": "hero", "keys": keys[i : i + 4]}
            for i in range(0, len(keys), 4)
        ],
    }


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.news = self.enterContext(
            patch.object(
                engine, "news", return_value=[story("news", i) for i in range(26)]
            )
        )
        self.video = self.enterContext(
            patch.object(
                engine, "youtube", return_value=[story("youtube", i) for i in range(26)]
            )
        )
        self.works = [story("library", i) for i in range(20)]

    def test_web_without_pc_per_source_cache_and_retry(self):
        cards, stale, previous = engine.collect(DAY, [CHANNEL, CHANNEL], [], {}, NOW)
        self.assertEqual(len(cards), 52)
        self.assertEqual(stale, [])
        self.video.assert_called_once_with(CHANNEL)
        rows = engine.shortlist(DAY, cards, [], [], NOW)
        issue = engine.build(DAY, cards, rows, {}, stale, [], NOW)
        self.assertEqual({i["kind"] for i in all_cards(issue)}, {"news", "youtube"})
        self.assertFalse(issue["partial"])
        self.assertEqual(issue["editor"], "local")
        _, _, cache = engine.collect(DAY, [CHANNEL], self.works, previous, NOW + 1)
        self.assertEqual(cache, previous)
        self.news.assert_called_once()
        self.video.side_effect = TimeoutError()
        new_day = "2026-12-31"
        cards, stale, cache = engine.collect(new_day, [CHANNEL], [], cache, NOW + 86400)
        self.assertEqual(stale, [CHANNEL])
        self.assertEqual(cache[CHANNEL]["ts"], NOW)
        self.assertEqual(len(cards), 52)
        self.video.side_effect = None
        _, stale, cache = engine.collect(new_day, [CHANNEL], [], cache, NOW + 86460)
        self.assertEqual(stale, [])
        self.assertEqual(self.news.call_count, 2)
        self.assertEqual(self.video.call_count, 3)
        _, stale, cache = engine.collect(new_day, [], [], cache, NOW + 86500)
        self.assertNotIn(CHANNEL, cache)
        self.assertFalse(stale)

    def test_ttl_no_fabricated_edition(self):
        _, _, prev = engine.collect(DAY, [], [], {}, NOW)
        self.news.side_effect = OSError()
        day = "2027-01-02"
        cards, stale, cache = engine.collect(day, [], [], prev, NOW + 72 * 3600 - 1)
        rows = engine.shortlist(day, cards, [], [], NOW)
        self.assertTrue(engine.build(day, cards, rows, {}, stale, [], NOW)["partial"])
        self.assertEqual(cache["news"]["ts"], NOW)
        cards, stale, cache = engine.collect(day, [], [], cache, NOW + 72 * 3600)
        self.assertEqual((cards, stale, cache), ({}, ["news"], {}))
        self.assertIsNone(engine.build(day, cards, [], {}, stale, [], NOW))

    def test_reject_cross_source_urls_and_private_fields(self):
        self.news.return_value = [
            story("news", 1) | {"url": "https://dok.news/wrong-1226news"},
            story("library", 1),
        ]
        self.video.return_value = [
            story("youtube", 2) | {"tag": "UC" + "x" * 22},
            story("youtube", 3) | {"url": "https://other.invalid/"},
        ]
        works = [
            self.works[0] | {"path": "PRIVATE", "id": "bad"},
            self.works[1] | {"private": "PRIVATE"},
            self.works[2] | {"url": "smb://PRIVATE"},
        ]
        cards, stale, cache = engine.collect(DAY, [CHANNEL], works, {}, NOW)
        self.assertEqual(stale, ["news", CHANNEL])
        self.assertEqual(list(cards.values()), [self.works[1]])
        self.assertNotIn("PRIVATE", str((cache, cards)))
        with self.assertRaises(ValueError):
            engine.collect(DAY, ["bad channel"], [], {}, NOW)

    def test_explicit_reactions_and_topic_only(self):
        cards, _, _ = engine.collect(DAY, [CHANNEL], self.works, {}, NOW)
        first = key(self.news.return_value[0])

        def rank(events, topics=None):
            return engine.shortlist(DAY, cards, topics or [], events, NOW)

        baseline = rank([])
        self.assertEqual(len(baseline), 48)
        self.assertEqual({s["kind"] for s in baseline[:3]}, set(engine.KINDS))
        self.assertEqual(set(baseline[0]), {"kind", "key", "title", "score", "tag"})
        ignored = [
            (NOW, name, first)
            for name in (
                "focus",
                "feed_open",
                "impression",
                "failed",
                "detail",
                "launch",
            )
        ]
        ignored.extend([(NOW + 1, "hide", first), (NOW - 31 * 86400, "like", first)])
        self.assertEqual(rank(ignored), baseline)
        reactions = [
            (NOW - 1, "like", first),
            (NOW, "save", first),
            (NOW, "like", first),
        ]
        self.assertEqual(rank(reactions)[0]["score"], baseline[0]["score"] + 6)
        reactions.extend([(NOW, "unlike", first), (NOW, "unsave", first)])
        self.assertEqual(rank(reactions), baseline)
        self.assertEqual(
            rank([(NOW, "source", first)] * 3)[0]["score"], baseline[0]["score"] + 1
        )
        self.assertGreater(rank([], ["космос"])[0]["score"], baseline[0]["score"])
        self.assertEqual(
            rank([(NOW, "restore", "-"), (NOW - 1, "hide", first)]), baseline
        )

    def test_plans_visibility_and_source_coverage(self):
        cards, _, _ = engine.collect(DAY, [CHANNEL], self.works, {}, NOW)
        rows = engine.shortlist(DAY, cards, [], [], NOW)
        first = rows[0]["key"]

        def build(data, events=None):
            return engine.build(DAY, cards, rows, data, [], events or [], NOW)

        for invalid in (
            plan(["unknown"]),
            plan([first] * 2),
            plan([first]) | {"date": "2026-11-30"},
            plan([first]) | {"title": "<fake>"},
            plan(list(cards)[:21]),
        ):
            self.assertEqual(build(invalid)["editor"], "local")
        late = build(plan([first]), [(NOW, "hide", first)])
        self.assertEqual(late["editor"], "local")
        self.assertNotIn(first, [key(x) for x in all_cards(late)])
        video_keys = [k for k in cards if k.startswith("youtube.")]
        for count in (1, 16, 20):
            issue = build(plan(video_keys[:count]))
            self.assertEqual(issue["editor"], "openai")
            self.assertLessEqual(len(issue["groups"]), 5)
            self.assertTrue(all(1 <= len(g["stories"]) <= 4 for g in issue["groups"]))
            flattened = all_cards(issue)
            self.assertEqual({s["kind"] for s in flattened}, set(engine.KINDS))
            self.assertEqual(len(flattened), len({key(s) for s in flattened}))
            self.assertLessEqual(
                len(json.dumps(issue, ensure_ascii=False).encode()), 65536
            )

    def test_maximum_unicode_payload(self):
        self.news.return_value = [
            story("news", i)
            | {
                "summary": "🌎" * 320,
                "title": "🌏" * 120,
                "subtitle": "🌍" * 54,
                "tag": "🌐" * 40,
            }
            for i in range(20)
        ]
        cards, stale, _ = engine.collect(DAY, [], [], {}, NOW)
        rows = engine.shortlist(DAY, cards, [], [], NOW)
        issue = engine.build(DAY, cards, rows, plan(list(cards)), stale, [], NOW)
        self.assertEqual(len(all_cards(issue)), 20)
        self.assertLessEqual(len(json.dumps(issue, ensure_ascii=False).encode()), 65536)
