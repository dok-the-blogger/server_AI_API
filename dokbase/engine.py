"""DOKbase TV editions. The caller owns persistence, Moscow scheduling and publishing."""

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from itertools import zip_longest

from .web_sources import news, youtube

KINDS = ("news", "youtube", "library")
_CACHE_TTL = 72 * 3600
_CHANNEL = re.compile(r"UC[A-Za-z0-9_-]{22}")
_ARTICLE = re.compile(
    r"https://dok\.news/[a-zA-Z0-9_-]{1,220}-(?:0[1-9]|1[0-2])[0-9]{2}news"
)
_FIELDS = {"kind": 7, "id": 64, "title": 120, "subtitle": 54, "summary": 320, "tag": 40}
Event = tuple[int, str, str]


def _valid_day(value):
    try:
        return (
            isinstance(value, str)
            and len(value) == 10
            and date.fromisoformat(value).isoformat() == value
        )
    except ValueError:
        return False


def _story(raw):
    """Keep only display fields and destinations accepted by Android's story parser."""
    if not isinstance(raw, dict):
        return None
    result = {}
    for field, limit in _FIELDS.items():
        value = raw.get(field)
        if not isinstance(value, str) or len(value) > limit or not value.isprintable():
            return None
        result[field] = value
    if not result["title"].strip() or not result["tag"].strip():
        return None
    kind, uid, url = result["kind"], result["id"], raw.get("url", "")
    if kind == "library":
        if (
            url != ""
            or not re.fullmatch(r"[0-9a-f]{64}", uid)
            or result["tag"] not in ("anime", "movie", "tv")
        ):
            return None
        return result
    if kind == "youtube":
        if (
            not _CHANNEL.fullmatch(result["tag"])
            or not re.fullmatch(r"[A-Za-z0-9_-]{11}", uid)
            or url != "https://www.youtube.com/watch?v=" + uid
        ):
            return None
    elif kind == "news":
        if (
            not isinstance(url, str)
            or not _ARTICLE.fullmatch(url)
            or uid != hashlib.sha256(url.encode("ascii")).hexdigest()[:24]
        ):
            return None
    else:
        return None
    stamp = raw.get("date", "")
    result.update(url=url, date=stamp if _valid_day(stamp) else "")
    return result


def _source_rows(source, items):
    kind = source if source in ("news", "library") else "youtube"
    if not isinstance(items, list):
        return []
    rows = []
    for item in items[: 54 if kind == "library" else 30]:
        card = _story(item)
        if (
            card
            and card["kind"] == kind
            and (kind != "youtube" or card["tag"] == source)
        ):
            rows.append(card)
    return rows


def collect(
    day: str, channels: list[str], library: list[dict], previous: dict, now: int
) -> tuple[dict, list[str], dict]:
    """Cache public sources separately, retry only failed ones. Library is an optional snapshot."""
    if not _valid_day(day) or any(
        not isinstance(c, str) or not _CHANNEL.fullmatch(c) for c in channels
    ):
        raise ValueError("Invalid date or channel")
    sources = ["news", *dict.fromkeys(channels)]
    if len(sources) > 13:
        raise ValueError("At most 12 channels")
    cache = {}
    with ThreadPoolExecutor(max_workers=6) as jobs:
        pending = {}
        for source in sources:
            old = previous.get(source) if isinstance(previous, dict) else None
            if (
                isinstance(old, dict)
                and type(old.get("ts")) is int
                and 0 <= now - old["ts"] < _CACHE_TTL
                and _valid_day(old.get("day"))
                and old["day"] <= day
            ):
                rows = _source_rows(source, old.get("rows"))
                if rows:
                    cache[source] = {"day": old["day"], "ts": old["ts"], "rows": rows}
                    if old["day"] == day:
                        continue
            future = (
                jobs.submit(news) if source == "news" else jobs.submit(youtube, source)
            )
            pending[future] = source
        for job in as_completed(pending):
            source = pending[job]
            try:
                rows = _source_rows(source, job.result())
            except Exception:  # noqa: BLE001, S112 - isolate each provider
                continue
            if rows:
                cache[source] = {"day": day, "ts": now, "rows": rows}
    stale = [s for s in sources if cache.get(s, {}).get("day") != day]
    cards = {}
    for source in sources + ["library"]:
        rows = (
            _source_rows("library", library)
            if source == "library"
            else cache.get(source, {}).get("rows", [])
        )
        for row in rows:
            cards.setdefault(row["kind"] + "." + row["id"], row)
    return cards, stale, cache


def _feedback(cards, events, now):
    # Stable timestamp order keeps consecutive buttons in arrival order within a second.
    flags = defaultdict(set)
    for ts, action, key in sorted(events, key=lambda event: event[0]):
        if not 0 <= now - ts <= 30 * 86400:
            continue
        if action == "restore":
            for state in flags.values():
                state.discard("hide")
        elif key in cards:
            if action in ("like", "save", "hide", "source"):
                flags[key].add(action)
            elif action in ("unlike", "unsave"):
                flags[key].discard(action[2:])
    return flags


def shortlist(
    day: str, cards: dict, topics: list[str], events: list[Event], now: int
) -> list[dict]:
    """Round-robin across sources. Viewing a card, focusing or scrolling are neutral."""
    today = date.fromisoformat(day)
    flags = _feedback(cards, events, now)
    weights = defaultdict(int)
    for key, state in flags.items():
        value = 4 * ("like" in state) + 3 * ("save" in state) + ("source" in state)
        weights[cards[key]["tag"]] += -3 if "hide" in state else value
    terms = {
        word[:6]
        for topic in topics[:8]
        if isinstance(topic, str)
        for word in re.findall(r"[а-яёa-z0-9]{3,}|\b(?:ии|ai)\b", topic[:48].lower())
    }
    buckets = {kind: [] for kind in KINDS}
    for key, card in cards.items():
        if "hide" in flags.get(key, ()):
            continue
        body = " ".join((card["title"], card["summary"], card["tag"])).lower()
        words = re.findall(r"[а-яёa-z0-9]+", body)
        hits = sum(
            any(w.startswith(t) if len(t) >= 4 else w == t for w in words)
            for t in terms
        )
        score = min(8, hits * 4) + max(-5, min(6, weights[card["tag"]]))
        score += 2 * ("ASUS" in card["subtitle"] and card["kind"] == "library")
        if _valid_day(card.get("date")):
            age = (today - date.fromisoformat(card["date"])).days
            score += 4 if 0 <= age <= 1 else 1 if 2 <= age <= 7 else -2
        tie = hashlib.sha256((day + key).encode()).digest()
        buckets[card["kind"]].append((score, tie, key))
    rows = []
    for round_ in zip_longest(
        *(sorted(group, reverse=True) for group in buckets.values())
    ):
        for ranked in round_:
            if ranked is not None:
                score, _, key = ranked
                card = cards[key]
                rows.append(
                    {
                        "key": key,
                        "kind": card["kind"],
                        "title": card["title"],
                        "tag": card["tag"],
                        "score": score,
                    }
                )
                if len(rows) == 48:
                    return rows
    return rows


def _label(text):
    return (
        isinstance(text, str)
        and 0 < len(text) <= 55
        and text.strip()
        and text.isprintable()
        and not re.search(r"https?:|[/\\<>]", text, re.IGNORECASE)
    )


def _plan(day, plan, allowed):
    if (
        not isinstance(plan, dict)
        or plan.get("date") != day
        or not _label(plan.get("title"))
    ):
        return None
    groups = plan.get("groups")
    if not isinstance(groups, list) or not 1 <= len(groups) <= 5:
        return None
    seen = set()
    for group in groups:
        if (
            not isinstance(group, dict)
            or not _label(group.get("title"))
            or group.get("layout") not in ("hero", "split", "grid")
        ):
            return None
        keys = group.get("keys")
        if not isinstance(keys, list) or not 1 <= len(keys) <= 4:
            return None
        for key in keys:
            if not isinstance(key, str) or key not in allowed or key in seen:
                return None
            seen.add(key)
    return groups


def build(
    day: str,
    cards: dict,
    rows: list[dict],
    plan: dict,
    stale: list,
    events: list[Event],
    now: int,
) -> dict | None:
    """Apply an optional layout only to known material, rechecking late hide events."""
    if not _valid_day(day):
        return None
    flags = _feedback(cards, events, now)
    # The editor saw an earlier shortlist. Re-ranking after a reaction may move
    # a referenced story below position 48. Require its original source to be
    # present and visible, never build a story out of text from the plan.
    pool = {}
    for key, raw in cards.items():
        if "hide" not in flags.get(key, ()):
            item = _story(raw)
            if item and key == item["kind"] + "." + item["id"]:
                pool[key] = item
    scores = {r["key"]: r["score"] for r in rows[:48] if r["key"] in pool}
    if not scores:
        return None
    groups = _plan(day, plan, pool)
    output = []
    remaining = dict(pool)

    def add(title, layout, keys):
        if keys and len(output) < 5:
            output.append(
                {
                    "title": title,
                    "layout": layout,
                    "stories": [remaining.pop(k) for k in keys],
                }
            )

    if groups:
        for g in groups:
            add(g["title"], g["layout"], g["keys"])
    else:
        add(
            "В центре внимания",
            "hero",
            sorted(list(scores)[:3], key=scores.get, reverse=True),
        )

    # Reserve space for every available source, even with a full single-source plan.
    available = {pool[k]["kind"] for k in scores}
    missing = available - {s["kind"] for g in output for s in g["stories"]}
    if missing and len(output) == 5:
        for s in output.pop()["stories"]:
            remaining[s["kind"] + "." + s["id"]] = s
        missing = available - {s["kind"] for g in output for s in g["stories"]}
    if len(missing) > 5 - len(output):
        add(
            "Ещё в выпуске",
            "split",
            [
                next(k for k in scores if pool[k]["kind"] == kind)
                for kind in KINDS
                if kind in missing
            ],
        )
    sections = {
        "library": ("Из коллекции", "grid"),
        "youtube": ("Посмотреть на YouTube", "split"),
        "news": ("Коротко о главном", "grid"),
    }
    for kind in sorted(sections, key=lambda k: k not in missing):
        title, layout = sections[kind]
        keys = [k for k in scores if k in remaining and pool[k]["kind"] == kind]
        add(title, layout, keys[: 2 if layout == "split" else 4])
    result = {
        "date": day,
        "title": plan["title"] if groups else "Твой выпуск",
        "groups": output,
        "editor": "openai" if groups else "local",
        "partial": bool(stale),
    }
    if (
        len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode())
        > 65536
    ):
        return None
    return result
