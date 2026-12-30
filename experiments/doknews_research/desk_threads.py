"""Reminders for subsequent editorial shifts. No automatic requests or event reservations."""
from datetime import timedelta
from urllib.parse import urlsplit

from .server_config import ResearchError, timestamp

LIMIT = 3
GRACE = timedelta(days=7)


def schema(db):
    db.execute("""CREATE TABLE IF NOT EXISTS desk_threads (
        topic TEXT NOT NULL, key TEXT NOT NULL, rev INTEGER NOT NULL,
        fact TEXT NOT NULL, url TEXT NOT NULL, trigger TEXT NOT NULL, review_at TEXT,
        PRIMARY KEY(topic,key))""")
    db.execute("CREATE INDEX IF NOT EXISTS threads_due ON desk_threads(topic,review_at)")


def due(db, topic, now):
    at = timestamp(now)
    rows = db.execute("""SELECT key,rev,fact,url,trigger,review_at FROM desk_threads
                         WHERE topic=? AND review_at>? AND review_at<=?
                         ORDER BY review_at,key""",
                      (topic, (at - GRACE).isoformat(), at.isoformat())).fetchall()
    if len(rows) > LIMIT:
        # Advance on recorded shifts, never on a repeated read of the same view.
        shifts = db.execute("SELECT count(*) FROM desk_watch WHERE topic=?", (topic,)).fetchone()[0]
        offset = (shifts * LIMIT) % len(rows)
        rows = rows[offset:] + rows[:offset]
    return [dict(row) for row in rows[:LIMIT]]


def _source(url):
    if not isinstance(url, str) or not 0 < len(url) <= 800 or any(c.isspace() for c in url):
        return False
    try:
        parsed = urlsplit(url)
        return (parsed.scheme in ("http", "https") and parsed.hostname and
                parsed.username is None and parsed.port != 0)
    except ValueError:
        return False


def update(db, topic, notes, now):
    """Part of watch's existing transaction. Closed/expired keys cannot be resurrected by replay."""
    from .desk import Invalid, require, line
    changes = notes.get("story_watch_v1", [])
    require(isinstance(changes, list) and len(changes) <= LIMIT, "invalid_followup")
    seen = set()
    at = timestamp(now)
    for item in changes:
        require(isinstance(item, dict), "invalid_followup")
        key, rev = item.get("key"), item.get("rev")
        require(line(key, 120) and key == key.strip().casefold() and key.isprintable() and
                key not in seen and type(rev) is int and 0 <= rev < 2**63 - 1, "invalid_followup")
        seen.add(key)
        match = (topic, key, rev, (at - GRACE).isoformat())
        if set(item) == {"key", "rev", "close"} and item["close"] is True:
            result = db.execute("""UPDATE desk_threads SET review_at=NULL, rev=rev+1
                                   WHERE topic=? AND key=? AND rev=? AND review_at>?""", match)
        else:
            try:
                review = timestamp(item.get("review_at"))
            except (ResearchError, OverflowError):
                raise Invalid("invalid_followup") from None
            require(at < review <= at + timedelta(days=30), "invalid_followup")
            if set(item) == {"key", "rev", "review_at"} and rev:
                result = db.execute("""UPDATE desk_threads SET review_at=?, rev=rev+1
                                       WHERE topic=? AND key=? AND rev=? AND review_at>?""",
                                    (review.isoformat(), *match))
            else:
                require(set(item) == {"key", "rev", "review_at", "fact", "url", "trigger"} and
                        line(item["fact"], 300) and line(item["trigger"], 200) and _source(item["url"]),
                        "invalid_followup")
                fields = (item["fact"], item["url"], item["trigger"], review.isoformat())
                if rev:
                    result = db.execute("""UPDATE desk_threads SET fact=?,url=?,trigger=?,review_at=?,rev=rev+1
                                           WHERE topic=? AND key=? AND rev=? AND review_at>?""", (*fields, *match))
                else:
                    result = db.execute("""INSERT INTO desk_threads VALUES (?,?,1,?,?,?,?)
                                           ON CONFLICT(topic,key) DO NOTHING""", (topic, key, *fields))
        require(result.rowcount == 1, "stale_followup")
