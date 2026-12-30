"""Text-only fact checks, separate from research admission and site writes."""
import hashlib
import json

if __package__:
    from . import luna_critique, pilot
    from .server_config import json_bytes, utc_now
else:
    import luna_critique
    import pilot
    from server_config import json_bytes, utc_now


FIELDS = ("title", "body_text", "source_url")


def schema(db):
    db.execute("""CREATE TABLE IF NOT EXISTS desk_reviews (
        review_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, attempt INTEGER NOT NULL,
        event_key TEXT NOT NULL, digest TEXT NOT NULL, draft TEXT NOT NULL,
        packet TEXT, status TEXT NOT NULL, result TEXT, updated_at TEXT NOT NULL,
        UNIQUE(run_id,digest), UNIQUE(run_id,attempt))""")
    db.execute("CREATE INDEX IF NOT EXISTS review_queue ON desk_reviews(status,updated_at)")


def latest(db, rid, include_text=False):
    row = db.execute("""SELECT review_id,attempt,event_key,status,result,draft
                        FROM desk_reviews WHERE run_id=? ORDER BY attempt DESC LIMIT 1""",
                     (rid,)).fetchone()
    if not row:
        return None
    review = {k: row[k] for k in ("review_id", "attempt", "event_key", "status")}
    if row["result"]:
        review.update(json.loads(row["result"]))
    if include_text:
        review["draft"] = json.loads(row["draft"])
    return review


def submit(c, db, request_id, r, cmd, now):
    from .desk import require, line
    draft, event = cmd.get("draft"), cmd.get("event_key")
    require(event in r["events"], "wrong_event")
    require(isinstance(draft, dict) and set(draft) == set(FIELDS) and
            line(draft["title"], 1024) and line(draft["body_text"], 50000) and
            (draft["source_url"] is None or (line(draft["source_url"], 2048) and
             draft["source_url"].startswith(("https://", "http://")))) and
            len(json_bytes(draft)) <= 53000, "invalid_review_draft")
    rid, prior = r["run_id"], r["review"]
    if prior:
        require(event == prior["event_key"], "wrong_event")
        if draft == prior["draft"]:
            return dict(review=latest(db, rid))
        require(prior["status"] == "revise" and prior["attempt"] == 1, "review_closed")
    dossier = r["data"].get("dossier")
    if dossier:
        # Only local -> ready (verified quota) and its paired copy can set this field.
        require(cmd.get("local_checked") is True, "manual_check_required")
        status, packet = "manual", None
    else:
        require(r.get("job_status") == "completed", "verified_dossier_required")
        require(c.config.api_enabled and c.worker_status()["ready"], "worker_not_ready")
        dossier = c.result(r["job_id"])["dossier_markdown"]
        require(line(dossier, 90000), "review_dossier_size")
        packet = json_bytes(dict(draft, topic=r["topic"], event_key=event, dossier=dossier)).decode()
        status = "queued"
    raw = json_bytes(draft)
    db.execute("""INSERT INTO desk_reviews VALUES (?,?,?,?,?,?,?,?,NULL,?)""",
               (request_id, rid, 2 if prior else 1, event, hashlib.sha256(raw).hexdigest(),
                raw.decode(), packet, status, now))
    return dict(review=latest(db, rid))


def check(db, r, following, payload):
    from .desk import require
    if not (r["data"].get("check_draft") or r["review"]):
        return  # backward-compatible with already running shifts and legacy drafts
    review = latest(db, r["run_id"], include_text=True)
    require(review and review["status"] in ("pass", "manual"), "review_required")
    if following == "draft_pending":
        require(all(k in payload for k in FIELDS), "review_mismatch")
    require(not payload.get("clear_source") and all(
        payload[k] == review["draft"][k] for k in FIELDS if k in payload), "review_mismatch")


def cancel(db, rid, now):
    db.execute("""UPDATE desk_reviews SET status='cancelled',packet=NULL,updated_at=?
                  WHERE run_id=? AND status='queued'""", (now, rid))


def initialize(ledger):
    # Only while holding the exclusive worker lock. A previous process may have
    # sent the request. Never POST a second time for an uncertain outcome.
    with ledger._connect(write=True) as db:
        schema(db)
        abandon_interrupted(db)


def abandon_interrupted(db):
    db.execute("""UPDATE desk_reviews SET status='unavailable',packet=NULL,updated_at=?
                  WHERE status='running'""", (utc_now(),))


def process_next(ledger, client_factory=pilot.make_client):
    """At most one comparison per turn of the single worker. No I/O under the DB lock."""
    with ledger._connect() as db:
        if not db.execute("SELECT 1 FROM desk_reviews WHERE status IN ('queued','running') LIMIT 1").fetchone():
            return False
    with ledger._connect(write=True) as db:
        # The single worker can also lose a result to a transient commit error.
        abandon_interrupted(db)
        row = db.execute("""SELECT review_id,packet FROM desk_reviews WHERE status='queued'
                            ORDER BY updated_at,review_id LIMIT 1""").fetchone()
        if not row:
            return False
        key = row["review_id"]
        db.execute("""UPDATE desk_reviews SET status='running',packet=NULL,updated_at=?
                      WHERE review_id=?""", (utc_now(), key))
    try:
        with client_factory(timeout=45) as client:
            result = luna_critique.critique(client, key, json.loads(row["packet"]))
        status = result.pop("verdict")
        raw = json_bytes(result).decode()
    except Exception:
        status, raw = "unavailable", None
    with ledger._connect(write=True) as db:
        db.execute("""UPDATE desk_reviews SET status=?,result=?,updated_at=?
                      WHERE review_id=? AND status='running'""", (status, raw, utc_now(), key))
    return True
