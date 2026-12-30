"""Editorial handoffs in the same transaction as research admission. No provider or site writes."""
from datetime import timedelta
import hashlib
import json
import re
from uuid import UUID, uuid4

from . import desk_posters, desk_reviews, desk_threads
from .server_config import EDITOR, SECRET, ResearchError, json_bytes, timestamp, utc_now, validate_snapshot
from .signal_ledger import InvalidSnapshot, LedgerBusy

DESK = "doknews-desk-v1"
TASKS = {
    "AI": "6aa14963b08c81919cf7c225483c684f",
    "videogames": "6a9df58eaff08191a288012a72f473c0",
    "crypto": "6aa679954b80819191545696c6d7f41b",
    "cybersecurity": "6ad8b4b43e28819184c083d66811cd9b",
    "cinema": "6aa677f537dc8191868488a150e5d2e4",
    "media": "6ae46711c0dc81918a5fcfc211876753",
    "bio": "6ad21fa5e3908191837d3b82f91ff6e9",
    "anime": "6ab7be7a04fc8191adc100e58a5e1b03",
    "general": "6a987f408c0081919d632be0358e181a",
    "politics_laws": "6abaea69dccc8191a22155eb0bf78805"
}
PAIRS = ({"crypto", "cybersecurity"}, {"cinema", "media"})
STATES = {
    "local": {"ready", "skipped"},
    "ready": {"draft_pending", "skipped"},
    "draft_pending": {"draft", "ready"},
    "draft": {"publish_pending", "skipped"},
    "publish_pending": {"published", "draft"},
}
SECRET_DATA = re.compile(r"dokagt_|github_pat_|ghp_|Bearer\s+\S{8,}|(?:password|passwd|token|secret|api[_-]?key)\s*=\s*\S+|-----BEGIN[^-]{0,64}PRIVATE KEY-----", re.I)


class Invalid(Exception):
    pass


def require(check, code):
    if not check:
        raise Invalid(code)


def line(s, limit=256):
    return isinstance(s, str) and 0 < len(s.strip()) <= limit


def identifier(s):
    require(isinstance(s, str) and len(s) == 36 and str(UUID(s)) == s, "expected_uuid")
    return s


def schema(db):
    desk_posters.schema(db)
    desk_reviews.schema(db)
    desk_threads.schema(db)
    # Separate additive tables. Old jobs always retain their original receipts.
    db.execute("""CREATE TABLE IF NOT EXISTS desk_legacy (
        topic TEXT PRIMARY KEY, rotation TEXT NOT NULL, pending TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS desk_runs (
        run_id TEXT PRIMARY KEY, topic TEXT NOT NULL, slot TEXT NOT NULL, owner TEXT NOT NULL,
        rev INTEGER NOT NULL, stage TEXT NOT NULL, job_id TEXT REFERENCES jobs(job_id),
        route TEXT NOT NULL, data TEXT NOT NULL, updated_at TEXT NOT NULL,
        UNIQUE(topic,slot))""")
    db.execute("""CREATE TABLE IF NOT EXISTS desk_events (
        event_key TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES desk_runs(run_id))""")
    db.execute("""CREATE TABLE IF NOT EXISTS desk_watch (
        topic TEXT NOT NULL, slot TEXT NOT NULL, notes TEXT NOT NULL, PRIMARY KEY(topic,slot))""")
    db.execute("""CREATE TABLE IF NOT EXISTS desk_log (
        request_id TEXT PRIMARY KEY, digest TEXT NOT NULL, topic TEXT NOT NULL,
        op TEXT NOT NULL, updated_at TEXT NOT NULL, command TEXT NOT NULL, reply TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS desk_writes (
        operation_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES desk_runs(run_id))""")
    # Keep the original unique admission per slot and foreign keys intact.
    db.execute("""CREATE TABLE IF NOT EXISTS desk_siblings (
        run_id TEXT PRIMARY KEY, topic TEXT NOT NULL, slot TEXT NOT NULL, owner TEXT NOT NULL,
        rev INTEGER NOT NULL, stage TEXT NOT NULL, job_id TEXT REFERENCES jobs(job_id),
        route TEXT NOT NULL, data TEXT NOT NULL, updated_at TEXT NOT NULL,
        parent_id TEXT NOT NULL REFERENCES desk_runs(run_id))""")
    db.execute("""CREATE VIEW IF NOT EXISTS desk_articles AS
        SELECT *,run_id AS parent_id FROM desk_runs UNION ALL SELECT * FROM desk_siblings""")


def route(db, now):
    last = db.execute("""SELECT usage_limit_verified,updated_at FROM jobs WHERE consumer=?
                   AND (status='completed' OR usage_limit_verified=1)
                   ORDER BY updated_at DESC LIMIT 1""", (EDITOR,)).fetchone()
    if last and last[0] and timestamp(last[1]) + timedelta(hours=3) > timestamp(now):
        return "chatgpt", (timestamp(last[1]) + timedelta(hours=3)).isoformat()
    return "server_api", None


def read_run(db, rid, topic, now, full=False):
    row = db.execute("SELECT * FROM desk_articles WHERE run_id=? AND topic=?", (rid, topic)).fetchone()
    require(row, "run_not_found")
    r = dict(row)
    data = json.loads(r.pop("data"))
    if r["job_id"]:
        job = db.execute("""SELECT status,usage_limit_verified,response_settled,cancel_verified,
                       failure_phase,run_id,CASE WHEN response_settled THEN receipt_json END AS settled
                       FROM jobs WHERE job_id=?""", (r["job_id"],)).fetchone()
        r["job_status"] = job["status"]
        if r["stage"] == "research":
            if job["status"] == "completed":
                r["stage"] = "ready"
            elif job["usage_limit_verified"]:
                r.update(stage="local", route="chatgpt")
            elif (job["cancel_verified"] or job["response_settled"] or
                  job["failure_phase"] == "capacity_unavailable" or
                  (job["failure_phase"] == "preflight_failed" and job["run_id"] is None)):
                r["stage"] = "failed"
                if job["settled"]:
                    receipt = json.loads(job["settled"])
                    if receipt.get("failure_code") == "invalid_request_error":
                        r.update(failure_code="invalid_request_error", retry_advice="do_not_repeat")
                        if (receipt.get("response_proof") or {}).get("detail") == "request_blocked":
                            r["failure_detail"] = "request_blocked"
            if job["failure_phase"]:
                r["failure"] = job["failure_phase"]
    r["claimable"] = (r["stage"] in STATES and
                      (not r["owner"] or timestamp(r["updated_at"]) + timedelta(minutes=25) <= timestamp(now)))
    r.update(events=data["events"], title=data["signals"][0]["title"][:200],
             article_id=data.get("article_id"))
    if full:
        r["data"] = data
        r["review"] = desk_reviews.latest(db, rid, include_text=r["stage"] == "ready")
        if r["stage"] == "draft":
            r["poster_transport"] = dict(op="poster", max_bytes=desk_posters.MAX_BYTES,
                base64_chars=desk_posters.PART, expiry_hours=6, fields=[
                    "owner","run_id","rev","upload_id","part","total","chunk"],
                operation_id="complete.operation_id", save_previous=True, ai_generated=True)
    return r


def slot_for(cmd, now):
    slot = timestamp(cmd.get("scheduled_for"))
    # The scheduler can start five minutes early. Allow one more minute for
    # clock skew, keeping ownership, deduplication and parity on scheduled_for.
    age = timestamp(now) - slot
    require(-timedelta(minutes=6) <= age <= timedelta(hours=6), "slot_outside_window")
    if cmd["topic"] == "cybersecurity":
        require((slot.hour + 3) % 2 == 0, "cybersecurity_not_scheduled")
    return slot.replace(minute=0, second=0, microsecond=0).isoformat()



POOLS = {"due": 10, "pending": 5, "recent": 5, "other": 10}


def cursors(value):
    require(isinstance(value, dict) and set(value) <= set(POOLS), "invalid_rotation")
    return {k: identifier(v) for k, v in value.items() if v is not None}


def inherited(db, topic):
    row = db.execute("SELECT rotation,pending FROM desk_legacy WHERE topic=?", (topic,)).fetchone()
    old = json.loads(row[0]) if row else {}
    prior = db.execute("""SELECT json_extract(notes, '$.rotation') FROM desk_watch
                          WHERE topic=? AND json_type(notes, '$.rotation')='object'
                          ORDER BY slot DESC LIMIT 1""", (topic,)).fetchone()
    return dict(rotation=json.loads(prior[0]) if prior else old,
                legacy_pending=json.loads(row[1]) if row else [])


def memory_overview(db, cmd, now):
    # Only ids, times and the pending flag are needed; keep text in DOK Agents.
    cards = cmd.get("cards")
    require(isinstance(cards, list) and len(cards) <= 4500 and type(cmd.get("complete")) is bool,
            "expected_compact_cards")
    before = inherited(db, cmd["topic"])["rotation"]
    asof = timestamp(now)
    groups = {key: [] for key in POOLS}
    seen = set()
    for row in cards:
        require(isinstance(row, list) and len(row) == 4, "expected_id_review_updated_pending")
        mid, due, updated, pending = row
        require(identifier(mid) not in seen and type(pending) is bool, "duplicate_or_invalid_card")
        seen.add(mid)
        group = ("due" if due and timestamp(due) <= asof else "pending" if pending
                 else "recent" if timestamp(updated) >= asof - timedelta(hours=48) else "other")
        groups[group].append(mid)
    for k, values in groups.items():
        cursor = before.get(k, "")
        values.sort(key=lambda val: (val <= cursor, val))
    used = {k: min(POOLS[k], len(group)) for k, group in groups.items()}
    for k, group in groups.items():
        used[k] += min(len(group) - used[k], 30 - sum(used.values()))
    rotation = dict(before)
    if cmd["complete"]:
        for k, n in used.items():
            if n:
                rotation[k] = groups[k][n - 1]
    return dict(selected=[mid for k in POOLS for mid in groups[k][:used[k]]],
                counts={k: len(group) for k, group in groups.items()}, shown=used,
                complete=cmd["complete"], rotation=rotation)


def carry(db, cmd):
    # Add a read-only pointer once. Never infer ownership or invoke a site operation from it.
    topic, pending = cmd["topic"], cmd.get("pending", [])
    require(cmd.get("archive_version") == 5142 and isinstance(pending, list) and len(pending) <= 8,
            "invalid_archive")
    require(not db.execute("SELECT 1 FROM desk_legacy WHERE topic=?", (topic,)).fetchone()
            and not db.execute("SELECT 1 FROM desk_watch WHERE topic=?", (topic,)).fetchone()
            and not db.execute("SELECT 1 FROM desk_runs WHERE topic=?", (topic,)).fetchone(),
            "already_initialized")
    for r in pending:
        require(isinstance(r, dict) and set(r) == {"run_id", "article_id", "operation_id", "start_line",
                                                   "max_lines", "event_key"}
                and identifier(r["run_id"]) and identifier(r["operation_id"])
                and line(r["article_id"], 240) and line(r["event_key"], 180)
                and 1 <= r["start_line"] <= 214512 and 1 <= r["max_lines"] <= 1000, "invalid_pointer")
    db.execute("INSERT INTO desk_legacy VALUES (?,?,?)",
               (topic, json.dumps(cursors(cmd["rotation"])), json_bytes(pending).decode()))
    return inherited(db, topic)


def recovery_page(db, cmd, now):
    topic = cmd["topic"]
    query = """SELECT DISTINCT slot FROM desk_articles
               WHERE topic=? AND stage NOT IN ('published','skipped')"""
    params = [topic]
    if "before_slot" in cmd:
        before = cmd["before_slot"]
        require(isinstance(before, str) and
                re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:00:00[+]00:00", before),
                "invalid_before_slot")
        try:
            timestamp(before)
        except ResearchError:
            raise Invalid("invalid_before_slot") from None
        query += " AND slot < ?"
        params.append(before)
    rows = db.execute(query + " ORDER BY slot DESC LIMIT 11", params).fetchall()
    # Advance over examined slots even when every linked job projected to failed.
    runs = []
    for row in db.execute("""SELECT run_id FROM desk_articles WHERE topic=? AND slot IN ("""
                          + query + """ ORDER BY slot DESC LIMIT 10)
                          AND stage NOT IN ('published','skipped') ORDER BY slot DESC,run_id""",
                          [topic, *params]):
        run = read_run(db, row["run_id"], topic, now)
        if run["stage"] in STATES:
            runs.append({k: run[k] for k in ("run_id", "job_id", "slot", "stage",
                                               "rev", "owner", "claimable")})
    return dict(runs=runs, next_before_slot=rows[9]["slot"] if len(rows) > 10 else None)


def overview(c, db, topic, now):
    choice, until = route(db, now)
    rows = db.execute("""SELECT run_id FROM desk_articles WHERE topic=? AND stage NOT IN ('published','skipped')
                       ORDER BY updated_at DESC LIMIT 40""", (topic,)).fetchall()
    current = [read_run(db, row[0], topic, now) for row in rows]
    scans = db.execute("SELECT slot,notes FROM desk_watch WHERE topic=? ORDER BY slot DESC LIMIT 4",
                       (topic,)).fetchall()
    # desk_runs.stage records the handoff. The worker settles the linked job
    # independently. Use the same projection as get, including for ended jobs.
    by_id = {r["run_id"]: r for r in current}
    recent = []
    for (rid,) in db.execute("""SELECT run_id FROM desk_articles WHERE topic=?
                                 ORDER BY updated_at DESC LIMIT 4""", (topic,)):
        run = by_id.get(rid) or read_run(db, rid, topic, now)
        recent.append({key: run[key] for key in ("topic", "run_id", "stage", "article_id",
                                                 "failure_code", "failure_detail", "retry_advice") if key in run})
    return dict(**inherited(db, topic), route=choice, quota_until=until, model=c.config.route(EDITOR).model,
                transport=c.config.transport(EDITOR), worker=c.worker_status()["phase"],
                active_job=c.ledger._blocking_job_id(db, EDITOR), now=now, recent=recent,
                due=desk_threads.due(db, topic, now),
                runs=[r for r in current if r["stage"] != "failed"][:10],
                backlog=[dict(slot=s[0], notes=json.loads(s[1])) for s in scans])


def start(c, db, rid, cmd, now):
    topic, owner, slot = cmd["topic"], identifier(cmd.get("owner")), slot_for(cmd, now)
    old = db.execute("SELECT run_id FROM desk_runs WHERE topic=? AND slot=?", (topic, slot)).fetchone()
    if old:
        return dict(ok=False, reason="slot_used", run_id=old[0])
    require(not db.execute("SELECT 1 FROM desk_siblings WHERE run_id=?", (rid,)).fetchone(),
            "request_conflict")
    packet = cmd.get("packet")
    require(isinstance(packet, dict) and set(packet) <= {
        "schema_version", "task", "captured_at", "coverage", "radar_signals",
        "archive_articles", "memory_records"}, "invalid_packet")
    require(packet.get("task", {}).get("topic") == topic, "wrong_topic")
    signals = packet.get("radar_signals")
    require(isinstance(signals, list) and 1 <= len(signals) <= min(c.config.max_signals, 3),
            "expected_one_to_three_signals")
    validate_snapshot(packet, c.config)
    # Reuse the same validator and ledger fingerprint logic even during a quota pause.
    from .signal_ledger import _snapshot
    frozen, identities = _snapshot(packet)
    events, brief = [], []
    held = {p["event_key"] for row in db.execute("SELECT pending FROM desk_legacy")
            for p in json.loads(row[0])}
    for s in signals:
        key = s.get("editorial_event_key")
        require(line(key, 180) and key == key.strip().casefold(), "invalid_event_key")
        require(s["source_url"].startswith(("https://", "http://")), "source_link_required")
        require(key not in held, "legacy_event_unresolved")
        prev = db.execute("SELECT run_id FROM desk_events WHERE event_key=?", (key,)).fetchone()
        if prev:
            linked = db.execute("SELECT topic FROM desk_runs WHERE run_id=?", (prev[0],)).fetchone()
            if read_run(db, prev[0], linked[0], now)["stage"] != "failed":
                child = db.execute("""SELECT run_id FROM desk_siblings WHERE parent_id=?
                                     AND json_extract(data,'$.events[0]')=?""", (prev[0], key)).fetchone()
                return dict(ok=False, reason="event_taken", run_id=child[0] if child else prev[0],
                            topic_owner=linked[0])
        if key not in events:
            events.append(key)
        brief.append({k: s[k] for k in ("signal_id", "version", "title", "source_url", "editorial_event_key")})
    data = dict(events=events, signals=brief, check_draft=True)
    require(len(json_bytes(data)) < 14000, "reduce_signal_titles_or_urls")
    job_id, (choice, _) = None, route(db, now)
    if cmd.get("reuse_from"):
        other = next((p - {topic} for p in PAIRS if topic in p), set())
        require(other, "unpaired")
        linked = read_run(db, identifier(cmd["reuse_from"]), next(iter(other)), now, True)
        require(linked["stage"] in ("ready", "draft", "draft_pending", "publish_pending", "published", "skipped")
                and (linked.get("job_status") == "completed" or linked["data"].get("dossier"))
                and line(cmd.get("evidence"), 2000), "no_paired_evidence")
        job_id, choice = linked["job_id"], "paired_dossier"
        data.update(reuse_from=cmd["reuse_from"], evidence=cmd["evidence"])
        if linked["data"].get("dossier"):
            data["dossier"] = linked["data"]["dossier"]
        stage = "ready"
    else:
        plan = c.ledger._plan(db, EDITOR, frozen, identities, c.config.max_signals)
        require(plan["selected_count"] == len(signals), "remove_already_researched_signals")
        if choice == "server_api":
            require(c.config.api_enabled and c.worker_status()["ready"], "worker_not_ready")
            require(not plan["blocked_job_id"], "pending_shared_job")
            require(not db.execute("SELECT 1 FROM requests WHERE consumer=? AND request_id=?",
                                   (EDITOR, rid)).fetchone(), "request_conflict")
            result = c.ledger.enqueue(EDITOR, rid, packet, c.config.route(EDITOR).model,
                                      c.config.max_signals, transport=c.config.transport(EDITOR),
                                      transaction=db)
            job_id, stage = result["job_id"], "research"
            require(job_id, "missing_job")
        else:
            stage = "local"
    db.execute("INSERT INTO desk_runs VALUES (?,?,?,?,1,?,?,?,?,?)",
               (rid, topic, slot, owner, stage, job_id, choice, json_bytes(data).decode(), now))
    for key in events:
        db.execute("INSERT OR REPLACE INTO desk_events VALUES (?,?)", (key, rid))
    return dict(run=read_run(db, rid, topic, now))


def split(db, r, keys, now):
    """Fan out only pre-reserved independent facts, never the research itself."""
    parent, data = r["run_id"], r["data"]
    require(r["topic"] in ("AI", "bio") and r["stage"] == "ready" and parent == r["parent_id"]
            and not data.get("group") and not r["review"] and not data.get("last_operation_id"),
            "cannot_split")
    require(isinstance(keys, list) and 2 <= len(keys) <= 3 and
            all(k in data["events"] for k in keys) and len(set(keys)) == len(keys), "invalid_event_keys")
    ids = [parent] + [str(uuid4()) for _ in keys[1:]]
    for rid, key in zip(ids, keys):
        item = dict(data, events=[key], group=ids, check_draft=True,
                    signals=[s for s in data["signals"] if s["editorial_event_key"] == key])
        raw = json_bytes(item).decode()
        if rid == parent:
            db.execute("""UPDATE desk_runs SET data=?,stage='ready',rev=rev+1,updated_at=?
                          WHERE run_id=?""", (raw, now, parent))
        else:
            db.execute("""INSERT INTO desk_siblings VALUES (?,?,?,?,1,'ready',?,?,?,?,?)""",
                       (rid, r["topic"], r["slot"], r["owner"], r["job_id"], r["route"], raw, now, parent))
    return dict(runs=[read_run(db, rid, r["topic"], now) for rid in ids])


def change(c, db, request_id, cmd, now):
    rid, topic, owner = identifier(cmd.get("run_id")), cmd["topic"], identifier(cmd.get("owner"))
    r = read_run(db, rid, topic, now, True)
    rev, stage, data = r["rev"], r["stage"], r["data"]
    require(type(cmd.get("rev")) is int and cmd["rev"] == rev, "stale_revision")
    require(stage in STATES, "run_not_editable")
    if cmd["op"] == "claim":
        require(r["claimable"] or r["owner"] == owner, "owner_busy")
    else:
        require(owner == r["owner"], "claim_first")
        if cmd["op"] == "split":
            return split(db, r, cmd.get("event_keys"), now)
        if cmd["op"] == "review":
            require(stage == "ready", "review_before_draft")
            return desk_reviews.submit(c, db, request_id, r, cmd, now)
        following = cmd.get("stage")
        require(following in STATES[stage] or (following == stage and cmd.get("park") is True),
                "bad_transition")
        if following != stage and following in ("draft_pending", "publish_pending"):
            payload = cmd.get("payload")
            require(isinstance(payload, dict) and len(json_bytes(payload)) <= 54000, "bounded_payload_required")
            operation = identifier(payload.get("operation_id"))
            if following == "draft_pending":
                require(payload.get("state") == "draft" and line(payload.get("title"), 1024)
                        and line(payload.get("body_text"), 50000) and not payload.get("article_id"),
                        "draft_first")
            else:
                require(payload.get("article_id") == data["article_id"] and
                        payload.get("expected_version") == data["version"] and
                        payload.get("state") == "published", "wrong_publication_target")
                desk_posters.bind(db, rid, payload, now)
            desk_reviews.check(db, r, following, payload)
            require(not db.execute("SELECT 1 FROM desk_writes WHERE operation_id=?", (operation,)).fetchone(),
                    "operation_id_used")
            db.execute("INSERT INTO desk_writes VALUES (?,?)", (operation, r["parent_id"]))
            data["pending"] = payload
        elif following != stage and stage in ("draft_pending", "publish_pending"):
            require(cmd.get("operation_id") == data["pending"]["operation_id"], "wrong_operation")
            if (stage, following) in (("draft_pending", "ready"), ("publish_pending", "draft")):
                require(cmd.get("effect_performed") is False and line(cmd.get("reason"), 900),
                        "confirmed_refusal_required")
            else:
                require(line(cmd.get("article_id"), 240) and type(cmd.get("short_id")) is int
                        and cmd["short_id"] > 0 and type(cmd.get("version")) is int and cmd["version"] > 0
                        and cmd.get("verified_state") == following, "readback_required")
                if following == "published":
                    require(cmd["article_id"] == data["article_id"] and cmd["short_id"] == data["short_id"]
                            and cmd["version"] > data["version"], "wrong_publication_target")
                data.update(article_id=cmd["article_id"], short_id=cmd["short_id"], version=cmd["version"])
            data["last_operation_id"] = data.pop("pending")["operation_id"]
        elif stage == "local" and following == "ready":
            require(line(cmd.get("dossier"), 10000) and len(cmd["dossier"].encode()) <= 22000,
                    "dossier_required")
            data["dossier"] = cmd["dossier"]
        if following == "skipped" or cmd.get("park") is True:
            require(line(cmd.get("reason"), 900), "reason_required")
            owner = ""
        if following == "skipped":
            desk_reviews.cancel(db, rid, now)
        if line(cmd.get("reason"), 900):
            data["reason"] = cmd["reason"]
        stage = following
    require(len(json_bytes(data)) < 96000, "reduce_checkpoint")
    table = "desk_runs" if rid == r["parent_id"] else "desk_siblings"
    changed = db.execute(f"""UPDATE {table} SET owner=?,rev=rev+1,stage=?,route=?,data=?,updated_at=?
                            WHERE run_id=? AND rev=?""",
                         (owner, stage, r["route"], json_bytes(data).decode(), now, rid, rev))
    require(changed.rowcount == 1, "stale_revision")
    return dict(run=read_run(db, rid, topic, now))


def command(c, db, rid, cmd, now):
    op, topic = cmd["op"], cmd["topic"]
    if op == "poster":
        return desk_posters.stage(db, cmd, now)
    if op == "overview":
        return memory_overview(db, cmd, now)
    if op == "carry":
        return carry(db, cmd)
    if op == "view":
        recovery = cmd.get("recovery", False)
        require(type(recovery) is bool, "invalid_recovery")
        if recovery:
            return recovery_page(db, cmd, now)
        require("before_slot" not in cmd, "invalid_before_slot")
        return overview(c, db, topic, now)
    if op == "get":
        return dict(run=read_run(db, identifier(cmd.get("run_id")), topic, now, True))
    if op == "watch":
        slot = slot_for(cmd, now)
        notes = cmd.get("notes")
        require(isinstance(notes, dict) and len(json_bytes(notes)) <= 8000, "bounded_notes_required")
        if "rotation" in notes:
            notes["rotation"] = cursors(notes["rotation"])
        require(not db.execute("SELECT 1 FROM desk_watch WHERE topic=? AND slot=?", (topic, slot)).fetchone(),
                "watch_already_recorded")
        db.execute("INSERT INTO desk_watch VALUES (?,?,?)", (topic, slot, json_bytes(notes).decode()))
        desk_threads.update(db, topic, notes, now)
        return dict(slot=slot)
    if op == "start":
        return start(c, db, rid, cmd, now)
    if op in ("claim", "save", "split", "review"):
        return change(c, db, rid, cmd, now)
    raise Invalid("unknown_operation")


def dispatch(c, rid, cmd):
    op, topic = (cmd.get("op"), cmd.get("topic")) if isinstance(cmd, dict) else (None, None)
    if not (line(op, 20) and line(topic, 40)):
        raise ResearchError("invalid_snapshot", "Specify desk operation and topic.", 422)

    def reply(**details):
        return dict(schema_version=1, consumer=DESK, request_id=rid, status="desk",
                    desk=dict(op=op, topic=topic, **details))

    try:
        require(EDITOR in c.config.consumers and topic in TASKS and TASKS[topic] == cmd.get("task_id"),
                "wrong_task_or_topic")
        require(type(cmd.get("schema_version")) is int and cmd["schema_version"] == 1, "bad_schema")
        raw = json_bytes(cmd)
        require(not SECRET.search(raw.decode()) and not SECRET_DATA.search(raw.decode()), "sensitive_data")
        digest = hashlib.sha256(raw).hexdigest()
        writing = op not in ("view", "get", "overview")
        with c.ledger._connect(write=writing) as db:
            now = utc_now()
            old = db.execute("SELECT digest,reply FROM desk_log WHERE request_id=?", (rid,)).fetchone()
            if old:
                require(old[0] == digest, "request_conflict")
                saved = json.loads(old[1])
                saved["desk"]["replayed"] = True
                return saved
            if writing:
                desk_posters.prune(db, now)
            result = command(c, db, rid, cmd, now)
            response = reply(**{"ok": True, **result})
            require(len(json_bytes(response)) < 118000, "response_too_large")
            if writing:
                if op == "poster":
                    raw = json_bytes({k: v for k, v in cmd.items() if k != "chunk"})
                if op == "review":
                    raw = json_bytes({k: v for k, v in cmd.items() if k != "draft"})
                db.execute("INSERT INTO desk_log VALUES (?,?,?,?,?,?,?)",
                           (rid, digest, topic, op, now, raw.decode(), json_bytes(response).decode()))
            return response
    except Invalid as exc:
        return reply(ok=False, reason=str(exc))
    except LedgerBusy:
        return reply(ok=False, reason="pending_shared_job")
    except ResearchError as exc:
        return reply(ok=False, reason=exc.code)
    except (InvalidSnapshot, ValueError, TypeError, AttributeError, KeyError):
        return reply(ok=False, reason="invalid_packet")
