"""One Responses POST. All observations after an interruption use the durable ID."""
import json
import re
import time

if __package__:
    from . import pilot
else:
    import pilot


def count(value):
    return value if type(value) is int and value >= 0 else None


def metrics(doc):
    data = doc.get("usage") or {}
    inputs = data.get("input_tokens_details") or {}
    outputs = data.get("output_tokens_details") or {}
    usage = {k: count(data[k]) for k in ("input_tokens", "output_tokens", "total_tokens")
             if count(data.get(k)) is not None}
    for name, field, group in (("input", "cached_tokens", inputs), ("output", "reasoning_tokens", outputs)):
        if count(group.get(field)) is not None:
            usage[name + "_tokens_details"] = {field: group[field]}
    seen, actions = set(), {}
    for item in doc.get("output") or []:
        if item.get("type") != "web_search_call" or item.get("id") in seen:
            continue
        seen.add(item["id"])
        kind = (item.get("action") or {}).get("type")
        if kind not in ("search", "open_page", "find_in_page"):
            kind = "other"
        actions[kind] = actions.get(kind, 0) + 1
    tool = (doc.get("tool_usage") or {}).get("web_search") or {}
    return dict(usage=usage or None, usage_refresh_attempted_at=pilot.now(),
                web_actions=actions, web_requests=count(tool.get("num_requests")),
                cache_writes=count(inputs.get("cache_write_tokens")))


def terminal(path, code, **proof):
    if not isinstance(code, str) or not re.fullmatch("[a-zA-Z0-9_.:-]{1,128}", code):
        code = "response_error"
    proof.update(code=code, observed_at=pilot.now())
    return pilot.update_receipt(path, phase="response_terminal", result_status=None,
                                failure_code=code, response_proof=proof)


def observe(path, doc):
    state = pilot.receipt(path)
    rid = doc.get("id")
    if (not isinstance(rid, str) or not re.fullmatch(r"resp_[A-Za-z0-9_-]{1,240}", rid)
            or state.get("transport") != "responses" or state.get("submission_attempts") != 1
            or state.get("response_id") not in (None, rid)
            or (doc.get("metadata") or {}).get("dok_research_run_id") != state["run_id"]):
        raise pilot.PilotError("Response identity mismatch.")
    status = doc.get("status")
    state = pilot.update_receipt(path, phase="observing", api_stage="retrieve_response",
                                 response_id=rid, create_accepted=True)
    if status in ("queued", "in_progress"):
        return state
    if status not in ("completed", "failed", "cancelled", "incomplete"):
        raise pilot.PilotError("Unrecognized response state.")
    pilot.update_receipt(path, **metrics(doc))
    proof = dict(source="responses", id=rid, status=status)
    if status != "completed":
        error = doc.get("error") or {}
        code = error.get("code") or status
        if status == "failed" and code == "invalid_request_error":
            # Keep only positive, bounded diagnostics. Neither raw text nor tool
            # arguments belong in the ledger or in the editorial context.
            message = error.get("message")
            if isinstance(message, str) and re.match(
                    r"^\s*(?:(?:your|the|this)\s+)?request\s+(?:(?:was|is|has been)\s+)?blocked\b",
                    message[:256], re.IGNORECASE):
                proof["detail"] = "request_blocked"
            if any(item.get("type") == "web_search_call" and item.get("status") == "incomplete"
                   for item in doc.get("output") or []):
                proof["web_search_incomplete"] = True
        return terminal(path, code, **proof)
    if doc.get("model") != "gpt-6-luna" or doc.get("service_tier") not in (None, "default"):
        return terminal(path, "unexpected_model_or_tier", **proof)
    messages = [m for m in doc.get("output") or [] if m.get("type") == "message"
                and m.get("role") == "assistant" and m.get("status") == "completed"
                and m.get("phase") in (None, "final_answer")]
    parts = [p for m in messages for p in m.get("content") or []]
    body = "\n".join(p["text"] for p in parts if p.get("type") == "output_text")
    if (not body.strip() or any(p.get("type") == "refusal" for p in parts)
            or len(body.encode()) > 2_000_000 or pilot.SECRET_PATTERN.search(body)):
        return terminal(path, "no_safe_dossier", **proof)
    pilot.save_output(path, body)
    return pilot.update_receipt(path, phase="completed", result_status="available")


def recover(client, path):
    state = pilot.receipt(path)
    rid = state.get("response_id")
    if not rid or state.get("phase") in ("response_terminal", "completed"):
        return state
    doc = pilot.as_dict(client.responses.retrieve(rid))
    if (doc.get("id") == rid and doc.get("status") in ("queued", "in_progress")
            and (doc.get("metadata") or {}).get("dok_research_run_id") == state.get("run_id")
            and time.time() >= state["deadline_epoch"]
            and time.time() - state.get("cancel_attempt_at", 0) >= 60):
        pilot.update_receipt(path, cancel_attempt_at=time.time())
        doc = pilot.as_dict(client.responses.cancel(rid))
    return observe(path, doc)


def run(client, path, max_seconds, signals):
    with pilot.locked(path):
        state = pilot.receipt(path)
        raw = (path / "request.json").read_bytes()
        if (state["phase"] != "prepared" or state["submission_attempts"] != 0
                or pilot.digest(raw) != state["request_sha256"]):
            raise pilot.PilotError("Already submitted or invalid research package.")
        spec = json.loads(raw)
        agent = spec["agent"]
        if (agent["model"] != "gpt-6-luna" or agent["service_tier"] != "default"
                or spec["environment"]["type"] != "none"
                or pilot.budget_policy(path, spec)["kind"] != "unlimited"):
            raise pilot.PilotError("Unexpected research profile.")
        payload = dict(model=agent["model"], service_tier="default", reasoning=agent["reasoning"],
                       instructions=agent["instructions"], input=spec["input"],
                       tools=[dict(type="web_search", search_context_size="medium")],
                       max_tool_calls=8 * min(3, max(1, signals)),
                       max_output_tokens=9000, background=True, store=True,
                       metadata=dict(dok_research_run_id=state["run_id"], purpose="doknews_editor"))
        encoded = pilot.encode(payload)
        pilot.atomic_bytes(path / "responses.json", encoded)
        state.update(transport="responses", phase="submitting", submitted_at=pilot.now(),
                     api_stage="create_request", deadline_epoch=time.time() + max_seconds,
                     submission_attempts=1, responses_sha256=pilot.digest(encoded))
        pilot.atomic_bytes(path / "receipt.json", pilot.encode(state))
    try:
        answer = client.responses.create(**payload)
    except Exception as exc:
        error = pilot.safe_error(exc)
        http = error.get("http_status")
        if http in (400, 401, 403, 404, 422, 429):
            pilot.update_receipt(path, create_accepted=False)
            return terminal(path, (error.get("error") or {}).get("code") or "http_rejected",
                            source="create_rejected", http=http)
        return pilot.update_receipt(path, phase="submission_unknown")
    state = observe(path, pilot.as_dict(answer))
    while state["phase"] == "observing" and time.time() <= state["deadline_epoch"] + 5:
        time.sleep(2)
        state = recover(client, path)
    return state
