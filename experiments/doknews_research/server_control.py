"""Durable job control. No OpenAI import, credential read, or paid work here."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import uuid

from . import tv_bridge, tv_edition
from .server_config import (EDITOR, LUNA, MAX_DOSSIER_BYTES, ResearchError, ServerConfig, SnapshotRejected,
                            ensure_state, read_private_json, timestamp,
                            validate_snapshot)
from .signal_ledger import InvalidSnapshot, Ledger, LedgerBusy, LedgerError


RECEIPT_FIELDS = (
    "response_id", "web_requests", "web_actions", "cache_writes",
    "phase", "session_id", "turn_id", "submitted_at", "updated_at", "last_event",
    "result_status", "submission_attempts", "failure_code", "usage", "session_usage",
    "latest_usage_unknown", "latest_session_usage_unknown",
    "usage_scope", "session_usage_scope", "usage_is_provisional", "session_usage_is_provisional",
)
PUBLIC_JOB_FIELDS = (
    "transport", "job_id", "consumer", "request_id", "status", "model", "selected_count", "pending_count",
    "pending_remaining", "total_count", "researched_count", "coverage", "input_coverage",
    "created_at", "updated_at", "failure_phase", "failure_message",
)


def checked_uuid(value) -> str:
    try:
        parsed = str(uuid.UUID(value))
        if parsed != value:
            raise ValueError()
        return parsed
    except (TypeError, ValueError, AttributeError) as exc:
        raise ResearchError("invalid_id", "Use the exact canonical UUID returned by the service.", 422) from exc


class Controller:
    def __init__(self, config: ServerConfig):
        self.config = config
        ensure_state(config)
        self.ledger = Ledger(config.db_path)
        from .desk import schema
        with self.ledger._connect(write=True) as db:
            schema(db)
            tv_edition.schema(db)

    def worker_status(self) -> dict:
        try:
            state = read_private_json(self.config.state_dir / "worker-status.json", 4096)
            age = (datetime.now(timezone.utc) - timestamp(state["observed_at"])).total_seconds()
            fresh = -5 <= age <= 30
            phase = state.get("phase")
            if phase not in ("idle", "running", "recovering", "recovery_required", "configuration_error", "stopped"):
                fresh = False
                phase = "unavailable"
            job_id = state.get("job_id") if fresh and phase in ("recovering", "recovery_required") else None
            return {"phase": phase, "fresh": fresh,
                    "recovery_job_id": checked_uuid(job_id) if job_id is not None else None,
                    "ready": self.config.api_enabled and fresh and phase in ("idle", "running")}
        except (ResearchError, KeyError, TypeError):
            return {"phase": "unavailable", "fresh": False, "ready": False}

    def readiness(self, consumer: str) -> dict:
        if consumer != tv_edition.CONSUMER and consumer not in self.config.consumers:
            raise ResearchError("consumer_not_configured", "This research consumer is not configured.", 422)
        worker = self.worker_status()
        blocker = (tv_edition.blocking_job_id(self.ledger) if consumer == tv_edition.CONSUMER
                   else self.ledger.blocking_job_id(consumer))
        if not self.config.api_enabled:
            reason = "research_disabled"
        elif not worker["ready"]:
            reason = "worker_not_ready"
        elif blocker:
            reason = "consumer_busy"
        else:
            reason = "ready"
        return {"schema_version": 1, "consumer": consumer, "ready": reason == "ready",
                "reason": reason, "worker_phase": worker["phase"], "worker_fresh": worker["fresh"],
                "blocking_job_id": blocker or worker.get("recovery_job_id")}

    def _run_path(self, job: dict) -> Path | None:
        if not job.get("run_dir"):
            return None
        expected = self.config.state_dir.absolute() / "runs" / checked_uuid(job["job_id"]) / "pilot"
        if Path(job["run_dir"]).absolute() != expected:
            raise ResearchError("state_integrity", "Saved research run is outside its job directory.")
        return expected

    def _receipt(self, job: dict) -> dict | None:
        path = self._run_path(job)
        if path is None or not job.get("run_id") or not (path / "receipt.json").exists():
            return job.get("receipt")
        result = read_private_json(path / "receipt.json")
        if not isinstance(result, dict) or result.get("run_id") != job.get("run_id"):
            raise ResearchError("state_integrity", "Saved research receipt does not match the job.")
        return result

    def public_job(self, job: dict) -> dict:
        result = {"schema_version": 1, **{key: job[key] for key in PUBLIC_JOB_FIELDS if key in job}}
        result.setdefault("updated_at", result.get("created_at"))
        if job.get("usage_limit_verified"):
            # Serve the exact committed observation, also after the run directory is archived.
            state = job["receipt"]
        else:
            state = self._receipt(job) if job.get("job_id") else None
            # Earlier versions accepted arbitrary local failure labels.
            if result.get("failure_phase") == "usage_limit_exceeded":
                result["failure_phase"] = "failed"
        result["new_research_submitted"] = bool(state and state.get("submission_attempts", 0) > 0)
        if state is not None:
            result["receipt"] = {key: state[key] for key in RECEIPT_FIELDS if key in state}
            result["receipt"]["usage_status"] = (
                "available" if state.get("session_usage") is not None or (
                    state.get("transport") == "responses" and state.get("usage") is not None) else
                "unavailable" if state.get("usage_refresh_attempted_at") or
                job["status"] == "failed" else "pending")
            result["receipt"]["usage_checked_at"] = (
                state.get("usage_refresh_attempted_at") or state.get("updated_at"))
        return result

    def _replay_before_enqueue(self, consumer: str, request_id: str, snapshot: dict) -> dict | None:
        try:
            validate_snapshot(snapshot, self.config, check_freshness=False)
            model = self.config.route(consumer).model
            try:
                old = self.ledger.replay(consumer, request_id, snapshot, model, self.config.max_signals)
            except InvalidSnapshot:
                raise
            except LedgerError:
                # The request hash includes the server-selected model. Only look up
                # a recorded request under its other permitted hash, never enqueue it.
                if consumer != EDITOR or not self.ledger.request_recorded(consumer, request_id):
                    raise
                previous = self.config.model if model == LUNA else LUNA
                old = self.ledger.replay(consumer, request_id, snapshot, previous, self.config.max_signals)
                if old is None:
                    raise
            if old is None:
                validate_snapshot(snapshot, self.config)
            return old
        except (InvalidSnapshot, ResearchError) as exc:
            if isinstance(exc, ResearchError) and exc.code not in (
                "invalid_snapshot", "invalid_timestamp", "invalid_json", "stale_snapshot",
                "secret_in_snapshot", "snapshot_too_large",
            ):
                raise
            # An invalid second payload must never release an already accepted request.
            if self.ledger.request_recorded(consumer, request_id):
                raise ResearchError("request_conflict", "Research request ID already recorded.", 409) from None
            error = exc if isinstance(exc, ResearchError) else ResearchError("invalid_snapshot", str(exc), 422)
            raise SnapshotRejected(consumer, request_id, error) from None

    def submit(self, body: dict) -> dict:
        if not isinstance(body, dict) or set(body) != {"request_id", "consumer", "snapshot"}:
            raise ResearchError("invalid_request", "Supply only request_id, consumer and snapshot.", 422)
        request_id = checked_uuid(body["request_id"])
        consumer, snapshot = body["consumer"], body["snapshot"]
        if consumer == tv_edition.CONSUMER:
            return tv_edition.submit(self, request_id, snapshot)
        if consumer == tv_bridge.DESK:
            return tv_bridge.dispatch(request_id, snapshot)
        if consumer == "doknews-desk-v1":
            from .desk import dispatch
            return dispatch(self, request_id, snapshot)
        if consumer not in self.config.consumers:
            raise ResearchError("consumer_not_configured", "This research consumer is not configured.", 422)
        try:
            old = self._replay_before_enqueue(consumer, request_id, snapshot)
            if old is not None:
                return self.public_job(old)
            # An empty diff can be reported without a live worker or an API key.
            plan = self.ledger.plan(consumer, snapshot, self.config.max_signals)
            if plan["selected_count"] and not self.worker_status()["ready"]:
                raise ResearchError("worker_not_ready", "Research worker is not ready; no new job was accepted.")
            if not self.config.api_enabled:
                raise ResearchError("research_disabled", "New research is not enabled on this server.")
            job = self.ledger.enqueue(consumer, request_id, snapshot, self.config.route(consumer).model,
                                      self.config.max_signals, transport=self.config.transport(consumer))
            return self.public_job(job)
        except LedgerBusy as exc:
            raise ResearchError("consumer_busy", f"Recover the existing research job {exc.job_id} first.", 409) from None
        except LedgerError as exc:
            code = "request_conflict" if "different payload" in str(exc) else "invalid_snapshot"
            raise ResearchError(code, str(exc), 409 if code == "request_conflict" else 422) from None

    def status(self, job_id: str, *, proof: bool = False, with_readiness: bool = False) -> dict:
        checked_uuid(job_id)
        try:
            job = self.ledger.get_job(job_id)
            result = self.public_job(job)
            if proof and result.get("receipt") is not None:
                result["receipt"]["cancel_confirmed"] = bool(job["cancel_verified"])
            if with_readiness and job["status"] in ("completed", "failed"):
                try:
                    result["queue_readiness"] = self.readiness(job["consumer"])
                except (LedgerError, ResearchError):
                    # A failed optional probe must not hide the existing job receipt.
                    pass
            return result
        except LedgerError:
            return tv_edition.read(self.ledger, job_id)

    def result(self, job_id: str) -> dict:
        checked_uuid(job_id)
        try:
            job = self.ledger.get_job(job_id)
        except LedgerError:
            return tv_edition.read(self.ledger, job_id, result=True)
        if job["status"] != "completed":
            raise ResearchError("result_not_ready", "This research job has no verified final dossier.", 409)
        root = self._run_path(job)
        path = root / "dossier.md" if root is not None else None
        try:
            if path is None or path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_DOSSIER_BYTES:
                raise ValueError()
            with path.open("rb") as stream:
                raw = stream.read(MAX_DOSSIER_BYTES + 1)
            if len(raw) > MAX_DOSSIER_BYTES or hashlib.sha256(raw).hexdigest() != job["dossier_sha256"]:
                raise ValueError()
            text = raw.decode("utf-8")
        except (OSError, ValueError, UnicodeError) as exc:
            raise ResearchError("result_integrity", "Saved research dossier failed verification.") from exc
        return {"schema_version": 1, "job_id": job_id, "status": "completed",
                "dossier_markdown": text, "sha256": job["dossier_sha256"], "bytes": len(raw)}
