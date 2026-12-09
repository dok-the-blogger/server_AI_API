"""Provider quota failures which can be settled from a verified refusal."""

QUOTA_CODES = frozenset({
    "usage_limit_exceeded", "insufficient_quota", "credit_balance_exhausted",
    "organization_usage_limit_exceeded", "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded", "api_key_spend_limit_exceeded",
})


def verified_create_refusal(state):
    error = state.get("observer_error") or {}
    return (state.get("phase") == "quota_rejected" and state.get("api_stage") == "create_request"
            and state.get("create_accepted") is False and state.get("submission_attempts") == 1
            and not state.get("session_id") and not state.get("turn_id")
            and error.get("http_status") == 429 and state.get("failure_code") in QUOTA_CODES
            and (error.get("error") or {}).get("code") == state["failure_code"]
            and not state.get("requires_action") and state.get("result_status") is None
            and not state.get("dossier_file") and not state.get("dossier_sha256"))
