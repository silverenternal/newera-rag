"""Fail-closed access policy for governance RAG and training data use."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import hashlib
import json
import os
import pwd
from typing import Any

from ..runtime.context import current_runtime_context


class Purpose(StrEnum):
    METADATA_DISCOVERY = "metadata_discovery"
    AUDIT_CONTENT_REVIEW = "audit_content_review"
    TRAINING_SELECTION = "training_selection"
    CAUSAL_PRETRAINING = "causal_pretraining"
    TOKENIZER_FITTING = "tokenizer_fitting"
    INSTRUCTION_SFT = "instruction_sft"
    DEFENSIVE_SECURITY_SFT = "defensive_security_sft"
    STRUCTURED_GENERATION = "structured_generation_training"
    VALIDATION_SELECTION = "validation_selection"
    FINAL_EVALUATION = "final_evaluation"
    MODEL_RELEASE = "model_release"


ROUTE_BY_PURPOSE = {
    Purpose.CAUSAL_PRETRAINING: "causal_pretraining",
    Purpose.TOKENIZER_FITTING: "tokenizer_fitting",
    Purpose.INSTRUCTION_SFT: "instruction_sft",
    Purpose.DEFENSIVE_SECURITY_SFT: "defensive_security_sft",
    Purpose.STRUCTURED_GENERATION: "structured_generation_training",
    Purpose.VALIDATION_SELECTION: "validation_selection",
    Purpose.FINAL_EVALUATION: "evaluation_only",
}
PURPOSE_BY_ROUTE = {route: purpose for purpose, route in ROUTE_BY_PURPOSE.items()}


def local_reviewer_id() -> str:
    """Stable authenticated local principal derived from the current POSIX process UID."""
    uid = os.getuid()
    return f"posix-uid:{uid}:{pwd.getpwuid(uid).pw_name}"


@dataclass(frozen=True)
class AccessDecision:
    allowed: bool
    purpose: str
    dataset_id: str
    split: str | None
    reason: str
    route: str | None = None
    record_id: str | None = None
    actor_id: str | None = None
    valid_until: str | None = None
    evaluated_at_utc: str | None = None
    policy_version: str | None = None
    content_access: str | None = None
    upstream_revision: str | None = None
    allowed_uses_sha256: str | None = None
    dataset_access_valid_until: str | None = None

    def require(self) -> "AccessDecision":
        if not self.allowed:
            raise PermissionError(f"governance access denied: {self.reason}")
        return self


def decide_access(
    dataset: dict[str, Any],
    routes: dict[str, dict[str, Any]],
    purpose: Purpose | str,
    *,
    split: str | None = None,
    reviewer_id: str | None = None,
    row_allowed_uses: list[str] | None = None,
    task_route: str | None = None,
) -> AccessDecision:
    """Decide access for one dataset; unknown, conflict and missing state deny."""
    return _decide_access_with_policy_version(
        dataset,
        routes,
        purpose,
        split=split,
        reviewer_id=reviewer_id,
        row_allowed_uses=row_allowed_uses,
        task_route=task_route,
        policy_version=_policy_version(),
    )


def _decide_access_with_policy_version(
    dataset: dict[str, Any],
    routes: dict[str, dict[str, Any]],
    purpose: Purpose | str,
    *,
    split: str | None = None,
    reviewer_id: str | None = None,
    row_allowed_uses: list[str] | None = None,
    task_route: str | None = None,
    policy_version: str,
) -> AccessDecision:
    """Evaluate one row using a policy fingerprint captured for its batch."""
    if not isinstance(policy_version, str) or not policy_version:
        raise ValueError("policy version must be a nonempty string")
    purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
    did = str(dataset.get("dataset_id", dataset.get("id", "unknown")))
    record_id = str(dataset["id"]) if "dataset_id" in dataset and dataset.get("id") else None
    if split is None and record_id is not None:
        split = dataset.get("split")
    now = datetime.now(UTC)
    now_iso = now.isoformat(timespec="seconds")

    def result(allowed: bool, reason: str, route: str | None = None) -> AccessDecision:
        return AccessDecision(allowed, purpose_value, did, split, reason, route, record_id,
                              actor_id=reviewer_id, valid_until=valid_until,
                              evaluated_at_utc=now_iso, policy_version=policy_version,
                              content_access=dataset.get("content_access"),
                              upstream_revision=dataset.get("upstream_revision"),
                              allowed_uses_sha256=(hashlib.sha256(
                                  json.dumps(dataset.get("allowed_uses", []), sort_keys=True,
                                             separators=(",", ":")).encode()).hexdigest()
                                  if isinstance(dataset.get("allowed_uses"), list) else None),
                              dataset_access_valid_until=(dataset.get("dataset_access_valid_until")
                                                          or dataset.get("access_valid_until")))

    valid_until = dataset.get("access_valid_until")
    dataset_valid_until = dataset.get("dataset_access_valid_until")
    if dataset_valid_until:
        valid_until = _earlier_expiry(valid_until, dataset_valid_until)

    def validate_expiry() -> str | None:
        if not isinstance(valid_until, str) or not valid_until:
            return "access validity is missing"
        try:
            expiry = datetime.fromisoformat(valid_until.replace("Z", "+00:00"))
        except ValueError:
            return "access validity is not an ISO-8601 timestamp"
        if expiry.tzinfo is None:
            return "access validity must include a timezone"
        if expiry <= now:
            return "access grant is expired"
        return None

    try:
        selected = Purpose(purpose_value)
    except ValueError:
        return result(False, "unknown purpose")

    if selected == Purpose.METADATA_DISCOVERY:
        return result(True, "metadata only")
    if selected == Purpose.AUDIT_CONTENT_REVIEW:
        if reviewer_id != local_reviewer_id():
            return result(False, "reviewer identity must match the authenticated local account")
        if dataset.get("content_access") not in {"local_review_only", "training_permitted"}:
            return result(False, "content review is not declared")
        expiry_error = validate_expiry()
        if expiry_error:
            return result(False, expiry_error)
        return result(True, "scoped local audit review")
    if selected == Purpose.MODEL_RELEASE:
        return result(False, "dataset access does not establish model release permission")
    route_id = task_route if selected in {Purpose.VALIDATION_SELECTION, Purpose.TRAINING_SELECTION} else ROUTE_BY_PURPOSE.get(selected)
    if route_id is None:
        return result(False, "purpose has no governed route")
    governed_use = PURPOSE_BY_ROUTE.get(route_id) if selected == Purpose.TRAINING_SELECTION else selected
    purpose_expiries = dataset.get("purpose_valid_until", {})
    if governed_use is not None and isinstance(purpose_expiries, dict):
        purpose_expiry = purpose_expiries.get(governed_use.value)
        if purpose_expiry is not None:
            valid_until = _earlier_expiry(valid_until, purpose_expiry)
    expiry_error = validate_expiry()
    if expiry_error:
        return result(False, expiry_error, route_id)
    if row_allowed_uses is None or governed_use is None or governed_use.value not in row_allowed_uses:
        return result(False, "row-level allowed_uses is absent or excludes purpose", route_id)
    route = routes.get(route_id)
    if not isinstance(route, dict):
        return result(False, "route is missing or not ready", route_id)
    route_ready = route.get("status") == "ready"
    if route.get("status") == "ready_local_only":
        constraints = route.get("constraints", {})
        valid_until_text = constraints.get("local_authorization_valid_until_utc")
        local_ids = constraints.get("local_authorization_dataset_ids", [])
        try:
            local_expiry = datetime.fromisoformat(str(valid_until_text).replace("Z", "+00:00"))
            route_ready = (
                constraints.get("local_authorization_kind") == "user_session_instruction_not_external_signature"
                and isinstance(local_ids, list) and did in local_ids
                and constraints.get("local_authorization_profile_sha256")
                and constraints.get("source_payload_redistribution") is False
                and constraints.get("external_checkpoint_or_model_release") is False
                and local_expiry.tzinfo is not None and local_expiry > now
            )
        except (TypeError, ValueError):
            route_ready = False
    if not route_ready:
        return result(False, "route is missing, stale, or not ready for this dataset", route_id)
    if did not in route.get("eligible_dataset_ids", []):
        return result(False, "dataset is not eligible for route", route_id)
    if selected == Purpose.VALIDATION_SELECTION:
        if split != "validation":
            return result(False, "selection may read validation only", route_id)
    elif selected == Purpose.TRAINING_SELECTION:
        if split != "train":
            return result(False, "training selection may inspect train records only", route_id)
    elif selected == Purpose.FINAL_EVALUATION:
        if split not in {"evaluation_only", "test_final_only"}:
            return result(False, "final evaluation requires held-out split", route_id)
    elif split != "train":
        return result(False, "gradient data access requires train split", route_id)
    return result(True, "route and split authorized", route_id)


def _earlier_expiry(row_expiry: str | None, dataset_expiry: str | None) -> str | None:
    """Return the stricter expiry; malformed grants are left for fail-closed validation."""
    try:
        row_dt = datetime.fromisoformat(str(row_expiry).replace("Z", "+00:00"))
        dataset_dt = datetime.fromisoformat(str(dataset_expiry).replace("Z", "+00:00"))
        if row_dt.tzinfo is None or dataset_dt.tzinfo is None:
            return None
        return min(row_dt, dataset_dt).isoformat(timespec="seconds")
    except (TypeError, ValueError):
        return None


def _policy_version() -> str:
    path = current_runtime_context().access_policy_path
    try:
        policy = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot load governance access policy: {path}") from exc
    if policy.get("default_decision") != "deny":
        raise RuntimeError("governance access policy must default to deny")
    if set(policy.get("purposes", {})) != {purpose.value for purpose in Purpose}:
        raise RuntimeError("Python purposes and governance_access_policy.json do not match")
    for purpose, route in ROUTE_BY_PURPOSE.items():
        configured = policy["purposes"].get(purpose.value, {}).get("route")
        if purpose == Purpose.VALIDATION_SELECTION:
            valid = configured == "caller_selected_qualified_route"
        else:
            valid = configured == route
        if not valid:
            raise RuntimeError(f"Python route mapping and governance policy disagree for {purpose.value}")
    if (policy["purposes"][Purpose.AUDIT_CONTENT_REVIEW.value].get("requires_reviewer_identity") is not True
            or policy["purposes"][Purpose.MODEL_RELEASE.value].get("decision") != "deny"):
        raise RuntimeError("Python reviewer/release rules and governance policy disagree")
    canonical = json.dumps(policy, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    return f"{policy.get('schema_version', '')}:{digest}"
