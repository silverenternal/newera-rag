"""Reproducible propensity-logged action assignment for governed GPU pilots.

This module assigns actions only after the caller's authoritative authorization
callback passes. It never reads source payloads or authorizes data access,
optimizer updates, checkpoint publication, or evaluation.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import stat
from typing import Any, Callable, Mapping, Sequence


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _valid_sha(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _contains_forbidden_fields(value: Any) -> bool:
    """Reject content-bearing fields from privacy-minimized governance ledgers."""
    forbidden = {"text", "body", "source_text", "prompt", "token_ids", "payload", "raw_text"}
    if isinstance(value, Mapping):
        return any(
            (isinstance(key, str) and key.lower().replace("-", "_") in forbidden)
            or _contains_forbidden_fields(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden_fields(item) for item in value)
    return False


_EXECUTION_EVIDENCE_FIELDS = frozenset({
    "assignment_id", "assignment_event_sha256", "randomized_selection_event_id",
    "assigned_action", "action_index", "governance_snapshot_id", "initial_state_sha256",
    "eligible_record_set_sha256", "selected_record_bindings", "effective_tokens",
    "optimizer_updates", "training_run_id", "training_commit_status",
    "training_receipt_id", "training_receipt_sha256", "checkpoint_sha256", "checkpoint_step",
    "evaluation_event_id", "evaluation_split", "evaluation_checkpoint_sha256",
    "evaluation_suite_sha256", "evaluation_config_sha256", "evaluation_metrics_sha256",
    "metric_name", "metric_direction", "metric_value", "risk_metric_name", "risk_observed",
    "gpu_cost_metric_name", "gpu_cost_measurement_method", "gpu_cost_ms",
    "hip_version_metric_name",
    "device", "hip_version", "cpu_neural_fallback", "final_test_access",
    "source_payload_saved", "commit_authorization_binding_sha256", "commit_store_generation",
})


def eligible_record_set_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    """Return the content-addressed identity of an exact eligible record pool."""
    bindings = sorted((str(row["record_id"]), str(row["content_sha256"])) for row in records)
    return _digest(_canonical({"eligible_record_bindings": bindings}))


def _validate_pool(records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        raise PermissionError("randomized action assignment requires a live nonempty eligible pool")
    ids: set[str] = set()
    for row in records:
        record_id = row.get("record_id")
        if (not isinstance(record_id, str) or not record_id or record_id in ids
                or not _valid_sha(row.get("content_sha256"))
                or row.get("eligible") is not True or row.get("split") != "train"
                or row.get("revoked") is not False or row.get("training_use") is not True
                or isinstance(row.get("effective_tokens"), bool)
                or not isinstance(row.get("effective_tokens"), int)
                or row["effective_tokens"] <= 0):
            raise PermissionError("randomization pool contains a stale, invalid, or ineligible row")
        ids.add(record_id)


def _validate_probabilities(
    probabilities: Mapping[str, float], *, minimum_probability: float,
) -> list[tuple[str, float]]:
    if (not isinstance(probabilities, Mapping) or len(probabilities) < 2
            or isinstance(minimum_probability, bool)
            or not isinstance(minimum_probability, (int, float))
            or not math.isfinite(float(minimum_probability)) or not 0 <= minimum_probability <= 0.5):
        raise ValueError("randomization requires at least two actions and a valid positivity bound")
    pairs: list[tuple[str, float]] = []
    for action, probability in probabilities.items():
        if (not isinstance(action, str) or not action.strip()
                or isinstance(probability, bool) or not isinstance(probability, (int, float))
                or not math.isfinite(float(probability)) or float(probability) <= 0
                or not minimum_probability <= float(probability) <= 1.0):
            raise ValueError("every preregistered action needs a finite positive propensity")
        pairs.append((action, float(probability)))
    if abs(sum(probability for _action, probability in pairs) - 1.0) > 1e-12:
        raise ValueError("randomization action propensities must sum to one")
    return sorted(pairs)


def _validate_preregistration(
    preregistration: Mapping[str, Any], *, experiment_id: str,
    action_probabilities: Mapping[str, float], minimum_probability: float,
    token_budget: int,
) -> tuple[dict[str, Any], str]:
    required = {
        "schema_version", "experiment_id", "action_probabilities", "minimum_probability",
        "token_budget", "evaluation_split", "metric_name", "metric_direction", "paired_design",
        "risk_metric_name", "gpu_cost_metric_name", "hip_version_metric_name",
        "gpu_cost_measurement_method", "bootstrap_replicates", "bootstrap_seed",
        "execution_verifier_implementation_sha256",
    }
    legacy_schema = "newera-rag7-randomized-pilot-prereg-v1"
    current_schema = "newera-rag7-randomized-pilot-prereg-v2"
    if (not isinstance(preregistration, Mapping)
            or (preregistration.get("schema_version") == legacy_schema
                and set(preregistration) != required)
            or (preregistration.get("schema_version") == current_schema
                and set(preregistration) != required | {"action_implementation_sha256"})
            or preregistration.get("schema_version") not in {legacy_schema, current_schema}):
        raise ValueError("randomized pilot preregistration fields do not match the fixed contract")
    frozen = dict(preregistration)
    if _contains_forbidden_fields(frozen):
        raise ValueError("preregistration cannot contain source content or payload fields")
    action_table = frozen.get("action_probabilities")
    registered_minimum = frozen.get("minimum_probability")
    registered_budget = frozen.get("token_budget")
    verifier_sha = frozen.get("execution_verifier_implementation_sha256")
    replicates, seed = frozen.get("bootstrap_replicates"), frozen.get("bootstrap_seed")
    action_implementations = frozen.get("action_implementation_sha256")
    implementations_valid = (
        frozen.get("schema_version") == legacy_schema
        or (isinstance(action_implementations, Mapping)
            and set(action_implementations) == set(action_table or {})
            and all(_valid_sha(value) for value in action_implementations.values()))
    )
    if (not implementations_valid
            or frozen.get("experiment_id") != experiment_id
            or not isinstance(action_table, Mapping)
            or isinstance(registered_minimum, bool)
            or not isinstance(registered_minimum, (int, float))
            or not math.isfinite(float(registered_minimum))
            or not 0 < registered_minimum <= 0.5
            or isinstance(registered_budget, bool)
            or not isinstance(registered_budget, int)
            or registered_budget <= 0
            or _validate_probabilities(action_table, minimum_probability=registered_minimum)
            != _validate_probabilities(action_probabilities, minimum_probability=minimum_probability)
            or registered_minimum != minimum_probability
            or registered_budget != token_budget
            or not isinstance(frozen.get("evaluation_split"), str)
            or frozen["evaluation_split"] not in {"development", "validation"}
            or not isinstance(frozen.get("metric_name"), str) or not frozen["metric_name"].strip()
            or any(not isinstance(frozen.get(field), str) or not frozen[field].strip()
                   for field in ("risk_metric_name", "gpu_cost_metric_name", "hip_version_metric_name"))
            or frozen.get("gpu_cost_measurement_method") != "synchronized_rocm_cuda_event"
            or not isinstance(frozen.get("metric_direction"), str)
            or frozen["metric_direction"] not in {"higher_is_better", "lower_is_better"}
            or frozen.get("paired_design") != "source_family_initial_state_pool_budget_suite"
            or isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 100
            or isinstance(seed, bool) or not isinstance(seed, int)
            or not _valid_sha(verifier_sha)):
        raise ValueError("randomized pilot assignment differs from the frozen preregistration")
    frozen["action_probabilities"] = dict(action_table)
    if frozen.get("schema_version") == current_schema:
        frozen["action_implementation_sha256"] = dict(action_implementations)
    return frozen, _digest(_canonical(frozen))


def _assignment_id(event: Mapping[str, Any]) -> str:
    material = dict(event)
    material.pop("assignment_id", None)
    return _digest(_canonical(material))


def assign_randomized_action(
    *,
    experiment_id: str,
    unit_id: str,
    source_family: str,
    action_probabilities: Mapping[str, float],
    candidate_records: Sequence[Mapping[str, Any]],
    authorization_recheck: Callable[[], Mapping[str, Any]],
    governance_snapshot_id: str,
    pool_id: str,
    preregistration: Mapping[str, Any],
    initial_state_sha256: str,
    token_budget: int,
    assignment_ledger_path: Path,
    repository_data_root: Path,
    minimum_probability: float = 0.05,
    pair_id: str | None = None,
) -> dict[str, Any]:
    """Randomize one action after a live gate and durably log its exact propensity.

    The OS CSPRNG draw is recorded as an integer on a 53-bit uniform grid, so
    an independent verifier can recompute the assigned action. This assignment
    is evidence of randomization only; downstream loader and optimizer fences
    remain mandatory.
    """
    for name, value in (("experiment_id", experiment_id), ("unit_id", unit_id),
                        ("source_family", source_family),
                        ("governance_snapshot_id", governance_snapshot_id), ("pool_id", pool_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"randomized assignment requires a nonempty {name}")
    if pair_id is not None and (not isinstance(pair_id, str) or not pair_id.strip()):
        raise ValueError("matched randomized assignments require a nonempty pair ID")
    if not _valid_sha(initial_state_sha256):
        raise ValueError("randomized assignment requires the frozen initial-state digest")
    if (isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0):
        raise ValueError("randomized assignment token budget must be a positive integer")
    if (isinstance(minimum_probability, bool) or not isinstance(minimum_probability, (int, float))
            or not math.isfinite(float(minimum_probability)) or not 0 < minimum_probability <= 0.5):
        raise ValueError("randomized assignment must enforce a positive preregistered propensity bound")
    _validate_pool(candidate_records)
    probabilities = _validate_probabilities(
        action_probabilities, minimum_probability=minimum_probability,
    )
    frozen_preregistration, preregistration_sha256 = _validate_preregistration(
        preregistration, experiment_id=experiment_id, action_probabilities=dict(probabilities),
        minimum_probability=float(minimum_probability), token_budget=token_budget,
    )
    if frozen_preregistration["schema_version"] != "newera-rag7-randomized-pilot-prereg-v2":
        raise ValueError("new randomized assignments require action implementation hashes in preregistration v2")
    pool_sha = eligible_record_set_sha256(candidate_records)
    receipt = dict(authorization_recheck())
    if (receipt.get("status") != "pass"
            or receipt.get("governance_snapshot_id") != governance_snapshot_id
            or receipt.get("pool_id") != pool_id
            or receipt.get("eligible_record_set_sha256") != pool_sha
            or receipt.get("initial_state_sha256") != initial_state_sha256
            or not isinstance(receipt.get("checked_at_utc"), str)
            or isinstance(receipt.get("store_generation"), bool)
            or not isinstance(receipt.get("store_generation"), int)
            or receipt["store_generation"] < 0
            or not _valid_sha(receipt.get("authorization_binding_sha256"))):
        raise PermissionError("authorization gate did not pass for this exact randomized candidate pool")

    draw_integer = secrets.randbits(53)
    draw = draw_integer / float(1 << 53)
    cumulative = 0.0
    assigned_action = probabilities[-1][0]
    propensity = probabilities[-1][1]
    for action, probability in probabilities:
        cumulative += probability
        if draw < cumulative:
            assigned_action, propensity = action, probability
            break
    event: dict[str, Any] = {
        "schema_version": "newera-rag7-randomized-assignment-v1",
        "event_type": "randomized_action_assigned",
        "experiment_id": experiment_id,
        "unit_id": unit_id,
        "source_family": source_family,
        "governance_snapshot_id": governance_snapshot_id,
        "pool_id": pool_id,
        "preregistration": frozen_preregistration,
        "preregistration_sha256": preregistration_sha256,
        "execution_verifier_implementation_sha256": frozen_preregistration[
            "execution_verifier_implementation_sha256"
        ],
        "eligible_record_set_sha256": pool_sha,
        "eligible_record_count": len(candidate_records),
        "store_generation": receipt["store_generation"],
        "candidate_content_bindings": [
            {"record_id": row["record_id"], "content_sha256": row["content_sha256"],
             "effective_tokens": row["effective_tokens"]}
            for row in sorted(candidate_records, key=lambda item: str(item["record_id"]))
        ],
        "initial_state_sha256": initial_state_sha256,
        "pair_id": pair_id,
        "token_budget": token_budget,
        "action_probabilities": dict(probabilities),
        "action_registry": [action for action, _probability in probabilities],
        "action_index": [action for action, _probability in probabilities].index(assigned_action),
        "action_count": len(probabilities),
        "minimum_probability": float(minimum_probability),
        "assigned_action": assigned_action,
        "logged_propensity": propensity,
        "random_draw_integer_53bit": draw_integer,
        "randomness_source": "python_secrets_OS_CSPRNG",
        "authorization_binding_sha256": receipt["authorization_binding_sha256"],
        "authorization_checked_at_utc": receipt["checked_at_utc"],
        "authorization_gate_passed": True,
        "randomized_assignment": True,
        "optimizer_consumption_authorized": False,
        "outcome_recorded": False,
    }
    event["assignment_id"] = _assignment_id(event)
    event_sha256 = append_assignment_event(
        assignment_ledger_path, event, repository_data_root=repository_data_root,
    )
    return {**event, "event_sha256": event_sha256}


def assign_randomized_pair(
    *,
    experiment_id: str,
    unit_ids: Sequence[str],
    source_family: str,
    action_probabilities: Mapping[str, float],
    candidate_records: Sequence[Mapping[str, Any]],
    authorization_recheck: Callable[[], Mapping[str, Any]],
    governance_snapshot_id: str,
    pool_id: str,
    preregistration: Mapping[str, Any],
    initial_state_sha256: str,
    token_budget: int,
    assignment_ledger_path: Path,
    repository_data_root: Path,
    pair_id: str,
) -> list[dict[str, Any]]:
    """Assign one matched pair by complete randomization with exact 1:1 balance.

    The CSPRNG chooses which member receives the first registered action. Each
    member has marginal propensity 0.5, while the pair has exactly one unit per
    action. The shared random draw and member index are logged for replay.
    """
    if len(unit_ids) != 2 or len(set(unit_ids)) != 2 or any(not item.strip() for item in unit_ids):
        raise ValueError("complete pair randomization requires two distinct nonempty unit IDs")
    if not pair_id.strip():
        raise ValueError("complete pair randomization requires a pair ID")
    if not _valid_sha(initial_state_sha256):
        raise ValueError("paired randomized assignment requires the frozen initial-state digest")
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0:
        raise ValueError("paired randomized assignment token budget must be positive")
    _validate_pool(candidate_records)
    probabilities = _validate_probabilities(action_probabilities, minimum_probability=0.05)
    if len(probabilities) != 2 or any(abs(probability - 0.5) > 1e-12 for _, probability in probabilities):
        raise ValueError("complete pair randomization requires exactly two equiprobable actions")
    frozen_preregistration, preregistration_sha256 = _validate_preregistration(
        preregistration, experiment_id=experiment_id, action_probabilities=dict(probabilities),
        minimum_probability=0.05, token_budget=token_budget,
    )
    if frozen_preregistration["schema_version"] != "newera-rag7-randomized-pilot-prereg-v2":
        raise ValueError("paired assignment requires action-bound preregistration v2")
    pool_sha = eligible_record_set_sha256(candidate_records)
    receipt = dict(authorization_recheck())
    if (receipt.get("status") != "pass"
            or receipt.get("governance_snapshot_id") != governance_snapshot_id
            or receipt.get("pool_id") != pool_id
            or receipt.get("eligible_record_set_sha256") != pool_sha
            or receipt.get("initial_state_sha256") != initial_state_sha256
            or not isinstance(receipt.get("checked_at_utc"), str)
            or isinstance(receipt.get("store_generation"), bool)
            or not isinstance(receipt.get("store_generation"), int)
            or receipt["store_generation"] < 0
            or not _valid_sha(receipt.get("authorization_binding_sha256"))):
        raise PermissionError("authorization gate did not pass for the exact paired candidate pool")

    draw_integer = secrets.randbits(53)
    first_draw = draw_integer < (1 << 52)
    actions = [action for action, _probability in probabilities]
    result = []
    for member_index, unit_id in enumerate(unit_ids):
        action_index = member_index if first_draw else 1 - member_index
        assigned_action = actions[action_index]
        event: dict[str, Any] = {
            "schema_version": "newera-rag7-randomized-assignment-v1",
            "event_type": "randomized_action_assigned",
            "experiment_id": experiment_id,
            "unit_id": unit_id,
            "source_family": source_family,
            "governance_snapshot_id": governance_snapshot_id,
            "pool_id": pool_id,
            "preregistration": frozen_preregistration,
            "preregistration_sha256": preregistration_sha256,
            "execution_verifier_implementation_sha256": frozen_preregistration[
                "execution_verifier_implementation_sha256"
            ],
            "eligible_record_set_sha256": pool_sha,
            "eligible_record_count": len(candidate_records),
            "candidate_content_bindings": [
                {"record_id": row["record_id"], "content_sha256": row["content_sha256"],
                 "effective_tokens": row["effective_tokens"]}
                for row in sorted(candidate_records, key=lambda item: str(item["record_id"]))
            ],
            "initial_state_sha256": initial_state_sha256,
            "pair_id": pair_id,
            "pair_member_index": member_index,
            "randomization_design": "paired_complete_randomization_v1",
            "pair_draw_integer_53bit": draw_integer,
            "random_draw_integer_53bit": draw_integer,
            "randomness_source": "python_secrets_OS_CSPRNG",
            "token_budget": token_budget,
            "store_generation": receipt["store_generation"],
            "action_probabilities": dict(probabilities),
            "action_registry": actions,
            "action_index": action_index,
            "action_count": len(actions),
            "minimum_probability": 0.05,
            "assigned_action": assigned_action,
            "logged_propensity": 0.5,
            "pair_assignment_probability": 0.5,
            "authorization_binding_sha256": receipt["authorization_binding_sha256"],
            "authorization_checked_at_utc": receipt["checked_at_utc"],
            "authorization_gate_passed": True,
            "randomized_assignment": True,
            "optimizer_consumption_authorized": False,
            "outcome_recorded": False,
        }
        event["assignment_id"] = _assignment_id(event)
        event_sha256 = append_assignment_event(
            assignment_ledger_path, event, repository_data_root=repository_data_root,
        )
        result.append({**event, "event_sha256": event_sha256})
    return result


def append_assignment_event(
    path: Path, event: Mapping[str, Any], *, repository_data_root: Path,
) -> str:
    """Append a privacy-minimized randomized assignment to a private hash chain."""
    root = repository_data_root.resolve()
    destination = path.resolve()
    if not destination.is_relative_to(root) or destination == root:
        raise PermissionError("randomization ledger must remain below the ignored data root")
    if (event.get("schema_version") != "newera-rag7-randomized-assignment-v1"
            or event.get("event_type") != "randomized_action_assigned"
            or event.get("assignment_id") != _assignment_id(event)
            or _contains_forbidden_fields(event)):
        raise ValueError("randomized assignment event is malformed or its ID does not match")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(
        destination, os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600,
    )
    try:
        os.fchmod(descriptor, 0o600)
        metadata = os.fstat(descriptor)
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_mode & 0o077
                or metadata.st_nlink != 1):
            raise PermissionError("randomization ledger must be a private, single-link regular file")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            existing = stream.read()
        previous = "0" * 64
        seen_ids: set[str] = set()
        seen_units: set[tuple[str, str]] = set()
        sequence = 0
        for line in existing.splitlines():
            envelope = json.loads(line)
            prior = envelope.get("event")
            if not isinstance(prior, dict):
                raise ValueError("randomization ledger contains a malformed event")
            expected = _digest(_canonical({
                "sequence": sequence, "previous_sha256": previous, "event": prior,
            }))
            key = (str(prior.get("experiment_id")), str(prior.get("unit_id")))
            if (envelope.get("sequence") != sequence or envelope.get("previous_sha256") != previous
                    or envelope.get("event_sha256") != expected
                    or prior.get("assignment_id") in seen_ids or key in seen_units):
                raise ValueError("randomization ledger is tampered or contains duplicate units")
            previous = expected
            seen_ids.add(str(prior["assignment_id"]))
            seen_units.add(key)
            sequence += 1
        unit_key = (str(event["experiment_id"]), str(event["unit_id"]))
        if event["assignment_id"] in seen_ids or unit_key in seen_units:
            raise ValueError("randomized assignment IDs and experiment units are append-once")
        envelope = {"sequence": sequence, "previous_sha256": previous, "event": dict(event)}
        event_hash = _digest(_canonical(envelope))
        envelope["event_sha256"] = event_hash
        payload = memoryview(_canonical(envelope) + b"\n")
        while payload:
            written = os.write(descriptor, payload)
            if written <= 0:
                raise OSError("randomization ledger append made no progress")
            payload = payload[written:]
        os.fsync(descriptor)
        return event_hash
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(descriptor)


def _find_verified_assignment(
    ledger_path: Path, assignment_id: str,
) -> tuple[dict[str, Any], str]:
    verify_assignment_ledger(ledger_path)
    for line in ledger_path.read_bytes().splitlines():
        envelope = json.loads(line)
        event = envelope["event"]
        if event.get("assignment_id") == assignment_id:
            return event, str(envelope["event_sha256"])
    raise PermissionError("randomized outcome references no verified assignment")


def _validate_execution_evidence(
    assignment: Mapping[str, Any], evidence: Mapping[str, Any], *, assignment_event_sha256: str,
) -> dict[str, Any]:
    if not isinstance(evidence, Mapping):
        raise TypeError("execution evidence must be a content-free mapping")
    if _contains_forbidden_fields(evidence):
        raise ValueError("randomized outcome evidence cannot include source text, prompts, or token payloads")
    required = _EXECUTION_EVIDENCE_FIELDS
    missing = required - evidence.keys()
    if missing:
        raise ValueError(f"randomized execution evidence is missing fields: {sorted(missing)}")
    unexpected = evidence.keys() - required
    if unexpected:
        raise ValueError(f"randomized execution evidence has unregistered fields: {sorted(unexpected)}")
    if (evidence["assignment_id"] != assignment["assignment_id"]
            or evidence["assignment_event_sha256"] != assignment_event_sha256
            or evidence["assigned_action"] != assignment["assigned_action"]
            or evidence["action_index"] != assignment["action_index"]
            or evidence["governance_snapshot_id"] != assignment["governance_snapshot_id"]
            or evidence["initial_state_sha256"] != assignment["initial_state_sha256"]
            or evidence["eligible_record_set_sha256"] != assignment["eligible_record_set_sha256"]):
        raise PermissionError("training outcome does not match the randomized action, pool, or initial state")
    if (not _valid_sha(evidence["assignment_event_sha256"])
            or not isinstance(evidence["randomized_selection_event_id"], str)
            or not evidence["randomized_selection_event_id"].startswith("urn:newera:rag7:event:")):
        raise ValueError("training outcome must bind the verified assignment and RAG7 selection event")
    preregistration = assignment.get("preregistration")
    if (not isinstance(preregistration, Mapping)
            or evidence["evaluation_split"] != preregistration.get("evaluation_split")
            or evidence["metric_name"] != preregistration.get("metric_name")
            or evidence["metric_direction"] != preregistration.get("metric_direction")
            or evidence["risk_metric_name"] != preregistration.get("risk_metric_name")
            or evidence["gpu_cost_metric_name"] != preregistration.get("gpu_cost_metric_name")
            or evidence["hip_version_metric_name"] != preregistration.get("hip_version_metric_name")
            or evidence["gpu_cost_measurement_method"]
            != preregistration.get("gpu_cost_measurement_method")):
        raise PermissionError("training outcome differs from its frozen metric/split preregistration")
    if (isinstance(evidence["action_index"], bool) or not isinstance(evidence["action_index"], int)
            or not 0 <= evidence["action_index"] < assignment["action_count"]):
        raise ValueError("outcome action index must be an integer inside the preregistered action set")
    candidates = {
        item["record_id"]: item for item in assignment["candidate_content_bindings"]
    }
    selected = evidence["selected_record_bindings"]
    if not isinstance(selected, list) or not selected:
        raise ValueError("training outcome requires a nonempty exact selected-record binding list")
    selected_ids: set[str] = set()
    for row in selected:
        if not isinstance(row, Mapping):
            raise ValueError("selected-record bindings must be objects")
        record_id = row.get("record_id")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("selected-record binding requires a stable record ID")
        candidate = candidates.get(record_id)
        if (candidate is None or record_id in selected_ids
                or row.get("content_sha256") != candidate["content_sha256"]
                or not _valid_sha(row.get("content_sha256"))
                or isinstance(row.get("effective_tokens"), bool)
                or not isinstance(row.get("effective_tokens"), int)
                or row.get("effective_tokens") != candidate["effective_tokens"]):
            raise PermissionError("outcome selected rows must be unique members of the assigned exact pool")
        selected_ids.add(str(record_id))
    realized_tokens = sum(int(row["effective_tokens"]) for row in selected)
    if (isinstance(evidence["effective_tokens"], bool)
            or not isinstance(evidence["effective_tokens"], int)
            or evidence["effective_tokens"] != realized_tokens
            or realized_tokens > assignment["token_budget"]):
        raise ValueError("realized optimizer tokens must equal selected rows and fit the assigned budget")
    integer_fields = ("optimizer_updates", "checkpoint_step")
    if any(isinstance(evidence[field], bool) or not isinstance(evidence[field], int)
           or evidence[field] <= 0 for field in integer_fields):
        raise ValueError("a qualifying outcome requires positive optimizer updates and checkpoint step")
    if (isinstance(evidence["commit_store_generation"], bool)
            or not isinstance(evidence["commit_store_generation"], int)
            or evidence["commit_store_generation"] < assignment["store_generation"]):
        raise PermissionError("commit authorization generation precedes the randomized pool generation")
    sha_fields = (
        "training_receipt_sha256", "checkpoint_sha256", "evaluation_checkpoint_sha256",
        "evaluation_suite_sha256", "evaluation_config_sha256", "evaluation_metrics_sha256",
        "commit_authorization_binding_sha256",
    )
    if any(not _valid_sha(evidence[field]) for field in sha_fields):
        raise ValueError("training/evaluation evidence requires valid SHA-256 bindings")
    if evidence["evaluation_checkpoint_sha256"] != evidence["checkpoint_sha256"]:
        raise PermissionError("evaluation outcome is not bound to the committed training checkpoint")
    for field in ("training_run_id", "training_commit_status", "training_receipt_id",
                  "evaluation_event_id", "metric_name", "hip_version"):
        if not isinstance(evidence[field], str) or not evidence[field].strip():
            raise ValueError(f"execution evidence requires a nonempty {field}")
    if (evidence["training_commit_status"] != "checkpoint_saved"
            or not isinstance(evidence["evaluation_split"], str)
            or evidence["evaluation_split"] not in {"development", "validation"}
            or evidence["device"] != "cuda:0" or evidence["cpu_neural_fallback"] is not False
            or evidence["final_test_access"] is not False or evidence["source_payload_saved"] is not False):
        raise PermissionError(
            "only committed ROCm cuda:0 non-final GPU contract outcomes are admissible"
        )
    if evidence["metric_direction"] not in {"higher_is_better", "lower_is_better"}:
        raise ValueError("outcome metric direction must be preregistered")
    value, gpu_cost = evidence["metric_value"], evidence["gpu_cost_ms"]
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or isinstance(gpu_cost, bool) or not isinstance(gpu_cost, (int, float))
            or not math.isfinite(gpu_cost) or gpu_cost <= 0
            or not isinstance(evidence["risk_observed"], bool)):
        raise ValueError("outcome, risk, and measured GPU cost must be finite and typed")
    return {
        "assignment_event_sha256": evidence["assignment_event_sha256"],
        "randomized_selection_event_id": evidence["randomized_selection_event_id"],
        "governance_snapshot_id": evidence["governance_snapshot_id"],
        "selected_record_bindings": [
            {"record_id": row["record_id"], "content_sha256": row["content_sha256"],
             "effective_tokens": row["effective_tokens"]}
            for row in sorted(selected, key=lambda item: str(item["record_id"]))
        ],
        "effective_tokens": realized_tokens,
        "optimizer_updates": evidence["optimizer_updates"],
        "training_run_id": evidence["training_run_id"],
        "training_receipt_id": evidence["training_receipt_id"],
        "training_commit_status": evidence["training_commit_status"],
        "training_receipt_sha256": evidence["training_receipt_sha256"],
        "checkpoint_sha256": evidence["checkpoint_sha256"],
        "checkpoint_step": evidence["checkpoint_step"],
        "evaluation_event_id": evidence["evaluation_event_id"],
        "evaluation_split": evidence["evaluation_split"],
        "evaluation_checkpoint_sha256": evidence["evaluation_checkpoint_sha256"],
        "evaluation_suite_sha256": evidence["evaluation_suite_sha256"],
        "evaluation_config_sha256": evidence["evaluation_config_sha256"],
        "evaluation_metrics_sha256": evidence["evaluation_metrics_sha256"],
        "metric_name": evidence["metric_name"],
        "metric_direction": evidence["metric_direction"],
        "metric_value": float(value),
        "risk_observed": evidence["risk_observed"],
        "gpu_cost_ms": float(gpu_cost),
        "device": evidence["device"],
        "hip_version": evidence["hip_version"],
        "cpu_neural_fallback": evidence["cpu_neural_fallback"],
        "final_test_access": evidence["final_test_access"],
        "source_payload_saved": evidence["source_payload_saved"],
        "commit_authorization_binding_sha256": evidence["commit_authorization_binding_sha256"],
        "commit_store_generation": evidence["commit_store_generation"],
    }


def record_randomized_outcome(
    *,
    assignment_ledger_path: Path,
    outcome_ledger_path: Path,
    assignment_id: str,
    execution_evidence: Mapping[str, Any],
    execution_verifier: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    repository_data_root: Path,
) -> dict[str, Any]:
    """Bind a committed GPU training/evaluation result to one random assignment.

    The independent ``execution_verifier`` must resolve the RAG5 receipt,
    checkpoint and RAG7 evaluation event from their authoritative ledgers. The
    outcome logger refuses evidence that has not passed that callback.
    """
    if not isinstance(assignment_id, str) or not assignment_id:
        raise ValueError("outcome linkage requires an assignment ID")
    assignment, assignment_event_sha256 = _find_verified_assignment(
        assignment_ledger_path, assignment_id,
    )
    verified = _validate_execution_evidence(
        assignment, execution_evidence, assignment_event_sha256=assignment_event_sha256,
    )
    evidence_sha256 = _digest(_canonical(execution_evidence))
    verification = dict(execution_verifier(execution_evidence))
    if (verification.get("status") != "pass"
            or verification.get("assignment_id") != assignment_id
            or verification.get("execution_evidence_sha256") != evidence_sha256
            or verification.get("training_receipt_sha256") != verified["training_receipt_sha256"]
            or verification.get("checkpoint_sha256") != verified["checkpoint_sha256"]
            or verification.get("evaluation_event_id") != verified["evaluation_event_id"]
            or not _valid_sha(verification.get("verification_binding_sha256"))
            or verification.get("verifier_implementation_sha256")
            != assignment.get("execution_verifier_implementation_sha256")):
        raise PermissionError("independent RAG5/RAG7 execution verification did not bind the outcome")
    event: dict[str, Any] = {
        "schema_version": "newera-rag7-randomized-outcome-v1",
        "event_type": "randomized_training_outcome_recorded",
        "experiment_id": assignment["experiment_id"],
        "unit_id": assignment["unit_id"],
        "source_family": assignment["source_family"],
        "assignment_id": assignment_id,
        "assignment_event_sha256": assignment_event_sha256,
        "assigned_action": assignment["assigned_action"],
        "action_index": assignment["action_index"],
        "action_count": assignment["action_count"],
        "logged_propensity": assignment["logged_propensity"],
        "governance_snapshot_id": assignment["governance_snapshot_id"],
        "store_generation_at_assignment": assignment["store_generation"],
        "pool_id": assignment["pool_id"],
        "preregistration_sha256": assignment["preregistration_sha256"],
        "eligible_record_set_sha256": assignment["eligible_record_set_sha256"],
        "initial_state_sha256": assignment["initial_state_sha256"],
        "pair_id": assignment.get("pair_id"),
        **verified,
        "execution_evidence": dict(execution_evidence),
        "execution_evidence_sha256": evidence_sha256,
        "execution_verification_binding_sha256": verification["verification_binding_sha256"],
        "execution_verifier_implementation_sha256": verification["verifier_implementation_sha256"],
        "randomized": True,
        "authorization_gate_passed": True,
        "final_test_access": False,
        "source_payload_saved": False,
    }
    event["critic_observation"] = {
        "unit_id": event["unit_id"],
        "source_family": event["source_family"],
        "action": event["action_index"],
        "outcome": event["metric_value"],
        "propensity": event["logged_propensity"],
        "tokens": event["effective_tokens"],
        "initial_state_sha256": event["initial_state_sha256"],
        "randomized": True,
        "authorization_gate_passed": True,
        "evaluation_suite_sha256": event["evaluation_suite_sha256"],
    }
    if event["pair_id"] is not None:
        event["critic_observation"].update({
            "pair_id": event["pair_id"],
            "arm": event["assigned_action"],
            "assignment_probability": event["logged_propensity"],
        })
    event["outcome_id"] = _digest(_canonical(event))
    event_sha256 = append_randomized_outcome_event(
        outcome_ledger_path, event, repository_data_root=repository_data_root,
    )
    return {**event, "event_sha256": event_sha256}


def append_randomized_outcome_event(
    path: Path, event: Mapping[str, Any], *, repository_data_root: Path,
) -> str:
    """Append one immutable outcome event, rejecting duplicate assignments."""
    root = repository_data_root.resolve()
    destination = path.resolve()
    if not destination.is_relative_to(root) or destination == root:
        raise PermissionError("randomized outcomes must remain below the ignored data root")
    if (event.get("schema_version") != "newera-rag7-randomized-outcome-v1"
            or event.get("event_type") != "randomized_training_outcome_recorded"
            or event.get("outcome_id") != _digest(_canonical({
                key: value for key, value in event.items() if key != "outcome_id"
            }))
            or _contains_forbidden_fields(event)):
        raise ValueError("randomized outcome event is malformed or its ID does not match")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(
        destination, os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600,
    )
    try:
        os.fchmod(descriptor, 0o600)
        metadata = os.fstat(descriptor)
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_mode & 0o077
                or metadata.st_nlink != 1):
            raise PermissionError("randomized outcomes ledger must be private and single-link")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            existing = stream.read()
        previous = "0" * 64
        seen_ids: set[str] = set()
        seen_assignments: set[str] = set()
        sequence = 0
        for line in existing.splitlines():
            envelope = json.loads(line)
            prior = envelope.get("event")
            if not isinstance(prior, dict):
                raise ValueError("randomized outcomes ledger contains a malformed event")
            current = _digest(_canonical({
                "sequence": sequence, "previous_sha256": previous, "event": prior,
            }))
            if (envelope.get("sequence") != sequence or envelope.get("previous_sha256") != previous
                    or envelope.get("event_sha256") != current
                    or prior.get("outcome_id") in seen_ids
                    or prior.get("assignment_id") in seen_assignments):
                raise ValueError("randomized outcome ledger is tampered or has duplicate assignments")
            previous = current
            seen_ids.add(str(prior["outcome_id"]))
            seen_assignments.add(str(prior["assignment_id"]))
            sequence += 1
        if event["outcome_id"] in seen_ids or event["assignment_id"] in seen_assignments:
            raise ValueError("each randomized assignment can record one outcome exactly once")
        envelope = {"sequence": sequence, "previous_sha256": previous, "event": dict(event)}
        event_hash = _digest(_canonical(envelope))
        envelope["event_sha256"] = event_hash
        payload = memoryview(_canonical(envelope) + b"\n")
        while payload:
            written = os.write(descriptor, payload)
            if written <= 0:
                raise OSError("randomized outcome append made no progress")
            payload = payload[written:]
        os.fsync(descriptor)
        return event_hash
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(descriptor)


def verify_randomized_outcome_ledger(
    assignment_ledger_path: Path, outcome_ledger_path: Path, *,
    execution_verifier: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> dict[str, Any]:
    """Replay evidence and rerun authoritative RAG5/RAG7 verification for every outcome."""
    verify_assignment_ledger(assignment_ledger_path)
    assignment_by_id: dict[str, tuple[dict[str, Any], str]] = {}
    for line in assignment_ledger_path.read_bytes().splitlines():
        envelope = json.loads(line)
        event = envelope["event"]
        assignment_by_id[event["assignment_id"]] = (event, envelope["event_sha256"])
    previous = "0" * 64
    seen_ids: set[str] = set()
    seen_assignments: set[str] = set()
    observations: list[dict[str, Any]] = []
    paired_effect_rows: list[dict[str, Any]] = []
    pair_members: dict[tuple[str, str], list[dict[str, Any]]] = {}
    count = 0
    for line in outcome_ledger_path.read_bytes().splitlines():
        envelope = json.loads(line)
        event = envelope.get("event")
        if not isinstance(event, dict):
            raise ValueError("randomized outcome hash chain is missing an event")
        expected_event_sha = _digest(_canonical({
            "sequence": count, "previous_sha256": previous, "event": event,
        }))
        assignment_pair = assignment_by_id.get(event.get("assignment_id"))
        if assignment_pair is None:
            raise PermissionError("outcome event references no verified randomized assignment")
        assignment, assignment_sha = assignment_pair
        if (event.get("schema_version") != "newera-rag7-randomized-outcome-v1"
                or event.get("event_type") != "randomized_training_outcome_recorded"
                or envelope.get("sequence") != count
                or envelope.get("previous_sha256") != previous
                or envelope.get("event_sha256") != expected_event_sha
                or event.get("outcome_id") != _digest(_canonical({
                    key: value for key, value in event.items() if key != "outcome_id"
                }))
                or event.get("assignment_event_sha256") != assignment_sha
                or event.get("experiment_id") != assignment.get("experiment_id")
                or event.get("unit_id") != assignment.get("unit_id")
                or event.get("source_family") != assignment.get("source_family")
                or event.get("assigned_action") != assignment.get("assigned_action")
                or event.get("action_index") != assignment.get("action_index")
                or event.get("action_count") != assignment.get("action_count")
                or event.get("logged_propensity") != assignment.get("logged_propensity")
                or event.get("governance_snapshot_id") != assignment.get("governance_snapshot_id")
                or event.get("store_generation_at_assignment") != assignment.get("store_generation")
                or event.get("pool_id") != assignment.get("pool_id")
                or event.get("preregistration_sha256") != assignment.get("preregistration_sha256")
                or event.get("execution_verifier_implementation_sha256")
                != assignment.get("execution_verifier_implementation_sha256")
                or event.get("eligible_record_set_sha256") != assignment.get("eligible_record_set_sha256")
                or event.get("initial_state_sha256") != assignment.get("initial_state_sha256")
                or event.get("pair_id") != assignment.get("pair_id")
                or event.get("randomized") is not True
                or event.get("authorization_gate_passed") is not True
                or event.get("final_test_access") is not False
                or event.get("source_payload_saved") is not False
                or event.get("evaluation_split") not in {"development", "validation"}
                or event.get("device") != "cuda:0"
                or _contains_forbidden_fields(event)):
            raise ValueError("randomized outcome failed its assignment or non-final GPU contract")
        # Reapply the full evidence contract during independent ledger replay;
        # append-time validation alone is not sufficient for an auditable log.
        execution_evidence = event.get("execution_evidence")
        if not isinstance(execution_evidence, dict):
            raise ValueError("randomized outcome does not preserve its content-free execution evidence")
        verified = _validate_execution_evidence(
            assignment, execution_evidence, assignment_event_sha256=assignment_sha,
        )
        if (event.get("execution_evidence_sha256") != _digest(_canonical(execution_evidence))
                or any(event.get(key) != value for key, value in verified.items())):
            raise ValueError("stored randomized outcome differs from its bound execution evidence")
        verification = dict(execution_verifier(execution_evidence))
        if (verification.get("status") != "pass"
                or verification.get("assignment_id") != event["assignment_id"]
                or verification.get("execution_evidence_sha256") != event["execution_evidence_sha256"]
                or verification.get("training_receipt_sha256") != event["training_receipt_sha256"]
                or verification.get("checkpoint_sha256") != event["checkpoint_sha256"]
                or verification.get("evaluation_event_id") != event["evaluation_event_id"]
                or verification.get("verification_binding_sha256")
                != event["execution_verification_binding_sha256"]
                or verification.get("verifier_implementation_sha256")
                != assignment["execution_verifier_implementation_sha256"]
                or event.get("execution_verifier_implementation_sha256")
                != verification.get("verifier_implementation_sha256")):
            raise PermissionError("independent RAG5/RAG7 verification failed during outcome replay")
        if (event["assignment_id"] in seen_assignments or event["outcome_id"] in seen_ids
                or not _valid_sha(event.get("execution_evidence_sha256"))
                or not _valid_sha(event.get("execution_verification_binding_sha256"))
                or not _valid_sha(event.get("execution_verifier_implementation_sha256"))):
            raise ValueError("outcome evidence hashes or append-once identities are invalid")
        selected = event.get("selected_record_bindings")
        pool = {item["record_id"]: item for item in assignment["candidate_content_bindings"]}
        if not isinstance(selected, list) or not selected:
            raise ValueError("randomized outcome has no selected record bindings")
        selected_ids: set[str] = set()
        for row in selected:
            if not isinstance(row, dict):
                raise ValueError("outcome selected-record binding must be an object")
            record_id = row.get("record_id")
            candidate = pool.get(record_id)
            if (candidate is None or record_id in selected_ids
                    or row.get("content_sha256") != candidate["content_sha256"]
                    or row.get("effective_tokens") != candidate["effective_tokens"]):
                raise PermissionError("outcome uses an out-of-pool or changed source record")
            selected_ids.add(str(record_id))
        tokens = sum(int(row["effective_tokens"]) for row in selected)
        if (tokens != event.get("effective_tokens") or tokens > assignment["token_budget"]
                or event.get("evaluation_checkpoint_sha256") != event.get("checkpoint_sha256")
                or not _valid_sha(event.get("training_receipt_sha256"))
                or not _valid_sha(event.get("checkpoint_sha256"))
                or not _valid_sha(event.get("evaluation_suite_sha256"))
                or not _valid_sha(event.get("evaluation_config_sha256"))
                or not _valid_sha(event.get("evaluation_metrics_sha256"))
                or not _valid_sha(event.get("commit_authorization_binding_sha256"))):
            raise ValueError("outcome token accounting or artifact lineage is inconsistent")
        observation = event.get("critic_observation")
        expected_observation = {
            "unit_id": event["unit_id"],
            "source_family": event["source_family"],
            "action": event["action_index"],
            "outcome": event["metric_value"],
            "propensity": event["logged_propensity"],
            "tokens": tokens,
            "initial_state_sha256": event["initial_state_sha256"],
            "randomized": True,
            "authorization_gate_passed": True,
            "evaluation_suite_sha256": event["evaluation_suite_sha256"],
        }
        if event.get("pair_id") is not None:
            expected_observation.update({
                "pair_id": event["pair_id"],
                "arm": event["assigned_action"],
                "assignment_probability": event["logged_propensity"],
            })
        if observation != expected_observation:
            raise ValueError("critic observation differs from the committed randomized outcome")
        observations.append({
            "unit_id": event["unit_id"], "source_family": event["source_family"],
            "action": event["action_index"], "outcome": event["metric_value"],
            "propensity": event["logged_propensity"], "tokens": tokens,
            "initial_state_sha256": event["initial_state_sha256"],
            "randomized": True, "authorization_gate_passed": True,
        })
        if event.get("pair_id") is not None:
            paired_row = {
                "experiment_id": event["experiment_id"],
                "unit_id": event["unit_id"],
                "pair_id": event["pair_id"],
                "arm": event["assigned_action"],
                "source_family": event["source_family"],
                "tokens": tokens,
                "token_budget": assignment["token_budget"],
                "initial_state_sha256": event["initial_state_sha256"],
                "evaluation_suite_sha256": event["evaluation_suite_sha256"],
                "governance_snapshot_id": event["governance_snapshot_id"],
                "pool_id": event["pool_id"],
                "preregistration_sha256": event["preregistration_sha256"],
                "assignment_id": event["assignment_id"],
                "assignment_event_sha256": event["assignment_event_sha256"],
                "metric_name": event["metric_name"],
                "metric_direction": event["metric_direction"],
                "outcome": event["metric_value"],
                "randomized": True,
                "authorization_gate_passed": True,
                "assignment_probability": event["logged_propensity"],
            }
            paired_effect_rows.append(paired_row)
            pair_members.setdefault((event["experiment_id"], event["pair_id"]), []).append(paired_row)
        seen_ids.add(event["outcome_id"])
        seen_assignments.add(event["assignment_id"])
        previous = expected_event_sha
        count += 1
    if count == 0:
        raise ValueError("randomized outcome ledger is empty")
    complete_pairs = 0
    incomplete_pairs = 0
    for members in pair_members.values():
        if len(members) == 1:
            incomplete_pairs += 1
            continue
        if (len(members) != 2 or members[0]["arm"] == members[1]["arm"]
                or any(members[0][field] != members[1][field] for field in (
                    "source_family", "tokens", "initial_state_sha256", "evaluation_suite_sha256",
                    "governance_snapshot_id", "pool_id", "preregistration_sha256", "token_budget",
                    "metric_name", "metric_direction",
                ))
                or any(not math.isclose(
                    float(member["assignment_probability"]), 0.5, rel_tol=0.0, abs_tol=1e-12,
                ) for member in members)):
            raise ValueError("matched pair outcomes must contain two different arms with identical controls")
        complete_pairs += 1
    action_counts: dict[str, int] = {}
    for assignment, _sha in assignment_by_id.values():
        action_counts.setdefault(assignment["experiment_id"], assignment["action_count"])
        if action_counts[assignment["experiment_id"]] != assignment["action_count"]:
            raise ValueError("one experiment cannot change its preregistered action count")
    return {
        "status": "pass",
        "outcomes": count,
        "assignments_without_outcomes": len(assignment_by_id) - count,
        "source_families": len({row["source_family"] for row in observations}),
        "critic_observations": observations,
        "paired_effect_rows": paired_effect_rows,
        "complete_matched_pairs": complete_pairs,
        "incomplete_matched_pairs": incomplete_pairs,
        "action_count_by_experiment": dict(sorted(action_counts.items())),
        "tail_sha256": previous,
        "final_test_opened_or_hashed": False,
    }


def verify_assignment_ledger(path: Path) -> dict[str, Any]:
    """Independently replay the random draw, propensity, uniqueness and hash links."""
    previous = "0" * 64
    seen_ids: set[str] = set()
    seen_units: set[tuple[str, str]] = set()
    action_counts: dict[str, int] = {}
    experiment_actions: dict[str, tuple[str, str, tuple[str, ...]]] = {}
    paired_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    count = 0
    for line in path.read_bytes().splitlines():
        envelope = json.loads(line)
        event = envelope.get("event")
        if not isinstance(event, dict):
            raise ValueError("randomized assignment chain is missing an event")
        expected_event_sha = _digest(_canonical({
            "sequence": count, "previous_sha256": previous, "event": event,
        }))
        preregistration = event.get("preregistration")
        if not isinstance(preregistration, Mapping):
            raise ValueError("randomized assignment is missing its frozen preregistration")
        frozen_preregistration, preregistration_sha = _validate_preregistration(
            preregistration,
            experiment_id=str(event.get("experiment_id", "")),
            action_probabilities=event.get("action_probabilities", {}),
            minimum_probability=event.get("minimum_probability"),
            token_budget=event.get("token_budget"),
        )
        minimum_probability = event.get("minimum_probability")
        probabilities = _validate_probabilities(
            event.get("action_probabilities", {}), minimum_probability=minimum_probability,
        )
        required_strings = (
            "experiment_id", "unit_id", "source_family", "governance_snapshot_id", "pool_id",
        )
        if any(not isinstance(event.get(field), str) or not event[field].strip()
               for field in required_strings):
            raise ValueError("randomized assignment identity fields must be nonempty strings")
        if event.get("pair_id") is not None and (
                not isinstance(event["pair_id"], str) or not event["pair_id"].strip()):
            raise ValueError("randomized assignment pair ID is malformed")
        draw_integer = event.get("random_draw_integer_53bit")
        action_index = event.get("action_index")
        logged_propensity = event.get("logged_propensity")
        randomization_design = event.get("randomization_design", "independent_action_csprng_v1")
        if (event.get("schema_version") != "newera-rag7-randomized-assignment-v1"
                or event.get("event_type") != "randomized_action_assigned"
                or event.get("randomized_assignment") is not True
                or event.get("authorization_gate_passed") is not True
                or event.get("optimizer_consumption_authorized") is not False
                or event.get("outcome_recorded") is not False
                or event.get("preregistration_sha256") != preregistration_sha
                or event.get("execution_verifier_implementation_sha256")
                != frozen_preregistration["execution_verifier_implementation_sha256"]
                or _contains_forbidden_fields(event)
                or isinstance(event.get("store_generation"), bool)
                or not isinstance(event.get("store_generation"), int)
                or event["store_generation"] < 0
                or isinstance(event.get("token_budget"), bool)
                or not isinstance(event.get("token_budget"), int)
                or event["token_budget"] <= 0
                or isinstance(minimum_probability, bool)
                or not isinstance(minimum_probability, (int, float))
                or not 0 < minimum_probability <= 0.5
                or isinstance(draw_integer, bool) or not isinstance(draw_integer, int)
                or not 0 <= draw_integer < (1 << 53)
                or isinstance(action_index, bool) or not isinstance(action_index, int)
                or not 0 <= action_index < len(probabilities)
                or isinstance(logged_propensity, bool)
                or not isinstance(logged_propensity, (int, float))
                or not math.isfinite(float(logged_propensity))
                or event.get("randomness_source") != "python_secrets_OS_CSPRNG"
                or randomization_design not in {
                    "independent_action_csprng_v1", "paired_complete_randomization_v1",
                }
                or not _valid_sha(event.get("initial_state_sha256"))
                or not _valid_sha(event.get("preregistration_sha256"))
                or not _valid_sha(event.get("execution_verifier_implementation_sha256"))
                or event.get("assignment_id") != _assignment_id(event)
                or envelope.get("sequence") != count
                or envelope.get("previous_sha256") != previous
                or envelope.get("event_sha256") != expected_event_sha):
            raise ValueError("randomized assignment event or hash-chain contract failed")
        records = event.get("candidate_content_bindings")
        if (not isinstance(records, list) or not records
                or event.get("eligible_record_count") != len(records)
                or any(not isinstance(row, dict) or not isinstance(row.get("record_id"), str)
                       or not _valid_sha(row.get("content_sha256"))
                       or isinstance(row.get("effective_tokens"), bool)
                       or not isinstance(row.get("effective_tokens"), int)
                       or row["effective_tokens"] <= 0 for row in records)
                or len({row["record_id"] for row in records}) != len(records)):
            raise ValueError("randomized assignment candidate binding is malformed")
        pool_sha = eligible_record_set_sha256([
            {"record_id": row["record_id"], "content_sha256": row["content_sha256"]}
            for row in records
        ])
        if pool_sha != event.get("eligible_record_set_sha256"):
            raise ValueError("randomized assignment pool hash does not match the logged records")
        if randomization_design == "paired_complete_randomization_v1":
            member_index = event.get("pair_member_index")
            pair_draw = event.get("pair_draw_integer_53bit")
            if (isinstance(member_index, bool) or member_index not in {0, 1}
                    or pair_draw != draw_integer
                    or len(probabilities) != 2
                    or any(abs(probability - 0.5) > 1e-12 for _, probability in probabilities)
                    or abs(float(logged_propensity) - 0.5) > 1e-15
                    or abs(float(event.get("pair_assignment_probability", -1.0)) - 0.5) > 1e-15):
                raise ValueError("complete-pair assignment metadata or marginal propensity is invalid")
            first_draw = draw_integer < (1 << 52)
            expected_index = member_index if first_draw else 1 - member_index
            assigned, propensity = probabilities[expected_index]
            paired_groups.setdefault((str(event["experiment_id"]), str(event["pair_id"])), []).append(event)
        else:
            draw = draw_integer / float(1 << 53)
            cumulative = 0.0
            assigned = probabilities[-1][0]
            propensity = probabilities[-1][1]
            for action, probability in probabilities:
                cumulative += probability
                if draw < cumulative:
                    assigned, propensity = action, probability
                    break
        if (assigned != event.get("assigned_action")
                or abs(propensity - float(logged_propensity)) > 1e-15
                or event.get("action_registry") != [action for action, _probability in probabilities]
                or event.get("action_count") != len(probabilities)
                or event.get("action_index") != [action for action, _probability in probabilities].index(assigned)
                or not _valid_sha(event.get("initial_state_sha256"))
                or not _valid_sha(event.get("preregistration_sha256"))
                or not _valid_sha(event.get("authorization_binding_sha256"))):
            raise ValueError("random draw, assigned action, or logged propensity disagree")
        unit_key = (str(event.get("experiment_id")), str(event.get("unit_id")))
        if event["assignment_id"] in seen_ids or unit_key in seen_units:
            raise ValueError("randomized assignment contains a duplicate unit or assignment")
        seen_ids.add(event["assignment_id"])
        seen_units.add(unit_key)
        action_registry = tuple(action for action, _probability in probabilities)
        registry_binding = (
            event["preregistration_sha256"],
            event["execution_verifier_implementation_sha256"],
            action_registry,
        )
        prior_registry = experiment_actions.setdefault(event["experiment_id"], registry_binding)
        if prior_registry != registry_binding:
            raise ValueError("one randomized experiment cannot change preregistration or action registry")
        action_counts[assigned] = action_counts.get(assigned, 0) + 1
        previous = expected_event_sha
        count += 1
    if count == 0:
        raise ValueError("randomized assignment ledger is empty")
    for (experiment_id, pair_id), members in paired_groups.items():
        if len(members) != 2:
            raise ValueError(f"complete-randomized pair {experiment_id}/{pair_id} is incomplete or duplicated")
        ordered = sorted(members, key=lambda event: event["pair_member_index"])
        first, second = ordered
        if (first["pair_member_index"] != 0 or second["pair_member_index"] != 1
                or first["unit_id"] == second["unit_id"]
                or first["pair_draw_integer_53bit"] != second["pair_draw_integer_53bit"]
                or first["random_draw_integer_53bit"] != second["random_draw_integer_53bit"]
                or first["action_registry"] != second["action_registry"]
                or first["preregistration_sha256"] != second["preregistration_sha256"]
                or first["source_family"] != second["source_family"]
                or first["eligible_record_set_sha256"] != second["eligible_record_set_sha256"]
                or first["initial_state_sha256"] != second["initial_state_sha256"]
                or first["assigned_action"] == second["assigned_action"]):
            raise ValueError(f"complete-randomized pair {experiment_id}/{pair_id} failed balance replay")
    return {
        "status": "pass",
        "assignments": count,
        "action_counts": dict(sorted(action_counts.items())),
        "tail_sha256": previous,
        "paired_complete_randomization_blocks": len(paired_groups),
        "outcomes_recorded": 0,
        "randomized_actions_authorize_optimizer_updates": False,
    }


__all__ = [
    "append_assignment_event", "assign_randomized_action", "assign_randomized_pair",
    "eligible_record_set_sha256",
    "record_randomized_outcome", "verify_assignment_ledger", "verify_randomized_outcome_ledger",
]
