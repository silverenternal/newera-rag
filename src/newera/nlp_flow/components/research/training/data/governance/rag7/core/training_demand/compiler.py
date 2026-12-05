"""Deterministic, hash-bound compilation from model state to retrieval obligations.

This module does not retrieve source content or authorize training. It translates a
registered development/validation evaluation into typed data needs. Every proposed
candidate must still pass current governance checks at retrieval, read, and optimizer
commit boundaries.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any

from ....policy.contract import Purpose, ROUTE_BY_PURPOSE
from ..events import RAG7Event, RAG7EventLedger
from ..evaluation import _checkpoint_is_committed
from .metrics import MetricObservation, MetricSpec, legacy_score_spec


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}\Z")
_TRAINING_PURPOSES = frozenset({
    Purpose.CAUSAL_PRETRAINING.value,
    Purpose.TOKENIZER_FITTING.value,
    Purpose.INSTRUCTION_SFT.value,
    Purpose.DEFENSIVE_SECURITY_SFT.value,
    Purpose.STRUCTURED_GENERATION.value,
})
_EVIDENCE_OBLIGATIONS = (
    ("record_identity", "governance_catalog", "deterministic"),
    ("source_revision_and_content_hash", "source_manifest", "deterministic"),
    ("license_and_terms_allow_training_purpose", "license_policy", "deterministic"),
    ("row_grant_allows_purpose_and_train_split", "authoritative_policy_store", "deterministic"),
    ("quality_state_is_current_and_passes_thresholds", "quality_ledger", "deterministic"),
    ("sample_supports_registered_capability", "capability_evidence", "semantic_or_registered_label"),
    ("dedup_and_contamination_checks_pass", "run_dedup_and_benchmark_manifest", "deterministic"),
    ("training_split_is_train", "split_manifest", "deterministic"),
    ("snapshot_and_record_hash_are_bound_to_batch", "batch_receipt", "deterministic"),
    ("authorization_rechecked_before_read_and_optimizer_commit", "rag5_governance_fence", "deterministic"),
)


@dataclass(frozen=True)
class _Artifact:
    value: dict[str, Any]
    sha256: str


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _read_json_artifact(path: Path, *, name: str) -> _Artifact:
    """Read one bounded regular file without following a symlink or hashing different bytes."""
    path = Path(path)
    if path.is_symlink():
        raise PermissionError(f"{name} artifact cannot be a symbolic link")
    resolved = path.resolve(strict=True)
    descriptor = os.open(resolved, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size > 16 * 1024 * 1024:
            raise ValueError(f"{name} artifact must be a regular file under 16 MiB")
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            raw = stream.read(16 * 1024 * 1024 + 1)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    before_signature = (
        before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns,
    )
    after_signature = (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns,
    )
    if before_signature != after_signature or len(raw) != before.st_size:
        raise OSError(f"{name} artifact changed while it was read")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{name} artifact must contain UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{name} artifact must contain a JSON object")
    return _Artifact(value=value, sha256=hashlib.sha256(raw).hexdigest())


def _require_hash(value: Any, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _require_identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{field} must be a stable identifier")
    return value


def _finite_score(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number in [0, 1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{field} must be a finite number in [0, 1]")
    return result


def _metric_gap_explanation(
    *, metric_id: str, value: float, unit: str, direction: str, target: float,
    raw_gap: float, normalized_gap: float, independent_unit: str, independent_count: int,
    minimum_count: int, underpowered: bool,
) -> str:
    """Render the exact registered metric arithmetic in a concise review string."""
    observed_text, target_text = f"{value:.8g}", f"{target:.8g}"
    comparator = "lower" if direction == "lower_is_better" else "higher"
    if underpowered:
        return (
            f"{metric_id}: observed {observed_text} {unit}; target {target_text} {unit}; "
            f"needs at least {minimum_count} independent {independent_unit} observations, "
            f"but has {independent_count}; no retrieval demand was issued."
        )
    if raw_gap <= 0:
        return (
            f"{metric_id}: observed {observed_text} {unit} meets the {comparator}-is-better "
            f"target {target_text} {unit} across {independent_count} independent {independent_unit} observations; "
            "no retrieval demand was issued."
        )
    return (
        f"{metric_id}: observed {observed_text} {unit} misses the {comparator}-is-better "
        f"target {target_text} {unit} by {raw_gap:.8g} {unit} "
        f"(normalized gap {normalized_gap:.8g}); based on {independent_count} independent "
        f"{independent_unit} observations."
    )


def _verify_event_identity(event: dict[str, Any]) -> None:
    rebuilt = RAG7Event(
        event_type=event["event_type"], subject_id=event["subject_id"], trace_id=event["trace_id"],
        actor=event["actor"], recorded_at_utc=event["recorded_at_utc"],
        valid_from_utc=event["valid_from_utc"], valid_until_utc=event["valid_until_utc"],
        payload=event["payload"],
    )
    if rebuilt.event_id != event["event_id"] or rebuilt.payload_sha256 != event["payload_sha256"]:
        raise ValueError("evaluation ledger event identity or payload hash mismatch")


def _validate_metrics(
    metrics: dict[str, Any], *, event_payload: dict[str, Any],
) -> tuple[int, dict[tuple[str, str], MetricObservation]]:
    required = {
        "evaluation_id", "checkpoint_sha256", "evaluation_suite_id", "evaluation_suite_sha256",
        "evaluation_config_sha256", "split", "metrics",
    }
    version = metrics.get("schema_version", 1)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("metrics schema_version must be integer 1 or 2")
    expected = required if version == 1 else required | {"schema_version"}
    if version not in {1, 2} or set(metrics) != expected:
        raise ValueError("metrics artifact fields do not match the RAG7 evaluation contract")
    for key in (
        "evaluation_id", "checkpoint_sha256", "evaluation_suite_id", "evaluation_suite_sha256",
        "evaluation_config_sha256", "split",
    ):
        if metrics[key] != event_payload[key]:
            raise PermissionError(f"metrics artifact {key} does not match its registered evaluation event")
    rows = metrics["metrics"]
    if not isinstance(rows, list) or not rows or len(rows) > 256:
        raise ValueError("metrics artifact requires 1..256 metric rows")
    parsed: dict[tuple[str, str], MetricObservation] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each metric row must be an object")
        capability = _require_identifier(row["capability_id"], "capability_id")
        metric = _require_identifier(row["metric_id"], "metric_id")
        if version == 1:
            if set(row) != {"capability_id", "metric_id", "score", "sample_count"}:
                raise ValueError("v1 metric rows must use the fixed capability/metric/score/count schema")
            value = _finite_score(row["score"], "score")
            count = row["sample_count"]
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError("sample_count must be a positive integer")
            observation = MetricObservation(
                value=value, denominator=count, record_count=count, query_count=0,
                source_family_count=0, unit="score", aggregation="legacy_score",
            )
        else:
            observation = MetricObservation.from_v2_row(row)
        key = (capability, metric)
        if key in parsed:
            raise ValueError("metrics artifact contains duplicate capability/metric pairs")
        parsed[key] = observation
    return version, parsed


def _validate_config(config: dict[str, Any], *, event_payload: dict[str, Any]) -> tuple[str, int, int, list[dict[str, Any]]]:
    required = {
        "schema_version", "evaluation_suite_id", "evaluation_suite_sha256", "evaluation_split",
        "checkpoint_sha256", "training_goal_id", "training_purpose", "training_split",
        "token_budget", "min_evaluation_samples", "objectives",
    }
    version = config.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("evaluation config schema_version must be integer 1 or 2")
    if set(config) != required or version not in {1, 2}:
        raise ValueError("evaluation config must match registered training-demand schema v1 or v2")
    for key in ("evaluation_suite_id", "evaluation_suite_sha256", "checkpoint_sha256"):
        if config[key] != event_payload[key]:
            raise PermissionError(f"evaluation config {key} does not match the evaluation event")
    if config["evaluation_split"] != event_payload["split"]:
        raise PermissionError("evaluation config split does not match the registered evaluation event")
    _require_identifier(config["training_goal_id"], "training_goal_id")
    purpose = config["training_purpose"]
    if not isinstance(purpose, str) or purpose not in _TRAINING_PURPOSES:
        raise PermissionError("training demand purpose is not an allowlisted model-training purpose")
    if config["training_split"] != "train":
        raise PermissionError("training demand may only select the train split")
    token_budget = config["token_budget"]
    min_samples = config["min_evaluation_samples"]
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 1:
        raise ValueError("token_budget must be a positive integer")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError("min_evaluation_samples must be a positive integer")
    objectives = config["objectives"]
    if not isinstance(objectives, list) or not objectives or len(objectives) > 64:
        raise ValueError("evaluation config requires 1..64 registered objectives")
    seen: set[tuple[str, str]] = set()
    parsed_objectives: list[dict[str, Any]] = []
    for objective in objectives:
        fields = ({"capability_id", "metric_id", "target_score", "priority_weight", "query_text"}
                  if version == 1 else
                  {"capability_id", "metric_id", "metric_spec", "priority_weight", "query_text"})
        if not isinstance(objective, dict) or set(objective) != fields:
            raise ValueError("each objective must use the fixed capability/target/query schema")
        capability = _require_identifier(objective["capability_id"], "capability_id")
        metric = _require_identifier(objective["metric_id"], "metric_id")
        key = (capability, metric)
        if key in seen:
            raise ValueError("evaluation config contains duplicate objectives")
        seen.add(key)
        weight = _finite_score(objective["priority_weight"], "priority_weight")
        if weight <= 0:
            raise ValueError("priority_weight must be greater than zero")
        query_text = objective["query_text"]
        if (not isinstance(query_text, str) or not query_text.strip() or len(query_text) > 512
                or any(ord(char) < 32 and char not in "\t\n\r" for char in query_text)):
            raise ValueError("query_text must be a bounded, nonempty retrieval query")
        spec = (legacy_score_spec(
            metric, _finite_score(objective["target_score"], "target_score"),
            event_payload["checkpoint_sha256"], event_payload["evaluation_suite_id"],
        ) if version == 1 else MetricSpec.from_dict(objective["metric_spec"]))
        if spec.metric_id != metric or spec.checkpoint_sha256 != event_payload["checkpoint_sha256"]:
            raise PermissionError("metric spec is bound to a different metric or checkpoint")
        if spec.suite_id != event_payload["evaluation_suite_id"]:
            raise PermissionError("metric spec is bound to a different evaluation suite")
        parsed_objectives.append({
            "capability_id": capability,
            "metric_id": metric,
            "metric_spec": spec,
            "priority_weight": weight,
            "query_text": query_text.strip(),
        })
    return purpose, token_budget, min_samples, parsed_objectives


def _allocate_tokens(demands: list[dict[str, Any]], token_budget: int) -> None:
    if not demands:
        return
    priorities = [Decimal(str(item["priority"])) for item in demands]
    total = sum(priorities)
    exact = [Decimal(token_budget) * value / total for value in priorities]
    allocated = [int(value.to_integral_value(rounding=ROUND_FLOOR)) for value in exact]
    remainder = token_budget - sum(allocated)
    order = sorted(
        range(len(demands)),
        key=lambda index: (-(exact[index] - allocated[index]), -priorities[index],
                           demands[index]["capability_id"], demands[index]["metric_id"]),
    )
    for index in order[:remainder]:
        allocated[index] += 1
    for demand, tokens in zip(demands, allocated, strict=True):
        demand["allocated_token_budget"] = tokens
        demand["budget_state"] = "allocated" if tokens > 0 else "deferred_zero_budget"


def compile_training_need(
    ledger: RAG7EventLedger,
    *,
    evaluation_id: str,
    metrics_path: Path,
    evaluation_config_path: Path,
    knowledge_time_utc: str,
    valid_time_utc: str,
) -> dict[str, Any]:
    """Compile a registered dev/validation evaluation into deterministic retrieval needs.

    The evaluation event must point to a previously committed checkpoint, and both
    artifacts must match the byte hashes recorded in that event. This compiler only
    emits a recommendation contract: it does not retrieve samples, check live grants,
    or execute training.
    """
    _require_identifier(evaluation_id, "evaluation_id")
    events = ledger.events_as_of(
        knowledge_time_utc=knowledge_time_utc,
        valid_time_utc=valid_time_utc,
    )
    matches = [
        event for event in events
        if event["event_type"] == "evaluation_completed"
        and event["subject_id"] == "urn:newera:rag7:evaluation:" + evaluation_id
        and event["payload"].get("evaluation_id") == evaluation_id
    ]
    if len(matches) != 1:
        raise ValueError("evaluation_id must resolve to exactly one visible immutable ledger event")
    event = matches[0]
    _verify_event_identity(event)
    payload = event["payload"]
    if payload["split"] not in {"development", "validation"}:
        raise PermissionError("training-demand compilation cannot use test or final evaluation")
    if not _checkpoint_is_committed(
        ledger.connection,
        checkpoint_sha256=payload["checkpoint_sha256"],
        checkpoint_step=payload["checkpoint_step"],
        evaluated_at_utc=event["recorded_at_utc"],
    ):
        raise PermissionError("evaluation is not bound to a committed checkpoint")

    metrics_artifact = _read_json_artifact(Path(metrics_path), name="metrics")
    config_artifact = _read_json_artifact(Path(evaluation_config_path), name="evaluation config")
    if metrics_artifact.sha256 != payload["metrics_sha256"]:
        raise PermissionError("metrics artifact bytes do not match the evaluation ledger hash")
    if config_artifact.sha256 != payload["evaluation_config_sha256"]:
        raise PermissionError("evaluation config bytes do not match the evaluation ledger hash")
    metrics_version, metrics = _validate_metrics(metrics_artifact.value, event_payload=payload)
    purpose, token_budget, min_samples, objectives = _validate_config(
        config_artifact.value, event_payload=payload,
    )
    config_version = config_artifact.value["schema_version"]
    if metrics_version != config_version:
        raise ValueError("metrics artifact and evaluation config schema versions must match")
    if set(metrics) != {(item["capability_id"], item["metric_id"]) for item in objectives}:
        raise ValueError("evaluation metrics and registered training objectives must match exactly")

    underpowered: list[dict[str, Any]] = []
    demands: list[dict[str, Any]] = []
    capability_state: list[dict[str, Any]] = []
    for objective in objectives:
        key = (objective["capability_id"], objective["metric_id"])
        observation = metrics[key]
        spec: MetricSpec = objective["metric_spec"]
        source_unit = observation.unit
        observation = spec.adapt_observation(observation)
        score = observation.value
        independent_count = spec.independent_count(observation)
        sample_count = independent_count
        raw_shortfall, shortfall = spec.normalized_shortfall(score)
        evidence_state = "eligible" if sample_count >= min_samples else "insufficient_evaluation_evidence"
        explanation = _metric_gap_explanation(
            metric_id=key[1], value=score, unit=spec.unit, direction=spec.direction, target=spec.target,
            raw_gap=raw_shortfall, normalized_gap=shortfall, independent_unit=spec.independent_unit,
            independent_count=independent_count, minimum_count=min_samples,
            underpowered=sample_count < min_samples,
        )
        capability_state.append({
            "capability_id": key[0],
            "metric_id": key[1],
            "direction": spec.direction,
            "unit": spec.unit,
            "source_observation_unit": source_unit,
            "unit_conversion": "none" if source_unit == spec.unit else
            f"{source_unit.replace('/', '_per_')}_to_{spec.unit.replace('/', '_per_')}",
            "aggregation": spec.aggregation,
            "denominator_name": spec.denominator,
            "independent_unit": spec.independent_unit,
            "denominator_count": observation.denominator,
            "observed_value": score,
            "target_value": spec.target,
            "observed_score": score,
            "registered_target_score": spec.target,
            "sample_count": sample_count,
            "independent_sample_count": independent_count,
            "record_count": observation.record_count,
            "query_count": observation.query_count,
            "source_family_count": observation.source_family_count,
            "minimum_evaluation_samples": min_samples,
            "explanation": explanation,
            "evidence_state": evidence_state,
            "state": (
                "below_registered_target"
                if raw_shortfall > 0 else "at_or_above_registered_target"
            ) if evidence_state == "eligible" else evidence_state,
        })
        if sample_count < min_samples:
            underpowered.append({
                "capability_id": key[0], "metric_id": key[1],
                "sample_count": sample_count, "minimum_sample_count": min_samples,
                "state": "insufficient_evaluation_evidence",
            })
            continue
        if shortfall <= 0:
            continue
        priority = shortfall * objective["priority_weight"]
        demands.append({
            "capability_id": key[0],
            "metric_id": key[1],
            "query_text": objective["query_text"],
            "observed_score": score,
            "registered_target_score": spec.target,
            "observed_value": score,
            "target_value": spec.target,
            "metric_unit": spec.unit,
            "source_observation_unit": source_unit,
            "unit_conversion": "none" if source_unit == spec.unit else
            f"{source_unit.replace('/', '_per_')}_to_{spec.unit.replace('/', '_per_')}",
            "metric_direction": spec.direction,
            "raw_shortfall": raw_shortfall,
            "normalized_shortfall": shortfall,
            "shortfall": shortfall,
            "normalization_scale": spec.normalization_scale,
            "priority": priority,
            "sample_count": sample_count,
            "independent_sample_count": independent_count,
            "denominator_count": observation.denominator,
            "record_count": observation.record_count,
            "query_count": observation.query_count,
            "source_family_count": observation.source_family_count,
            "explanation": explanation,
            "evidence_obligations": [
                {
                    "obligation_id": name,
                    "authority": authority,
                    "verification_mode": mode,
                    "status": "pending_candidate_retrieval",
                    "fail_closed": True,
                }
                for name, authority, mode in _EVIDENCE_OBLIGATIONS
            ],
        })
    demands.sort(key=lambda row: (-row["priority"], row["capability_id"], row["metric_id"]))
    capability_state.sort(key=lambda row: (row["capability_id"], row["metric_id"]))
    _allocate_tokens(demands, token_budget)
    if demands and underpowered:
        status = "partial_evaluation_evidence"
    elif demands:
        status = "ready_for_governed_retrieval"
    elif underpowered:
        status = "needs_more_evaluation"
    else:
        status = "no_registered_shortfall"

    body: dict[str, Any] = {
        "schema_version": 2,
        "plan_type": "model_state_to_governed_retrieval_need",
        "status": status,
        "training_goal_id": config_artifact.value["training_goal_id"],
        "training_purpose": purpose,
        "training_route": {item.value: route for item, route in ROUTE_BY_PURPOSE.items()}[purpose],
        "training_split": "train",
        "token_budget": token_budget,
        "evaluation_binding": {
            "evaluation_id": evaluation_id,
            "evaluation_event_id": event["event_id"],
            "evaluation_event_sha256": event["payload_sha256"],
            "evaluation_split": payload["split"],
            "checkpoint_sha256": payload["checkpoint_sha256"],
            "checkpoint_step": payload["checkpoint_step"],
            "suite_id": payload["evaluation_suite_id"],
            "suite_sha256": payload["evaluation_suite_sha256"],
            "config_sha256": payload["evaluation_config_sha256"],
            "metrics_sha256": payload["metrics_sha256"],
            "observed_at_utc": event["recorded_at_utc"],
        },
        "capability_state": capability_state,
        "demands": demands,
        "underpowered_metrics": underpowered,
        "execution": "recommendation_only",
        "authorization_state": "not_checked_by_compiler",
        "required_downstream_controls": [
            "retrieve_under_current_governance_snapshot",
            "require_train_split_and_row_level_authorization",
            "recheck_authorization_before_read_and_optimizer_commit",
            "record_selected_content_hashes_and_batch_receipt",
            "bind_optimizer_update_checkpoint_and_followup_evaluation",
        ],
    }
    plan = {**body, "plan_sha256": hashlib.sha256(_canonical(body)).hexdigest()}
    if not verify_training_need_plan(plan):
        raise RuntimeError("compiled training-need plan failed its integrity check")
    return plan


def verify_training_need_plan(plan: dict[str, Any]) -> bool:
    """Verify plan self-integrity; this digest is not a signature or permission grant."""
    if not isinstance(plan, dict) or not isinstance(plan.get("plan_sha256"), str):
        return False
    if _SHA256.fullmatch(plan["plan_sha256"]) is None:
        return False
    body = deepcopy(plan)
    claimed = body.pop("plan_sha256")
    try:
        return hashlib.sha256(_canonical(body)).hexdigest() == claimed
    except (TypeError, ValueError):
        return False
