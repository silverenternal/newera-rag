"""Versioned, time-bounded learner-state events for adaptive data planning.

These events carry only registered development/validation measurements. They do
not grant data access and are never a substitute for the live eligibility gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from typing import Any


_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_METRIC_FIELDS = {
    "capability_id", "metric_id", "value", "unit", "aggregation", "denominator",
    "record_count", "query_count", "source_family_count",
}


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or len(value) > 40:
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{field} must use UTC")
    return parsed.astimezone(timezone.utc)


def _digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _metric_rows(value: Any, field: str) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list) or len(value) > 64:
        raise ValueError(f"{field} must be a list with at most 64 metric rows")
    rows = []
    identities = set()
    for row in value:
        if not isinstance(row, dict) or set(row) != _METRIC_FIELDS:
            raise ValueError(f"{field} rows must use the complete HF observer metric contract")
        for name in ("capability_id", "metric_id"):
            if not isinstance(row[name], str) or _IDENTIFIER.fullmatch(row[name]) is None:
                raise ValueError(f"{field} {name} must be a stable identifier")
        for name in ("unit", "aggregation"):
            if not isinstance(row[name], str) or not row[name].strip() or len(row[name]) > 128:
                raise ValueError(f"{field} {name} must be a bounded nonempty string")
        metric_value = row["value"]
        if isinstance(metric_value, bool) or not isinstance(metric_value, (int, float)) or not math.isfinite(metric_value):
            raise ValueError(f"{field} metric values must be finite numbers")
        for name in ("denominator", "record_count", "query_count", "source_family_count"):
            count = row[name]
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"{field} {name} must be a nonnegative integer")
        if row["denominator"] < 1:
            raise ValueError(f"{field} denominator must be positive")
        identity = (row["capability_id"], row["metric_id"])
        if identity in identities:
            raise ValueError(f"{field} contains duplicate capability/metric rows")
        identities.add(identity)
        rows.append({**row, "value": float(metric_value)})
    if not rows:
        raise ValueError(f"{field} must contain at least one metric")
    return tuple(sorted(rows, key=lambda item: (item["capability_id"], item["metric_id"])))


@dataclass(frozen=True)
class TrainingStateEvent:
    """A checkpoint-bound observation suitable for bounded curriculum planning."""

    event_id: str
    ledger_event_sha256: str
    step: int
    checkpoint_sha256: str
    dev_suite_id: str
    dev_suite_sha256: str
    observed_at_utc: str
    split: str
    metrics: tuple[dict[str, Any], ...]
    protected_metrics: tuple[dict[str, Any], ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TrainingStateEvent":
        fields = {
            "schema_version", "event_id", "ledger_event_sha256", "step", "checkpoint_sha256", "dev_suite_id",
            "dev_suite_sha256", "observed_at_utc", "split", "metrics", "protected_metrics",
        }
        if not isinstance(value, dict) or set(value) != fields or value.get("schema_version") != 1:
            raise ValueError("training state event must use the complete v1 schema")
        event_id = value["event_id"]
        if not isinstance(event_id, str) or _IDENTIFIER.fullmatch(event_id) is None:
            raise ValueError("training state event ID must be a stable identifier")
        step = value["step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("training state step must be a nonnegative integer")
        suite_id = value["dev_suite_id"]
        if not isinstance(suite_id, str) or _IDENTIFIER.fullmatch(suite_id) is None:
            raise ValueError("training state development-suite ID must be stable")
        split = value["split"]
        if split not in {"development", "validation"}:
            raise PermissionError("training state may only use development or validation measurements")
        observed = _utc(value["observed_at_utc"], "observed_at_utc").isoformat().replace("+00:00", "Z")
        return cls(
            event_id=event_id,
            ledger_event_sha256=_digest(value["ledger_event_sha256"], "ledger_event_sha256"),
            step=step,
            checkpoint_sha256=_digest(value["checkpoint_sha256"], "checkpoint_sha256"),
            dev_suite_id=suite_id,
            dev_suite_sha256=_digest(value["dev_suite_sha256"], "dev_suite_sha256"),
            observed_at_utc=observed,
            split=split,
            metrics=_metric_rows(value["metrics"], "metrics"),
            protected_metrics=_metric_rows(value["protected_metrics"], "protected_metrics"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "event_id": self.event_id,
            "ledger_event_sha256": self.ledger_event_sha256,
            "step": self.step,
            "checkpoint_sha256": self.checkpoint_sha256,
            "dev_suite_id": self.dev_suite_id,
            "dev_suite_sha256": self.dev_suite_sha256,
            "observed_at_utc": self.observed_at_utc,
            "split": self.split,
            "metrics": list(self.metrics),
            "protected_metrics": list(self.protected_metrics),
        }

    @property
    def sha256(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def validate_training_state_history(
    events: list[dict[str, Any] | TrainingStateEvent],
    *,
    as_of_utc: str,
    max_age_seconds: int,
    expected_suite_id: str,
    expected_suite_sha256: str,
) -> dict[str, Any]:
    """Validate monotonic, same-suite history and label the latest event fresh/stale."""
    if not isinstance(events, list) or not events or len(events) > 4096:
        raise ValueError("training state history must contain 1..4096 events")
    if isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, int) or max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be a positive integer")
    if not isinstance(expected_suite_id, str) or _IDENTIFIER.fullmatch(expected_suite_id) is None:
        raise ValueError("expected development-suite ID must be stable")
    expected_suite_sha256 = _digest(expected_suite_sha256, "expected_suite_sha256")
    as_of = _utc(as_of_utc, "as_of_utc")
    parsed = [event if isinstance(event, TrainingStateEvent) else TrainingStateEvent.from_dict(event)
              for event in events]
    if len({event.event_id for event in parsed}) != len(parsed):
        raise ValueError("training state event IDs must be unique")
    if any(event.dev_suite_id != expected_suite_id or event.dev_suite_sha256 != expected_suite_sha256
           for event in parsed):
        raise PermissionError("training state history mixes unregistered development suites")
    timestamps = [_utc(event.observed_at_utc, "observed_at_utc") for event in parsed]
    if any(timestamp > as_of for timestamp in timestamps):
        raise PermissionError("future training-state observations cannot affect a batch proposal")
    if any(right.step <= left.step or right_time <= left_time
           for left, right, left_time, right_time in zip(
               parsed[:-1], parsed[1:], timestamps[:-1], timestamps[1:], strict=True,
           )):
        raise ValueError("training state history must be strictly ordered by step and observation time")
    latest = parsed[-1]
    age_seconds = int((as_of - timestamps[-1]).total_seconds())
    state = "fresh" if age_seconds <= max_age_seconds else "stale"
    return {
        "schema": "newera-training-state-history-v1",
        "status": state,
        "event_count": len(parsed),
        "latest_event_id": latest.event_id,
        "latest_event_sha256": latest.sha256,
        "latest_step": latest.step,
        "latest_checkpoint_sha256": latest.checkpoint_sha256,
        "latest_observed_at_utc": latest.observed_at_utc,
        "age_seconds": age_seconds,
        "max_age_seconds": max_age_seconds,
        "development_suite_id": expected_suite_id,
        "development_suite_sha256": expected_suite_sha256,
        "metric_count": len(latest.metrics),
        "protected_metric_count": len(latest.protected_metrics),
        "proposal_allowed": state == "fresh",
    }


def verify_state_event_plan_binding(
    plan: dict[str, Any],
    event: dict[str, Any] | TrainingStateEvent,
) -> dict[str, Any]:
    """Prove a compiled retrieval need came from this exact committed dev event."""
    from .compiler import verify_training_need_plan

    if not verify_training_need_plan(plan):
        raise PermissionError("training-need plan integrity check failed")
    parsed = event if isinstance(event, TrainingStateEvent) else TrainingStateEvent.from_dict(event)
    binding = plan.get("evaluation_binding")
    if not isinstance(binding, dict):
        raise PermissionError("training-need plan has no committed evaluation binding")
    expected = {
        "evaluation_event_id": parsed.event_id,
        "evaluation_event_sha256": parsed.ledger_event_sha256,
        "evaluation_split": parsed.split,
        "checkpoint_sha256": parsed.checkpoint_sha256,
        "checkpoint_step": parsed.step,
        "suite_id": parsed.dev_suite_id,
        "suite_sha256": parsed.dev_suite_sha256,
    }
    try:
        observed_matches = _utc(binding.get("observed_at_utc"), "observed_at_utc") == _utc(
            parsed.observed_at_utc, "observed_at_utc",
        )
    except ValueError:
        observed_matches = False
    if not observed_matches or any(binding.get(key) != value for key, value in expected.items()):
        raise PermissionError("compiled demand is detached from the supplied learner-state event")
    rows = { (row["capability_id"], row["metric_id"]): row
             for row in (*parsed.metrics, *parsed.protected_metrics) }
    state_rows = plan.get("capability_state")
    if not isinstance(state_rows, list) or len(state_rows) != len(rows):
        raise PermissionError("compiled capability state does not cover the learner-state metrics")
    state_by_id = {(row.get("capability_id"), row.get("metric_id")): row for row in state_rows}
    if set(state_by_id) != set(rows):
        raise PermissionError("compiled capability state has different registered metrics")
    for identity, source in rows.items():
        state = state_by_id[identity]
        source_unit = source["unit"]
        value = source["value"]
        target_unit = state.get("unit")
        if source_unit != target_unit:
            if source_unit == "bits/token" and target_unit == "nats/token":
                value *= math.log(2.0)
            elif source_unit == "nats/token" and target_unit == "bits/token":
                value /= math.log(2.0)
            else:
                raise PermissionError("learner-state metric units differ from compiled capability state")
        if (state.get("source_observation_unit") != source_unit
                or state.get("aggregation") != source["aggregation"]
                or state.get("observed_value") != value
                or state.get("denominator_count") != source["denominator"]
                or state.get("record_count") != source["record_count"]
                or state.get("query_count") != source["query_count"]
                or state.get("source_family_count") != source["source_family_count"]):
            raise PermissionError("compiled capability metrics differ from the committed state event")
    body = {
        "schema": "newera-training-state-plan-binding-v1",
        "plan_sha256": plan["plan_sha256"],
        "state_event_id": parsed.event_id,
        "ledger_event_sha256": parsed.ledger_event_sha256,
        "state_event_sha256": parsed.sha256,
        "checkpoint_sha256": parsed.checkpoint_sha256,
        "checkpoint_step": parsed.step,
        "dev_suite_id": parsed.dev_suite_id,
        "dev_suite_sha256": parsed.dev_suite_sha256,
        "split": parsed.split,
        "observed_at_utc": parsed.observed_at_utc,
    }
    return {**body, "binding_sha256": hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                   allow_nan=False).encode("utf-8")
    ).hexdigest()}
