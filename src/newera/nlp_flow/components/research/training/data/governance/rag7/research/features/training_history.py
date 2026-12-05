"""Bitemporal, train-only encoding of RAG5 lifecycle receipts for RAG7 models.

The adapter reads only content-free receipt events with explicit train-split
source revision bindings and RAG7 selections explicitly marked ``train``.
Evaluation events are excluded in SQL, so sealed validation/final evaluation
metadata cannot enter the feature sequence.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Mapping, Sequence

from ...core.events import RAG7Event, temporal_status


_EVENT_GROUPS = {
    "batch_reserved": 1,
    "batch_read": 2,
    "optimizer_update_started": 3,
    "optimizer_update_committed": 4,
    "checkpoint_saved": 5,
    "recovery_action_recorded": 6,
    "randomized_batch_selected": 7,
}
_READ_EVENTS = frozenset({"batch_read"})
_STARTED_EVENTS = frozenset({"optimizer_update_started"})
_COMMITTED_EVENTS = frozenset({"optimizer_update_committed"})
_CHECKPOINT_EVENTS = frozenset({"checkpoint_saved"})
_RECOVERY_EVENTS = frozenset({"recovery_action_recorded"})
_VALIDITY_WEIGHT = {
    "valid": 1.0,
    "valid_time_unspecified": 0.5,
    "validity_unknown_start": 0.25,
    "expired": 0.0,
    "not_yet_valid": 0.0,
    "not_yet_observed": 0.0,
}
_FEATURE_SCHEMA = {
    "schema_version": "newera-rag7-training-history-features-v2",
    "event_types": _EVENT_GROUPS,
    "event_vector": ["reserved", "read", "update_started", "update_committed",
                     "checkpoint_saved", "recovery", "randomized_selection", "reserved_zero"],
    "relation_ids": {"no_history": 0, **_EVENT_GROUPS},
    "state_vector": ["cumulative_read", "cumulative_update_started", "cumulative_update_committed",
                      "cumulative_checkpoint", "cumulative_recovery", "cumulative_randomized_selection",
                      "event_temporal_validity", "cumulative_temporal_validity"],
    "time_transform": "elapsed_seconds_from_first_event_divided_by_5_years_clipped_0_1",
    "history_order": "recorded_at_utc_then_event_id",
    "temporal_semantics": "recorded_at_knowledge_cutoff_and_valid_at_query_time",
    "cutoff_binding": "canonical_utc_knowledge_and_valid_time_are_digest_bound",
    "event_integrity": "reconstruct_event_identity_and_verify_payload_sha256",
    "source_scope": "receipt_revisions_and_randomized_selection_must_be_train",
    "evaluation_events_read": False,
    "no_history": "single_zero_feature_sentinel_marked_no_history",
}
_SCHEMA_BYTES = json.dumps(
    _FEATURE_SCHEMA, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
).encode("utf-8")
_SCHEMA_SHA256 = hashlib.sha256(_SCHEMA_BYTES).hexdigest()
_FIVE_YEARS_SECONDS = 5 * 365.25 * 24 * 60 * 60


def _utc(value: str, field_name: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a timezone-aware ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field_name} is not a valid ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone")
    return parsed.astimezone(UTC)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def training_history_feature_schema_sha256() -> str:
    """Digest the fixed feature semantics, vocabulary and temporal transform."""
    return _SCHEMA_SHA256


def read_training_history(
    connection: sqlite3.Connection,
    *,
    knowledge_time_utc: str,
    valid_time_utc: str,
) -> list[dict[str, Any]]:
    """Read verified, train-only RAG5 lifecycle events at bitemporal cutoffs.

    The query explicitly excludes ``evaluation_completed``. Receipt events
    require train-split source bindings; selection events require ``split=train``.
    """
    knowledge_time = _utc(knowledge_time_utc, "knowledge_time_utc")
    valid_time = _utc(valid_time_utc, "valid_time_utc")
    table = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rag7_events'",
    ).fetchone()
    if table is None:
        return []
    event_types = tuple(_EVENT_GROUPS)
    placeholders = ",".join("?" for _ in event_types)
    knowledge_cutoff = knowledge_time.isoformat(timespec="microseconds").replace("+00:00", "Z")
    valid_cutoff = valid_time.isoformat(timespec="microseconds").replace("+00:00", "Z")
    cursor = connection.execute(
        "SELECT event_id,event_type,subject_id,trace_id,actor,recorded_at_utc,valid_from_utc,"
        "valid_until_utc,payload_json,payload_sha256 FROM rag7_events "
        f"WHERE event_type IN ({placeholders}) AND recorded_at_utc<=? "
        "ORDER BY recorded_at_utc,event_id",
        (*event_types, knowledge_time.isoformat(timespec="microseconds").replace("+00:00", "Z")),
    )
    columns = [item[0] for item in cursor.description]
    rows = cursor.fetchall()
    output = []
    for raw in rows:
        row = dict(zip(columns, raw, strict=True))
        payload = json.loads(row["payload_json"])
        if hashlib.sha256(_canonical(payload)).hexdigest() != row["payload_sha256"]:
            raise ValueError("RAG7 training-history event payload hash mismatch")
        event = RAG7Event(
            event_type=row["event_type"], subject_id=row["subject_id"], trace_id=row["trace_id"],
            actor=row["actor"], recorded_at_utc=row["recorded_at_utc"], payload=payload,
            valid_from_utc=row["valid_from_utc"], valid_until_utc=row["valid_until_utc"],
        )
        if event.event_id != row["event_id"]:
            raise ValueError("RAG7 training-history event identity mismatch")
        if event.event_type == "randomized_batch_selected":
            if payload.get("split") != "train":
                raise PermissionError("RAG7 selection history is not train split")
        else:
            bindings = payload.get("source_revision_bindings")
            if not isinstance(bindings, list) or not bindings:
                continue
            if any(not isinstance(binding, dict) or binding.get("split") != "train" for binding in bindings):
                raise PermissionError("RAG7 training-history feature source is not exclusively train split")
        document = event.to_dict()
        document["temporal_status"] = temporal_status(
            document, knowledge_time_utc=knowledge_cutoff, valid_time_utc=valid_cutoff,
        )
        document["feature_knowledge_time_utc"] = knowledge_cutoff
        document["feature_valid_time_utc"] = valid_cutoff
        output.append(document)
    return output


@dataclass(frozen=True)
class EncodedTrainingHistory:
    """CPU metadata representation; tensorization is explicitly ROCm cuda:0-only."""

    state_history: tuple[tuple[float, ...], ...]
    event_features: tuple[tuple[float, ...], ...]
    event_relation_ids: tuple[int, ...]
    event_time_features: tuple[float, ...]
    event_mask: tuple[bool, ...]
    history_status: str
    event_count: int
    truncated: bool
    feature_schema_sha256: str
    included_event_ids: tuple[str, ...]
    included_event_sha256s: tuple[str, ...]
    knowledge_time_utc: str | None
    valid_time_utc: str | None

    def to_rocm_tensors(self, torch: Any, *, device: Any) -> dict[str, Any]:
        """Materialize the model inputs only on the mandatory ROCm ``cuda:0`` device."""
        from ....runtime.gpu import require_rocm_cuda0

        expected = require_rocm_cuda0(torch, "cuda:0")
        target = torch.device(device)
        if target != expected:
            raise RuntimeError("training-history tensors must be created on ROCm cuda:0")
        return {
            "state_history": torch.tensor([self.state_history], dtype=torch.float32, device=target),
            "event_features": torch.tensor([self.event_features], dtype=torch.float32, device=target),
            "event_relation_ids": torch.tensor([self.event_relation_ids], dtype=torch.long, device=target),
            "event_time_features": torch.tensor(
                [[(value,) for value in self.event_time_features]], dtype=torch.float32, device=target,
            ),
            "event_mask": torch.tensor([self.event_mask], dtype=torch.bool, device=target),
        }


def encode_training_history(
    events: Sequence[Mapping[str, Any]],
    *,
    max_events: int = 128,
    knowledge_time_utc: str | None = None,
    valid_time_utc: str | None = None,
) -> EncodedTrainingHistory:
    """Encode content-minimized train receipts with fixed categorical and temporal semantics."""
    if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
        raise ValueError("max_events must be a positive integer")
    if (knowledge_time_utc is None) != (valid_time_utc is None):
        raise ValueError("knowledge_time_utc and valid_time_utc must be supplied together")
    if any(not isinstance(row, Mapping) for row in events):
        raise TypeError("training-history events must be mappings")
    ordered = sorted(events, key=lambda row: (
        _utc(str(row.get("recorded_at_utc")), "recorded_at_utc"), str(row.get("event_id")),
    ))
    seen: set[str] = set()
    times: list[datetime] = []
    event_cutoffs: set[tuple[str, str]] = set()
    for row in ordered:
        event_id = row.get("event_id")
        event_type = row.get("event_type")
        payload = row.get("payload", {})
        if not isinstance(payload, dict):
            raise TypeError("training-history event payload must be a JSON object")
        event = RAG7Event(
            event_type=str(event_type), subject_id=str(row.get("subject_id")),
            trace_id=str(row.get("trace_id")), actor=str(row.get("actor")),
            recorded_at_utc=str(row.get("recorded_at_utc")), payload=payload,
            valid_from_utc=row.get("valid_from_utc"), valid_until_utc=row.get("valid_until_utc"),
        )
        if (event.event_id != event_id or event.payload_sha256 != row.get("payload_sha256")):
            raise ValueError("training-history event identity or payload hash mismatch")
        row_knowledge = row.get("feature_knowledge_time_utc")
        row_valid = row.get("feature_valid_time_utc")
        if (row_knowledge is None) != (row_valid is None):
            raise ValueError("training-history event has an incomplete bitemporal cutoff")
        if row_knowledge is not None:
            event_cutoffs.add((str(row_knowledge), str(row_valid)))
        if event_type == "randomized_batch_selected":
            bindings = payload.get("selected_record_bindings") if isinstance(payload, Mapping) else None
            valid_scope = payload.get("split") == "train" if isinstance(payload, Mapping) else False
        else:
            bindings = payload.get("source_revision_bindings") if isinstance(payload, Mapping) else None
            valid_scope = (isinstance(bindings, list) and bool(bindings)
                           and all(isinstance(binding, Mapping) and binding.get("split") == "train"
                                   for binding in bindings))
        if (not isinstance(event_id, str) or not event_id or event_id in seen
                or event_type not in _EVENT_GROUPS or not isinstance(bindings, list) or not bindings
                or not valid_scope):
            raise PermissionError("training-history encoder accepts only unique, typed train-bound events")
        seen.add(event_id)
        times.append(_utc(str(row.get("recorded_at_utc")), "recorded_at_utc"))
    if not ordered:
        if knowledge_time_utc is None:
            knowledge_cutoff = valid_cutoff = None
        else:
            knowledge_cutoff = _utc(knowledge_time_utc, "knowledge_time_utc").isoformat(
                timespec="microseconds",
            ).replace("+00:00", "Z")
            valid_cutoff = _utc(valid_time_utc or "", "valid_time_utc").isoformat(
                timespec="microseconds",
            ).replace("+00:00", "Z")
        zero = (0.0,) * 8
        return EncodedTrainingHistory(
            state_history=(zero,), event_features=(zero,), event_relation_ids=(0,),
            event_time_features=(0.0,), event_mask=(True,), history_status="no_history",
            event_count=0, truncated=False, feature_schema_sha256=_SCHEMA_SHA256,
            included_event_ids=(), included_event_sha256s=(),
            knowledge_time_utc=knowledge_cutoff, valid_time_utc=valid_cutoff,
        )

    if knowledge_time_utc is not None:
        knowledge_cutoff = _utc(knowledge_time_utc, "knowledge_time_utc").isoformat(
            timespec="microseconds",
        ).replace("+00:00", "Z")
        valid_cutoff = _utc(valid_time_utc or "", "valid_time_utc").isoformat(
            timespec="microseconds",
        ).replace("+00:00", "Z")
        if event_cutoffs and event_cutoffs != {(knowledge_cutoff, valid_cutoff)}:
            raise ValueError("event bitemporal cutoffs differ from the requested feature cutoffs")
    elif len(event_cutoffs) == 1:
        knowledge_cutoff, valid_cutoff = next(iter(event_cutoffs))
        knowledge_cutoff = _utc(knowledge_cutoff, "knowledge_time_utc").isoformat(
            timespec="microseconds",
        ).replace("+00:00", "Z")
        valid_cutoff = _utc(valid_cutoff, "valid_time_utc").isoformat(
            timespec="microseconds",
        ).replace("+00:00", "Z")
    else:
        raise ValueError("nonempty training history requires one explicit bitemporal cutoff pair")
    knowledge_time = _utc(knowledge_cutoff, "knowledge_time_utc")
    _utc(valid_cutoff, "valid_time_utc")
    for row in ordered:
        if _utc(str(row["recorded_at_utc"]), "recorded_at_utc") > knowledge_time:
            raise PermissionError("training history contains an event newer than its knowledge cutoff")
        calculated_status = temporal_status(
            row, knowledge_time_utc=knowledge_cutoff, valid_time_utc=valid_cutoff,
        )
        supplied_status = row.get("temporal_status")
        if supplied_status is not None and supplied_status != calculated_status:
            raise ValueError("training-history temporal status differs from its bitemporal cutoffs")

    state_rows: list[tuple[float, ...]] = []
    event_rows: list[tuple[float, ...]] = []
    relation_ids: list[int] = []
    time_features: list[float] = []
    counters = {name: 0 for name in ("batch_read", "optimizer_update_started",
                                      "optimizer_update_committed", "checkpoint_saved",
                                      "recovery_action_recorded", "randomized_batch_selected")}
    validities: list[float] = []
    first_time = times[0]
    normalizer = float(max_events)
    for index, (row, timestamp) in enumerate(zip(ordered, times, strict=True), start=1):
        event_type = str(row["event_type"])
        if event_type in counters:
            counters[event_type] += 1
        validity_status = temporal_status(
            row, knowledge_time_utc=knowledge_cutoff, valid_time_utc=valid_cutoff,
        )
        validity = _VALIDITY_WEIGHT.get(validity_status, 0.0)
        validities.append(validity)
        cumulative = len(validities)
        state_rows.append((
            min(1.0, counters["batch_read"] / normalizer),
            min(1.0, counters["optimizer_update_started"] / normalizer),
            min(1.0, counters["optimizer_update_committed"] / normalizer),
            min(1.0, counters["checkpoint_saved"] / normalizer),
            min(1.0, counters["recovery_action_recorded"] / normalizer),
            min(1.0, counters["randomized_batch_selected"] / normalizer),
            validity,
            sum(validities) / cumulative,
        ))
        group = _EVENT_GROUPS[event_type]
        one_hot = [0.0] * 8
        one_hot[group - 1] = 1.0
        event_rows.append(tuple(one_hot))
        relation_ids.append(group)
        elapsed = max(0.0, (timestamp - first_time).total_seconds())
        time_features.append(min(1.0, elapsed / _FIVE_YEARS_SECONDS))

    start = max(0, len(ordered) - max_events)
    retained = ordered[start:]
    return EncodedTrainingHistory(
        state_history=tuple(state_rows[start:]),
        event_features=tuple(event_rows[start:]),
        event_relation_ids=tuple(relation_ids[start:]),
        event_time_features=tuple(time_features[start:]),
        event_mask=tuple(True for _ in retained),
        history_status="history_available",
        event_count=len(ordered),
        truncated=start > 0,
        feature_schema_sha256=_SCHEMA_SHA256,
        included_event_ids=tuple(str(row["event_id"]) for row in retained),
        included_event_sha256s=tuple(str(row["payload_sha256"]) for row in retained),
        knowledge_time_utc=knowledge_cutoff,
        valid_time_utc=valid_cutoff,
    )


__all__ = [
    "EncodedTrainingHistory", "encode_training_history", "read_training_history",
    "training_history_feature_schema_sha256",
]
