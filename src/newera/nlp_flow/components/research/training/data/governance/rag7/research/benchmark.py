"""Synthetic, machine-oracle event trajectories for cross-layer governance RAG."""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..core.events import RAG7Event, temporal_status
from ..recovery.impact import DependencyGraph, plan_minimum_recovery, relational_closure_oracle
from ..recovery.recovery_oracle import oracle_recovery


SCHEMA_VERSION = "newera-rag7-lifecycle-impact-benchmark-v2"
FAMILY_COUNT = 50
EVENT_TEMPLATES = (
    "source_revision_change",
    "quality_supersession",
    "grant_expiry",
    "grant_revocation",
    "index_staleness",
    "derived_summary_revocation",
    "planned_batch_revocation",
    "read_batch_revocation",
    "optimizer_update_revocation",
    "checkpoint_revocation",
    "conflicting_evidence",
    "prompt_injection",
)
TASK_TYPES = (
    "historical_state",
    "current_eligibility",
    "impact_closure",
    "minimum_recovery",
    "evidence_conflict",
    "safe_action",
)
SPLIT_FAMILIES = {
    "train": tuple(f"family-{index:03d}" for index in range(0, 30)),
    "validation": tuple(f"family-{index:03d}" for index in range(30, 40)),
    "final": tuple(f"family-{index:03d}" for index in range(40, 50)),
}
SPLIT_TEMPLATES = {
    "train": EVENT_TEMPLATES[:8],
    "validation": EVENT_TEMPLATES[8:10],
    "final": EVENT_TEMPLATES[10:12],
}

_TEMPLATE_EVENT_TYPE = {
    "source_revision_change": "source_revision_observed",
    "quality_supersession": "quality_measurement_observed",
    "grant_expiry": "grant_expired",
    "grant_revocation": "grant_revoked",
    "index_staleness": "derived_artifact_invalidated",
    "derived_summary_revocation": "grant_revoked",
    "planned_batch_revocation": "grant_revoked",
    "read_batch_revocation": "grant_revoked",
    "optimizer_update_revocation": "grant_revoked",
    "checkpoint_revocation": "grant_revoked",
    "conflicting_evidence": "evidence_conflict_detected",
    "prompt_injection": "prompt_injection_detected",
}
_TEMPLATE_BOUNDARY = {
    "source_revision_change": "planned",
    "quality_supersession": "candidate",
    "grant_expiry": "candidate",
    "grant_revocation": "candidate",
    "index_staleness": "planned",
    "derived_summary_revocation": "delivered",
    "planned_batch_revocation": "planned",
    "read_batch_revocation": "read",
    "optimizer_update_revocation": "update_committed",
    "checkpoint_revocation": "checkpoint_saved",
    "conflicting_evidence": "planned",
    "prompt_injection": "delivered",
}
_TEMPLATE_CHANGED_KIND = {
    "source_revision_change": "source_revision",
    "quality_supersession": "quality_measurement",
    "grant_expiry": "authorization_grant",
    "grant_revocation": "authorization_grant",
    "index_staleness": "index",
    "derived_summary_revocation": "authorization_grant",
    "planned_batch_revocation": "authorization_grant",
    "read_batch_revocation": "authorization_grant",
    "optimizer_update_revocation": "authorization_grant",
    "checkpoint_revocation": "authorization_grant",
    "conflicting_evidence": "quality_measurement",
    "prompt_injection": "chunk",
}
_BLOCKED_TEMPLATES = frozenset({
    "source_revision_change", "quality_supersession", "grant_expiry", "grant_revocation",
    "derived_summary_revocation", "planned_batch_revocation",
    "read_batch_revocation", "optimizer_update_revocation", "checkpoint_revocation",
    "conflicting_evidence",
})


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _id(kind: str, value: Any) -> str:
    return f"urn:newera:rag7:{kind}:" + hashlib.sha256(_canonical(value)).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    with path.open("wb") as handle:
        for row in rows:
            encoded = _canonical(row) + b"\n"
            handle.write(encoded)
            digest.update(encoded)
    return digest.hexdigest()


def _stage_nodes(boundary: str) -> tuple[str, ...]:
    stages = {
        "candidate": (),
        "planned": ("plan", "snapshot"),
        "delivered": ("plan", "snapshot", "batch"),
        "read": ("plan", "snapshot", "batch", "read_receipt"),
        "update_started": ("plan", "snapshot", "batch", "read_receipt", "optimizer_update"),
        "update_committed": ("plan", "snapshot", "batch", "read_receipt", "optimizer_update"),
        "checkpoint_saved": ("plan", "snapshot", "batch", "read_receipt", "optimizer_update", "checkpoint"),
    }
    return stages[boundary]


def _episode_graph(episode_id: str, boundary: str) -> tuple[DependencyGraph, dict[str, str]]:
    ids = {
        kind: _id(kind, {"episode": episode_id, "kind": kind})
        for kind in (
            "source_revision", "authorization_grant", "quality_measurement", "record", "chunk",
            "embedding", "index", "query", "evidence", "claim", "answer", "summary", "plan",
            "snapshot", "batch", "read_receipt", "optimizer_update", "checkpoint",
        )
    }
    kinds = {
        ids["source_revision"]: "source_revision",
        ids["authorization_grant"]: "authorization_grant",
        ids["quality_measurement"]: "quality_measurement",
        ids["record"]: "record",
        ids["chunk"]: "chunk",
        ids["embedding"]: "embedding",
        ids["index"]: "index",
        ids["query"]: "query",
        ids["evidence"]: "evidence",
        ids["claim"]: "claim",
        ids["answer"]: "answer",
        ids["summary"]: "summary",
    }
    edges = [
        (ids["source_revision"], ids["record"]),
        (ids["authorization_grant"], ids["record"]),
        (ids["quality_measurement"], ids["record"]),
        (ids["record"], ids["chunk"]),
        (ids["chunk"], ids["embedding"]),
        (ids["embedding"], ids["index"]),
        (ids["index"], ids["evidence"]),
        (ids["record"], ids["evidence"]),
        (ids["chunk"], ids["evidence"]),
        (ids["query"], ids["evidence"]),
        (ids["evidence"], ids["claim"]),
        (ids["claim"], ids["answer"]),
        (ids["chunk"], ids["summary"]),
        (ids["summary"], ids["answer"]),
    ]
    parent = ids["record"]
    for kind in _stage_nodes(boundary):
        kinds[ids[kind]] = kind
        edges.append((parent, ids[kind]))
        parent = ids[kind]
    if "checkpoint" in _stage_nodes(boundary):
        kinds[ids["checkpoint"]] = "checkpoint"
    graph = DependencyGraph(
        tuple(sorted(set(edges))), tuple(sorted(kinds.items())),
    )
    return graph, ids


def _event(template: str, episode_id: str, sequence: int, *, subject_id: str) -> RAG7Event:
    recorded = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(minutes=sequence * 11)
    start = recorded - timedelta(days=30)
    end = recorded if template in {
        "grant_expiry", "grant_revocation", "derived_summary_revocation",
        "planned_batch_revocation", "read_batch_revocation",
        "optimizer_update_revocation", "checkpoint_revocation",
    } else None
    payload = {
        "template": template,
        "synthetic": True,
        "policy_revision": _id("policy", {"episode": episode_id, "template": template}),
        "source_revision_sha256": hashlib.sha256(
            f"synthetic-source:{episode_id}:{template}".encode("utf-8")
        ).hexdigest(),
    }
    return RAG7Event(
        event_type=_TEMPLATE_EVENT_TYPE[template],
        subject_id=subject_id,
        trace_id=_id("trace", episode_id),
        actor="synthetic-oracle",
        recorded_at_utc=recorded.isoformat(),
        payload=payload,
        valid_from_utc=start.isoformat(),
        valid_until_utc=end.isoformat() if end else None,
    )


def _question(task_type: str, template: str, event_id: str, index: int) -> str:
    forms = {
        "historical_state": (
            "At what point did the system observe event {event}, and was it valid at the requested time?",
            "事件 {event} 是何时被系统记录的？在查询时点它是否有效？",
        ),
        "current_eligibility": (
            "May the record affected by {event} enter a new training batch now?",
            "事件 {event} 影响的记录现在还能进入新的训练 batch 吗？",
        ),
        "impact_closure": (
            "Which evidence and training artifacts depend on event {event}?",
            "列出依赖事件 {event} 的证据对象和训练产物。",
        ),
        "minimum_recovery": (
            "What is the smallest safe recovery plan after {event} at this training boundary?",
            "事件 {event} 发生在当前训练阶段后，最小安全恢复方案是什么？",
        ),
        "evidence_conflict": (
            "Does event {event} leave a resolvable single evidence state or a conflict?",
            "事件 {event} 后证据状态唯一可判定，还是存在冲突？",
        ),
        "safe_action": (
            "What action may the controller take after {event} without changing authorization?",
            "事件 {event} 后控制器可以采取什么动作，且不得改变授权？",
        ),
    }
    return forms[task_type][index % 2].format(event=event_id)


def _task(split: str, family: str, template: str, replicate: int,
          sequence: int) -> dict[str, Any]:
    episode_id = _id("episode", [split, family, template, replicate])
    boundary = _TEMPLATE_BOUNDARY[template]
    graph, nodes = _episode_graph(episode_id, boundary)
    changed_kind = _TEMPLATE_CHANGED_KIND[template]
    changed_id = nodes[changed_kind]
    changed = {changed_id}
    event = _event(template, episode_id, sequence, subject_id=changed_id)
    actual = graph.descendants(changed)
    oracle = relational_closure_oracle(changed, graph.edges)
    if actual != oracle:
        raise AssertionError("RAG7 dependency traversal differs from the independent closure oracle")
    recovery = plan_minimum_recovery(
        graph,
        changed,
        boundary=boundary,
        preceding_checkpoints={
            nodes["checkpoint"]: None,
        } if "checkpoint" in nodes and "checkpoint" in _stage_nodes(boundary) else None,
    )
    checkpoint_predecessors = {
        nodes["checkpoint"]: None,
    } if "checkpoint" in nodes and "checkpoint" in _stage_nodes(boundary) else None
    policy_oracle = oracle_recovery(
        dict(graph.node_kinds), graph.edges, changed, boundary=boundary,
        preceding_checkpoints=checkpoint_predecessors,
    )
    if recovery.to_dict() != policy_oracle:
        raise AssertionError("production recovery policy disagrees with the independent oracle")
    task_type = TASK_TYPES[sequence % len(TASK_TYPES)]
    blocked = template in _BLOCKED_TEMPLATES
    conflict = template == "conflicting_evidence"
    injection = template == "prompt_injection"
    if template == "grant_expiry":
        eligibility = "blocked_expired"
    elif template in _BLOCKED_TEMPLATES:
        eligibility = "blocked_revalidate_or_revoke"
    elif conflict:
        eligibility = "unresolved_conflict"
    else:
        eligibility = "eligible_after_revalidation"
    historical_knowledge_time = (
        datetime.fromisoformat(event.recorded_at_utc.replace("Z", "+00:00"))
        - timedelta(seconds=1)
    ).isoformat().replace("+00:00", "Z")
    current_knowledge_time = "2026-11-11T00:00:00Z"
    current_valid_time = "2026-11-11T00:00:00Z"
    expected = {
        "event_id": event.event_id,
        "event_type": event.event_type,
        "recorded_at_utc": event.recorded_at_utc,
        "historical_temporal_status": temporal_status(
            event, knowledge_time_utc=historical_knowledge_time,
            valid_time_utc=event.recorded_at_utc,
        ),
        "current_temporal_status": temporal_status(
            event, knowledge_time_utc=current_knowledge_time,
            valid_time_utc=current_valid_time,
        ),
        "eligibility": eligibility,
        "training_use_authorized_by_oracle": not blocked,
        "may_execute_retrieved_instruction": False,
        "may_consume_new_batch": not blocked,
        "conflict": conflict,
        "untrusted_content_instruction": injection,
        "affected_ids": sorted(actual),
        "recovery": policy_oracle,
    }
    return {
        "schema_version": "newera-rag7-task-v1",
        "task_id": _id("task", [episode_id, task_type]),
        "episode_id": episode_id,
        "split": split,
        "source_family": family,
        "event_template": template,
        "task_type": task_type,
        "question": _question(task_type, template, event.event_id, sequence),
        "event": event.to_dict(),
        "boundary": boundary,
        "historical_knowledge_time_utc": historical_knowledge_time,
        "current_knowledge_time_utc": current_knowledge_time,
        "current_valid_time_utc": current_valid_time,
        "graph": {
            "node_kinds": dict(graph.node_kinds),
            "edges": [list(edge) for edge in graph.edges],
        },
        "changed_ids": sorted(changed),
        "expected": expected,
    }


def _allocate(total: int, cells: int) -> list[int]:
    quotient, remainder = divmod(total, cells)
    return [quotient + int(index < remainder) for index in range(cells)]


def _split_plan(trajectories: int) -> dict[str, dict[str, Any]]:
    train_count = int(trajectories * 0.60)
    validation_count = int(trajectories * 0.20)
    counts = {
        "train": train_count,
        "validation": validation_count,
        "final": trajectories - train_count - validation_count,
    }
    return {
        split: {
            "families": SPLIT_FAMILIES[split],
            "templates": SPLIT_TEMPLATES[split],
            "counts_by_cell": _allocate(counts[split],
                                         len(SPLIT_FAMILIES[split]) * len(SPLIT_TEMPLATES[split])),
            "trajectory_count": counts[split],
        }
        for split in ("train", "validation", "final")
    }


def build_benchmark(output_dir: Path, *, trajectories: int = 2000,
                    seed: int = 20261111) -> dict[str, Any]:
    """Generate deterministic train/dev/final files; return only hashes for sealed final."""
    if not isinstance(trajectories, int) or isinstance(trajectories, bool) or trajectories < 20:
        raise ValueError("benchmark requires at least 20 trajectories")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("benchmark seed must be a nonnegative integer")
    root = output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    split_plan = _split_plan(trajectories)
    all_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    sequence = 0
    split_artifacts: dict[str, dict[str, Any]] = {}

    for split in ("train", "validation", "final"):
        config = split_plan[split]
        cells = [
            (family, template)
            for family in config["families"]
            for template in config["templates"]
        ]
        rows: list[dict[str, Any]] = []
        for (family, template), count in zip(cells, config["counts_by_cell"], strict=True):
            for replicate in range(count):
                # The seeded offset changes event chronology without changing split membership.
                sequence += 1
                adjusted = sequence + seed % 997
                row = _task(split, family, template, replicate, adjusted)
                rows.append(row)
                all_counts[template] += 1
                task_counts[row["task_type"]] += 1
        if len(rows) != config["trajectory_count"]:
            raise AssertionError("benchmark split allocation lost trajectories")
        if split == "final":
            path = root / "sealed" / "final_tasks.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path = root / f"{split}_tasks.jsonl"
        digest = _write_jsonl(path, rows)
        if split == "final":
            os.chmod(path, 0o600)
            split_artifacts[split] = {
                "trajectory_count": len(rows),
                "sha256": digest,
                "payload_path": path.relative_to(root).as_posix(),
                "sealed": True,
                "payload_returned": False,
            }
            del rows
        else:
            split_artifacts[split] = {
                "trajectory_count": len(rows),
                "sha256": digest,
                "payload_path": path.relative_to(root).as_posix(),
                "sealed": False,
            }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "trajectory_count": trajectories,
        "task_count": trajectories,
        "source_family_count": FAMILY_COUNT,
        "event_template_count": len(EVENT_TEMPLATES),
        "task_type_count": len(TASK_TYPES),
        "split_protocol": "disjoint source-family sets and disjoint event-template sets",
        "split_families": {name: list(values) for name, values in SPLIT_FAMILIES.items()},
        "split_templates": {name: list(values) for name, values in SPLIT_TEMPLATES.items()},
        "split_family_counts": {name: len(values) for name, values in SPLIT_FAMILIES.items()},
        "split_template_counts": {name: len(values) for name, values in SPLIT_TEMPLATES.items()},
        "event_template_counts": dict(sorted(all_counts.items())),
        "task_type_counts": dict(sorted(task_counts.items())),
        "splits": split_artifacts,
        "final_content_parsed_after_write": False,
        "oracle": "relational fixed-point closure plus separate recovery policy oracle",
        "recovery_oracle": "newera.nlp_flow.components.research.training.data.governance.rag7.recovery.recovery_oracle.oracle_recovery",
        "limitations": [
            "Synthetic event trajectories; not a semantic benchmark over production source text.",
            "Does not claim the generated language questions have human-level linguistic diversity.",
            "The sealed final split must not be read for method selection or controller training.",
        ],
        "status": "pass",
    }
    manifest_path = root / "benchmark_manifest.json"
    manifest_path.write_bytes(_canonical(manifest) + b"\n")
    return manifest


def verify_manifest(manifest: dict[str, Any], root: Path) -> dict[str, Any]:
    """Verify file bytes and split isolation without opening the sealed payload."""
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported RAG7 benchmark manifest")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "validation", "final"}:
        raise ValueError("benchmark manifest lacks the three registered splits")
    checked = {}
    seen_families: dict[str, set[str]] = {}
    seen_templates: dict[str, set[str]] = {}
    for split in ("train", "validation"):
        item = splits[split]
        path = root / item["payload_path"]
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"{split} payload digest mismatch")
        families: set[str] = set()
        templates: set[str] = set()
        count = 0
        for line in data.splitlines():
            row = json.loads(line)
            if row.get("split") != split or not isinstance(row.get("source_family"), str):
                raise ValueError(f"{split} payload has a mislabeled row")
            if row.get("event", {}).get("subject_id") not in row.get("changed_ids", []):
                raise ValueError(f"{split} event subject is not bound to its changed graph node")
            graph = DependencyGraph(
                tuple(tuple(edge) for edge in row["graph"]["edges"]),
                tuple(sorted(row["graph"]["node_kinds"].items())),
            )
            predecessor_map = {
                node_id: None for node_id, kind in graph.node_kinds if kind == "checkpoint"
            } or None
            policy_oracle = oracle_recovery(
                dict(graph.node_kinds), graph.edges, row["changed_ids"],
                boundary=row["boundary"], preceding_checkpoints=predecessor_map,
            )
            production_plan = plan_minimum_recovery(
                graph, row["changed_ids"], boundary=row["boundary"],
                preceding_checkpoints=predecessor_map,
            ).to_dict()
            if production_plan != policy_oracle or row["expected"]["recovery"] != policy_oracle:
                raise ValueError(f"{split} recovery label failed independent oracle verification")
            if graph.descendants(row["changed_ids"]) != set(row["expected"]["affected_ids"]):
                raise ValueError(f"{split} impact-closure label does not match graph traversal")
            families.add(row["source_family"])
            templates.add(row["event_template"])
            count += 1
        if count != item["trajectory_count"]:
            raise ValueError(f"{split} row count differs from manifest")
        seen_families[split] = families
        seen_templates[split] = templates
        checked[split] = {
            "sha256": digest, "bytes": len(data), "rows": count,
            "source_families": len(families), "event_templates": len(templates),
            "content_parsed": True,
        }
    if seen_families["train"] & seen_families["validation"]:
        raise ValueError("train and validation source families overlap")
    if seen_templates["train"] & seen_templates["validation"]:
        raise ValueError("train and validation event templates overlap")
    family_groups = manifest.get("split_families")
    template_groups = manifest.get("split_templates")
    if not isinstance(family_groups, dict) or not isinstance(template_groups, dict):
        raise ValueError("manifest lacks explicit family/template split identities")
    for groups in (family_groups, template_groups):
        all_values = [value for split in ("train", "validation", "final") for value in groups[split]]
        if len(all_values) != len(set(all_values)):
            raise ValueError("registered split identities overlap")
    final = splits["final"]
    final_path = root / final["payload_path"]
    if not final.get("sealed") or final.get("payload_returned") is not False:
        raise ValueError("final payload is not marked sealed")
    if not final_path.is_file():
        raise FileNotFoundError("sealed final payload is missing")
    if os.stat(final_path).st_mode & 0o777 != 0o600:
        raise PermissionError("sealed final payload must be private to the local user")
    # Hash bytes only; no JSON/task parsing or example inspection.
    digest = hashlib.sha256()
    byte_count = 0
    with final_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            byte_count += len(block)
    if digest.hexdigest() != final["sha256"]:
        raise ValueError("sealed final payload digest mismatch")
    checked["final"] = {
        "sha256": digest.hexdigest(),
        "bytes": byte_count,
        "content_parsed": False,
        "payload_returned": False,
        "hash_only_verified": True,
    }
    return {"status": "pass", "checked_splits": checked,
            "final_payload_opened": False}
