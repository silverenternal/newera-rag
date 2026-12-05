"""Deterministic governance queries over the current catalog and audit ledger."""
from __future__ import annotations

from collections import Counter
from typing import Any


def route_explanation(inventory: dict[str, Any], route_id: str,
                      dataset_id: str | None = None) -> dict[str, Any]:
    routes = inventory.get("routes", {})
    route = routes.get(route_id)
    if not isinstance(route, dict):
        return {"status": "unknown", "route_id": route_id,
                "reason": "route is absent from the current catalog"}
    eligible = set(route.get("eligible_dataset_ids", []))
    withheld = {item["dataset_id"]: item for item in route.get("withheld", [])}
    if dataset_id is None:
        return {"status": route.get("status", "unknown"), "route_id": route_id,
                "eligible_dataset_ids": sorted(eligible),
                "withheld": sorted(route.get("withheld", []), key=lambda item: item["dataset_id"]),
                "required_gates": route.get("required_gates", [])}
    dataset = next((item for item in inventory.get("datasets", []) if item.get("id") == dataset_id), None)
    if dataset is None:
        return {"status": "unknown", "route_id": route_id, "dataset_id": dataset_id,
                "reason": "dataset is absent from the current catalog"}
    if dataset_id in eligible:
        state, reasons = "eligible", []
    elif dataset_id in withheld:
        state, reasons = "withheld", withheld[dataset_id].get("reasons", [])
    else:
        state, reasons = "not_eligible", []
    return {"status": state, "route_id": route_id, "dataset_id": dataset_id,
            "reasons": reasons, "gates": dataset.get("gates", {}),
            "gate_evidence": dataset.get("gate_evidence", []),
            "registry_sha256": inventory.get("registry_sha256")}


def coverage_report(inventory: dict[str, Any]) -> dict[str, Any]:
    datasets = inventory.get("datasets", [])
    domain_counts = Counter(str(item.get("domain", "unknown")) for item in datasets)
    task_counts = Counter(str(item.get("task", "unknown")) for item in datasets)
    route_counts = {route_id: {"status": route.get("status"),
                               "eligible": len(route.get("eligible_dataset_ids", [])),
                               "withheld": len(route.get("withheld", []))}
                    for route_id, route in sorted(inventory.get("routes", {}).items())}
    gate_counts = Counter(str(state) for item in datasets for state in item.get("gates", {}).values())
    conflicts = []
    artifact_owners: dict[str, list[dict[str, str]]] = {}
    for dataset in datasets:
        evidence_by_gate: dict[str, set[str]] = {}
        for evidence in dataset.get("gate_evidence", []):
            evidence_by_gate.setdefault(str(evidence.get("gate")), set()).add(
                str(evidence.get("status", "unknown")).casefold()
            )
        for gate, declared in dataset.get("gates", {}).items():
            state = str(declared).casefold()
            evidence_states = evidence_by_gate.get(str(gate), set())
            affirmative = state.startswith("pass")
            contradictory = ((affirmative and bool(evidence_states & {"fail", "failed", "conflict"}))
                             or (state in {"fail", "failed", "conflict"}
                                 and bool(evidence_states & {"pass", "approved"})))
            if contradictory:
                conflicts.append({"dataset_id": dataset["id"], "gate": gate,
                                  "declared_state": declared,
                                  "evidence_states": sorted(evidence_states)})
        for artifact in dataset.get("artifacts", []):
            digest = artifact.get("sha256") or artifact.get("expected_sha256")
            if isinstance(digest, str) and digest:
                artifact_owners.setdefault(digest, []).append(
                    {"dataset_id": dataset["id"], "split": str(artifact.get("split", "unknown"))}
                )
    duplicate_artifacts = {digest: owners for digest, owners in sorted(artifact_owners.items())
                           if len(owners) > 1}
    return {"dataset_count": len(datasets), "domains": dict(sorted(domain_counts.items())),
            "tasks": dict(sorted(task_counts.items())), "gate_states": dict(sorted(gate_counts.items())),
            "routes": route_counts, "gate_evidence_conflicts": conflicts,
            "duplicate_artifact_hashes": duplicate_artifacts,
            "registry_sha256": inventory.get("registry_sha256"),
            "status": inventory.get("status")}


def compare_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_deps = {item["path"]: (item.get("exists"), item.get("sha256"))
                   for item in before.get("dependencies", [])}
    after_deps = {item["path"]: (item.get("exists"), item.get("sha256"))
                  for item in after.get("dependencies", [])}
    changed = sorted(path for path in before_deps.keys() | after_deps.keys()
                     if before_deps.get(path) != after_deps.get(path))
    before_routes, after_routes = before.get("routes", {}), after.get("routes", {})
    changed_routes = sorted(route for route in before_routes.keys() | after_routes.keys()
                            if before_routes.get(route) != after_routes.get(route))
    return {"status": "changed" if changed or changed_routes else "identical",
            "before_snapshot_id": before.get("snapshot_id"),
            "after_snapshot_id": after.get("snapshot_id"),
            "registry_changed": before.get("registry_sha256") != after.get("registry_sha256"),
            "changed_dependencies": changed, "changed_routes": changed_routes}
