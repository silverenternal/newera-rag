"""Bind query authorization inputs to a previously validated governance snapshot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ...provenance.snapshot import _should_fingerprint_evidence, sha256_file
from ...runtime.context import current_runtime_context

FIXED_INPUTS = (
    "project/configs/data/training_data_registry.json",
    "project/configs/data/governance_access_policy.json",
    "project/configs/data/governance_route_approval.json",
    "project/configs/data/governance_operations_policy.json",
)


def capture_catalog_fence(
    root: Path, snapshot: dict[str, Any], inventory: dict[str, Any],
) -> tuple[tuple[Path, Path, bool, str | None], ...]:
    """Select catalog authorization inputs and check them against the validated snapshot."""
    dependencies = snapshot.get("dependencies")
    if not isinstance(dependencies, list):
        raise PermissionError("governance snapshot has no dependency list")
    by_path: dict[str, dict[str, Any]] = {}
    for item in dependencies:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or item["path"] in by_path:
            raise PermissionError("governance snapshot has invalid or duplicate dependencies")
        by_path[item["path"]] = item
    context = current_runtime_context()
    root = root.resolve()
    runtime_root = context.project_root or context.resource_root
    uses_runtime_context = root == runtime_root.resolve()
    if uses_runtime_context:
        registry_name = context.relative_project_path(context.registry_path)
        policy_name = context.relative_project_path(context.access_policy_path)
        paths = (set(FIXED_INPUTS)
                 - {"project/configs/data/training_data_registry.json", "project/configs/data/governance_access_policy.json"}
                 | {registry_name, policy_name})
    else:
        paths = set(FIXED_INPUTS)
    for dataset in inventory.get("datasets", []):
        for field in ("manifest", "source_contract", "route_approval", "local_review_grant",
                      "audit_source_manifest"):
            item = dataset.get(field)
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                paths.add(item["path"])
        for evidence in dataset.get("gate_evidence", []):
            if (isinstance(evidence, dict) and isinstance(evidence.get("path"), str)
                    and _should_fingerprint_evidence(dataset, evidence)):
                paths.add(evidence["path"])
    try:
        approval_name = "project/configs/data/governance_route_approval.json"
        approval_path = (context.resolve_project_path(approval_name) if uses_runtime_context
                         else root / approval_name)
        approval_entry = by_path[approval_name]
        recheck_catalog_fence(((root, approval_path.relative_to(root), approval_entry["exists"],
                                approval_entry.get("sha256")),))
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
    except (KeyError, OSError, ValueError) as exc:
        raise PermissionError("cannot bind route approval policy") from exc
    if not isinstance(approval, dict):
        raise PermissionError("route approval policy must be a JSON object")
    if isinstance(approval.get("trusted_public_key_path"), str) and approval["trusted_public_key_path"]:
        paths.add(approval["trusted_public_key_path"])
    fence = []
    for name in sorted(paths):
        entry = by_path.get(name)
        if entry is None or not isinstance(entry.get("exists"), bool):
            raise PermissionError("authorization input is not bound by the governance snapshot")
        exists, digest = entry["exists"], entry.get("sha256")
        if (exists and (not isinstance(digest, str) or len(digest) != 64)) or (not exists and digest is not None):
            raise PermissionError("governance snapshot dependency digest is invalid")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise PermissionError("authorization input escapes the repository")
        fence.append((root, relative, exists, digest))
    result = tuple(fence)
    recheck_catalog_fence(result)
    return result


def recheck_catalog_fence(fence: tuple[tuple[Path, Path, bool, str | None], ...]) -> None:
    """Fail closed when an authorization input differs from the captured bytes."""
    for root, relative, expected_exists, expected_hash in fence:
        try:
            context = current_runtime_context()
            runtime_root = context.project_root or context.resource_root
            if root.resolve() == runtime_root.resolve():
                path = context.resolve_project_path(relative, field="authorization input")
            else:
                path = (root / relative).resolve()
                if not path.is_relative_to(root):
                    raise PermissionError("authorization input escapes the repository")
            exists = path.is_file()
            digest = sha256_file(path) if exists else None
        except OSError as exc:
            raise PermissionError("cannot revalidate catalog authorization input") from exc
        if exists != expected_exists or digest != expected_hash:
            raise PermissionError("catalog authorization input changed during query")
