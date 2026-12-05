"""Freshness fingerprints for registry, manifests, evidence, and retrieval code."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .identity import canonical_json, stable_id
from ..runtime.context import current_runtime_context


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _manager(manager_path: Path):
    spec = importlib.util.spec_from_file_location("governance_snapshot_catalog_manager", manager_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("catalog manager is unavailable")
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _should_fingerprint_evidence(dataset: dict[str, Any], evidence: dict[str, Any]) -> bool:
    """Avoid a pending human-review report creating a snapshot/query hash cycle.

    The registry's candidate state and expected qualification status remain in the
    snapshot. Once a route is approved, its qualification report is fingerprinted.
    """
    pending_candidate_qualification = (
        evidence.get("gate") == "qualification"
        and any(state == "candidate" for state in dataset.get("routes", {}).values())
    )
    return not pending_candidate_qualification


def _training_spec_paths(inventory: dict[str, Any]) -> set[str]:
    """Return every discovered experiment contract path for snapshot binding."""
    training_specs = inventory.get("training_specs", {})
    entries = training_specs.get("entries", []) if isinstance(training_specs, dict) else []
    if not isinstance(entries, list):
        raise RuntimeError("catalog training_specs.entries is not a list")
    paths: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise RuntimeError("catalog has a training spec without a path")
        paths.add(entry["path"])
    return paths


def _workspace_relative(root: Path, path: Path) -> str:
    context = current_runtime_context()
    configured_root = context.project_root or context.resource_root
    if root.resolve() == configured_root.resolve():
        return context.relative_project_path(path)
    try:
        return path.resolve(strict=True).relative_to(root.resolve(strict=True)).as_posix()
    except ValueError as error:
        raise RuntimeError("legacy snapshot format cannot bind data artifacts outside the workspace") from error


def _route_snapshot_fingerprint(route: dict[str, Any]) -> str:
    """Hash route state without transient reasons attached to withheld candidates.

    Candidate qualification reports are intentionally excluded from snapshot
    dependencies to avoid a review-package/snapshot cycle. Their validation
    messages must also be excluded from the route digest: the candidate state
    already makes the route ineligible, while the exact review package remains
    separately bound by its evidence and any eventual signed approval.
    """
    normalized = json.loads(canonical_json(route))
    withheld = normalized.get("withheld")
    if isinstance(withheld, list):
        for item in withheld:
            if isinstance(item, dict) and item.get("route_state") == "candidate":
                item.pop("reasons", None)
    return hashlib.sha256(canonical_json(normalized)).hexdigest()


def _external_code_fingerprint(root: Path) -> dict[str, Any]:
    """Bind a local integration checkout to both its Git base and dirty-tree bytes."""
    root = root.resolve()
    pyfiles = sorted((root / "epsilongraph").rglob("*.py"))
    digest = hashlib.sha256()
    for file in pyfiles:
        digest.update(file.relative_to(root).as_posix().encode() + b"\0")
        digest.update(file.read_bytes() + b"\0")
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
                                check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"cannot fingerprint external source checkout: {root}") from error
    license_path = root / "LICENSE"
    return {"root": str(root), "git_commit": commit,
            "working_tree_dirty": bool(status),
            "working_tree_status_sha256": hashlib.sha256(status.encode()).hexdigest(),
            "python_tree_sha256": digest.hexdigest(), "python_files": len(pyfiles),
            "license_sha256": sha256_file(license_path) if license_path.is_file() else None}


def current_snapshot(
    *,
    kgraph_root: Path | None = None,
    local_authorization_profile: Path | None = None,
    registry_path: Path | None = None,
    database_path: Path | None = None,
) -> dict[str, Any]:
    """Rebuild catalog and hash every policy/evidence/index dependency."""
    context = current_runtime_context()
    root = context.require_project_root()
    registry = context.registry_path if registry_path is None else Path(registry_path).resolve(strict=True)
    model_config_path = context.resolve_project_path("project/configs/data/governance_rag_models.json")
    access_policy_name = context.relative_project_path(context.access_policy_path)
    default_database = context.data_root / "training_data_catalog/governance.sqlite"
    governance_db = default_database if database_path is None else Path(database_path).resolve(strict=True)
    manager = _manager(context.resolve_project_path("project/scripts/data/manage_training_data.py"))
    profile_digest = None
    if local_authorization_profile is not None:
        local_authorization_profile = Path(local_authorization_profile)
        if local_authorization_profile.is_symlink() or not local_authorization_profile.is_file():
            raise PermissionError("snapshot authorization profile requires a regular non-symlink file")
        profile_digest = sha256_file(local_authorization_profile)
    inventory, routes, errors = manager.build_catalog(
        registry, verify_hashes=False, local_authorization_profile=local_authorization_profile,
    )
    if errors:
        raise RuntimeError(f"catalog integrity failed: {errors[:12]}")
    # The service snapshot binds the live authorization/retrieval path and its
    # data evidence. Research notes, test files, audit report builders, and
    # unrelated training experiments are packaged separately; editing them must
    # not take the already-built local retrieval service offline.
    paths: set[str] = {
        context.relative_project_path(registry),
        "project/scripts/data/manage_training_data.py",
        "project/scripts/data/corpus/query_governance_graph.py",
        "project/scripts/data/corpus/export_governance_epsilongraph.py",
        "project/scripts/data/corpus/governance_rag.py",
        "project/scripts/data/corpus/governance_tools.py",
        "project/scripts/data/corpus/rag7/query_grounded_governance.py",
        "project/scripts/data/corpus/governance_snapshot.py",
        "project/scripts/data/corpus/ingest_governance_records.py",
        "project/scripts/data/corpus/issue_local_research_authorization.py",
        "project/scripts/data/corpus/governance/manage_route_approval.py",
        access_policy_name,
        "project/configs/data/governance_route_approval.json",
        "project/configs/data/governance_operations_policy.json",
        model_config_path.relative_to(root).as_posix(),
        "project/configs/data/corpus/pilots/nlp_code_engineering_preprocessing_v1.json",
    }
    code_root = Path(__file__).resolve().parents[1]
    paths.update(context.relative_project_path(path) for path in code_root.rglob("*.py"))
    paths.update(_training_spec_paths(inventory))
    reproducibility = governance_db.parent / "reproducibility"
    machine_gold_audit = governance_db.parent / "audits/governance_eval_machine_gold_v1/report.json"
    if machine_gold_audit.is_file():
        paths.add(_workspace_relative(root, machine_gold_audit))
    opencodeinstruct_audit = governance_db.parent / "audits/opencodeinstruct_sft_quality_v2/report.json"
    if opencodeinstruct_audit.is_file():
        paths.add(_workspace_relative(root, opencodeinstruct_audit))
    for artifact in ("epsilongraph-source.tar.gz", "epsilongraph-source-manifest.json"):
        candidate = reproducibility / artifact
        if candidate.is_file():
            paths.add(_workspace_relative(root, candidate))
    for dataset in inventory["datasets"]:
        for field in ("manifest", "source_contract"):
            item = dataset.get(field)
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                paths.add(item["path"])
        for evidence in dataset.get("gate_evidence", []):
            if (isinstance(evidence.get("path"), str)
                    and _should_fingerprint_evidence(dataset, evidence)):
                paths.add(evidence["path"])
        approval = dataset.get("route_approval")
        if isinstance(approval, dict) and isinstance(approval.get("path"), str):
            paths.add(approval["path"])
    approval_policy = json.loads(
        context.resolve_project_path("project/configs/data/governance_route_approval.json")
        .read_text(encoding="utf-8")
    )
    trusted_key_path = approval_policy.get("trusted_public_key_path")
    if isinstance(trusted_key_path, str) and trusted_key_path:
        paths.add(trusted_key_path)
    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    for model in model_config.values():
        if not isinstance(model, dict) or not isinstance(model.get("local_path"), str):
            continue
        directory = context.resolve_project_path(model["local_path"], field="model dependency")
        if directory.is_dir():
            weight = directory / "model.safetensors"
            expected_weight_hash = model.get("weight_sha256")
            if weight.is_file() and expected_weight_hash and sha256_file(weight) != expected_weight_hash:
                raise RuntimeError(f"pinned model weight hash mismatch: {model['repo_id']}")
            paths.update(path.relative_to(root).as_posix() for path in directory.rglob("*")
                         if path.is_file() and ".cache" not in path.relative_to(directory).parts)
        else:
            paths.add(model["local_path"].rstrip("/"))
    dependencies = []
    db_state: dict[str, Any] = {"generation": 0}
    if governance_db != default_database:
        db_state["path"] = context.relative_project_path(governance_db)
    if governance_db.is_file():
        try:
            uri = f"file:{governance_db.resolve().as_posix()}?mode=ro"
            with sqlite3.connect(uri, uri=True, timeout=5) as connection:
                row = connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
                if row is None:
                    raise RuntimeError("governance database has no source generation marker")
                db_state["generation"] = int(row[0])
                for review_row in connection.execute("SELECT evidence_json FROM review_queue"):
                    for evidence in json.loads(review_row[0]):
                        evidence_path = evidence.get("path")
                        if not isinstance(evidence_path, str):
                            raise RuntimeError("review evidence reference has no local path")
                        paths.add(evidence_path)
        except sqlite3.Error as error:
            raise RuntimeError("cannot read governance source generation") from error
    for rel in sorted(paths):
        path = context.resolve_project_path(rel, field="snapshot dependency")
        dependencies.append({"path": rel, "exists": path.is_file(),
                             "sha256": sha256_file(path) if path.is_file() else None})
    external_code = None
    if kgraph_root is not None:
        external_code = _external_code_fingerprint(kgraph_root)
    core = {"schema": "newera-governance-snapshot-v4",
            "registry_sha256": inventory["registry_sha256"], "catalog_status": inventory["status"],
            "catalog_errors": inventory["errors"], "dependencies": dependencies,
            "governance_database": db_state,
            "routes": {key: {"status": value["status"],
                              "eligible_dataset_ids": sorted(value.get("eligible_dataset_ids", [])),
                              "route_sha256": _route_snapshot_fingerprint(value)}
                       for key, value in sorted(routes.items())},
            "external_code": external_code,
            "implementation_binding": context.implementation_binding()}
    if local_authorization_profile is not None:
        if sha256_file(local_authorization_profile) != profile_digest:
            raise PermissionError("local authorization profile changed while building the governance snapshot")
        core["local_authorization_profile_sha256"] = profile_digest
    return {**core, "snapshot_id": stable_id("snapshot", core),
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds")}


def check_snapshot(
    snapshot: dict[str, Any], *, kgraph_root: Path | None = None,
    current: dict[str, Any] | None = None,
    local_authorization_profile: Path | None = None,
    registry_path: Path | None = None,
    database_path: Path | None = None,
) -> dict[str, Any]:
    """Compare a published snapshot with current inputs, accepting a prebuilt view.

    Callers that already built the current view can pass it here to avoid hashing
    model and evidence artifacts twice in one request.
    """
    current = current if current is not None else current_snapshot(
        kgraph_root=kgraph_root, local_authorization_profile=local_authorization_profile,
        registry_path=registry_path, database_path=database_path,
    )
    stale = snapshot.get("snapshot_id") != current["snapshot_id"]
    return {"status": "stale" if stale else "fresh", "expected": current["snapshot_id"],
            "observed": snapshot.get("snapshot_id"),
            "changed_dependencies": _changed(snapshot.get("dependencies", []), current["dependencies"])}


def _changed(old: list[dict], new: list[dict]) -> list[str]:
    a = {item["path"]: (item.get("exists"), item.get("sha256")) for item in old}
    b = {item["path"]: (item.get("exists"), item.get("sha256")) for item in new}
    return sorted(path for path in a.keys() | b.keys() if a.get(path) != b.get(path))


def write_snapshot(
    path: Path, *, kgraph_root: Path | None = None, local_authorization_profile: Path | None = None,
    registry_path: Path | None = None, database_path: Path | None = None,
) -> dict[str, Any]:
    payload = current_snapshot(
        kgraph_root=kgraph_root, local_authorization_profile=local_authorization_profile,
        registry_path=registry_path, database_path=database_path,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return payload
