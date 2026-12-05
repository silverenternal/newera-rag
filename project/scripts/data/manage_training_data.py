#!/usr/bin/env python3
"""Build and audit the project-wide training-data catalog and stage routes.

The tool reads dataset manifests and metadata. It hashes bytes for approved
route artifacts but never decodes, changes, or copies dataset content, and it
never promotes a candidate automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from newera.nlp_flow.components.research.training.data.governance.runtime.context import current_runtime_context

CONTEXT = current_runtime_context()
ROOT = CONTEXT.require_project_root()
from newera.nlp_flow.components.research.training.data.governance.provenance.route_approval import (  # noqa: E402
    verify_local_research_profile,
    verify_route_approval,
)

DEFAULT_REGISTRY = CONTEXT.registry_path
ROUTE_APPROVAL_POLICY = CONTEXT.resolve_project_path("project/configs/data/governance_route_approval.json")
FILE_FIELDS = {
    "path": ("bytes", "sha256"),
    "little_endian_u32": ("data_bytes", "data_sha256"),
    "source_index": (None, "source_index_sha256"),
}
SPLIT_CONTAINERS = ("splits", "project_splits")
DATA_PATH_SUFFIXES = {
    ".arrow",
    ".bin",
    ".c",
    ".cc",
    ".cpp",
    ".csv",
    ".h",
    ".html",
    ".ipynb",
    ".json",
    ".jsonl",
    ".md",
    ".npy",
    ".parquet",
    ".pdf",
    ".pt",
    ".py",
    ".rs",
    ".rst",
    ".sh",
    ".toml",
    ".tsv",
    ".txt",
    ".u32",
    ".xml",
    ".yaml",
    ".yml",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def repo_path(value: str, *, context: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise ValueError(f"{context} must be repository-relative: {value}")
    try:
        return CONTEXT.resolve_project_path(path, field=context)
    except (ValueError, PermissionError) as error:
        raise ValueError(f"{context} escapes its configured runtime root: {value}") from error


def relative_path(path: Path) -> str:
    return CONTEXT.relative_project_path(path)


def looks_like_data_path(value: str) -> bool:
    candidate = Path(value)
    return (
        candidate.is_absolute()
        or value.startswith((".data/", "outputs/", "project/", "./", "../"))
        or candidate.suffix.lower() in DATA_PATH_SUFFIXES
        or CONTEXT.resolve_project_path(candidate).exists()
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_pointer(value: Any, pointer: str) -> Any:
    current = value
    if not pointer:
        return current
    if not pointer.startswith("/"):
        raise ValueError(f"JSON pointer must start with '/': {pointer}")
    for part in pointer[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            current = current[int(part)]
        elif isinstance(current, dict):
            current = current[part]
        else:
            raise KeyError(pointer)
    return current


def add_artifact(
    artifacts: list[dict[str, Any]],
    *,
    value: str,
    split: str,
    pointer: str,
    owner: dict[str, Any],
    path_field: str,
) -> None:
    if not value.startswith(".data/"):
        return
    byte_field, hash_field = FILE_FIELDS[path_field]
    expected_bytes = owner.get(byte_field) if byte_field else None
    expected_hash = owner.get(hash_field) if hash_field else None
    artifact = {
        "path": value,
        "split": split,
        "manifest_pointer": pointer,
        "expected_bytes": expected_bytes,
        "expected_sha256": expected_hash,
    }
    split_selector = owner.get("split_selector")
    if isinstance(split_selector, str):
        artifact["split_selector"] = split_selector
    if not any(item["path"] == value and item["split"] == split for item in artifacts):
        artifacts.append(artifact)


def collect_nested_artifacts(
    node: Any,
    *,
    split: str,
    pointer: str,
    artifacts: list[dict[str, Any]],
) -> None:
    if isinstance(node, dict):
        for field, (byte_field, hash_field) in FILE_FIELDS.items():
            value = node.get(field)
            if isinstance(value, str):
                add_artifact(
                    artifacts,
                    value=value,
                    split=split,
                    pointer=f"{pointer}/{field}",
                    owner=node,
                    path_field=field,
                )
        for key, child in node.items():
            if isinstance(child, (dict, list)):
                collect_nested_artifacts(
                    child,
                    split=split,
                    pointer=f"{pointer}/{key}",
                    artifacts=artifacts,
                )
    elif isinstance(node, list):
        for index, child in enumerate(node):
            collect_nested_artifacts(
                child,
                split=split,
                pointer=f"{pointer}/{index}",
                artifacts=artifacts,
            )


def manifest_artifacts(manifest: Any, declared_paths: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    split_summary: dict[str, Any] = {}
    if isinstance(manifest, dict):
        for container_name in SPLIT_CONTAINERS:
            container = manifest.get(container_name)
            if not isinstance(container, dict):
                continue
            for split_name, split_data in container.items():
                if not isinstance(split_data, dict):
                    continue
                split_summary[split_name] = {
                    key: split_data[key]
                    for key in ("rows", "tokens", "bytes", "characters")
                    if isinstance(split_data.get(key), (int, float))
                }
                collect_nested_artifacts(
                    split_data,
                    split=split_name,
                    pointer=f"/{container_name}/{split_name}",
                    artifacts=artifacts,
                )
        benchmark_items = manifest.get("benchmarks")
        if isinstance(benchmark_items, list):
            for index, item in enumerate(benchmark_items):
                if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                    continue
                split = str(item.get("split", "unassigned"))
                split_summary.setdefault(split, {"rows": 0})
                if isinstance(item.get("rows"), int):
                    split_summary[split]["rows"] += item["rows"]
                add_artifact(
                    artifacts,
                    value=item["path"],
                    split=split,
                    pointer=f"/benchmarks/{index}/path",
                    owner=item,
                    path_field="path",
                )
        if not split_summary and isinstance(manifest.get("dataset_path"), str):
            artifacts.append(
                {
                    "path": manifest["dataset_path"],
                    "split": "embedded",
                    "manifest_pointer": "/dataset_path",
                    "expected_bytes": manifest.get("dataset_bytes"),
                    "expected_sha256": manifest.get("dataset_sha256"),
                }
            )
        if not split_summary and isinstance(manifest.get("output_file"), str):
            artifacts.append(
                {
                    "path": manifest["output_file"],
                    "split": "embedded",
                    "manifest_pointer": "/output_file",
                    "expected_bytes": None,
                    "expected_sha256": manifest.get("output_sha256"),
                }
            )
        tokenizer_path = manifest.get("tokenizer")
        if isinstance(tokenizer_path, str) and tokenizer_path.startswith(".data/"):
            add_artifact(
                artifacts,
                value=tokenizer_path,
                split="embedded",
                pointer="/tokenizer",
                owner={"sha256": manifest.get("sha256")},
                path_field="path",
            )
    elif isinstance(manifest, list):
        for index, item in enumerate(manifest):
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                continue
            split = str(item.get("split", "unassigned"))
            split_summary.setdefault(split, {"rows": 0})
            if isinstance(item.get("rows"), int):
                split_summary[split]["rows"] += item["rows"]
            add_artifact(
                artifacts,
                value=item["path"],
                split=split,
                pointer=f"/{index}/path",
                owner=item,
                path_field="path",
            )

    for path in declared_paths:
        if not any(item["path"] == path for item in artifacts):
            artifacts.append(
                {
                    "path": path,
                    "split": "embedded",
                    "manifest_pointer": None,
                    "expected_bytes": None,
                    "expected_sha256": None,
                }
            )
    return artifacts, split_summary


def inspect_artifacts(
    artifacts: list[dict[str, Any]], verify_hashes: bool, *, hash_splits: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compatibility entry point for importable artifact inspection."""
    from newera.nlp_flow.components.research.training.data.governance.product.catalog.inventory import (
        inspect_artifacts as inspect_artifacts_impl,
    )

    return inspect_artifacts_impl(
        artifacts, verify_hashes, hash_splits=hash_splits, repo_path=repo_path,
        is_file=lambda path: path.is_file(), file_size=lambda path: path.stat().st_size, sha256_file=sha256_file,
    )


def check_evidence(dataset: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    checks: list[dict[str, Any]] = []
    problems_by_gate: dict[str, list[str]] = {}
    for evidence in dataset.get("gate_evidence", []):
        gate = evidence["gate"]
        path_text = evidence["path"]
        check: dict[str, Any] = {"gate": gate, "path": path_text, "pointer": evidence.get("pointer")}
        try:
            path = repo_path(path_text, context="gate evidence path")
            check["sha256"] = sha256_file(path) if path.is_file() else None
            if not path.is_file():
                raise FileNotFoundError(path_text)
            actual = json_pointer(read_json(path), evidence.get("pointer", ""))
            check["actual"] = actual
            if "equals" in evidence:
                okay = actual == evidence["equals"]
            elif "one_of" in evidence:
                okay = actual in evidence["one_of"]
            else:
                okay = True
            if evidence.get("verify_sha256_map"):
                if not isinstance(actual, dict):
                    raise ValueError("SHA-256 evidence map pointer did not resolve to an object")
                mismatches = []
                for relative, expected_hash in actual.items():
                    evidence_file = repo_path(relative, context="SHA-256 evidence target")
                    if not evidence_file.is_file() or sha256_file(evidence_file) != expected_hash:
                        mismatches.append(relative)
                check["sha256_map_files"] = len(actual)
                check["sha256_map_mismatches"] = mismatches
                okay = okay and not mismatches
            check["status"] = "pass" if okay else "mismatch"
            if not okay:
                problems_by_gate.setdefault(gate, []).append(
                    f"evidence mismatch: {path_text}#{evidence.get('pointer', '')}"
                )
        except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError) as error:
            check["status"] = "unavailable"
            check["error"] = str(error)
            problems_by_gate.setdefault(gate, []).append(f"evidence unavailable: {path_text}: {error}")
        checks.append(check)
    return checks, problems_by_gate


def inspect_dataset(
    dataset: dict[str, Any], verify_hashes: bool, *, hash_splits: set[str] | None = None,
) -> dict[str, Any]:
    """Compatibility entry point for the importable catalog implementation."""
    from newera.nlp_flow.components.research.training.data.governance.product.catalog.inventory import (
        inspect_dataset as inspect_dataset_impl,
    )

    return inspect_dataset_impl(
        dataset, verify_hashes, hash_splits=hash_splits, repo_path=repo_path,
        is_file=lambda path: path.is_file(), sha256_file=sha256_file, read_json=read_json,
        manifest_artifacts=manifest_artifacts, inspect_artifacts=inspect_artifacts, check_evidence=check_evidence,
    )


def route_dataset_reasons(
    dataset: dict[str, Any], inspected: dict[str, Any], route_id: str,
    route_policy: dict[str, Any], registry: dict[str, Any], *, local_authorized: bool = False,
) -> list[str]:
    """Compatibility entry point for the importable catalog route checks."""
    from newera.nlp_flow.components.research.training.data.governance.product.catalog.inventory import (
        route_dataset_reasons as route_dataset_reasons_impl,
    )

    return route_dataset_reasons_impl(
        dataset, inspected, route_id, route_policy, registry, local_authorized=local_authorized,
        repo_path=repo_path, relative_path=relative_path, read_json=read_json,
        approval_policy_path=ROUTE_APPROVAL_POLICY, verify_route_approval=verify_route_approval,
    )


def make_route(
    route_id: str,
    route_policy: dict[str, Any],
    registry: dict[str, Any],
    inspected_by_id: dict[str, dict[str, Any]],
    *,
    local_profile: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    eligible = []
    withheld = []
    errors = []
    buckets: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test_final_only": [],
        "evaluation_only": [],
        "embedded": [],
    }
    local_dataset_ids: list[str] = []
    profile_scope = (local_profile or {}).get("scope", {})
    replay_only = (local_profile or {}).get("preparation_only") is True
    matched_comparison = bool((local_profile or {}).get("paired_comparison"))
    exact_record_scope = replay_only or matched_comparison
    local_route_dataset_id = (
        profile_scope.get("dataset_id") if route_id == profile_scope.get("route") else
        profile_scope.get("tokenizer_dataset_id") if route_id == profile_scope.get("tokenizer_route") else
        None
    )
    for dataset in registry["datasets"]:
        state = dataset.get("routes", {}).get(route_id, "excluded")
        if state == "excluded":
            continue
        if local_profile is not None and local_route_dataset_id is not None \
                and dataset["id"] != local_route_dataset_id:
            withheld.append({"dataset_id": dataset["id"], "route_state": state,
                             "reasons": ["outside the exact local research profile dataset scope"]})
            continue
        inspected = inspected_by_id[dataset["id"]]
        local_authorized = bool(
            local_profile
            and local_profile.get("status") == "pass"
            and ((dataset["id"] == profile_scope.get("dataset_id")
                  and route_id == profile_scope.get("route"))
                 or (dataset["id"] == profile_scope.get("tokenizer_dataset_id")
                     and route_id == profile_scope.get("tokenizer_route")))
        )
        effective_dataset = dataset
        if local_authorized:
            effective_dataset = dict(dataset)
            effective_dataset["routes"] = {**dataset.get("routes", {}), route_id: "approved"}
            effective_dataset["gates"] = {**dataset.get("gates", {}), "qualification": "pass_local_only"}
            local_dataset_ids.append(dataset["id"])
        reasons = route_dataset_reasons(
            effective_dataset, inspected, route_id, route_policy, registry,
            local_authorized=local_authorized,
        )
        if reasons:
            withheld.append({"dataset_id": dataset["id"], "route_state": state, "reasons": reasons})
            if state in {"approved", "evaluation_only"}:
                errors.extend(f"{dataset['id']} [{route_id}]: {reason}" for reason in reasons)
            continue
        eligible.append(dataset["id"])
        if local_authorized and exact_record_scope:
            # The profile admits exact catalog records, never the pilot's token streams.
            continue
        entry = {
            "dataset_id": dataset["id"],
            "registry_route_state": state,
            "manifest": dataset["manifest"],
            "manifest_sha256": inspected["manifest"].get("sha256"),
            "source_contract": inspected.get("source_contract"),
            "gate_evidence": inspected["gate_evidence"],
            "split_summary": inspected["split_summary"],
            "task": dataset["task"],
            "redistribution": dataset.get("redistribution"),
        }
        if local_authorized:
            entry["local_authorization"] = {
                "kind": "user_session_instruction_not_external_signature",
                "profile_sha256": local_profile.get("profile_sha256"),
                "valid_until_utc": local_profile.get("valid_until_utc"),
                "local_only": True,
                "source_payload_redistribution": False,
                "external_checkpoint_or_model_release": False,
            }
        for artifact in inspected["artifacts"]:
            split = artifact["split"]
            if route_id == "evaluation_only":
                bucket = "evaluation_only"
            elif split == route_policy.get("train_split"):
                bucket = "train"
            elif split == route_policy.get("validation_split"):
                bucket = "validation"
            elif split == route_policy.get("test_split"):
                bucket = "test_final_only"
            else:
                bucket = "embedded"
            buckets[bucket].append({**entry, **artifact})
    split_totals: dict[str, dict[str, int]] = {}
    for dataset_id in eligible:
        if exact_record_scope and dataset_id in local_dataset_ids:
            split_totals["train"] = {"rows": len(local_profile["record_scope"])}
            continue
        for split, summary in inspected_by_id[dataset_id]["split_summary"].items():
            totals = split_totals.setdefault(split, {})
            for key in ("rows", "tokens", "bytes", "characters"):
                value = summary.get(key)
                if isinstance(value, (int, float)):
                    totals[key] = totals.get(key, 0) + int(value)
    route = {
        "version": "training-data-route-v1",
        "route": route_id,
        "description": route_policy["description"],
        "status": ("ready_local_only" if eligible and local_dataset_ids else
                   "ready" if eligible else "no_eligible_datasets"),
        "eligible_dataset_ids": eligible,
        "withheld": withheld,
        "totals_by_split": split_totals,
        "inputs": buckets,
        "constraints": {
            "required_gates": route_policy["required_gates"],
            "test_policy": route_policy.get("test_policy"),
            "source_policy": route_policy.get("source_policy"),
            "development_only": route_policy.get("development_only", False),
            "test_inputs_are_never_training_inputs": True,
            "route_manifest_is_metadata_only": True,
            "local_authorization_dataset_ids": sorted(local_dataset_ids),
            "local_authorization_kind": (
                "user_session_instruction_not_external_signature" if local_dataset_ids else None
            ),
            "local_authorization_profile_sha256": (
                local_profile.get("profile_sha256") if local_dataset_ids and local_profile else None
            ),
            "local_authorization_valid_until_utc": (
                local_profile.get("valid_until_utc") if local_dataset_ids and local_profile else None
            ),
            "source_payload_redistribution": False if local_dataset_ids else None,
            "external_checkpoint_or_model_release": False if local_dataset_ids else None,
            **({"training_data_replay_only": True,
                "record_scope_sha256": local_profile["bindings"]["record_scope"]["sha256"]}
               if eligible and local_dataset_ids and replay_only else {}),
            **({"paired_development_comparison_only": True,
                "record_scope_sha256": local_profile["bindings"]["record_scope"]["sha256"]}
               if eligible and local_dataset_ids and matched_comparison else {}),
            "tokenizer_artifact_only": (route_id == "tokenizer_fitting"
                                         and bool(set(local_dataset_ids) & {
                                             profile_scope.get("tokenizer_dataset_id")
                                         })),
        },
    }
    return route, errors


def discover_training_specs(
    route_catalog: dict[str, dict[str, Any]],
    datasets: list[dict[str, Any]],
    inspected_by_id: dict[str, dict[str, Any]],
    catalog_output_root: str,
) -> dict[str, Any]:
    config_root = ROOT / "project/configs"
    required_sections = {"data", "model", "optimizer", "runtime", "evaluation"}
    dataset_for_path: dict[str, str] = {}
    for dataset in datasets:
        dataset_for_path[dataset["manifest"]] = dataset["id"]
        for artifact in inspected_by_id[dataset["id"]]["artifacts"]:
            dataset_for_path[artifact["path"]] = dataset["id"]
    entries = []
    for path in sorted(config_root.rglob("*.json")):
        try:
            payload = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or not required_sections.issubset(payload):
            continue
        data = payload.get("data")
        if not isinstance(data, dict):
            continue
        data_paths = []
        missing_paths = []
        external_paths = []
        referenced_dataset_ids = set()
        for key, value in data.items():
            values = value if isinstance(value, list) else [value]
            for item in values:
                if isinstance(item, str) and looks_like_data_path(item):
                    try:
                        resolved = repo_path(item, context="training spec data path")
                        exists = resolved.is_file()
                        repository_relative = True
                    except ValueError:
                        external_paths.append(item)
                        exists = Path(item).is_file()
                        repository_relative = False
                    data_paths.append(
                        {
                            "field": key,
                            "path": item,
                            "exists": exists,
                            "repository_relative": repository_relative,
                        }
                    )
                    if not exists:
                        missing_paths.append(item)
                    dataset_id = dataset_for_path.get(item)
                    if dataset_id:
                        referenced_dataset_ids.add(dataset_id)
        model = payload.get("model")
        tokenizer_path = model.get("tokenizer") if isinstance(model, dict) else None
        if isinstance(tokenizer_path, str) and looks_like_data_path(tokenizer_path):
            try:
                resolved_tokenizer = repo_path(tokenizer_path, context="training spec tokenizer path")
                exists = resolved_tokenizer.is_file()
                repository_relative = True
            except ValueError:
                external_paths.append(tokenizer_path)
                exists = Path(tokenizer_path).is_file()
                repository_relative = False
            data_paths.append(
                {
                    "field": "model.tokenizer",
                    "path": tokenizer_path,
                    "exists": exists,
                    "repository_relative": repository_relative,
                }
            )
            if not exists:
                missing_paths.append(tokenizer_path)
            tokenizer_dataset_id = dataset_for_path.get(tokenizer_path)
            if tokenizer_dataset_id:
                referenced_dataset_ids.add(tokenizer_dataset_id)
        if isinstance(data.get("manifest"), str):
            dataset_id = dataset_for_path.get(data["manifest"])
            if dataset_id:
                referenced_dataset_ids.add(dataset_id)
        route_id = data.get("catalog_route")
        dataset_id = data.get("catalog_dataset_id")
        explicit_block_reason = data.get("catalog_blocked_reason")
        intent_value = data.get("catalog_intended_routes", [])
        if isinstance(intent_value, str):
            intended_routes = [intent_value]
        elif isinstance(intent_value, list) and all(isinstance(item, str) for item in intent_value):
            intended_routes = list(dict.fromkeys(intent_value))
        else:
            intended_routes = []
        invalid_intended_routes = sorted(set(intended_routes) - set(route_catalog))
        blockers = []
        if explicit_block_reason is not None:
            if not isinstance(explicit_block_reason, str) or not explicit_block_reason.strip():
                blockers.append("catalog_blocked_reason must be a nonempty human-readable string")
            else:
                blockers.append(f"explicitly blocked: {explicit_block_reason.strip()}")
        if external_paths:
            blockers.append(f"data references escape the repository: {sorted(set(external_paths))}")
        if invalid_intended_routes:
            blockers.append(f"unknown intended routes: {invalid_intended_routes}")
        if not route_id:
            blockers.append("catalog route metadata is missing")
            if intended_routes:
                blockers.append(
                    f"intended routes are review hints only and are not approved bindings: {intended_routes}"
                )
            if missing_paths:
                blockers.append(f"{len(set(missing_paths))} configured data files or manifests are missing")
            candidate_references = [
                item_id
                for item_id in referenced_dataset_ids
                if any(state == "candidate" for state in next(item for item in datasets if item["id"] == item_id)["routes"].values())
            ]
            if candidate_references:
                blockers.append(f"referenced candidate datasets are not route-qualified: {sorted(candidate_references)}")
            if invalid_intended_routes:
                binding_status = "invalid_intended_route"
            elif external_paths:
                binding_status = "external_data_path"
            elif missing_paths and candidate_references:
                binding_status = "blocked_missing_and_unqualified_dataset"
            elif missing_paths:
                binding_status = "blocked_missing_data"
            elif candidate_references:
                binding_status = "blocked_unqualified_dataset"
            else:
                binding_status = "unbound_requires_route_review"
        else:
            route = route_catalog.get(str(route_id))
            if invalid_intended_routes:
                binding_status = "invalid_intended_route"
            elif external_paths:
                binding_status = "external_data_path"
            elif intended_routes and route_id not in intended_routes:
                binding_status = "route_intent_mismatch"
                blockers.append(f"approved route {route_id} is not among intended routes {intended_routes}")
            elif route is None:
                binding_status = "unknown_route"
                blockers.append(f"unknown route: {route_id}")
            elif route.get("status") != "ready" or dataset_id not in route.get("eligible_dataset_ids", []):
                binding_status = "route_dataset_not_eligible"
                blockers.append(f"dataset is not eligible for route {route_id}: {dataset_id}")
            else:
                configured_route_manifest = data.get("catalog_route_manifest")
                expected_route_manifest = (
                    Path(catalog_output_root) / "routes" / f"{route_id}.json"
                ).as_posix()
                route_manifests = {
                    item.get("manifest")
                    for split_name in ("train", "validation", "test_final_only")
                    for item in route.get("inputs", {}).get(split_name, [])
                    if item.get("dataset_id") == dataset_id
                }
                configured_manifest = data.get("manifest")
                if not isinstance(configured_route_manifest, str):
                    binding_status = "route_manifest_missing"
                    blockers.append("catalog_route_manifest is required for a route-bound spec")
                elif Path(configured_route_manifest).as_posix() != expected_route_manifest:
                    binding_status = "route_manifest_mismatch"
                    blockers.append("configured route manifest does not match the selected route")
                elif configured_manifest and configured_manifest not in route_manifests:
                    binding_status = "route_manifest_mismatch"
                    blockers.append("configured source manifest differs from the selected route dataset")
                elif (data_error := configured_route_data_error(data, route, str(dataset_id))) is not None:
                    binding_status = "route_data_mismatch"
                    blockers.append(data_error)
                elif isinstance(tokenizer_path, str) and not isinstance(configured_manifest, str):
                    binding_status = "route_manifest_missing"
                    blockers.append("source manifest is required to bind the configured tokenizer")
                elif isinstance(tokenizer_path, str):
                    source_manifest = read_json(repo_path(str(configured_manifest), context="training spec manifest"))
                    approved_tokenizer = source_manifest.get("tokenizer") if isinstance(source_manifest, dict) else None
                    if tokenizer_path != approved_tokenizer:
                        binding_status = "route_manifest_mismatch"
                        blockers.append("configured tokenizer differs from the selected source manifest")
                    elif missing_paths:
                        binding_status = "blocked_missing_data"
                        blockers.append(f"{len(set(missing_paths))} configured data files or manifests are missing")
                    else:
                        binding_status = "route_bound"
                elif missing_paths:
                    binding_status = "blocked_missing_data"
                    blockers.append(f"{len(set(missing_paths))} configured data files or manifests are missing")
                else:
                    binding_status = "route_bound"
        if explicit_block_reason is not None:
            binding_status = (
                "invalid_block_reason"
                if not isinstance(explicit_block_reason, str) or not explicit_block_reason.strip()
                else "explicitly_blocked"
            )
        entries.append(
            {
                "path": relative_path(path),
                "sha256": sha256_file(path),
                "name": payload.get("name"),
                "tier": payload.get("tier"),
                "route": route_id,
                "intended_routes": intended_routes,
                "catalog_intent_status": (
                    "route_bound" if binding_status == "route_bound"
                    else "intent_only" if intended_routes
                    else "not_declared"
                ),
                "dataset_id": dataset_id,
                "referenced_dataset_ids": sorted(referenced_dataset_ids),
                "binding_status": binding_status,
                "blocking_reasons": blockers,
                "missing_data_paths": sorted(set(missing_paths)),
                "external_data_paths": sorted(set(external_paths)),
                "configured_data_paths": data_paths,
            }
        )
    counts: dict[str, int] = {}
    for entry in entries:
        state = entry["binding_status"]
        counts[state] = counts.get(state, 0) + 1
    return {
        "scope": "Tracked experiment specs under project/configs with data, model, optimizer, runtime, and evaluation sections.",
        "total": len(entries),
        "counts_by_binding_status": counts,
        "entries": entries,
        "evidence_boundary": "Discovery only. Unbound historical or exploratory specs are listed for review and are not promoted into a route.",
    }


def configured_route_data_error(
    data: dict[str, Any], route: dict[str, Any], dataset_id: str
) -> str | None:
    dataset_kind = str(data.get("dataset", "packed_token"))
    is_balanced_pilot = dataset_kind == "balanced_pilot"
    if is_balanced_pilot:
        if data.get("train_split", "train") != "train":
            return "balanced-pilot training split must be train"
        if data.get("validation_split", "validation") != "validation":
            return "balanced-pilot validation split must be validation"

    def configured_paths(field: str) -> list[str] | None:
        value = data.get(field)
        if value is None:
            return None
        values = value if isinstance(value, list) else [value]
        if not values or not all(isinstance(item, str) for item in values):
            return None
        return sorted(repo_path(item, context=f"training spec data.{field}").as_posix() for item in values)

    def approved_paths(bucket: str) -> list[str]:
        return sorted(
            repo_path(item["path"], context=f"route {bucket} artifact").as_posix()
            for item in route.get("inputs", {}).get(bucket, [])
            if item.get("dataset_id") == dataset_id
        )

    if not is_balanced_pilot:
        for field, bucket in (("train", "train"), ("validation", "validation")):
            if configured_paths(field) != approved_paths(bucket):
                return f"configured data.{field} paths differ from the approved route"
        configured_test = configured_paths("test")
        if configured_test is not None and configured_test != approved_paths("test_final_only"):
            return "configured data.test paths differ from final-only route artifacts"

    def local_paths(value: Any) -> list[str]:
        if isinstance(value, dict):
            return [path for item in value.values() for path in local_paths(item)]
        if isinstance(value, list):
            return [path for item in value for path in local_paths(item)]
        if isinstance(value, str) and looks_like_data_path(value):
            return [value]
        return []

    allowed = {
        repo_path(str(item["path"]), context="route artifact")
        for bucket in ("train", "validation", "test_final_only", "evaluation_only", "embedded")
        for item in route.get("inputs", {}).get(bucket, [])
        if item.get("dataset_id") == dataset_id
    }
    configured_manifest = data.get("manifest")
    if isinstance(configured_manifest, str):
        allowed.add(repo_path(configured_manifest, context="training spec manifest"))
    configured_route_manifest = data.get("catalog_route_manifest")
    if isinstance(configured_route_manifest, str):
        allowed.add(repo_path(configured_route_manifest, context="training route manifest"))
    registry_path = route.get("registry")
    if isinstance(registry_path, str):
        allowed.add(repo_path(registry_path, context="training data registry"))
    source_contract = next(
        (
            item.get("source_contract")
            for bucket in ("train", "validation", "test_final_only", "evaluation_only", "embedded")
            for item in route.get("inputs", {}).get(bucket, [])
            if item.get("dataset_id") == dataset_id and item.get("source_contract")
        ),
        None,
    )
    if isinstance(source_contract, dict) and isinstance(source_contract.get("path"), str):
        allowed.add(repo_path(source_contract["path"], context="route source contract"))
    extras = sorted(
        {
            str(repo_path(path, context="configured training data path"))
            for path in local_paths(data)
            if repo_path(path, context="configured training data path") not in allowed
        }
    )
    if extras:
        return f"configured data paths include files outside the approved route: {extras[:8]}"
    return None


def build_catalog(
    registry_path: Path, verify_hashes: bool, *, local_authorization_profile: Path | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[str]]:
    """Compatibility entry point for the importable catalog builder."""
    from newera.nlp_flow.components.research.training.data.governance.product.catalog.inventory import (
        build_catalog as build_catalog_impl,
    )

    return build_catalog_impl(
        registry_path, verify_hashes, local_authorization_profile=local_authorization_profile,
        root=ROOT, read_json=read_json, verify_local_research_profile=verify_local_research_profile,
        inspect_dataset=inspect_dataset, make_route=make_route, sha256_file=sha256_file,
        relative_path=relative_path, discover_training_specs=discover_training_specs,
        now_utc=lambda: datetime.now(UTC),
    )


def write_outputs(inventory: dict[str, Any], routes: dict[str, dict[str, Any]], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    route_dir = output_root / "routes"
    route_dir.mkdir(parents=True, exist_ok=True)
    for route_id, route in routes.items():
        (route_dir / f"{route_id}.json").write_text(
            json.dumps(route, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "audit"), nargs="?", default="build")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Recompute SHA-256 for every materialized data artifact; large candidates can take a long time.",
    )
    parser.add_argument(
        "--local-authorization-profile",
        type=Path,
        help="apply a verified, expiring local-only session profile without changing registry route states",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    registry_path = args.registry if args.registry.is_absolute() else ROOT / args.registry
    registry_path = registry_path.resolve()
    output_root = args.output_root
    if output_root is None:
        output_root = repo_path(read_json(registry_path)["output_root"], context="catalog output root")
    elif not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root = output_root.resolve()
    output_root.relative_to(ROOT.resolve())

    inventory, routes, errors = build_catalog(
        registry_path, args.verify_hashes,
        local_authorization_profile=args.local_authorization_profile,
    )
    write_outputs(inventory, routes, output_root)
    summary = {
        "status": inventory["status"],
        "inventory": relative_path(output_root / "inventory.json"),
        "datasets": inventory["dataset_count"],
        "training_specs": inventory["training_specs"]["counts_by_binding_status"],
        "warnings": inventory["warnings"],
        "routes": {
            route_id: {
                "status": route["status"],
                "eligible": len(route["eligible_dataset_ids"]),
                "withheld": len(route["withheld"]),
                "manifest": relative_path(output_root / "routes" / f"{route_id}.json"),
            }
            for route_id, route in routes.items()
        },
        "errors": errors,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if args.command == "audit" and errors else 0


if __name__ == "__main__":
    sys.exit(main())
