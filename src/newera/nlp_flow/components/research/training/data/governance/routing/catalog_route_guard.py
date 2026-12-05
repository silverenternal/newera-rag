"""Fail-closed validation for local training-data catalog routes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from ..runtime.context import current_runtime_context

_PATH_SUFFIXES = {
    ".arrow",
    ".bin",
    ".c",
    ".cc",
    ".ckpt",
    ".cpp",
    ".csv",
    ".h",
    ".h5",
    ".hdf5",
    ".html",
    ".ipynb",
    ".json",
    ".jsonl",
    ".md",
    ".npy",
    ".nwb",
    ".parquet",
    ".pdf",
    ".pt",
    ".py",
    ".rs",
    ".safetensors",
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
_CANONICAL_REGISTRY_PATH = "project/configs/data/training_data_registry.json"
_CATALOG_MANAGERS: dict[Path, ModuleType] = {}


def _runtime_root(root: Path | None = None) -> Path:
    if root is not None:
        resolved = Path(root).resolve(strict=True)
        if not resolved.is_dir():
            raise NotADirectoryError(resolved)
        return resolved
    return current_runtime_context().require_project_root()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_repo_path(value: str, *, context: str, root: Path | None = None) -> Path:
    root = _runtime_root(root)
    candidate = Path(value)
    resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{context} escapes the repository: {value}") from error
    return resolved


def _audit_tokenizer_binding(
    tokenizer_path_text: str,
    embedded_inputs: list[dict[str, Any]],
    *,
    current_routes: dict[str, dict[str, Any]],
    local_profile: dict[str, Any] | None,
    routes_dir: Path,
    root: Path,
) -> dict[str, Any]:
    """Bind a model tokenizer to either its data route or an explicitly scoped fit route."""
    tokenizer_path = _resolve_repo_path(tokenizer_path_text, context="training tokenizer", root=root)
    data_candidates = [item for item in embedded_inputs if item.get("manifest_pointer") == "/tokenizer"]
    if len(data_candidates) > 1:
        raise RuntimeError("approved data route contains multiple tokenizer artifacts")
    data_input = data_candidates[0] if data_candidates else None

    if data_input is not None:
        data_path = _resolve_repo_path(str(data_input.get("path")), context="route tokenizer", root=root)
        if data_path != tokenizer_path:
            raise RuntimeError("configured tokenizer differs from the approved route artifact")
        actual_sha256 = _sha256_file(tokenizer_path)
        expected_sha256 = data_input.get("expected_sha256")
        route_sha256 = data_input.get("actual_sha256")
        if expected_sha256 and route_sha256 and expected_sha256 == route_sha256 == actual_sha256:
            return {"path": data_input["path"], "sha256": actual_sha256,
                    "binding_route": "data_route"}
        if expected_sha256 and expected_sha256 != actual_sha256:
            raise RuntimeError("tokenizer hash differs from the data route manifest")
    else:
        actual_sha256 = _sha256_file(tokenizer_path)

    if local_profile is None:
        raise RuntimeError("approved route must bind exactly one tokenizer artifact with a verifiable hash")
    scope = local_profile.get("scope", {})
    tokenizer_route_id = scope.get("tokenizer_route")
    tokenizer_dataset_id = scope.get("tokenizer_dataset_id")
    if not isinstance(tokenizer_route_id, str) or not isinstance(tokenizer_dataset_id, str):
        raise PermissionError("local profile does not bind a separate tokenizer fitting route")
    tokenizer_route = current_routes.get(tokenizer_route_id)
    if (not isinstance(tokenizer_route, dict)
            or tokenizer_route.get("catalog_status") != "pass"
            or tokenizer_route.get("status") not in {"ready", "ready_local_only"}
            or tokenizer_dataset_id not in tokenizer_route.get("eligible_dataset_ids", [])
            or tokenizer_route.get("constraints", {}).get("tokenizer_artifact_only") is not True):
        raise PermissionError("the profile-bound tokenizer fitting route is not currently eligible")

    route_inputs = tokenizer_route.get("inputs", {})
    if any(route_inputs.get(bucket) for bucket in ("train", "validation", "test_final_only", "evaluation_only")):
        raise PermissionError("tokenizer fitting route must expose only its bound tokenizer artifact")
    tokenizer_inputs = [
        item for item in route_inputs.get("embedded", [])
        if item.get("dataset_id") == tokenizer_dataset_id
        and item.get("manifest_pointer") == "/tokenizer"
    ]
    if len(tokenizer_inputs) != 1:
        raise PermissionError("tokenizer fitting route must bind exactly one tokenizer artifact")
    tokenizer_input = tokenizer_inputs[0]
    if _resolve_repo_path(str(tokenizer_input.get("path")), context="approved tokenizer route artifact",
                          root=root) != tokenizer_path:
        raise PermissionError("configured tokenizer differs from the profile-bound tokenizer route")
    expected_sha256 = tokenizer_input.get("expected_sha256")
    route_sha256 = tokenizer_input.get("actual_sha256")
    if not expected_sha256 or expected_sha256 != route_sha256 or actual_sha256 != expected_sha256:
        raise RuntimeError("tokenizer hash differs from the approved tokenizer fitting route")
    if data_input is not None:
        data_expected = data_input.get("expected_sha256")
        if data_expected is not None and data_expected != expected_sha256:
            raise RuntimeError("data and tokenizer routes bind different tokenizer hashes")

    profile_sha256 = local_profile.get("profile_sha256")
    local_binding = next((
        item.get("local_authorization") for item in route_inputs.get("embedded", [])
        if item.get("dataset_id") == tokenizer_dataset_id and item.get("local_authorization")
    ), None)
    if (not isinstance(profile_sha256, str) or not isinstance(local_binding, dict)
            or local_binding.get("profile_sha256") != profile_sha256
            or tokenizer_route.get("constraints", {}).get("local_authorization_profile_sha256") != profile_sha256):
        raise PermissionError("tokenizer fitting route is not bound to the active local profile")

    route_path = (routes_dir / f"{tokenizer_route_id}.json").resolve()
    if not route_path.is_file() or json.loads(route_path.read_text(encoding="utf-8")) != tokenizer_route:
        raise RuntimeError("profile-bound tokenizer route manifest is stale")
    return {
        "path": tokenizer_input["path"],
        "sha256": actual_sha256,
        "binding_route": tokenizer_route_id,
        "dataset_id": tokenizer_dataset_id,
        "route_manifest": route_path.relative_to(root.resolve()).as_posix(),
        "route_manifest_sha256": _sha256_file(route_path),
        "local_authorization_profile_sha256": profile_sha256,
    }


def _has_local_path_reference(value: Any, *, root: Path) -> bool:
    if isinstance(value, dict):
        return any(_has_local_path_reference(item, root=root) for item in value.values())
    if isinstance(value, list):
        return any(_has_local_path_reference(item, root=root) for item in value)
    if not isinstance(value, str) or not value:
        return False
    candidate = Path(value)
    return (
        candidate.is_absolute()
        or value.startswith((".data/", "outputs/", "project/", "./", "../"))
        or candidate.suffix.lower() in _PATH_SUFFIXES
        or (root / candidate).exists()
    )


def _local_path_references(value: Any, *, root: Path) -> list[str]:
    """Collect path-like strings so route-bound configs cannot hide extra inputs."""
    if isinstance(value, dict):
        return [
            path
            for item in value.values()
            for path in _local_path_references(item, root=root)
        ]
    if isinstance(value, list):
        return [path for item in value for path in _local_path_references(item, root=root)]
    if not isinstance(value, str) or not value:
        return []
    candidate = Path(value)
    if (
        candidate.is_absolute()
        or value.startswith((".data/", "outputs/", "project/", "./", "../"))
        or candidate.suffix.lower() in _PATH_SUFFIXES
        or (root / candidate).exists()
    ):
        return [value]
    return []


def _catalog_manager(root: Path | None = None) -> ModuleType:
    project_root = _runtime_root(root)
    cached = _CATALOG_MANAGERS.get(project_root)
    if cached is not None:
        return cached
    manager_path = project_root / "project/scripts/data/manage_training_data.py"
    module_name = "newera_training_data_catalog_manager_" + hashlib.sha256(
        str(project_root).encode("utf-8"),
    ).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(module_name, manager_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load training-data catalog manager: {manager_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _CATALOG_MANAGERS[project_root] = module
    return module


def audit_catalog_dataset_eligibility(
    route_id: str,
    dataset_id: str,
    *,
    manifest_path_text: str,
    artifact_paths: list[str],
    required_split_selectors: dict[str, str] | None = None,
    development_only: bool = False,
    root: Path | None = None,
) -> dict[str, Any]:
    """Require a dataset to be eligible in the canonical, current catalog route."""

    root = _runtime_root(root)
    if not route_id or not dataset_id or not manifest_path_text or not artifact_paths:
        raise RuntimeError("catalog eligibility requires a route, dataset, manifest, and artifacts")
    registry_path = _resolve_repo_path(
        _CANONICAL_REGISTRY_PATH, context="canonical training-data registry", root=root
    )
    manager = _catalog_manager(root)
    registry = manager.read_json(registry_path)
    _inventory, current_routes, errors = manager.build_catalog(registry_path, verify_hashes=False)
    if errors:
        raise RuntimeError(f"current training-data catalog audit failed: {errors[:8]}")
    current_route = current_routes.get(route_id)
    if current_route is None:
        raise RuntimeError(f"unknown catalog route: {route_id}")
    output_root = _resolve_repo_path(
        str(registry["output_root"]), context="catalog output root", root=root
    )
    route_path = output_root / "routes" / f"{route_id}.json"
    if not route_path.is_file():
        raise FileNotFoundError(f"training data route is missing: {route_path}")
    route = json.loads(route_path.read_text(encoding="utf-8"))
    if route != current_route:
        raise RuntimeError("catalog route is stale or differs from current evidence and artifacts")
    if route.get("catalog_status") != "pass" or route.get("status") != "ready":
        raise RuntimeError(f"training data route is not ready: {route_id}")
    if dataset_id not in route.get("eligible_dataset_ids", []):
        raise RuntimeError(f"dataset is not approved for route {route_id}: {dataset_id}")
    if development_only and route.get("constraints", {}).get("development_only") is not True:
        raise RuntimeError(f"route is not explicitly limited to development use: {route_id}")

    requested_manifest = _resolve_repo_path(
        manifest_path_text, context="dataset source manifest", root=root
    )
    requested_artifacts = {
        _resolve_repo_path(path, context="dataset artifact", root=root) for path in artifact_paths
    }
    route_inputs = [
        item
        for split_inputs in route.get("inputs", {}).values()
        for item in split_inputs
        if item.get("dataset_id") == dataset_id
    ]
    approved_manifests = {
        _resolve_repo_path(str(item["manifest"]), context="route source manifest", root=root)
        for item in route_inputs
        if isinstance(item.get("manifest"), str)
    }
    approved_artifacts = {
        _resolve_repo_path(str(item["path"]), context="route artifact", root=root)
        for item in route_inputs
        if isinstance(item.get("path"), str)
    }
    if approved_manifests != {requested_manifest}:
        raise RuntimeError("dataset source manifest differs from the approved route")
    if not requested_artifacts.issubset(approved_artifacts):
        raise RuntimeError("dataset artifacts differ from the approved route")
    selected_inputs: dict[str, dict[str, Any]] = {}
    if required_split_selectors:
        split_buckets = {
            "train": "train",
            "validation": "validation",
            "test": "test_final_only",
        }
        for split, selector in required_split_selectors.items():
            bucket = split_buckets.get(split)
            if bucket is None or not isinstance(selector, str) or not selector:
                raise RuntimeError(f"invalid required split selector: {split}={selector!r}")
            matching = [
                item
                for item in route.get("inputs", {}).get(bucket, [])
                if item.get("dataset_id") == dataset_id
                and item.get("split_selector") == selector
            ]
            if not matching:
                raise RuntimeError(
                    f"route has no {split} input with the required internal selector {selector!r}"
                )
            if not all(
                _resolve_repo_path(str(item.get("path")), context="route split artifact", root=root)
                in requested_artifacts
                for item in matching
            ):
                raise RuntimeError(f"{split} selector is bound to an unrequested artifact")
            selected_inputs[split] = {
                "selector": selector,
                "artifact_paths": sorted(
                    str(item["path"]) for item in matching
                ),
            }
        if development_only and "test" in required_split_selectors:
            raise RuntimeError("development-only training cannot consume a final test selector")
    return {
        "route": route_id,
        "dataset_id": dataset_id,
        "route_manifest": str(route_path.resolve().relative_to(root.resolve())),
        "route_manifest_sha256": _sha256_file(route_path),
        "registry": _CANONICAL_REGISTRY_PATH,
        "registry_sha256": _sha256_file(registry_path),
        "source_manifest": str(requested_manifest.resolve().relative_to(root.resolve())),
        "source_manifest_sha256": _sha256_file(requested_manifest),
        "artifact_paths": sorted(
            str(path.resolve().relative_to(root.resolve())) for path in requested_artifacts
        ),
        "split_selectors": selected_inputs,
        "development_only": development_only,
    }


def audit_catalog_route(
    data_config: dict[str, Any],
    model_config: dict[str, Any] | None = None,
    *,
    local_authorization_profile: Path | None = None,
    root: Path | None = None,
) -> dict[str, Any] | None:
    """Rebuild and validate the current route before local data enters training."""

    root = _runtime_root(root)
    route_id = data_config.get("catalog_route")
    dataset_kind = str(data_config.get("dataset", "packed_token"))
    if route_id is None:
        if dataset_kind == "balanced_pilot" or _has_local_path_reference(data_config, root=root) or _has_local_path_reference(
            model_config or {}, root=root
        ):
            raise RuntimeError("local training data requires an approved catalog_route")
        return None
    if not isinstance(route_id, str) or not route_id:
        raise RuntimeError("catalog_route must be a non-empty route ID")

    route_path_text = data_config.get("catalog_route_manifest")
    if not isinstance(route_path_text, str):
        raise RuntimeError("catalog_route_manifest is required for local training data")
    route_path = _resolve_repo_path(route_path_text, context="catalog route manifest", root=root)
    if not route_path.is_file():
        raise FileNotFoundError(f"training data route is missing: {route_path}")
    route = json.loads(route_path.read_text(encoding="utf-8"))
    if route.get("route") != route_id:
        raise RuntimeError(f"training data route ID does not match the spec: {route_id}")

    registry_text = route.get("registry")
    if registry_text != _CANONICAL_REGISTRY_PATH:
        raise RuntimeError("route must reference the canonical training-data registry")
    registry_path = _resolve_repo_path(registry_text, context="training data registry", root=root)
    manager = _catalog_manager(root)
    registry = manager.read_json(registry_path)
    expected_route_path = manager.repo_path(registry["output_root"], context="catalog output root")
    expected_route_path = expected_route_path / "routes" / f"{route_id}.json"
    if route_path.resolve() != expected_route_path.resolve():
        raise RuntimeError("catalog_route_manifest is not the registered route output")

    profile_path = None
    if local_authorization_profile is not None:
        profile_path = (local_authorization_profile if local_authorization_profile.is_absolute()
                        else root / local_authorization_profile).resolve()
    _inventory, current_routes, errors = manager.build_catalog(
        registry_path, verify_hashes=False,
        local_authorization_profile=profile_path,
    )
    if errors:
        raise RuntimeError(f"current training-data catalog audit failed: {errors[:8]}")
    current_route = current_routes.get(route_id)
    if current_route is None or route != current_route:
        raise RuntimeError("route manifest is stale or differs from the current evidence and artifact audit")
    if route.get("catalog_status") != "pass" or route.get("status") not in {"ready", "ready_local_only"}:
        raise RuntimeError(f"training data route is not ready: {route_id}")
    if route.get("constraints", {}).get("training_data_replay_only") is True:
        raise PermissionError("local preparation permits governed delivery replay only")
    if route.get("constraints", {}).get("paired_development_comparison_only") is True:
        raise PermissionError("paired development route requires the registered RAG5 comparison worker")

    dataset_id = data_config.get("catalog_dataset_id")
    if not isinstance(dataset_id, str) or dataset_id not in route.get("eligible_dataset_ids", []):
        raise RuntimeError(f"dataset is not approved for route {route_id}: {dataset_id}")
    local_binding = next((item.get("local_authorization") for bucket in route.get("inputs", {}).values()
                          for item in bucket if item.get("dataset_id") == dataset_id
                          and item.get("local_authorization")), None)
    local_profile = None
    if route.get("status") == "ready_local_only":
        if profile_path is None or local_binding is None:
            raise PermissionError("local-only route requires its matching authorization profile")
        profile = manager.verify_local_research_profile(profile_path)
        if (profile.get("status") != "pass"
                or local_binding.get("profile_sha256") != profile.get("profile_sha256")):
            raise PermissionError("local route authorization profile is stale or mismatched")
        local_profile = profile
    inputs = route.get("inputs", {})
    train_inputs = [item for item in inputs.get("train", []) if item.get("dataset_id") == dataset_id]
    validation_inputs = [item for item in inputs.get("validation", []) if item.get("dataset_id") == dataset_id]
    final_test_inputs = [item for item in inputs.get("test_final_only", []) if item.get("dataset_id") == dataset_id]
    embedded_inputs = [item for item in inputs.get("embedded", []) if item.get("dataset_id") == dataset_id]
    if not train_inputs or not validation_inputs or not final_test_inputs:
        raise RuntimeError(f"route lacks a complete train/validation/final-test split for {dataset_id}")
    if any(item.get("split") != "train" for item in train_inputs):
        raise RuntimeError("a non-train split was routed to training inputs")
    train_paths = {str(item.get("path")) for item in train_inputs}
    heldout_paths = {
        str(item.get("path")) for item in validation_inputs + final_test_inputs
    }
    if train_paths & heldout_paths:
        raise RuntimeError("a held-out artifact overlaps the route's training inputs")
    if data_config.get("test") is not None:
        raise RuntimeError("final-only test artifacts cannot be exposed to a training entrypoint")

    def configured_paths(field: str) -> list[Path] | None:
        value = data_config.get(field)
        if value is None:
            return None
        values = value if isinstance(value, list) else [value]
        if not values or not all(isinstance(item, str) for item in values):
            raise RuntimeError(f"data.{field} must be a non-empty path or path list")
        return sorted(
            (
                _resolve_repo_path(item, context=f"data.{field} artifact", root=root)
                for item in values
            ),
            key=lambda path: path.as_posix(),
        )

    def route_paths(items: list[dict[str, Any]]) -> list[Path]:
        return sorted(
            (
                _resolve_repo_path(str(item["path"]), context="approved route artifact", root=root)
                for item in items
            ),
            key=lambda path: path.as_posix(),
        )

    if dataset_kind == "balanced_pilot":
        if data_config.get("train_split", "train") != "train":
            raise RuntimeError("balanced-pilot training split must be train")
        if data_config.get("validation_split", "validation") != "validation":
            raise RuntimeError("balanced-pilot validation split must be validation")
    else:
        for field, approved_inputs in (("train", train_inputs), ("validation", validation_inputs)):
            actual = configured_paths(field)
            if actual is None or actual != route_paths(approved_inputs):
                raise RuntimeError(f"configured data.{field} paths differ from the approved route")
        configured_test = configured_paths("test")
        if configured_test is not None and configured_test != route_paths(final_test_inputs):
            raise RuntimeError("configured data.test paths differ from final-only route artifacts")

    manifest_text = data_config.get("manifest")
    if not isinstance(manifest_text, str):
        raise RuntimeError("source manifest is required for a route-bound training spec")
    manifest_path = _resolve_repo_path(manifest_text, context="source manifest", root=root)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"training data manifest is missing: {manifest_path}")
    selected_inputs = train_inputs + validation_inputs + final_test_inputs + embedded_inputs
    route_manifests = {
        _resolve_repo_path(str(item["manifest"]), context="route source manifest", root=root)
        for item in selected_inputs
    }
    if route_manifests != {manifest_path}:
        raise RuntimeError("training spec manifest does not match the approved route manifest")

    approved_local_paths = {
        _resolve_repo_path(str(item["path"]), context="approved route artifact", root=root)
        for item in inputs.get("train", [])
        + inputs.get("validation", [])
        + inputs.get("test_final_only", [])
        + inputs.get("evaluation_only", [])
        + inputs.get("embedded", [])
    }
    approved_local_paths.update({manifest_path, route_path, registry_path})
    source_contract = next(
        (item.get("source_contract") for item in selected_inputs if item.get("source_contract")),
        None,
    )
    if isinstance(source_contract, dict) and isinstance(source_contract.get("path"), str):
        approved_local_paths.add(
            _resolve_repo_path(
                source_contract["path"], context="approved route source contract", root=root
            )
        )
    all_local_paths = _local_path_references(
        {"data": data_config, "model": model_config or {}}, root=root
    )
    unbound_data_paths = sorted(
        {
            str(_resolve_repo_path(path, context="unbound data path", root=root))
            for path in all_local_paths
            if _resolve_repo_path(path, context="unbound data path", root=root)
            not in approved_local_paths
        }
    )
    if unbound_data_paths:
        raise RuntimeError(
            "training config contains local data paths outside the approved route: "
            f"{unbound_data_paths[:8]}"
        )
    source_manifest_sha256 = _sha256_file(manifest_path)
    if any(item.get("manifest_sha256") != source_manifest_sha256 for item in selected_inputs):
        raise RuntimeError("training data manifest changed after the approved route was built")

    tokenizer_path_text = (model_config or {}).get("tokenizer")
    if dataset_kind == "balanced_pilot" and not isinstance(tokenizer_path_text, str):
        raise RuntimeError("balanced-pilot specs must name the tokenizer bound by the source manifest")
    tokenizer_binding = None
    if tokenizer_path_text is not None:
        if not isinstance(tokenizer_path_text, str):
            raise RuntimeError("model.tokenizer must be a repository-relative path")
        tokenizer_binding = _audit_tokenizer_binding(
            tokenizer_path_text,
            embedded_inputs,
            current_routes=current_routes,
            local_profile=local_profile,
            routes_dir=route_path.parent,
            root=root,
        )

    return {
        "route": route_id,
        "dataset_id": dataset_id,
        "route_manifest": str(route_path.resolve().relative_to(root.resolve())),
        "route_manifest_sha256": _sha256_file(route_path),
        "registry": registry_text,
        "registry_sha256": _sha256_file(registry_path),
        "source_manifest": str(manifest_path.resolve().relative_to(root.resolve())),
        "source_manifest_sha256": source_manifest_sha256,
        "train_artifact_count": len(train_inputs),
        "validation_artifact_count": len(validation_inputs),
        "test_final_only_artifact_count": len(final_test_inputs),
        "embedded_artifact_count": len(embedded_inputs),
        "tokenizer": tokenizer_binding,
        "source_policy": route.get("constraints", {}).get("source_policy"),
        "test_split_used_for_training_or_selection": False,
        "local_authorization": local_binding,
    }


def audit_catalog_evaluation_inputs(
    dataset_id: str,
    artifact_paths: list[str],
    *,
    route_manifest_text: str = ".data/training_data_catalog/routes/evaluation_only.json",
    root: Path | None = None,
) -> dict[str, Any]:
    """Bind evaluator-only files to the current, isolated evaluation route."""
    root = _runtime_root(root)
    if not dataset_id or not artifact_paths:
        raise RuntimeError("evaluation route requires a dataset ID and artifact paths")
    route_path = _resolve_repo_path(route_manifest_text, context="evaluation route manifest", root=root)
    if not route_path.is_file():
        raise FileNotFoundError(f"evaluation route is missing: {route_path}")
    route = json.loads(route_path.read_text(encoding="utf-8"))
    if route.get("route") != "evaluation_only":
        raise RuntimeError("evaluation input must bind to the evaluation_only route")
    registry_text = route.get("registry")
    if registry_text != _CANONICAL_REGISTRY_PATH:
        raise RuntimeError("evaluation route must reference the canonical training-data registry")
    registry_path = _resolve_repo_path(registry_text, context="training data registry", root=root)
    manager = _catalog_manager(root)
    registry = manager.read_json(registry_path)
    expected_route_path = manager.repo_path(registry["output_root"], context="catalog output root")
    expected_route_path = expected_route_path / "routes" / "evaluation_only.json"
    if route_path.resolve() != expected_route_path.resolve():
        raise RuntimeError("evaluation route manifest is not the registered route output")
    _inventory, current_routes, errors = manager.build_catalog(registry_path, verify_hashes=False)
    if errors:
        raise RuntimeError(f"current training-data catalog audit failed: {errors[:8]}")
    current_route = current_routes.get("evaluation_only")
    if current_route is None or route != current_route:
        raise RuntimeError("evaluation route is stale or differs from current evidence and artifacts")
    if route.get("catalog_status") != "pass" or route.get("status") != "ready":
        raise RuntimeError("evaluation-only route is not ready")
    if dataset_id not in route.get("eligible_dataset_ids", []):
        raise RuntimeError(f"dataset is not approved for evaluation: {dataset_id}")
    inputs = [
        item
        for item in route.get("inputs", {}).get("evaluation_only", [])
        if item.get("dataset_id") == dataset_id
    ]
    approved_paths = {
        _resolve_repo_path(str(item["path"]), context="evaluation route artifact", root=root)
        for item in inputs
    }
    requested = {
        _resolve_repo_path(path, context="evaluation input artifact", root=root)
        for path in artifact_paths
    }
    if not requested or not requested.issubset(approved_paths):
        raise RuntimeError("evaluator requested a file outside the selected evaluation-only route")
    manifests = {
        _resolve_repo_path(str(item["manifest"]), context="evaluation source manifest", root=root)
        for item in inputs
    }
    if len(manifests) != 1:
        raise RuntimeError("evaluation route dataset must resolve to exactly one source manifest")
    manifest_path = next(iter(manifests))
    manifest_hash = _sha256_file(manifest_path)
    if any(item.get("manifest_sha256") != manifest_hash for item in inputs):
        raise RuntimeError("evaluation manifest changed after the route was built")
    return {
        "route": "evaluation_only",
        "dataset_id": dataset_id,
        "route_manifest": str(route_path.resolve().relative_to(root.resolve())),
        "route_manifest_sha256": _sha256_file(route_path),
        "source_manifest": str(manifest_path.resolve().relative_to(root.resolve())),
        "source_manifest_sha256": manifest_hash,
        "artifact_paths": sorted(str(path.resolve().relative_to(root.resolve())) for path in requested),
    }
