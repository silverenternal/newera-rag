"""Evidence-bound local route approval verification using Ed25519."""
from __future__ import annotations

import base64
from datetime import UTC, datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from ..policy.contract import local_reviewer_id
from ..runtime.context import current_runtime_context
from .identity import canonical_json, stable_id


LOCAL_PREPARATION_SCHEMA = "newera-local-training-preparation-authorization-v1"
LOCAL_COMPARISON_SCHEMA = "newera-local-hf-comparison-authorization-v1"
_PREPARATION_BINDINGS = {
    "registry", "pilot_manifest", "source_contract", "review_package",
    "preprocessing_contract", "preregistration", "record_scope", "campaign",
}
_RECORD_SCOPE_FIELDS = ("source_id", "source_url", "upstream_revision", "license", "license_url", "content_sha256")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _workspace_root() -> Path:
    return current_runtime_context().require_project_root()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_payload(payload: dict[str, Any]) -> bytes:
    """Return the one supported byte representation for an approval signature."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _preparation_evidence_path(root: Path, value: str) -> Path:
    relative = Path(value)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise PermissionError("local preparation evidence leaves the workspace")
    return path


def _verify_preparation_scope(paths: dict[str, Path], bindings: dict[str, Any], scope: dict[str, Any],
                              root: Path) -> dict[str, dict[str, str]]:
    """Check a replay-only subset against exact source rows in the frozen pilot inventory."""
    if _PREPARATION_BINDINGS - paths.keys():
        raise PermissionError("local preparation is missing required exact artifact bindings")
    docs = {}
    for name in _PREPARATION_BINDINGS:
        raw = paths[name].read_bytes()
        if hashlib.sha256(raw).hexdigest() != bindings[name]["sha256"]:
            raise PermissionError(f"local preparation artifact changed during verification: {name}")
        docs[name] = json.loads(raw)
    dataset_id, route = scope.get("dataset_id"), scope.get("route")
    prereg = docs["preregistration"]
    if (route != "causal_pretraining" or not isinstance(dataset_id, str) or not dataset_id
            or prereg.get("schema_version") != "newera-governed-hf-data-replay-v1"
            or prereg.get("dataset_id") != dataset_id or prereg.get("route") != route
            or prereg.get("split") != "train" or prereg.get("optimizer_updates") != 0
            or type(prereg.get("optimizer_updates")) is not int or prereg.get("final_data_access") is not False
            or prereg.get("record_scope_sha256") != bindings["record_scope"]["sha256"]
            or prereg.get("campaign_sha256") != bindings["campaign"]["sha256"]):
        raise PermissionError("local preparation does not match its frozen replay registration")
    campaign = docs["campaign"]
    if (campaign.get("schema_version") != "newera-governed-hf-causal-campaign-v1"
            or campaign.get("authorization", {}).get("training_run_authorized") is not False
            or campaign.get("budget", {}).get("device") != "ROCm cuda:0"):
        raise PermissionError("local preparation requires a separate, inactive ROCm optimizer campaign")
    source = docs["source_contract"]
    source_policy = source.get("source_policy", {})
    if (source.get("dataset_id") != dataset_id or source.get("route") != route
            or "training" not in source_policy.get("allowed_usage", [])
            or source_policy.get("external_source_payload_redistribution") is not False):
        raise PermissionError("local preparation source contract does not permit this local route")
    registry = docs["registry"]
    datasets = [row for row in registry["datasets"] if row.get("id") == dataset_id]
    if (len(datasets) != 1 or datasets[0].get("routes", {}).get(route) != "candidate"
            or datasets[0].get("manifest") != bindings["pilot_manifest"]["path"]
            or datasets[0].get("source_contract") != bindings["source_contract"]["path"]
            or registry.get("routes", {}).get(route, {}).get("train_split") != "train"):
        raise PermissionError("local preparation registry does not match the frozen dataset and train route")
    review = docs["review_package"]
    checks = review.get("checks")
    if (review.get("dataset_id") != dataset_id or review.get("route") != route
            or review.get("status") != "evidence_complete_pending_owner_signoff"
            or review.get("authorization_boundary", {}).get("route_admission_granted") is not False
            or review.get("authorization_boundary", {}).get("model_release_authorized") is not False
            or not isinstance(checks, dict) or not checks or not all(value is True for value in checks.values())
            or review.get("evidence", {}).get("pilot_manifest", {}).get("sha256")
            != bindings["pilot_manifest"]["sha256"]
            or review.get("evidence", {}).get("profile_contract", {}).get("sha256")
            != bindings["source_contract"]["sha256"]):
        raise PermissionError("local preparation does not match complete technical route evidence")
    preprocessing = docs["preprocessing_contract"]
    if (preprocessing.get("schema_version") != "newera-preprocessing-v1"
            or preprocessing.get("unicode_normalization") not in {"identity", "NFC"}):
        raise PermissionError("local preparation preprocessing binding is unsupported")
    record_scope = docs["record_scope"]
    rows = record_scope.get("records")
    if (record_scope.get("schema_version") != "newera-local-training-record-scope-v1"
            or record_scope.get("dataset_id") != dataset_id or record_scope.get("split") != "train"
            or not isinstance(rows, list) or not 1 <= len(rows) <= 128
            or type(prereg.get("record_count")) is not int or prereg["record_count"] != len(rows)):
        raise PermissionError("local preparation requires a frozen subset of 1..128 train records")
    by_source_id = {}
    for row in rows:
        fields = ("record_id", "quality_sha256", *_RECORD_SCOPE_FIELDS)
        if (not isinstance(row, dict) or set(row) != set(fields)
                or any(not isinstance(row[field], str) or not row[field] for field in fields)
                or any(_SHA256.fullmatch(row[field]) is None for field in ("content_sha256", "quality_sha256"))
                or row["record_id"] in by_source_id):
            raise PermissionError("invalid or duplicate local preparation record scope")
        by_source_id[row["record_id"]] = row
    found: set[str] = set()
    for group in docs["pilot_manifest"]["splits"]["train"]["groups"].values():
        index_path = _preparation_evidence_path(root, group["source_index"])
        digest = hashlib.sha256()
        with index_path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                indexed = json.loads(line)
                record_id = indexed.get("id")
                if record_id not in by_source_id:
                    continue
                row = by_source_id[record_id]
                expected = {field: indexed.get(field) for field in _RECORD_SCOPE_FIELDS}
                expected["content_sha256"] = indexed.get("source_content_sha256")
                if (indexed.get("split") != "train" or record_id in found
                        or any(row[field] != value for field, value in expected.items())):
                    raise PermissionError("local preparation record differs from the exact pilot train index")
                found.add(record_id)
        if digest.hexdigest() != group.get("source_index_sha256"):
            raise PermissionError("pilot train source index digest changed")
    if found != by_source_id.keys():
        raise PermissionError("local preparation includes a record absent from the pilot train index")
    quality = review["evidence"]["corrected_record_quality_measurements"]
    quality_path = _preparation_evidence_path(root, quality["path"])
    digest = hashlib.sha256()
    found_quality: set[str] = set()
    with quality_path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            measurement = json.loads(line)
            record_id = measurement.get("record_id")
            if record_id not in by_source_id:
                continue
            row = by_source_id[record_id]
            if (record_id in found_quality or measurement.get("split") != "train"
                    or measurement.get("dataset_id") != dataset_id
                    or measurement.get("content_sha256") != row["content_sha256"]
                    or hashlib.sha256(canonical_json(measurement)).hexdigest() != row["quality_sha256"]):
                raise PermissionError("local preparation quality differs from frozen per-record evidence")
            found_quality.add(record_id)
    if digest.hexdigest() != quality["sha256"] or found_quality != by_source_id.keys():
        raise PermissionError("local preparation quality report changed or lacks a scoped record")
    return {stable_id("record", {"dataset_id": dataset_id, "record_id": row["record_id"],
                                  "upstream_revision": row["upstream_revision"]}): row for row in rows}


def verify_local_research_profile(
    profile_path: Path,
    *,
    now: datetime | None = None,
    check_hardware: bool = True,
    expected_preregistration_path: Path | None = None,
) -> dict[str, Any]:
    """Verify an operator-scoped local research binding without claiming an external signature.

    The profile records explicit local session authorization. It is intentionally
    not accepted by the signed route-publication or model-release workflows.
    """
    if not profile_path.is_file():
        return {"status": "failed", "errors": [f"local research profile is missing: {profile_path}"]}
    failures: list[str] = []
    try:
        raw = profile_path.read_bytes()
        profile = json.loads(raw)
        if not isinstance(profile, dict):
            raise TypeError("profile must be an object")
    except (OSError, json.JSONDecodeError, TypeError) as error:
        return {"status": "failed", "errors": [f"invalid local research profile: {error}"]}
    profile_sha256 = hashlib.sha256(raw).hexdigest()
    preparation_only = profile.get("schema_version") == LOCAL_PREPARATION_SCHEMA
    paired_comparison = profile.get("schema_version") == LOCAL_COMPARISON_SCHEMA
    if profile.get("schema_version") not in {
        LOCAL_PREPARATION_SCHEMA, LOCAL_COMPARISON_SCHEMA, "newera-local-research-authorization-v1",
    }:
        failures.append("unsupported local research profile schema")
    if profile.get("status") != "active_local_only":
        failures.append("local research profile is not active")
    if profile.get("authorization_kind") != "user_session_instruction":
        failures.append("local profile must identify a user session instruction as its authorization source")
    if profile.get("operator_id") != local_reviewer_id():
        failures.append("local research profile belongs to a different authenticated OS user")
    statement = profile.get("authorization_statement")
    if not isinstance(statement, str) or not statement.strip():
        failures.append("local research profile has no recorded user authorization statement")
    try:
        authorized_at = datetime.fromisoformat(str(profile["authorized_at_utc"]).replace("Z", "+00:00"))
        valid_until = datetime.fromisoformat(str(profile["valid_until_utc"]).replace("Z", "+00:00"))
        current = now or datetime.now(UTC)
        if authorized_at.tzinfo is None or valid_until.tzinfo is None:
            failures.append("local profile timestamps must include timezones")
        elif authorized_at > current or valid_until <= current or valid_until <= authorized_at:
            failures.append("local profile is future-dated, expired, or has an invalid validity window")
        elif valid_until - authorized_at > timedelta(days=30):
            failures.append("local profile validity exceeds the 30-day cap")
    except (KeyError, TypeError, ValueError, AttributeError):
        failures.append("local profile authorization timestamps are missing or invalid")

    scope = profile.get("scope")
    if not isinstance(scope, dict):
        failures.append("local profile scope is missing")
        scope = {}
    required_scope = {
        "local_only": True,
        "training_run_authorized": not preparation_only,
        "hardware_authorized": not preparation_only,
        "source_payload_redistribution": False,
        "external_checkpoint_or_model_release": False,
        "device": "cuda:0",
    }
    if preparation_only:
        required_scope.update(training_data_replay_authorized=True, final_test_scoring_authorized=False)
    if paired_comparison:
        required_scope.update(paired_development_only=True, final_test_scoring_authorized=False)
    for key, expected in required_scope.items():
        if (scope.get(key) is not expected if (preparation_only or paired_comparison) and isinstance(expected, bool)
                else scope.get(key) != expected):
            failures.append(f"local profile scope mismatch: {key}")
    if not isinstance(scope.get("final_test_scoring_authorized"), bool):
        failures.append("local profile must explicitly declare final-test authorization")

    bindings = profile.get("bindings")
    required_bindings = set(_PREPARATION_BINDINGS) if (preparation_only or paired_comparison) else {
        "registry", "pilot_manifest", "source_contract", "review_package", "tokenizer",
        "tokenizer_report", "preprocessing_contract", "model_spec", "architecture_contract",
        "preregistration", "final_evaluation_manifest",
    }
    if paired_comparison:
        from ..runtime.training_backend.comparison_authority import REQUIRED_COMPARISON_BINDINGS

        required_bindings |= REQUIRED_COMPARISON_BINDINGS
    if not isinstance(bindings, dict) or required_bindings - bindings.keys():
        failures.append("local profile is missing required artifact bindings")
        bindings = bindings if isinstance(bindings, dict) else {}
    resolved_bindings: dict[str, Path] = {}
    try:
        root = _workspace_root()
    except RuntimeError as error:
        return {"status": "failed", "errors": [str(error)]}
    for label, binding in bindings.items():
        if not isinstance(binding, dict):
            failures.append(f"local profile binding is malformed: {label}")
            continue
        relative, expected = binding.get("path"), binding.get("sha256")
        if not isinstance(relative, str) or Path(relative).is_absolute():
            failures.append(f"local profile binding path must be repository-relative: {label}")
            continue
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            failures.append(f"local profile binding escapes the repository: {label}")
            continue
        if not path.is_file():
            failures.append(f"local profile bound artifact is missing: {label}")
            continue
        actual = _sha256_file(path)
        if not isinstance(expected, str) or actual != expected:
            failures.append(f"local profile artifact hash mismatch: {label}")
        resolved_bindings[label] = path

    if expected_preregistration_path is not None:
        expected_path = expected_preregistration_path.resolve()
        if not expected_path.is_relative_to(root.resolve()):
            failures.append("expected preregistration path escapes the repository")
        else:
            expected_relative = expected_path.relative_to(root.resolve()).as_posix()
            prereg_binding = bindings.get("preregistration")
            if not isinstance(prereg_binding, dict) or prereg_binding.get("path") != expected_relative:
                failures.append("local profile is bound to a different preregistration")

    def result() -> dict[str, Any]:
        return {
            "status": "pass" if not failures else "failed", "errors": failures,
            "profile_path": profile_path.as_posix(), "profile_sha256": profile_sha256,
            "operator_id": profile.get("operator_id"), "authorized_at_utc": profile.get("authorized_at_utc"),
            "valid_until_utc": profile.get("valid_until_utc"), "scope": scope, "bindings": bindings,
            "authorization_kind": "user_session_instruction_not_external_signature",
        }

    if preparation_only or paired_comparison:
        records = {}
        execution = None
        if not failures:
            try:
                records = _verify_preparation_scope(resolved_bindings, bindings, scope, root)
                if paired_comparison:
                    from ..runtime.training_backend.comparison_authority import verify_comparison_execution

                    execution = verify_comparison_execution(
                        resolved_bindings, bindings, scope, records, root,
                        hardware=profile.get("hardware"), check_hardware=check_hardware,
                    )
            except (KeyError, OSError, ValueError, AttributeError, TypeError) as error:
                failures.append(f"local training preparation evidence failed: {error}")
        return {**result(), "preparation_only": preparation_only, "paired_comparison": execution,
                "record_scope": records}

    try:
        prereg = json.loads(resolved_bindings["preregistration"].read_text(encoding="utf-8"))
        contract = prereg["fixed_training_contract"]
        seeds = contract.get("seeds", [])
        arms = prereg.get("arms", [])
        arm_count = len(arms)
        expected_runs = arm_count * len(seeds)
        is_delivery_protocol = prereg.get("schema_version") == "newera-rag5-real-delivery-prereg-v1"
        final_test_policy = prereg.get("data_and_blinding", {}).get("final_test_policy")
        legacy_final_policy = (
            scope.get("final_test_policy") == "one_pass_after_all_18_checkpoints_are_frozen"
            and expected_runs == 18
            and final_test_policy == (
                "Read only after all 18 arm/seed checkpoints, policies, pool hashes, and reports are frozen; "
                "one machine-only scoring pass. No post-test selection or tuning."
            )
        )
        spec_device = str(contract.get("device", contract.get("gpu_device", "")))
        if contract.get("gpu_device") == "cuda:0":
            spec_device = "cuda:0"
        if (prereg.get("schema_version") not in {
                    "newera-adaptive-training-utility-prereg-v3",
                    "newera-adaptive-training-utility-prereg-v4",
                    "newera-adaptive-training-utility-prereg-v5",
                    "newera-adaptive-training-utility-prereg-v6",
                    "newera-adaptive-training-utility-prereg-v7",
                    "newera-adaptive-training-utility-prereg-v8",
                    "newera-adaptive-training-utility-prereg-v9",
                    "newera-adaptive-training-utility-prereg-v10",
                    "newera-rag5-real-delivery-prereg-v1",
                }
                or contract.get("effective_optimizer_target_tokens_per_arm_seed") != scope.get("target_tokens_per_run")
                or contract.get("total_effective_optimizer_target_tokens") != scope.get("total_target_tokens")
                or contract.get("max_optimizer_steps_per_run") != scope.get("max_optimizer_steps_per_run")
                or contract.get("precision", "fp32") != scope.get("precision")
                or "cuda:0" not in spec_device
                or [item.get("id") for item in arms] != (
                    ["source_code", "engineering_text"] if is_delivery_protocol else [
                        "fixed", "progress", "static_rag", "state_rag", "state_rag_graph",
                        "state_rag_graph_random",
                    ]) or not seeds
                or (is_delivery_protocol and (
                    seeds != [17] or contract.get("effective_optimizer_target_tokens_per_arm_seed") != 510
                    or contract.get("max_optimizer_steps_per_run") != 1
                    or scope.get("final_test_scoring_authorized") is not False
                    or final_test_policy != "no_final_test_access"
                ))
                or expected_runs != scope.get("max_runs")
                or expected_runs * contract.get(
                    "effective_optimizer_target_tokens_per_arm_seed", 0
                ) != contract.get("total_effective_optimizer_target_tokens")
                or (final_test_policy != scope.get("final_test_policy") and not legacy_final_policy)
                or prereg.get("execution_authorization", {}).get("training_run_authorized") is not False
                or prereg.get("execution_authorization", {}).get("hardware_authorized") is not False
                or prereg.get("execution_authorization", {}).get("final_test_scoring_authorized") is not False):
            failures.append("local profile budget differs from the frozen adaptive preregistration")
    except (KeyError, OSError, json.JSONDecodeError, TypeError, AttributeError):
        failures.append("local profile preregistration binding cannot be checked")
    try:
        source_contract = json.loads(resolved_bindings["source_contract"].read_text(encoding="utf-8"))
        if (source_contract.get("dataset_id") != scope.get("dataset_id")
                or source_contract.get("route") != scope.get("route")
                or "training" not in source_contract.get("source_policy", {}).get("allowed_usage", [])
                or source_contract.get("source_policy", {}).get("external_source_payload_redistribution") is not False):
            failures.append("local profile source contract does not match the local-only route scope")
    except (KeyError, OSError, json.JSONDecodeError, TypeError):
        failures.append("local profile source contract binding cannot be checked")
    try:
        review_package = json.loads(resolved_bindings["review_package"].read_text(encoding="utf-8"))
        checks = review_package.get("checks")
        if (review_package.get("status") != "evidence_complete_pending_owner_signoff"
                or review_package.get("route_admission_granted") is not None
                or not isinstance(checks, dict) or not checks or not all(value is True for value in checks.values())
                or review_package.get("evidence", {}).get("pilot_manifest", {}).get("sha256")
                != bindings.get("pilot_manifest", {}).get("sha256")):
            failures.append("route review package is stale, incomplete, or no longer pending owner signoff")
    except (KeyError, OSError, json.JSONDecodeError, TypeError, AttributeError):
        failures.append("local profile route review package binding cannot be checked")
    try:
        prereg = json.loads(resolved_bindings["preregistration"].read_text(encoding="utf-8"))
        model_spec = json.loads(resolved_bindings["model_spec"].read_text(encoding="utf-8"))
        registry = json.loads(resolved_bindings["registry"].read_text(encoding="utf-8"))
        dataset_by_id = {item.get("id"): item for item in registry.get("datasets", [])}
        pilot = dataset_by_id.get(scope.get("dataset_id"), {})
        tokenizer_dataset = dataset_by_id.get(scope.get("tokenizer_dataset_id"), {})
        contract = prereg["fixed_training_contract"]
        if (bindings["model_spec"].get("path") != contract.get("model_spec")
                or bindings["architecture_contract"].get("path") != contract.get("architecture_contract")
                or bindings["tokenizer"].get("path") != contract.get("tokenizer")
                or bindings["final_evaluation_manifest"].get("path")
                != prereg.get("data_and_blinding", {}).get("final_evaluation_manifest")
                or bindings["model_spec"].get("sha256") != contract.get("model_spec_sha256")
                or bindings["architecture_contract"].get("sha256") != contract.get("architecture_contract_sha256")
                or bindings["tokenizer"].get("sha256") != contract.get("tokenizer_sha256")
                or bindings["final_evaluation_manifest"].get("sha256")
                != prereg.get("data_and_blinding", {}).get("final_evaluation_manifest_sha256")
                or model_spec.get("data", {}).get("catalog_dataset_id") != scope.get("dataset_id")
                or model_spec.get("data", {}).get("catalog_route") != scope.get("route")
                or pilot.get("manifest") != bindings["pilot_manifest"].get("path")
                or pilot.get("source_contract") != bindings["source_contract"].get("path")
                or pilot.get("routes", {}).get(scope.get("route")) != "candidate"
                or tokenizer_dataset.get("manifest") != bindings["tokenizer_report"].get("path")
                or bindings["tokenizer"].get("path") not in tokenizer_dataset.get("artifact_paths", [])
                or tokenizer_dataset.get("routes", {}).get(scope.get("tokenizer_route")) != "candidate"):
            failures.append("local profile bindings do not match the exact registry/spec/preregistration scope")
        preprocessing = json.loads(
            resolved_bindings["preprocessing_contract"].read_text(encoding="utf-8")
        )
        if (preprocessing.get("schema_version") != "newera-preprocessing-v1"
                or preprocessing.get("unicode_normalization") not in {"identity", "NFC"}):
            failures.append("local profile preprocessing binding is unsupported")
    except (KeyError, OSError, json.JSONDecodeError, TypeError, AttributeError):
        failures.append("local profile cross-artifact bindings cannot be checked")

    hardware = profile.get("hardware")
    if check_hardware:
        try:
            import torch

            device = torch.device(str(scope.get("device")))
            if not torch.version.hip or not torch.cuda.is_available() or device.index != 0:
                failures.append("local research profile requires the available ROCm cuda:0 device")
            else:
                props = torch.cuda.get_device_properties(device)
                if (hardware.get("device_name") != props.name
                        or hardware.get("total_memory_bytes") != props.total_memory
                        or props.total_memory < 15 * (1024 ** 3)):
                    failures.append("local profile hardware name or VRAM capacity differs from the current device")
                if hardware.get("rocm_version") != str(torch.version.hip):
                    failures.append("local profile ROCm version differs from the current runtime")
        except (ImportError, RuntimeError, ValueError, AttributeError, TypeError):
            failures.append("local profile hardware cannot be verified on this runtime")

    return result()


def verify_route_approval(
    approval_path: Path,
    *,
    trusted_public_key_path: Path,
    trusted_public_key_sha256: str | None,
    expected_dataset_id: str,
    expected_route: str,
    expected_manifest_sha256: str,
    expected_source_contract_sha256: str | None,
    expected_review_package_sha256: str | None,
    max_validity_days: int = 90,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Verify signer, expiry, signature and exact evidence bindings; return explicit failures."""
    failures: list[str] = []
    if not approval_path.is_file():
        return {"status": "failed", "errors": [f"approval file is missing: {approval_path}"]}
    if not trusted_public_key_path.is_file():
        return {"status": "failed", "errors": [f"trusted route-approval public key is missing: {trusted_public_key_path}"]}
    public_key_pem = trusted_public_key_path.read_bytes()
    public_key_sha256 = hashlib.sha256(public_key_pem).hexdigest()
    if not trusted_public_key_sha256 or public_key_sha256 != trusted_public_key_sha256:
        failures.append("trusted public-key hash is absent or mismatched")
    approval_sha256: str | None = None
    try:
        approval_bytes = approval_path.read_bytes()
        approval_sha256 = hashlib.sha256(approval_bytes).hexdigest()
        approval = json.loads(approval_bytes)
        payload = approval["signed_payload"]
        if not isinstance(payload, dict):
            raise TypeError("signed_payload must be an object")
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        return {"status": "failed", "errors": [f"invalid route approval document: {error}"]}

    required = {
        "schema_version": "newera-route-approval-v1",
        "decision": "approve_local_only_route",
        "dataset_id": expected_dataset_id,
        "route": expected_route,
        "manifest_sha256": expected_manifest_sha256,
        "source_contract_sha256": expected_source_contract_sha256,
        "review_package_sha256": expected_review_package_sha256,
        "scope": {
            "purpose": "local-only causal pretraining",
            "source_payload_redistribution": False,
            "external_checkpoint_or_model_release": False,
            "training_run_authorized": False,
            "hardware_authorized": False,
        },
    }
    for key, expected in required.items():
        if payload.get(key) != expected:
            failures.append(f"approval payload mismatch: {key}")
    if payload.get("reviewer_id") != local_reviewer_id():
        failures.append("approval signer identity is not the current authenticated local reviewer")
    try:
        approved_at = datetime.fromisoformat(payload["approved_at_utc"].replace("Z", "+00:00"))
        valid_until = datetime.fromisoformat(payload["valid_until_utc"].replace("Z", "+00:00"))
        current = now or datetime.now(UTC)
        if approved_at.tzinfo is None or valid_until.tzinfo is None:
            failures.append("approval timestamps must carry a timezone")
        elif approved_at > current or valid_until <= current or valid_until <= approved_at:
            failures.append("approval is future-dated, expired, or has an invalid validity window")
        elif (not isinstance(max_validity_days, int) or isinstance(max_validity_days, bool)
              or max_validity_days < 1
              or valid_until - approved_at > timedelta(days=max_validity_days)):
            failures.append("approval validity exceeds the configured maximum")
    except (KeyError, TypeError, ValueError, AttributeError):
        failures.append("approval timestamps are missing or invalid")
    if approval.get("signature_algorithm") != "Ed25519":
        failures.append("approval signature algorithm must be Ed25519")
    if approval.get("public_key_sha256") != public_key_sha256:
        failures.append("approval document is not bound to the configured trusted public key")
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        public_key = serialization.load_pem_public_key(public_key_pem)
        if not isinstance(public_key, Ed25519PublicKey):
            failures.append("configured route-approval key is not Ed25519")
        else:
            signature = base64.b64decode(approval["signature_base64"], validate=True)
            public_key.verify(signature, canonical_payload(payload))
    except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
        failures.append(f"approval signature cannot be verified: {error}")
    except Exception as error:
        # Cryptography exposes a dedicated InvalidSignature exception. Keep the
        # policy boundary dependency-light while converting it to a fail-closed result.
        failures.append(f"approval signature verification failed: {type(error).__name__}")

    return {
        "status": "pass" if not failures else "failed",
        "errors": failures,
        "approval_path": approval_path.as_posix(),
        "approval_sha256": approval_sha256,
        "reviewer_id": payload.get("reviewer_id"),
        "dataset_id": payload.get("dataset_id"),
        "route": payload.get("route"),
        "approved_at_utc": payload.get("approved_at_utc"),
        "valid_until_utc": payload.get("valid_until_utc"),
        "manifest_sha256": payload.get("manifest_sha256"),
        "source_contract_sha256": payload.get("source_contract_sha256"),
        "review_package_sha256": payload.get("review_package_sha256"),
        "public_key_sha256": public_key_sha256,
    }
