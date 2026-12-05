#!/usr/bin/env python3
"""Prepare, sign, trust and admit the exact local causal-pretraining route decision."""
from __future__ import annotations

import argparse
import base64
from datetime import UTC, datetime, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
from newera.nlp_flow.components.research.training.data.governance.policy.contract import (  # noqa: E402
    local_reviewer_id,
)
from newera.nlp_flow.components.research.training.data.governance.provenance.route_approval import (  # noqa: E402
    canonical_payload,
    verify_route_approval,
)
from newera.nlp_flow.components.research.training.data.governance.runtime.store import (  # noqa: E402
    GovernanceStore,
)

REGISTRY_PATH = ROOT / "project/configs/data/training_data_registry.json"
POLICY_PATH = ROOT / "project/configs/data/governance_route_approval.json"
DEFAULT_DB = ROOT / ".data/training_data_catalog/governance.sqlite"
DEFAULT_UNSIGNED = ROOT / ".data/training_data_catalog/approvals/route_approval_unsigned.json"
DEFAULT_APPROVAL = ROOT / ".data/training_data_catalog/approvals/nlp_code_engineering_pilot_v5.json"
DATASET_ID = "nlp_code_engineering_pilot_v5"
ROUTE_ID = "causal_pretraining"
REQUIRED_SCOPE = {
    "purpose": "local-only causal pretraining",
    "source_payload_redistribution": False,
    "external_checkpoint_or_model_release": False,
    "training_run_authorized": False,
    "hardware_authorized": False,
}


def _manager():
    path = ROOT / "project/scripts/data/manage_training_data.py"
    spec = importlib.util.spec_from_file_location("route_approval_catalog_manager", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("training-data catalog manager is unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object at {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_path(value: str, *, label: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise ValueError(f"{label} must be repository-relative")
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT.resolve()):
        raise ValueError(f"{label} escapes the repository")
    return resolved


def current_evidence() -> dict[str, Any]:
    registry = _json(REGISTRY_PATH)
    dataset = next((item for item in registry.get("datasets", [])
                   if item.get("id") == DATASET_ID), None)
    if dataset is None:
        raise ValueError(f"registered dataset is missing: {DATASET_ID}")
    if dataset.get("routes", {}).get(ROUTE_ID) != "candidate":
        raise PermissionError("the exact route must still be a candidate before approval")
    inventory, _routes, errors = _manager().build_catalog(REGISTRY_PATH, verify_hashes=False)
    if errors:
        raise RuntimeError(f"current catalog integrity checks failed: {errors[:12]}")
    inspected = next((item for item in inventory["datasets"] if item.get("id") == DATASET_ID), None)
    if inspected is None or not inspected.get("manifest", {}).get("sha256"):
        raise ValueError("candidate manifest is absent or unreadable")
    contract = inspected.get("source_contract")
    if not isinstance(contract, dict) or not contract.get("sha256"):
        raise ValueError("candidate source contract is absent or unreadable")
    qualification = next((item for item in inspected.get("gate_evidence", [])
                          if item.get("gate") == "qualification" and item.get("status") == "pass"), None)
    if qualification is None:
        raise ValueError("candidate qualification review package evidence is not current")
    package_path = _repo_path(qualification["path"], label="review package")
    package = _json(package_path)
    checks = package.get("checks")
    if (package.get("status") != "evidence_complete_pending_owner_signoff"
            or package.get("route_admission_granted") is not None
            or not isinstance(checks, dict) or not checks or not all(value is True for value in checks.values())):
        raise PermissionError("review package must remain pending signoff with every machine check passing")
    if package.get("evidence", {}).get("pilot_manifest", {}).get("sha256") != inspected["manifest"]["sha256"]:
        raise PermissionError("review package does not bind the current pilot manifest")
    snapshot_path = ROOT / ".data/training_data_catalog/governance_snapshot.json"
    snapshot_ref = package.get("evidence", {}).get("governance_snapshot", {})
    if (not snapshot_path.is_file() or snapshot_ref.get("sha256") != _sha256(snapshot_path)):
        raise PermissionError("review package does not bind the current governance snapshot")
    from newera.nlp_flow.components.research.training.data.governance.provenance.snapshot import (
        check_snapshot,
    )

    kgraph = Path("kgraph")
    freshness = check_snapshot(_json(snapshot_path),
                               kgraph_root=kgraph if (kgraph / "epsilongraph").is_dir() else None)
    if freshness.get("status") != "fresh":
        raise PermissionError("governance snapshot is stale; rebuild snapshot and the route-review evidence package")
    return {
        "dataset": dataset,
        "manifest_sha256": inspected["manifest"]["sha256"],
        "source_contract_sha256": contract["sha256"],
        "review_package_sha256": qualification["sha256"],
        "review_package_path": qualification["path"],
        "review_package_checks": len(checks),
    }


def build_unsigned_payload(*, validity_days: int = 30,
                           now: datetime | None = None) -> dict[str, Any]:
    policy = _json(POLICY_PATH)
    maximum = policy.get("approval_validity_days_max", 90)
    if (not isinstance(validity_days, int) or isinstance(validity_days, bool)
            or validity_days < 1 or not isinstance(maximum, int)
            or validity_days > maximum):
        raise ValueError(f"validity_days must be between 1 and {maximum}")
    evidence = current_evidence()
    approved_at = now or datetime.now(UTC)
    if approved_at.tzinfo is None:
        raise ValueError("approval timestamp must include a timezone")
    approved_at = approved_at.astimezone(UTC)
    signed_payload = {
        "schema_version": "newera-route-approval-v1",
        "decision": "approve_local_only_route",
        "dataset_id": DATASET_ID,
        "route": ROUTE_ID,
        "manifest_sha256": evidence["manifest_sha256"],
        "source_contract_sha256": evidence["source_contract_sha256"],
        "review_package_sha256": evidence["review_package_sha256"],
        "reviewer_id": local_reviewer_id(),
        "approved_at_utc": approved_at.isoformat(timespec="seconds"),
        "valid_until_utc": (approved_at + timedelta(days=validity_days)).isoformat(timespec="seconds"),
        "scope": REQUIRED_SCOPE,
    }
    return {"schema_version": "newera-route-approval-unsigned-v1",
            "review_package_path": evidence["review_package_path"],
            "review_package_sha256": evidence["review_package_sha256"],
            "machine_check_count": evidence["review_package_checks"],
            "signed_payload": signed_payload}


def write_json_atomic(path: Path, value: dict[str, Any], *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if mode is not None:
        temporary.chmod(mode)
    temporary.replace(path)


def trust_public_key(public_path: Path, *, confirmed_sha256: str) -> dict[str, Any]:
    policy = _json(POLICY_PATH)
    source = public_path.resolve(strict=True)
    public_bytes = source.read_bytes()
    digest = hashlib.sha256(public_bytes).hexdigest()
    if digest != confirmed_sha256:
        raise PermissionError("typed public-key fingerprint does not match the supplied key")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    key = serialization.load_pem_public_key(public_bytes)
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("route-approval trusted key must be Ed25519 PEM")
    destination = _repo_path(policy["trusted_public_key_path"], label="trusted key path")
    previous_hash = policy.get("trusted_public_key_sha256")
    if previous_hash == digest and destination.is_file() and destination.read_bytes() == public_bytes:
        return {"status": policy.get("status"), "trusted_public_key_path": str(destination.relative_to(ROOT)),
                "trusted_public_key_sha256": digest, "unchanged": True,
                "review_package_refresh_required": False}
    history = policy.setdefault("trusted_key_history", [])
    if not isinstance(history, list):
        raise ValueError("trusted_key_history must be an append-only JSON array")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_bytes(public_bytes)
    temporary.chmod(0o644)
    temporary.replace(destination)
    policy["status"] = "trusted_key_configured"
    policy["trusted_public_key_sha256"] = digest
    history.append({"public_key_sha256": digest,
                    "replaced_public_key_sha256": previous_hash,
                    "configured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "configured_by": local_reviewer_id()})
    write_json_atomic(POLICY_PATH, policy)
    return {"status": policy["status"], "trusted_public_key_path": str(destination.relative_to(ROOT)),
            "trusted_public_key_sha256": digest,
            "review_package_refresh_required": True,
            "reason": "the trust anchor is part of the governance snapshot and must be bound by the signed package"}


def sign_approval(unsigned_path: Path, private_key_path: Path, *, confirmation: str,
                   output_path: Path) -> dict[str, Any]:
    policy = _json(POLICY_PATH)
    if policy.get("status") != "trusted_key_configured":
        raise PermissionError("a separately trusted public key must be configured first")
    unsigned = _json(unsigned_path)
    if unsigned.get("schema_version") != "newera-route-approval-unsigned-v1":
        raise ValueError("unsupported unsigned route approval document")
    payload = unsigned.get("signed_payload")
    if not isinstance(payload, dict) or payload.get("scope") != REQUIRED_SCOPE:
        raise ValueError("unsigned document does not have the required local-only scope")
    expected_confirmation = (
        "APPROVE_LOCAL_ONLY_CAUSAL_PRETRAINING:" + str(payload.get("review_package_sha256"))
    )
    if confirmation != expected_confirmation:
        raise PermissionError("exact scope and review-package confirmation did not match")
    latest = build_unsigned_payload(
        validity_days=max(1, (datetime.fromisoformat(payload["valid_until_utc"]).date()
                              - datetime.fromisoformat(payload["approved_at_utc"]).date()).days),
        now=datetime.fromisoformat(payload["approved_at_utc"]),
    )
    if latest["signed_payload"] != payload:
        raise PermissionError("unsigned approval no longer matches current route evidence or reviewer")
    if payload.get("reviewer_id") != local_reviewer_id():
        raise PermissionError("route approval must be signed by the current local reviewer identity")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private_key = serialization.load_pem_private_key(private_key_path.read_bytes(), password=None)
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ValueError("route-approval signing key must be Ed25519 PEM")
    trusted_key_path = _repo_path(policy["trusted_public_key_path"], label="trusted key path")
    public_bytes = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    public_digest = hashlib.sha256(public_bytes).hexdigest()
    if (public_digest != policy.get("trusted_public_key_sha256")
            or public_bytes != trusted_key_path.read_bytes()):
        raise PermissionError("signing private key does not match the independently trusted public key")
    approval = {
        "signature_algorithm": "Ed25519",
        "public_key_sha256": public_digest,
        "signed_payload": payload,
        "signature_base64": base64.b64encode(private_key.sign(canonical_payload(payload))).decode("ascii"),
    }
    write_json_atomic(output_path, approval, mode=0o600)
    return {"status": "signed", "approval_path": str(output_path),
            "approval_sha256": _sha256(output_path),
            "scope": payload["scope"], "optimizer_updates_authorized": False,
            "hardware_authorized": False}


def _staged_registry(approval_path: Path, approval_sha256: str) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    registry = _json(REGISTRY_PATH)
    dataset = next(item for item in registry["datasets"] if item["id"] == DATASET_ID)
    dataset["routes"][ROUTE_ID] = "approved"
    dataset["gates"]["qualification"] = "pass_local_only"
    dataset["layer"] = "local_only_approved"
    dataset["route_approval"] = {
        "path": approval_path.resolve().relative_to(ROOT.resolve()).as_posix(),
        "sha256": approval_sha256,
        "scope": "local-only causal pretraining; no optimizer, hardware, redistribution or release grant",
    }
    staging_dir = ROOT / ".data/training_data_catalog/approvals"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staging_path = staging_dir / "training_data_registry_staged.json"
    write_json_atomic(staging_path, registry)
    return registry, staging_path, dataset


def admit_route(approval_path: Path, *, db_path: Path = DEFAULT_DB) -> dict[str, Any]:
    policy = _json(POLICY_PATH)
    evidence = current_evidence()
    trusted_key_path = _repo_path(policy["trusted_public_key_path"], label="trusted key path")
    verification = verify_route_approval(
        approval_path,
        trusted_public_key_path=trusted_key_path,
        trusted_public_key_sha256=policy.get("trusted_public_key_sha256"),
        expected_dataset_id=DATASET_ID,
        expected_route=ROUTE_ID,
        expected_manifest_sha256=evidence["manifest_sha256"],
        expected_source_contract_sha256=evidence["source_contract_sha256"],
        expected_review_package_sha256=evidence["review_package_sha256"],
        max_validity_days=policy.get("approval_validity_days_max", 90),
    )
    if verification.get("status") != "pass":
        raise PermissionError("signed route approval failed: " + "; ".join(verification.get("errors", [])))
    approval_sha256 = verification["approval_sha256"]
    registry, staged_path, _dataset = _staged_registry(approval_path, approval_sha256)
    manager = _manager()
    inventory, routes, errors = manager.build_catalog(staged_path, verify_hashes=False)
    route = routes.get(ROUTE_ID, {})
    if (errors or route.get("status") != "ready"
            or DATASET_ID not in route.get("eligible_dataset_ids", [])
            or any(item.get("dataset_id") == DATASET_ID for item in route.get("withheld", []))):
        staged_path.unlink(missing_ok=True)
        raise PermissionError(f"staged catalog does not admit the exact route: {errors[:8]}")

    original_bytes = REGISTRY_PATH.read_bytes()
    write_json_atomic(REGISTRY_PATH, registry)
    try:
        with GovernanceStore(db_path) as store:
            grant = store.install_route_use_grant(
                approval_path=approval_path,
                trusted_public_key_path=trusted_key_path,
                trusted_public_key_sha256=policy["trusted_public_key_sha256"],
                expected_dataset_id=DATASET_ID,
                expected_route=ROUTE_ID,
                expected_manifest_sha256=evidence["manifest_sha256"],
                expected_source_contract_sha256=evidence["source_contract_sha256"],
                expected_review_package_sha256=evidence["review_package_sha256"],
                max_validity_days=policy.get("approval_validity_days_max", 90),
                created=datetime.now(UTC).isoformat(timespec="seconds"),
            )
    except BaseException:
        write_json_atomic(REGISTRY_PATH, json.loads(original_bytes))
        staged_path.unlink(missing_ok=True)
        raise
    inventory, routes, errors = manager.build_catalog(REGISTRY_PATH, verify_hashes=True)
    route = routes.get(ROUTE_ID, {})
    if (errors or route.get("status") != "ready"
            or DATASET_ID not in route.get("eligible_dataset_ids", [])):
        raise RuntimeError(f"post-admission audit failed; route remains fail-closed: {errors[:8]}")
    manager.write_outputs(inventory, routes, ROOT / ".data/training_data_catalog/audit_route_approved")
    from newera.nlp_flow.components.research.training.data.governance.provenance.snapshot import (
        write_snapshot,
    )

    kgraph = Path("kgraph")
    snapshot = write_snapshot(
        ROOT / ".data/training_data_catalog/governance_snapshot.json",
        kgraph_root=kgraph if (kgraph / "epsilongraph").is_dir() else None,
    )
    staged_path.unlink(missing_ok=True)
    return {"status": "admitted", "dataset_id": DATASET_ID, "route": ROUTE_ID,
            "route_status": route.get("status"), "eligible_dataset_ids": route.get("eligible_dataset_ids"),
            "withheld_count": len(route.get("withheld", [])), "route_use_grant": grant,
            "approval_sha256": approval_sha256, "governance_snapshot_id": snapshot["snapshot_id"],
            "optimizer_updates_authorized": False, "hardware_authorized": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="write current exact scope for owner review")
    prepare.add_argument("--output", type=Path, default=DEFAULT_UNSIGNED)
    prepare.add_argument("--validity-days", type=int, default=30)
    trust = commands.add_parser("trust-key", help="configure the owner-provided Ed25519 trust anchor")
    trust.add_argument("--public-key", type=Path, required=True)
    trust.add_argument("--confirm-sha256", required=True)
    sign = commands.add_parser("sign", help="sign after explicit scope/hash confirmation")
    sign.add_argument("--unsigned", type=Path, default=DEFAULT_UNSIGNED)
    sign.add_argument("--private-key", type=Path, required=True)
    sign.add_argument("--confirm", required=True)
    sign.add_argument("--output", type=Path, default=DEFAULT_APPROVAL)
    admit = commands.add_parser("admit", help="verify and install the approved route-use overlay")
    admit.add_argument("--approval", type=Path, default=DEFAULT_APPROVAL)
    admit.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    if args.command == "prepare":
        output = args.output if args.output.is_absolute() else ROOT / args.output
        payload = build_unsigned_payload(validity_days=args.validity_days)
        write_json_atomic(output, payload, mode=0o600)
        result = {"status": "prepared", "output": str(output),
                  "review_package_sha256": payload["review_package_sha256"],
                  "machine_checks": payload["machine_check_count"],
                  "scope": payload["signed_payload"]["scope"]}
    elif args.command == "trust-key":
        key_path = args.public_key if args.public_key.is_absolute() else ROOT / args.public_key
        result = trust_public_key(key_path, confirmed_sha256=args.confirm_sha256)
    elif args.command == "sign":
        unsigned = args.unsigned if args.unsigned.is_absolute() else ROOT / args.unsigned
        private_key = args.private_key if args.private_key.is_absolute() else ROOT / args.private_key
        output = args.output if args.output.is_absolute() else ROOT / args.output
        result = sign_approval(unsigned, private_key, confirmation=args.confirm, output_path=output)
    else:
        approval_path = args.approval if args.approval.is_absolute() else ROOT / args.approval
        db_path = args.db if args.db.is_absolute() else ROOT / args.db
        result = admit_route(approval_path, db_path=db_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
