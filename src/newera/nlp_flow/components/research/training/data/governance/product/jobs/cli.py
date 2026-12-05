"""Local product entry point for supervised catalog inventory and job status."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from pathlib import Path

from .store import JobStore, inspect_job_journal, migrate_job_journal
from .supervisor import _read_regular_input, _rewrite_probe_vram, run_job
from ...runtime.context import current_runtime_context

_INVENTORY = "newera.nlp_flow.components.research.training.data.governance.product.catalog.batch"
_SNAPSHOT = "newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker"
_DENSE = "newera.nlp_flow.components.research.training.data.governance.product.index.dense_check"


def _workspace_root() -> Path:
    """Resolve workspace scripts through the configured runtime contract."""
    return current_runtime_context().require_project_root()


def _governance_database_path() -> Path:
    """Resolve the writable governance catalog independently from code resources."""
    return current_runtime_context().data_root / "training_data_catalog/governance.sqlite"



def submit_source_coverage_job(*, dataset_id: str, journal_path: Path, run_id: str, artifact_dir: Path,
                               output_name: str, page_size: int = 100, max_pages: int = 100,
                               budget_seconds: float = 60, resume: Path | None = None,
                               resume_run_id: str | None = None, id_after: str | None = None,
                               id_through: str | None = None) -> dict:
    """Run a bounded coverage scan, resuming only a receipted partial checkpoint."""
    if (not isinstance(dataset_id, str) or not 1 <= len(dataset_id) <= 512
            or not Path(artifact_dir).is_dir() or not isinstance(output_name, str)
            or Path(output_name).name != output_name or output_name in {"", ".", ".."}
            or isinstance(page_size, bool) or not isinstance(page_size, int) or not 1 <= page_size <= 100
            or isinstance(max_pages, bool) or not isinstance(max_pages, int) or not 1 <= max_pages <= 256
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 300
            or bool(resume) != bool(resume_run_id)):
        raise ValueError("invalid authorized coverage job bounds or checkpoint reference")
    root = Path(artifact_dir).resolve(strict=True)
    from ..catalog.batch import plan_coverage_shards

    for bound in (id_after, id_through):
        if bound is not None:
            plan_coverage_shards(dataset_id, [bound])
    if id_after is not None and id_through is not None:
        plan_coverage_shards(dataset_id, [id_after, id_through])
    repo = _workspace_root()
    database = _governance_database_path()
    argv = [sys.executable, "-m", _INVENTORY, str(database), "--source-coverage", dataset_id,
            "--output", str(root / output_name), "--page-size", str(page_size),
            "--max-pages", str(max_pages), "--budget-seconds", str(budget_seconds)]
    if id_after is not None:
        argv.append(f"--id-after={id_after}")
    if id_through is not None:
        argv.append(f"--id-through={id_through}")
    journal = JobStore(journal_path)
    try:
        if resume is not None:
            resume = Path(resume)
            if resume.is_symlink() or resume.resolve(strict=True).parent != root:
                raise PermissionError("coverage checkpoint must be a regular file in the artifact directory")
            raw = _read_regular_input(resume, 8 * 1024 * 1024)
            row = journal.db.execute("SELECT state,artifact_root,result_json FROM jobs WHERE run_id=?",
                                     (resume_run_id,)).fetchone()
            if row is None:
                raise PermissionError("coverage resume job does not exist")
            summary = journal.inspect_inventory_result(resume_run_id)
            if (row["state"] != "succeeded" or Path(row["artifact_root"]) != root
                    or summary.get("artifact_status") != "verified" or summary.get("coverage_status") != "partial"):
                raise PermissionError("coverage resume requires a verified partial job receipt")
            receipt = json.loads(row["result_json"])
            artifacts = receipt.get("artifacts")
            if (not isinstance(artifacts, list) or len(artifacts) != 1 or not isinstance(artifacts[0], dict)
                    or artifacts[0].get("path") != resume.name
                    or artifacts[0].get("sha256") != hashlib.sha256(raw).hexdigest()):
                raise PermissionError("coverage checkpoint differs from its job receipt")
            checkpoint = json.loads(raw)
            if (not isinstance(checkpoint, dict) or checkpoint.get("dataset_id") != dataset_id
                    or checkpoint.get("page_size") != page_size or checkpoint.get("id_after") != id_after
                    or checkpoint.get("id_through") != id_through):
                raise PermissionError("coverage checkpoint dataset, page size or ID range differs")
            from ..catalog.batch import COVERAGE_MAX_PAGES

            if (checkpoint.get("reason") == "total_page_limit" and checkpoint.get("end_seen") is False
                    and type(checkpoint.get("pages")) is int and checkpoint["pages"] >= COVERAGE_MAX_PAGES):
                raise ValueError("coverage ledger exhausted; partitioned scan is required")
            argv.extend(("--resume", str(resume.resolve(strict=True)), "--resume-sha256", hashlib.sha256(raw).hexdigest()))
        return run_job(journal, run_id, argv=argv, cwd=repo, artifact_root=root,
                       output_paths=[output_name], device="none", workload_kind="control",
                       budget={"wall_seconds": budget_seconds + 15, "max_artifact_bytes": 8 * 1024**2})
    finally:
        journal.close()


def submit_source_coverage_plan_job(*, dataset_id: str, journal_path: Path, run_id: str, artifact_dir: Path,
                                    output_name: str, target_records: int = 5000, max_pages: int = 256,
                                    budget_seconds: float = 60) -> dict:
    """Supervise replay-verified discovery of authorized shard boundaries."""
    if (not isinstance(dataset_id, str) or not 1 <= len(dataset_id) <= 512
            or not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id)
            or not isinstance(output_name, str) or Path(output_name).name != output_name
            or output_name in {"", ".", ".."} or type(target_records) is not int or not 1 <= target_records <= 102400
            or type(max_pages) is not int or not 1 <= max_pages <= 1024
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 300):
        raise ValueError("invalid authorized coverage planning job")
    root = Path(artifact_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("coverage plan artifact root must be a directory")
    repo = _workspace_root()
    argv = [sys.executable, "-m", _INVENTORY, str(_governance_database_path()),
            "--coverage-plan", dataset_id, "--target-records", str(target_records), "--max-pages", str(max_pages),
            "--output", str(root / output_name), "--budget-seconds", str(budget_seconds)]
    journal = JobStore(journal_path)
    try:
        return run_job(journal, run_id, argv=argv, cwd=repo, artifact_root=root, output_paths=[output_name],
                       device="none", workload_kind="control",
                       budget={"wall_seconds": budget_seconds + 15, "max_artifact_bytes": 8 * 1024**2})
    finally:
        journal.close()


def submit_source_coverage_merge_job(*, dataset_id: str, boundaries: list[str], shard_run_ids: list[str],
                                     journal_path: Path, run_id: str, artifact_dir: Path, output_name: str,
                                     budget_seconds: float = 60) -> dict:
    """Bind complete shard receipts to an immutable worker manifest and supervise replay."""
    from ..catalog.batch import plan_coverage_shards

    plan = plan_coverage_shards(dataset_id, boundaries)
    if (not isinstance(shard_run_ids, list) or len(shard_run_ids) != len(plan["shards"])
            or any(not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", item) for item in shard_run_ids)
            or len(set(shard_run_ids)) != len(shard_run_ids)
            or not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id)
            or run_id in shard_run_ids or not isinstance(output_name, str) or Path(output_name).name != output_name
            or output_name in {"", ".", "..", run_id + ".merge-input.json"}
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 300):
        raise ValueError("invalid authorized coverage merge job")
    root = Path(artifact_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("coverage merge artifact root must be a directory")
    repo = _workspace_root()
    journal = JobStore(journal_path)
    try:
        inputs = []
        size = 0
        for shard_id, bounds in zip(shard_run_ids, plan["shards"], strict=True):
            row = journal.db.execute("SELECT state,artifact_root,device,result_json FROM jobs WHERE run_id=?",
                                     (shard_id,)).fetchone()
            summary = journal.inspect_inventory_result(shard_id) if row is not None else {}
            if (row is None or row["state"] != "succeeded" or Path(row["artifact_root"]) != root
                    or row["device"] != "none" or summary.get("artifact_status") != "verified"
                    or summary.get("coverage_status") != "complete" or summary.get("coverage_scope") != "shard"):
                raise PermissionError("coverage merge requires successful verified shard receipts")
            artifacts = json.loads(row["result_json"]).get("artifacts")
            if (not isinstance(artifacts, list) or len(artifacts) != 1 or not isinstance(artifacts[0], dict)
                    or not isinstance(artifacts[0].get("path"), str)
                    or Path(artifacts[0]["path"]).name != artifacts[0]["path"]
                    or artifacts[0]["path"] in {"", ".", "..", output_name, run_id + ".merge-input.json"}):
                raise PermissionError("invalid coverage shard receipt path")
            data = _read_regular_input(root / artifacts[0]["path"], 8 * 1024 * 1024)
            size += len(data)
            digest = hashlib.sha256(data).hexdigest()
            if size > 32 * 1024 * 1024 or digest != artifacts[0].get("sha256"):
                raise PermissionError("coverage shard receipt digest or size mismatch")
            report = json.loads(data)
            if (not isinstance(report, dict) or report.get("dataset_id") != dataset_id
                    or report.get("id_after") != bounds["id_after"] or report.get("id_through") != bounds["id_through"]
                    or report.get("replay_verified") is not True):
                raise PermissionError("coverage shard receipt does not match its planned range")
            inputs.append({"run_id": shard_id, "path": artifacts[0]["path"], "sha256": digest})
        manifest = json.dumps({"schema": "newera-coverage-merge-input-v1", "plan": plan, "inputs": inputs},
                              ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        if len(manifest) > 1024 * 1024:
            raise ValueError("coverage merge manifest exceeds budget")
        manifest_path = root / (run_id + ".merge-input.json")
        fd = os.open(manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(manifest)
            stream.flush()
            os.fsync(stream.fileno())
        argv = [sys.executable, "-m", _INVENTORY, str(_governance_database_path()),
                "--merge-manifest", str(manifest_path), "--merge-sha256", hashlib.sha256(manifest).hexdigest(),
                "--output", str(root / output_name), "--budget-seconds", str(budget_seconds)]
        return run_job(journal, run_id, argv=argv, cwd=repo, artifact_root=root,
                       output_paths=[output_name], device="none", workload_kind="control",
                       budget={"wall_seconds": budget_seconds + 15, "max_artifact_bytes": 8 * 1024**2})
    finally:
        journal.close()


def _reconcile_query(output: Path, publication_id: str | None = None) -> dict:
    from ..index.dense_check import reconcile_scoped_query_result

    return reconcile_scoped_query_result(output, publication_id=publication_id)


def submit_import_commit(*, journal: JobStore, run_id: str, artifact_dir: Path, output_name: str,
                         project_root: Path, database: Path, preview: Path, dataset_id: str, source: str,
                         reviewer_id: str, budget_seconds: float, replay_of: str | None = None,
                         prior_intent: dict | None = None, expected_preview_sha256: str | None = None,
                         allow_existing_intent: bool = False, expected_database_identity: dict | None = None) -> dict:
    """Persist the exact import intent, then launch the existing supervised worker."""
    if (not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id) or Path(output_name).name != output_name
            or output_name in {"", ".", "..", run_id + ".intent.json"}
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 86400):
        raise ValueError("invalid import commit identity or budget")
    root = Path(artifact_dir).resolve(strict=True)
    repo = Path(project_root).resolve(strict=True)
    preview_path = Path(preview).resolve(strict=True)
    with preview_path.open("rb") as stream:
        preview_bytes = stream.read(1024 * 1024 + 1)
    if len(preview_bytes) > 1024 * 1024:
        raise ValueError("preview exceeds 1 MiB")
    preview_digest = hashlib.sha256(preview_bytes).hexdigest()
    if expected_preview_sha256 is not None and preview_digest != expected_preview_sha256:
        raise PermissionError("preview changed before import submission")
    if replay_of is not None and (not isinstance(prior_intent, dict)
                                  or preview_digest != prior_intent.get("preview_sha256")):
        raise PermissionError("replay preview changed")
    database_path = Path(database).resolve(strict=True)
    database_stat = database_path.stat()
    if expected_database_identity is not None and expected_database_identity != {
            "device": database_stat.st_dev, "inode": database_stat.st_ino}:
        raise PermissionError("import database changed before submission")
    if replay_of is not None and prior_intent.get("database_identity") != {
            "device": database_stat.st_dev, "inode": database_stat.st_ino}:
        raise PermissionError("replay database identity changed")
    intent = {"schema": "newera-audit-import-intent-v1", "run_id": run_id, "project_root": str(repo),
              "database": str(database_path), "database_identity": {"device": database_stat.st_dev,
              "inode": database_stat.st_ino}, "dataset_id": dataset_id, "source": source,
              "reviewer_id": reviewer_id, "preview_path": str(preview_path), "preview_sha256": preview_digest,
              "output_name": output_name}
    if replay_of is not None:
        intent["replay_of"] = replay_of
    intent_bytes = (json.dumps(intent, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    intent_digest = hashlib.sha256(intent_bytes).hexdigest()
    intent_path = root / (run_id + ".intent.json")
    try:
        with intent_path.open("xb") as stream:
            stream.write(intent_bytes)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        if (replay_of is None and not allow_existing_intent) or intent_path.is_symlink():
            raise
        with intent_path.open("rb") as stream:
            if stream.read(1024 * 1024 + 1) != intent_bytes:
                raise PermissionError("reserved replay intent does not match")
            os.fsync(stream.fileno())
    directory = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    argv = [sys.executable, "-m", _SNAPSHOT, "--output", str(root / output_name),
            "--project-root", str(repo), "--database", str(database_path),
            "--commit-preview", str(preview_path), "--preview-sha256", preview_digest,
            "--intent", str(intent_path), "--intent-sha256", intent_digest,
            "--preview-dataset", dataset_id, "--preview-source", source, "--reviewer-id", reviewer_id]
    result = run_job(journal, run_id, argv=argv, cwd=repo, artifact_root=root, output_paths=[output_name],
                     device="none", workload_kind="control",
                     budget={"wall_seconds": budget_seconds, "max_artifact_bytes": 1024 * 1024})
    return {**result, "intent_path": str(intent_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    register_local = subcommands.add_parser(
        "register-local", help="authorize a local document collection for time-limited content review"
    )
    register_local.add_argument("--dataset", required=True)
    register_local.add_argument("--review-days", default=30, type=int)
    journal_inspect = subcommands.add_parser(
        "job-journal-inspect", help="read-only schema, integrity and migration preflight for a job journal"
    )
    journal_inspect.add_argument("--journal", type=Path, required=True)
    journal_migrate = subcommands.add_parser(
        "job-journal-migrate", help="version a quiescent legacy journal after explicit digest confirmation and backup"
    )
    journal_migrate.add_argument("--journal", type=Path, required=True)
    journal_migrate.add_argument("--expected-snapshot-sha256", required=True)
    journal_migrate.add_argument("--backup", type=Path, required=True)
    inventory = subcommands.add_parser("inventory", help="run bounded read-only inventory as a supervised job")
    inventory.add_argument("--journal", type=Path, required=True)
    inventory.add_argument("--run-id", required=True)
    inventory.add_argument("--database", type=Path, required=True)
    inventory.add_argument("--artifact-dir", type=Path, required=True)
    inventory.add_argument("--output-name", required=True)
    inventory.add_argument("--revision", action="append", required=True)
    inventory.add_argument("--resume", type=Path)
    inventory.add_argument("--page-size", type=int, default=100)
    inventory.add_argument("--max-pages", type=int, default=10)
    inventory.add_argument("--budget-seconds", type=float, default=10)
    inventory.add_argument("--max-artifact-bytes", type=int, default=16 * 1024 * 1024)
    scope_suggest = subcommands.add_parser("scope-suggest", help="discover authorized train records for audit")
    scope_suggest.add_argument("--dataset", required=True)
    scope_suggest.add_argument("--limit", type=int, default=16)
    scope_suggest.add_argument("--cursor")
    scope_suggest.add_argument("--source-family")
    scope_suggest.add_argument("--language")
    coverage = subcommands.add_parser("source-coverage", help="summarize one authorized source/index metadata page")
    coverage.add_argument("--dataset", required=True)
    coverage.add_argument("--cursor")
    coverage.add_argument("--limit", type=int, default=100)
    coverage_job = subcommands.add_parser("source-coverage-job", help="supervise a replay-verified authorized coverage scan")
    coverage_job.add_argument("--dataset", required=True)
    coverage_job.add_argument("--journal", type=Path, required=True)
    coverage_job.add_argument("--run-id", required=True)
    coverage_job.add_argument("--artifact-dir", type=Path, required=True)
    coverage_job.add_argument("--output-name", required=True)
    coverage_job.add_argument("--resume", type=Path)
    coverage_job.add_argument("--resume-run-id", help="successful job that receipted the partial checkpoint")
    coverage_job.add_argument("--page-size", type=int, default=100)
    coverage_job.add_argument("--max-pages", type=int, default=100)
    coverage_job.add_argument("--budget-seconds", type=float, default=60)
    coverage_job.add_argument("--id-after", help="exclusive lower ID bound for a coverage shard")
    coverage_job.add_argument("--id-through", help="inclusive upper ID bound for a coverage shard")
    coverage_merge = subcommands.add_parser("source-coverage-merge-job", help="reauthorize and merge receipted coverage shards")
    coverage_merge.add_argument("--dataset", required=True)
    coverage_merge.add_argument("--boundary", action="append", required=True)
    coverage_merge.add_argument("--shard-run-id", action="append", required=True)
    coverage_merge.add_argument("--journal", type=Path, required=True)
    coverage_merge.add_argument("--run-id", required=True)
    coverage_merge.add_argument("--artifact-dir", type=Path, required=True)
    coverage_merge.add_argument("--output-name", required=True)
    coverage_merge.add_argument("--budget-seconds", type=float, default=60)
    coverage_plan = subcommands.add_parser("source-coverage-plan-job", help="discover authorized shard boundaries")
    coverage_plan.add_argument("--dataset", required=True)
    coverage_plan.add_argument("--journal", type=Path, required=True)
    coverage_plan.add_argument("--run-id", required=True)
    coverage_plan.add_argument("--artifact-dir", type=Path, required=True)
    coverage_plan.add_argument("--output-name", required=True)
    coverage_plan.add_argument("--target-records", type=int, default=5000)
    coverage_plan.add_argument("--max-pages", type=int, default=256)
    coverage_plan.add_argument("--budget-seconds", type=float, default=60)
    preflight = subcommands.add_parser("index-preflight", help="check authorized scoped chunk budgets without publishing")
    preflight.add_argument("--snapshot", type=Path, required=True)
    preflight_plan = subcommands.add_parser("index-preflight-plan", help="plan bounded batches from a receipted preflight")
    preflight_plan.add_argument("--artifact-dir", type=Path, required=True)
    preflight_plan.add_argument("--check-id", required=True)
    preflight_save = subcommands.add_parser("index-batch-plan-save", help="save a current preflight batch plan")
    preflight_save.add_argument("--artifact-dir", type=Path, required=True)
    preflight_save.add_argument("--check-id", required=True)
    preflight_restore = subcommands.add_parser("index-batch-plan-restore", help="restore saved batches with current authorization")
    preflight_restore.add_argument("--artifact-dir", type=Path, required=True)
    preflight_restore.add_argument("--plan-id", required=True)
    preflight_catalog = subcommands.add_parser("index-batch-plan-list", help="list unverified local batch plan IDs")
    preflight_catalog.add_argument("--artifact-dir", type=Path, required=True)
    preflight_catalog.add_argument("--after")
    preflight_catalog.add_argument("--limit", type=int, default=16)
    preflight_link = subcommands.add_parser("index-batch-plan-link", help="link a verified publication to a saved batch")
    preflight_link.add_argument("--artifact-dir", type=Path, required=True)
    preflight_link.add_argument("--plan-id", required=True)
    preflight_link.add_argument("--batch-index", type=int, required=True, help="zero-based batch index")
    preflight_link.add_argument("--run-id", required=True)
    index_observe = subcommands.add_parser("index-publications-observe", help="read committed index receipts for a source snapshot")
    index_observe.add_argument("--snapshot", type=Path, required=True)
    index_job = subcommands.add_parser("index-publication-job", help="inspect a bound publication intent and worker")
    index_job.add_argument("--journal", type=Path, required=True)
    index_job.add_argument("--artifact-dir", type=Path, required=True)
    index_job.add_argument("--run-id", required=True)
    selection = scope_suggest.add_mutually_exclusive_group()
    selection.add_argument("--active-only", action="store_true")
    selection.add_argument("--new-only", action="store_true", help="exclude records with any lexical generation")
    route_declarations = subcommands.add_parser("route-declarations", help="inspect declared training route and gates")
    route_declarations.add_argument("--dataset", required=True)
    route_declarations.add_argument("--route", required=True)
    loader_report = subcommands.add_parser("route-verify-loader-report", help="inspect the reviewed loader metadata report")
    loader_report.add_argument("--dataset", required=True)
    loader_report.add_argument("--route", required=True)
    train_manifest = subcommands.add_parser("route-inspect-train-manifest", help="inspect reviewed train manifest metadata")
    train_manifest.add_argument("--dataset", required=True)
    train_manifest.add_argument("--route", required=True)
    train_manifest.add_argument("--check-file-metadata", action="store_true")
    train_manifest.add_argument("--check-review-scope", action="store_true")
    snapshot = subcommands.add_parser("snapshot-build", help="stage a new snapshot without overwriting history")
    snapshot.add_argument("--journal", type=Path, required=True)
    snapshot.add_argument("--run-id", required=True)
    snapshot.add_argument("--artifact-dir", type=Path, required=True)
    snapshot.add_argument("--output-name", required=True)
    snapshot.add_argument("--budget-seconds", type=float, default=20)
    snapshot.add_argument("--kgraph", type=Path, default=Path("kgraph"))
    snapshot.add_argument("--scope-file", type=Path, help="JSON containing explicit dataset_ids and record_ids")
    for name in ("catalog-backup", "catalog-restore"):
        catalog = subcommands.add_parser(name, help="supervise a private catalog backup or quarantine restore")
        catalog.add_argument("--journal", type=Path, required=True)
        catalog.add_argument("--run-id", required=True)
        catalog.add_argument("--artifact-dir", type=Path, required=True)
        catalog.add_argument("--destination-name", required=True)
        catalog.add_argument("--budget-seconds", type=float, default=300)
        catalog.add_argument("--max-bytes", type=int, default=8 * 1024**3)
        if name == "catalog-backup":
            catalog.add_argument("--database", type=Path, required=True)
        else:
            catalog.add_argument("--bundle", type=Path, required=True)
            catalog.add_argument("--manifest-sha256", required=True)
            catalog.add_argument("--reconcile-database", type=Path,
                                  help="read-only current catalog whose revocation events are replayed into quarantine")
    compare = subcommands.add_parser("catalog-quarantine-compare", help="compare restored and live catalog metadata")
    compare.add_argument("--database", type=Path, required=True)
    compare.add_argument("--quarantine", type=Path, required=True)
    compare.add_argument("--manifest-sha256", required=True)
    compare.add_argument("--budget-seconds", type=float, default=30)
    audit = subcommands.add_parser("catalog-quarantine-audit", help="recheck selected restored records for current audit")
    audit.add_argument("--database", type=Path, required=True)
    audit.add_argument("--quarantine", type=Path, required=True)
    audit.add_argument("--manifest-sha256", required=True)
    audit.add_argument("--record-id", action="append", required=True)
    audit.add_argument("--budget-seconds", type=float, default=60)
    content = subcommands.add_parser("catalog-quarantine-content", help="verify selected authorized restored content")
    content.add_argument("--database", type=Path, required=True)
    content.add_argument("--quarantine", type=Path, required=True)
    content.add_argument("--manifest-sha256", required=True)
    content.add_argument("--record-id", action="append", required=True)
    content.add_argument("--budget-seconds", type=float, default=60)
    importer = subcommands.add_parser("import-commit", help="commit a frozen audit preview under supervision")
    importer.add_argument("--journal", type=Path, required=True)
    importer.add_argument("--run-id", required=True)
    importer.add_argument("--artifact-dir", type=Path, required=True)
    importer.add_argument("--output-name", required=True)
    importer.add_argument("--project-root", type=Path, required=True)
    importer.add_argument("--database", type=Path, required=True)
    importer.add_argument("--preview", type=Path, required=True)
    importer.add_argument("--dataset", required=True)
    importer.add_argument("--source", required=True)
    importer.add_argument("--reviewer-id", required=True)
    importer.add_argument("--budget-seconds", type=float, default=30)
    resume = subcommands.add_parser("import-resume", help="replay a confirmed terminated failed import")
    resume.add_argument("--journal", type=Path, required=True)
    resume.add_argument("--previous-run-id", required=True)
    resume.add_argument("--run-id", required=True)
    resume.add_argument("--output-name", required=True)
    resume.add_argument("--budget-seconds", type=float, default=30)
    status = subcommands.add_parser("status", help="observe a job and reconcile a missing supervisor")
    status.add_argument("--journal", type=Path, required=True)
    status.add_argument("--run-id", required=True)
    stage_list = subcommands.add_parser("query-staging", help="list unfinished staging for one query output")
    stage_list.add_argument("--output", type=Path, required=True)
    stage_cleanup = subcommands.add_parser("query-staging-clean", help="clean an inactive registered staging file")
    stage_cleanup.add_argument("--output", type=Path, required=True)
    stage_cleanup.add_argument("--publication-id", required=True)
    query_reconcile = subcommands.add_parser("query-reconcile", help="recheck a query publication receipt")
    query_reconcile.add_argument("--output", type=Path, required=True)
    query_reconcile.add_argument("--publication-id", help="select a specific receipt instead of the latest")
    query_scan = subcommands.add_parser("query-reconcile-batch", help="recheck a bounded page of query receipts")
    query_scan.add_argument("--cursor", type=int, default=0)
    query_scan.add_argument("--upper-bound", type=int)
    query_scan.add_argument("--limit", type=int, default=10)
    revocation_status = subcommands.add_parser("revocation-status", help="inspect a recorded train-record revocation")
    revocation_status.add_argument("--record-id", required=True)
    revocation_status.add_argument("--event-id", required=True)
    record_activity = subcommands.add_parser("record-activity", help="page an authorized record's registered history")
    record_activity.add_argument("--snapshot", type=Path, required=True)
    record_activity.add_argument("--record-id", required=True)
    record_activity.add_argument("--limit", type=int, default=50)
    record_activity.add_argument("--cursor")
    provenance = subcommands.add_parser("record-provenance", help="inspect authorized record provenance metadata")
    provenance.add_argument("--snapshot", type=Path, required=True)
    provenance.add_argument("--record-id", required=True)
    provenance.add_argument("--check-source-contract", action="store_true")
    source_batch = subcommands.add_parser("record-source-contracts", help="inspect a bounded batch of source contracts")
    source_batch.add_argument("--snapshot", type=Path, required=True)
    source_batch.add_argument("--record-id", action="append", required=True)
    record_impact = subcommands.add_parser("record-index-impact", help="inspect an authorized record's active index")
    record_impact.add_argument("--snapshot", type=Path, required=True)
    record_impact.add_argument("--record-id", required=True)
    record_impact.add_argument("--max-chunks", type=int, default=100)
    record_impact.add_argument("--cursor", help="continuation token from the previous page")
    record_impact.add_argument("--max-hops", type=int, default=3)
    record_impact.add_argument("--max-nodes", type=int, default=500)
    record_impact.add_argument("--include-activity", action="store_true")
    record_impact.add_argument("--activity-limit", type=int, default=50)
    query_impact = subcommands.add_parser("query-impact", help="inspect returned evidence and index lineage")
    query_impact.add_argument("--output", type=Path, required=True)
    query_impact.add_argument("--publication-id", required=True)
    query_impact.add_argument("--record-id", required=True)
    query_impact.add_argument("--max-hops", type=int, default=3)
    query_impact.add_argument("--max-nodes", type=int, default=100)
    query_sources = subcommands.add_parser("query-source-contracts", help="inspect source contracts for returned records")
    query_sources.add_argument("--output", type=Path, required=True)
    query_sources.add_argument("--publication-id", required=True)
    query_quality = subcommands.add_parser("query-quality", help="inspect quality measurements for returned records")
    query_quality.add_argument("--output", type=Path, required=True)
    query_quality.add_argument("--publication-id", required=True)
    query_quality.add_argument("--include-history", action="store_true", help="compare the preceding measurement")
    query_dossier = subcommands.add_parser("query-dossier", help="combine source and quality evidence for returned records")
    query_dossier.add_argument("--output", type=Path, required=True)
    query_dossier.add_argument("--publication-id", required=True)
    query_dossier.add_argument("--include-history", action="store_true")
    candidates = subcommands.add_parser("query-candidates", help="create a content-free audit candidate manifest")
    candidates.add_argument("--output", type=Path, required=True)
    candidates.add_argument("--publication-id", required=True)
    candidate_verify = subcommands.add_parser("query-candidates-verify", help="revalidate an audit candidate manifest")
    candidate_verify.add_argument("--output", type=Path, required=True)
    candidate_verify.add_argument("--manifest", type=Path, required=True)
    candidate_publish = subcommands.add_parser("query-candidates-publish", help="publish a private audit candidate manifest")
    candidate_publish.add_argument("--output", type=Path, required=True)
    candidate_publish.add_argument("--publication-id", required=True)
    candidate_publish.add_argument("--manifest", type=Path, required=True)
    candidate_reconcile = subcommands.add_parser("query-candidates-reconcile", help="reconcile a candidate publication receipt")
    candidate_reconcile.add_argument("--manifest", type=Path, required=True)
    candidate_reconcile.add_argument("--receipt-id", required=True)
    query_records = subcommands.add_parser("query-verify-records", help="verify returned records against stored source")
    query_records.add_argument("--output", type=Path, required=True)
    query_records.add_argument("--publication-id", required=True)
    query_records.add_argument("--record-id", action="append", required=True)
    query_request = subcommands.add_parser("query-verify-request", help="verify exact request against a published query")
    query_request.add_argument("--output", type=Path, required=True)
    query_request.add_argument("--publication-id", required=True)
    query_request.add_argument("--request", type=Path, required=True)
    focus = subcommands.add_parser("query-focus-prepare", help="prepare a focused follow-up for returned records")
    focus.add_argument("--output", type=Path, required=True)
    focus.add_argument("--publication-id", required=True)
    focus.add_argument("--request", type=Path, required=True)
    focus.add_argument("--record-id", action="append", required=True)
    query_verify = subcommands.add_parser("query-verify-spans", help="verify exact quotations against returned evidence")
    query_verify.add_argument("--output", type=Path, required=True)
    query_verify.add_argument("--publication-id", required=True)
    query_verify.add_argument("--spans", type=Path, required=True)
    evidence_verify = subcommands.add_parser("query-verify-evidence", help="bind exact spans to stored source records")
    evidence_verify.add_argument("--output", type=Path, required=True)
    evidence_verify.add_argument("--publication-id", required=True)
    evidence_verify.add_argument("--spans", type=Path, required=True)
    query_read = subcommands.add_parser("query-read", help="output a verified authorized query result")
    query_read.add_argument("--output", type=Path, help="legacy explicit output path; verified against the receipt")
    query_read.add_argument("--artifact-dir", type=Path,
                            help="resolve the result path from the authoritative journal under this root")
    query_read.add_argument("--publication-id", required=True)
    fts = subcommands.add_parser("scoped-fts-query", help="run a digest-bound scoped FTS query as a control job")
    for name in ("journal", "artifact-dir", "request", "snapshot"):
        fts.add_argument(f"--{name}", type=Path, required=True)
    for name in ("run-id", "output-name", "request-sha256", "snapshot-sha256"):
        fts.add_argument(f"--{name}", required=True)
    fts.add_argument("--budget-seconds", type=float, default=90)
    fts_retry = subcommands.add_parser("scoped-fts-retry", help="retry a terminated unsuccessful FTS job in a separate directory")
    for name in ("journal", "artifact-dir", "snapshot"):
        fts_retry.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source-run-id", "run-id", "output-name", "snapshot-sha256"):
        fts_retry.add_argument(f"--{name}", required=True)
    fts_retry.add_argument("--budget-seconds", type=float, default=90)
    fts_read = subcommands.add_parser("scoped-fts-read", help="revalidate and read a completed scoped FTS job")
    fts_read.add_argument("--journal", type=Path, required=True)
    fts_read.add_argument("--run-id", required=True)
    fts_status = subcommands.add_parser("scoped-fts-status", help="inspect a scoped FTS job without trusting partial output")
    fts_status.add_argument("--journal", type=Path, required=True)
    fts_status.add_argument("--run-id", required=True)
    for name in ("index-publish", "index-query", "index-evaluate", "index-collision-evaluate", "index-natural-evaluate", "index-rewrite-probe", "index-answer-probe", "index-blocked-compare",
                 "index-batch-evaluate"):
        neural = subcommands.add_parser(name, help="run a bounded supervised audit index operation on ROCm")
        neural.add_argument("--journal", type=Path, required=True)
        neural.add_argument("--run-id", required=True)
        neural.add_argument("--artifact-dir", type=Path, required=True)
        neural.add_argument("--output-name", required=True)
        neural.add_argument("--snapshot", type=Path, required=True)
        neural.add_argument("--expected-gpu-name", required=True)
        neural.add_argument("--budget-seconds", type=float, default=90)
        if name == "index-query":
            neural.add_argument("--request", type=Path, required=True)
        if name in {"index-natural-evaluate", "index-rewrite-probe", "index-answer-probe", "index-blocked-compare"}:
            neural.add_argument("--suite", type=Path, required=True)
            neural.add_argument("--suite-sha256", required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.action == "register-local":
        from ..catalog.local_upload import register

        try:
            result = register(args.dataset, args.review_days)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "job-journal-inspect":
        print(json.dumps(inspect_job_journal(args.journal), ensure_ascii=False, sort_keys=True))
        return 0
    if args.action == "job-journal-migrate":
        result = migrate_job_journal(args.journal, expected_snapshot_sha256=args.expected_snapshot_sha256,
                                     backup_path=args.backup)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    if args.action == 'scoped-fts-status':
        from ..search.service import inspect_scoped_fts_job

        print(json.dumps(inspect_scoped_fts_job(journal_path=args.journal, run_id=args.run_id)))
        return 0
    if args.action == 'scoped-fts-read':
        from ..search.service import read_scoped_fts_job

        sys.stdout.buffer.write(read_scoped_fts_job(journal_path=args.journal, run_id=args.run_id))
        return 0
    if args.action in {'scoped-fts-query', 'scoped-fts-retry'}:
        if (not math.isfinite(args.budget_seconds) or not 0 < args.budget_seconds <= 600
                or not re.fullmatch(r'[A-Za-z0-9_.-]{1,96}', args.run_id)
                or Path(args.output_name).name != args.output_name or args.output_name in {'', '.', '..'}
                or re.fullmatch(r'[0-9a-f]{64}', args.snapshot_sha256) is None
                or (args.action == 'scoped-fts-query' and re.fullmatch(r'[0-9a-f]{64}', args.request_sha256) is None)
                or (args.action == 'scoped-fts-retry' and re.fullmatch(r'[A-Za-z0-9_.-]{1,96}', args.source_run_id) is None)):
            parser.error('invalid controlled FTS job bounds or digests')
        artifact_root = args.artifact_dir.resolve(strict=True)
        repo = _workspace_root()
        if args.action == 'scoped-fts-retry' and (args.journal.is_symlink() or not args.journal.is_file()):
            raise PermissionError('FTS retry requires the existing regular job journal')
        journal = JobStore(args.journal)
        try:
            if args.action == 'scoped-fts-retry':
                prior = journal.db.execute('SELECT payload_json FROM job_preflights WHERE run_id=?',
                                           (args.source_run_id,)).fetchone()
                metadata = json.loads(prior[0]) if prior is not None else {}
                binding = metadata.get('fts_binding') if isinstance(metadata, dict) else None
                if not isinstance(binding, dict) or not isinstance(binding.get('request_path'), str) or not isinstance(binding.get('request_sha256'), str):
                    raise PermissionError('source FTS request binding is unavailable')
                request_path, request_sha256 = Path(binding['request_path']), binding['request_sha256']
            else:
                request_path, request_sha256 = args.request, args.request_sha256
            argv = [sys.executable, str(repo / 'project/scripts/data/corpus/governance_rag.py'), 'query',
                    '--input', str(request_path.resolve(strict=True)), '--snapshot', str(args.snapshot.resolve(strict=True)),
                    '--output', str(artifact_root / args.output_name), '--control-fts',
                    '--input-sha256', request_sha256, '--snapshot-sha256', args.snapshot_sha256]
            if args.action == 'scoped-fts-retry':
                argv.extend(('--retry-of', args.source_run_id))
            result = run_job(journal, args.run_id, argv=argv, cwd=repo, artifact_root=artifact_root,
                             output_paths=[args.output_name], device='none', workload_kind='control',
                             budget={'wall_seconds': args.budget_seconds, 'max_artifact_bytes': 8388608})
        finally:
            journal.close()
        print(json.dumps({key: result.get(key) for key in ('state', 'exit_code', 'reason')}))
        return 0 if result['state'] == 'succeeded' else 1
    if args.action == 'index-preflight-plan':
        from ..search.service import plan_index_preflight_batches

        print(json.dumps(plan_index_preflight_batches(artifact_dir=args.artifact_dir, check_id=args.check_id), ensure_ascii=False))
        return 0
    if args.action in {'index-batch-plan-save', 'index-batch-plan-restore'}:
        from ..search.service import restore_index_batch_plan, save_index_batch_plan

        result = (save_index_batch_plan(artifact_dir=args.artifact_dir, check_id=args.check_id)
                  if args.action == 'index-batch-plan-save' else
                  restore_index_batch_plan(artifact_dir=args.artifact_dir, plan_id=args.plan_id))
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == 'index-batch-plan-list':
        from ..search.service import list_index_batch_plans

        print(json.dumps(list_index_batch_plans(artifact_dir=args.artifact_dir, after=args.after, limit=args.limit)))
        return 0
    if args.action == 'index-batch-plan-link':
        from ..search.service import link_index_batch_publication

        print(json.dumps(link_index_batch_publication(artifact_dir=args.artifact_dir, plan_id=args.plan_id,
                         batch_index=args.batch_index, run_id=args.run_id), ensure_ascii=False))
        return 0
    if args.action == "route-inspect-train-manifest":
        from ..catalog.scoped_snapshot import inspect_known_train_manifest

        root = _workspace_root()
        print(json.dumps(inspect_known_train_manifest(root, dataset_id=args.dataset, route_id=args.route,
                                                    check_file_metadata=args.check_file_metadata,
                                                    check_review_scope=args.check_review_scope), ensure_ascii=False))
        return 0
    if args.action == "route-verify-loader-report":
        from ..catalog.scoped_snapshot import verify_known_loader_report

        root = _workspace_root()
        print(json.dumps(verify_known_loader_report(root, dataset_id=args.dataset, route_id=args.route), ensure_ascii=False))
        return 0
    if args.action == "route-declarations":
        from ..catalog.scoped_snapshot import inspect_route_declarations

        root = _workspace_root()
        print(json.dumps(inspect_route_declarations(root, dataset_id=args.dataset, route_id=args.route), ensure_ascii=False))
        return 0
    if args.action == "index-preflight":
        from ..index.dense_check import preflight_scoped_build

        print(json.dumps(preflight_scoped_build(args.snapshot), ensure_ascii=False))
        return 0
    if args.action == "index-publications-observe":
        from ..index.dense_check import inspect_scoped_index_publications

        print(json.dumps(inspect_scoped_index_publications(args.snapshot), ensure_ascii=False))
        return 0
    if args.action == "index-publication-job":
        from ..search.service import inspect_index_publication_job

        print(json.dumps(inspect_index_publication_job(journal_path=args.journal, artifact_dir=args.artifact_dir,
                                                       run_id=args.run_id), ensure_ascii=False))
        return 0
    if args.action == "source-coverage-plan-job":
        result = submit_source_coverage_plan_job(dataset_id=args.dataset, journal_path=args.journal,
            run_id=args.run_id, artifact_dir=args.artifact_dir, output_name=args.output_name,
            target_records=args.target_records, max_pages=args.max_pages, budget_seconds=args.budget_seconds)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["state"] == "succeeded" else 1
    if args.action == "source-coverage-merge-job":
        result = submit_source_coverage_merge_job(dataset_id=args.dataset, boundaries=args.boundary,
            shard_run_ids=args.shard_run_id, journal_path=args.journal, run_id=args.run_id,
            artifact_dir=args.artifact_dir, output_name=args.output_name, budget_seconds=args.budget_seconds)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["state"] == "succeeded" else 1
    if args.action == "source-coverage-job":
        result = submit_source_coverage_job(dataset_id=args.dataset, journal_path=args.journal, run_id=args.run_id,
            artifact_dir=args.artifact_dir, output_name=args.output_name, page_size=args.page_size,
            max_pages=args.max_pages, budget_seconds=args.budget_seconds, resume=args.resume,
            resume_run_id=args.resume_run_id, id_after=args.id_after, id_through=args.id_through)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["state"] == "succeeded" else 1
    if args.action == "source-coverage":
        from ..search.service import summarize_audit_source_coverage

        print(json.dumps(summarize_audit_source_coverage(args.dataset, cursor=args.cursor, limit=args.limit), ensure_ascii=False))
        return 0
    if args.action == "scope-suggest":
        from ..search.service import discover_scoped_audit_records

        result = discover_scoped_audit_records(args.dataset, limit=args.limit, cursor=args.cursor,
                                               active_only=args.active_only, new_only=args.new_only,
                                               source_family=args.source_family, language=args.language)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action in {"catalog-backup", "catalog-restore"}:
        from ..search.service import submit_catalog_backup, submit_catalog_restore

        common = {"journal_path": args.journal, "run_id": args.run_id, "artifact_dir": args.artifact_dir,
                  "destination_name": args.destination_name, "budget_seconds": args.budget_seconds,
                  "max_bytes": args.max_bytes}
        result = (submit_catalog_backup(**common, database=args.database) if args.action == "catalog-backup" else
                  submit_catalog_restore(**common, bundle=args.bundle, expected_manifest_sha256=args.manifest_sha256,
                                         reconcile_database=args.reconcile_database))
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["state"] == "succeeded" else 1
    if args.action == "catalog-quarantine-compare":
        from ..search.service import inspect_audit_catalog_quarantine

        result = inspect_audit_catalog_quarantine(args.database, args.quarantine,
            expected_manifest_sha256=args.manifest_sha256, budget_seconds=args.budget_seconds)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["status"] == "record_index_metadata_equal" else 1
    if args.action == "catalog-quarantine-audit":
        from ..search.service import verify_quarantined_records_for_audit

        result = verify_quarantined_records_for_audit(args.database, args.quarantine, args.record_id,
            expected_manifest_sha256=args.manifest_sha256, budget_seconds=args.budget_seconds)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "catalog-quarantine-content":
        from ..search.service import verify_quarantined_audit_content

        result = verify_quarantined_audit_content(args.database, args.quarantine, args.record_id,
            expected_manifest_sha256=args.manifest_sha256, budget_seconds=args.budget_seconds)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "query-staging":
        from ..index.dense_check import list_query_staging

        print(json.dumps(list_query_staging(args.output)))
        return 0
    if args.action == "query-staging-clean":
        from ..index.dense_check import cleanup_query_staging

        result = cleanup_query_staging(args.output, args.publication_id)
        print(json.dumps(result))
        return 0 if result["state"] in {"cleaned", "already_cleaned"} else 1
    if args.action == "query-reconcile-batch":
        from ..index.dense_check import reconcile_query_publications

        result = reconcile_query_publications(cursor=args.cursor, upper_bound=args.upper_bound, limit=args.limit)
        print(json.dumps(result))
        return 0 if (result["failed_row"] is None and not result["counts"]["uncertain"]
                     and result.get("reason") != "database_busy") else 1
    if args.action == "revocation-status":
        from ..catalog.scoped_snapshot import inspect_revoked_record_status

        root = _workspace_root()
        result = inspect_revoked_record_status(root, _governance_database_path(),
                                               record_id=args.record_id, event_id=args.event_id)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "record-activity":
        from ..index.dense_check import inspect_scoped_record_activity

        result = inspect_scoped_record_activity(args.snapshot, args.record_id, limit=args.limit, cursor=args.cursor)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "record-source-contracts":
        from ..index.dense_check import inspect_scoped_source_contracts

        print(json.dumps(inspect_scoped_source_contracts(args.snapshot, args.record_id), ensure_ascii=False))
        return 0
    if args.action == "record-provenance":
        from ..index.dense_check import inspect_scoped_record_provenance

        result = inspect_scoped_record_provenance(args.snapshot, args.record_id,
                                                  check_source_contract=args.check_source_contract)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "record-index-impact":
        from ..index.dense_check import inspect_scoped_record_index_impact

        result = inspect_scoped_record_index_impact(args.snapshot, args.record_id, max_chunks=args.max_chunks,
                                                     max_hops=args.max_hops, max_nodes=args.max_nodes,
                                                     include_activity=args.include_activity, activity_limit=args.activity_limit,
                                                     cursor=args.cursor)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "query-source-contracts":
        from ..index.dense_check import inspect_query_source_contracts

        print(json.dumps(inspect_query_source_contracts(args.output, publication_id=args.publication_id), ensure_ascii=False))
        return 0
    if args.action == "query-quality":
        from ..index.dense_check import inspect_query_quality

        print(json.dumps(inspect_query_quality(args.output, publication_id=args.publication_id,
                                               include_history=args.include_history), ensure_ascii=False))
        return 0
    if args.action == "query-dossier":
        from ..search.service import inspect_scoped_query_dossier

        result = inspect_scoped_query_dossier(args.output, publication_id=args.publication_id,
                                              include_history=args.include_history)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "query-candidates":
        from ..index.dense_check import create_query_candidates

        print(json.dumps(create_query_candidates(args.output, publication_id=args.publication_id), ensure_ascii=False))
        return 0
    if args.action == "query-candidates-verify":
        from ..index.dense_check import verify_query_candidates

        print(json.dumps(verify_query_candidates(args.output, args.manifest), ensure_ascii=False))
        return 0
    if args.action == "query-candidates-publish":
        from ..index.dense_check import publish_query_candidates

        result = publish_query_candidates(args.output, args.manifest, publication_id=args.publication_id)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["state"] == "published" else 1
    if args.action == "query-candidates-reconcile":
        from ..index.dense_check import reconcile_query_candidates

        result = reconcile_query_candidates(args.manifest, receipt_id=args.receipt_id)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["state"] == "published" else 1
    if args.action == "query-impact":
        from ..search.service import inspect_scoped_query_lineage

        result = inspect_scoped_query_lineage(args.output, args.record_id, publication_id=args.publication_id,
                                              max_hops=args.max_hops, max_nodes=args.max_nodes)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "query-focus-prepare":
        from ..search.service import prepare_scoped_query_focus

        result = prepare_scoped_query_focus(args.output, args.request, args.record_id, publication_id=args.publication_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.action == "query-verify-request":
        from ..index.dense_check import verify_scoped_query_request

        result = verify_scoped_query_request(args.output, args.request, publication_id=args.publication_id)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["status"] == "match" else 1
    if args.action == "query-verify-records":
        from ..index.dense_check import verify_scoped_query_records

        result = verify_scoped_query_records(args.output, args.record_id, publication_id=args.publication_id)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action in {"query-verify-spans", "query-verify-evidence"}:
        from ..index.dense_check import verify_scoped_query_spans
        from ..search.service import verify_scoped_query_evidence

        with args.spans.open("rb") as stream:
            raw = stream.read(512 * 1024 + 1)
        if len(raw) > 512 * 1024:
            parser.error("span request exceeds its size limit")
        request = json.loads(raw)
        if not isinstance(request, dict) or set(request) != {"spans"}:
            parser.error("span request must contain only spans")
        verify = verify_scoped_query_evidence if args.action == "query-verify-evidence" else verify_scoped_query_spans
        result = verify(args.output, request["spans"], publication_id=args.publication_id)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.action == "query-read":
        from ..search.service import read_scoped_query
        from ..search.service import read_scoped_query_by_publication

        if (args.output is None) == (args.artifact_dir is None):
            parser.error("query-read requires exactly one of --artifact-dir or legacy --output")
        payload = (read_scoped_query_by_publication(args.publication_id, artifact_root=args.artifact_dir)
                   if args.artifact_dir is not None
                   else read_scoped_query(args.output, publication_id=args.publication_id))
        sys.stdout.buffer.write(payload)
        return 0
    if args.action == "query-reconcile":
        result = _reconcile_query(args.output, publication_id=args.publication_id)
        print(json.dumps(result))
        return 0 if result["state"] == "published" else 1
    if args.action == "index-query":
        from ..search.service import submit_scoped_query

        if (not math.isfinite(args.budget_seconds) or not 0 < args.budget_seconds <= 600
                or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.run_id)
                or Path(args.output_name).name != args.output_name or args.output_name in {"", ".", ".."}
                or not args.artifact_dir.is_dir() or not args.snapshot.is_file() or not args.request.is_file()):
            parser.error("index query requires valid paths, run ID, output name and a finite budget up to 600s")
        summary = submit_scoped_query(journal_path=args.journal, run_id=args.run_id, artifact_dir=args.artifact_dir,
            output_name=args.output_name, snapshot_path=args.snapshot, request_path=args.request,
            expected_gpu_name=args.expected_gpu_name, budget_seconds=args.budget_seconds)
        print(json.dumps(summary, ensure_ascii=False))
        return 0 if summary["state"] == "succeeded" and summary.get("publication_state") == "published" else 1
    if args.action in {"index-publish", "index-evaluate", "index-collision-evaluate", "index-natural-evaluate", "index-rewrite-probe", "index-answer-probe", "index-blocked-compare",
                       "index-batch-evaluate"}:
        if (not math.isfinite(args.budget_seconds) or not 0 < args.budget_seconds <= 600
                or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.run_id)
                or Path(args.output_name).name != args.output_name or args.output_name in {"", ".", ".."}
                or not args.artifact_dir.is_dir() or not args.snapshot.is_file()
                or (args.action in {"index-natural-evaluate", "index-rewrite-probe", "index-answer-probe", "index-blocked-compare"} and
                    (not args.suite.is_file() or not re.fullmatch(r"[0-9a-f]{64}", args.suite_sha256)))):
            parser.error("index operation requires valid paths, run ID, output name and a finite budget up to 600s")
        root = args.artifact_dir.resolve(strict=True)
        argv = [sys.executable, "-m", _DENSE, "--generation-output", str(root / args.output_name),
                "--scoped-snapshot", str(args.snapshot.resolve(strict=True))]
        if args.action == "index-publish":
            snapshot_digest = hashlib.sha256(_read_regular_input(args.snapshot, 4 * 1024 * 1024)).hexdigest()
            argv.extend(("--publish-scoped", "--publish-input-sha256", snapshot_digest))
        elif args.action == "index-evaluate":
            argv.append("--evaluate-scoped")
        elif args.action == "index-batch-evaluate":
            argv.append("--batch-evaluate")
        elif args.action == "index-natural-evaluate":
            argv.extend(("--natural-evaluate", str(args.suite.resolve(strict=True)), "--suite-sha256", args.suite_sha256))
        elif args.action == "index-rewrite-probe":
            argv.extend(("--rewrite-probe", str(args.suite.resolve(strict=True)), "--suite-sha256", args.suite_sha256))
        elif args.action == "index-answer-probe":
            argv.extend(("--answer-probe", str(args.suite.resolve(strict=True)), "--suite-sha256", args.suite_sha256))
        elif args.action == "index-blocked-compare":
            argv.extend(("--blocked-compare", str(args.suite.resolve(strict=True)), "--suite-sha256", args.suite_sha256))
        else:
            argv.append("--collision-evaluate")
        if args.action == "index-publish" and args.journal.is_symlink():
            raise PermissionError("publication journal must not be a symbolic link")
        journal = JobStore(args.journal)
        reserved = False
        try:
            max_vram = (_rewrite_probe_vram(args.suite) if args.action == "index-rewrite-probe" else
                        4 * 1024**3 if args.action == "index-answer-probe" else 2 * 1024**3)
            job_budget = {"wall_seconds": args.budget_seconds, "max_vram_bytes": max_vram,
                          "max_artifact_bytes": 8 * 1024**2}
            if args.action == "index-publish":
                from .store import read_index_publication_intent

                journal.reserve_index_publication(args.run_id, artifact_root=root,
                    snapshot_path=args.snapshot.resolve(strict=True), snapshot_sha256=snapshot_digest,
                    output_name=args.output_name, expected_gpu_name=args.expected_gpu_name,
                    budget=job_budget, cwd=Path.cwd())
                reserved = True
                journal_path = args.journal.resolve(strict=True)
                _, intent_digest = read_index_publication_intent(journal_path, args.run_id)
                argv.extend(("--publish-job-id", args.run_id, "--publish-intent-sha256", intent_digest,
                             "--publish-journal", str(journal_path)))
            result = run_job(journal, args.run_id, argv=argv, cwd=Path.cwd(), artifact_root=root,
                             output_paths=[args.output_name], device="cuda:0", workload_kind="neural",
                             expected_gpu_name=args.expected_gpu_name,
                             budget=job_budget)
            summary = {key: result.get(key) for key in ("state", "pid", "exit_code", "gpu_fault")}
            print(json.dumps(summary, ensure_ascii=False))
            return 0 if result["state"] == "succeeded" else 1
        except BaseException:
            if reserved:
                try:
                    journal.close_unstarted_index_publication(args.run_id)
                except (OSError, ValueError, IndexError, sqlite3.Error):
                    pass  # Keep an unresolved intent blocked if closure cannot be recorded.
            raise
        finally:
            journal.close()
    if args.action in {"import-commit", "import-resume"} and (
        not math.isfinite(args.budget_seconds) or not 0 < args.budget_seconds <= 86400
    ):
        parser.error("import budget must be finite and in (0, 86400]")
    if args.action in {"status", "import-resume"} and not args.journal.is_file():
        parser.error("job journal does not exist")
    if args.action == "import-resume" and (Path(args.output_name).name != args.output_name
                                            or args.output_name in {"", ".", ".."}
                                            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.run_id)
                                            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.previous_run_id)):
        parser.error("replay requires valid run IDs and a single output filename")
    if args.action in {"inventory", "snapshot-build", "import-commit"}:
        if (Path(args.output_name).name != args.output_name or args.output_name in {"", ".", ".."}):
            parser.error("output-name must be a single filename")
        if not args.artifact_dir.is_dir() or (args.action in {"inventory", "import-commit"} and not args.database.is_file()):
            parser.error("artifact directory and database must already exist")
        if args.action == "import-commit" and (not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.run_id)
                                                or not args.project_root.is_dir() or not args.preview.is_file()):
            parser.error("import requires a valid run ID, project root and preview file")
    if args.action == "snapshot-build" and args.scope_file is not None:
        from ..search.service import stage_scoped_snapshot

        result = stage_scoped_snapshot(journal_path=args.journal, run_id=args.run_id, artifact_dir=args.artifact_dir,
            output_name=args.output_name, scope_path=args.scope_file, budget_seconds=args.budget_seconds,
            kgraph_path=args.kgraph)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["state"] == "succeeded" else 1
    journal = JobStore(args.journal)
    try:
        if args.action == "status":
            result = journal.recover(args.run_id)
            table = journal.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_preflights'"
            ).fetchone()
            row = (journal.db.execute("SELECT payload_json FROM job_preflights WHERE run_id=?", (args.run_id,)).fetchone()
                   if table else None)
            entry_point = json.loads(row[0]).get("entry_point") if row else None
            if result["state"] == "succeeded":
                if entry_point == _INVENTORY:
                    summary = journal.inspect_inventory_result(args.run_id)
                    result["coverage" if "coverage_status" in summary else "inventory"] = summary
                elif entry_point == _SNAPSHOT:
                    result["snapshot_status"] = "requires_full_freshness_check"
            if entry_point == "audit_import_commit":
                result["import_progress"] = journal.inspect_import_progress(args.run_id)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        replay_source = None
        if args.action == "import-resume":
            prior = journal.db.execute("SELECT artifact_root FROM jobs WHERE run_id=?", (args.previous_run_id,)).fetchone()
            if prior is None:
                raise KeyError(args.previous_run_id)
            root = Path(prior["artifact_root"]).resolve(strict=True)
            if ((root / args.output_name).exists() or (root / args.output_name).is_symlink()
                    or any((root / f"{args.run_id}.{channel}.log").exists() for channel in ("stdout", "stderr"))):
                raise ValueError("replay output and logs must not exist")
            reservation = journal.reserve_import_replay(args.previous_run_id, args.run_id)
            prior_intent = reservation["intent"]
            replay_source = args.previous_run_id
            args.project_root = Path(prior_intent["project_root"])
            args.database = Path(prior_intent["database"])
            args.preview = Path(prior_intent["preview_path"])
            args.dataset = prior_intent["dataset_id"]
            args.source = prior_intent["source"]
            args.reviewer_id = prior_intent["reviewer_id"]
            args.action = "import-commit"
        else:
            root = args.artifact_dir.resolve()
        if args.action == "import-commit":
            result = submit_import_commit(journal=journal, run_id=args.run_id, artifact_dir=root,
                output_name=args.output_name, project_root=args.project_root, database=args.database,
                preview=args.preview, dataset_id=args.dataset, source=args.source, reviewer_id=args.reviewer_id,
                budget_seconds=args.budget_seconds, replay_of=replay_source,
                prior_intent=prior_intent if replay_source is not None else None)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["state"] == "succeeded" else 1
        if args.action == "snapshot-build":
            argv = [sys.executable, "-m", _SNAPSHOT, "--output", str(root / args.output_name),
                    "--kgraph", str(args.kgraph)]
            result = run_job(journal, args.run_id, argv=argv, cwd=root, artifact_root=root,
                             output_paths=[args.output_name], device="none", workload_kind="control",
                             budget={"wall_seconds": args.budget_seconds, "max_artifact_bytes": 16 * 1024 * 1024})
            if result["state"] == "succeeded":
                result["snapshot_status"] = "staged_unverified"
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["state"] == "succeeded" else 1
        argv = [sys.executable, "-m", _INVENTORY, str(args.database.resolve()), "--output",
                str(root / args.output_name), "--page-size", str(args.page_size), "--max-pages", str(args.max_pages),
                "--budget-seconds", str(args.budget_seconds)]
        for revision in args.revision:
            argv.extend(("--revision", revision))
        if args.resume is not None:
            argv.extend(("--resume", str(args.resume.resolve(strict=True))))
        result = run_job(journal, args.run_id, argv=argv, cwd=root, artifact_root=root,
                         output_paths=[args.output_name], device="none", workload_kind="control",
                         budget={"wall_seconds": args.budget_seconds + 3,
                                 "max_artifact_bytes": args.max_artifact_bytes})
        if result["state"] == "succeeded":
            result["inventory"] = journal.inspect_inventory_result(args.run_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["state"] == "succeeded" else 1
    finally:
        journal.close()


if __name__ == "__main__":
    raise SystemExit(main())
