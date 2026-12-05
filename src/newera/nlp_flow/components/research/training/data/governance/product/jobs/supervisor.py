"""Bounded local subprocess supervision; no shell and no automatic retries."""

from __future__ import annotations

import hashlib
import errno
import fcntl
import json
import os
import re
import selectors
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from .store import JobStore, process_identity
from .gpu_monitor import DeviceWatchdog, hip_pci_bus_id, read_device_identity


def _worker_launch_command(command: list[str]) -> list[str]:
    """Wrap Python module/file workers to distinguish child-side disk exhaustion."""
    runner = "newera.nlp_flow.components.research.training.data.governance.product.jobs.worker_runner"
    if command[0] != os.path.abspath(sys.executable):
        return command
    if len(command) >= 3 and command[1] == "-m":
        return [command[0], "-m", runner, "--module", command[2], *command[3:]]
    if len(command) >= 2 and command[1].endswith(".py"):
        return [command[0], "-m", runner, "--script", command[1], *command[2:]]
    return command


_CONTROL_MODULES = frozenset({
    "newera.nlp_flow.components.research.training.data.governance.product.catalog.batch",
    "newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker",
    "newera.nlp_flow.components.research.training.data.governance.product.index.symbol_eval",
})
# Tests may inject an explicit temporary workspace; production leaves this unset.
_REPO_ROOT: Path | None = None
_BARRIER_WRAPPER = ("import os,sys; fd=int(sys.argv[1]); token=os.read(fd,1); os.close(fd); "
                    "token==b'1' or sys.exit(125); os.execvpe(sys.argv[2],sys.argv[2:],os.environ)")


def _workspace_root() -> Path:
    """Resolve source-bound product resources from the configured workspace."""
    if _REPO_ROOT is not None:
        return Path(_REPO_ROOT).resolve(strict=True)
    from ...runtime.context import current_runtime_context

    return current_runtime_context().require_project_root()


def _snapshot_path_is_confined(snapshot_path: Path, *, workspace: Path) -> bool:
    """Accept snapshots only from the workspace or the configured artifact mount."""
    from ...runtime.context import current_runtime_context

    resolved = snapshot_path.resolve(strict=True)
    roots = [Path(workspace).resolve(strict=True)]
    artifact_root = current_runtime_context().artifact_root
    try:
        roots.append(artifact_root.resolve(strict=True))
    except FileNotFoundError:
        pass
    return any(resolved.is_relative_to(root) for root in roots)


def _catalog_state_root() -> Path:
    """Resolve mutable catalog state independently from package code."""
    if _REPO_ROOT is not None:
        return Path(_REPO_ROOT) / ".data/training_data_catalog"
    from ...runtime.context import current_runtime_context

    return current_runtime_context().data_root / "training_data_catalog"


class IndexPublicationBusy(RuntimeError):
    """Another supervised index publication holds the catalog-wide lease."""


def _acquire_index_publication_lock() -> int:
    """Acquire the catalog-wide publication lock without affecting other GPU workloads."""
    directory = _catalog_state_root().resolve(strict=True)
    fd = os.open(directory / ".index-publication.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        current = os.stat(directory / ".index-publication.lock", follow_symlinks=False)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                or info.st_nlink != 1 or (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino)):
            raise PermissionError("catalog publication lock must be a private regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise IndexPublicationBusy("another catalog index publication is running") from exc
        return fd
    except BaseException:
        os.close(fd)
        raise


def _needs_startup_barrier(command: list[str], workload_kind: str) -> bool:
    """Gate receipted checks and previews until worker identity is durably registered."""
    return ((workload_kind == "neural" and len(command) == 16
             and command[1:3] == ["-m", "newera.nlp_flow.components.research.training.data.governance.product.index.dense_check"]
             and command[7:9] == ["--publish-scoped", "--publish-input-sha256"])
            or (workload_kind == "control" and len(command) >= 3
            and command[1:3] == ["-m", "newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker"]
            and ("--snapshot-check-run" in command or "--index-preflight-run" in command
                 or "--preview-expected-manifest-sha256" in command
                 or "--commit-preview" in command))
            or (workload_kind == "control" and len(command) in {14, 16}
                and Path(command[1]).resolve() == (_workspace_root() / "project/scripts/data/corpus/governance_rag.py").resolve()
                and command[2] == "query" and command[9] == "--control-fts"))


def _read_regular_input(path: Path, maximum: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise PermissionError("supervised input must be a regular file")
        data = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    if (len(data) > maximum or len(data) != before.st_size
            or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
        raise PermissionError("supervised input changed or exceeds its limit")
    return data


def _execution_environment(command: list[str], workload_kind: str) -> dict[str, str]:
    """Bind resolved governance roots and remove volatile query tracing IDs."""
    environment = dict(os.environ)
    governance_worker = (
        workload_kind == "neural"
        or (len(command) >= 3 and command[1] == "-m" and command[2] in _CONTROL_MODULES)
        or (workload_kind == "control" and len(command) > 1
            and Path(command[1]).resolve() == (_workspace_root() / "project/scripts/data/corpus/governance_rag.py").resolve())
    )
    runtime_keys = {
        "NEWERA_RUNTIME_PROJECT_ROOT", "NEWERA_RUNTIME_RESOURCE_ROOT", "NEWERA_RUNTIME_DATA_ROOT",
        "NEWERA_RUNTIME_MODEL_CACHE_ROOT", "NEWERA_RUNTIME_ARTIFACT_ROOT", "NEWERA_RUNTIME_REGISTRY_PATH",
        "NEWERA_RUNTIME_ACCESS_POLICY_PATH", "NEWERA_RUNTIME_IMPLEMENTATION_MANIFEST",
        "NEWERA_RUNTIME_IMPLEMENTATION_SHA256",
    }
    if governance_worker and any(environment.get(key) for key in runtime_keys):
        from ...runtime.context import RuntimeContext

        context = RuntimeContext.from_environment(environment)
        environment.update(context.environment_bindings())
    elif governance_worker:
        from ...runtime.context import current_runtime_context

        try:
            context = current_runtime_context(environ=environment)
        except RuntimeError:
            context = None
        if context is not None:
            environment.update(context.environment_bindings())
    if (workload_kind == "neural" and len(command) == 11 and command[7] == "--query-scoped"
            and command[9] == "--input-sha256"):
        environment.pop("CODEX_TOOL_CALL_ID", None)
    return environment


def _validate_control_command(command: list[str]) -> None:
    """Limit non-neural execution to reviewed product control-plane modules."""
    if (Path(command[0]) != Path(os.path.abspath(sys.executable)) or len(command) < 3
            or command[1] != "-m" or command[2] not in _CONTROL_MODULES):
        raise PermissionError("control jobs require an approved non-neural product module")


def _validate_control_fts_command(command: list[str], root: Path, outputs: list[str], *,
                                  journal: JobStore | None = None, run_id: str | None = None) -> None:
    """Admit only digest-bound scoped FTS, never a neural query under control accounting."""
    workspace = _workspace_root()
    script = (workspace / "project/scripts/data/corpus/governance_rag.py").resolve()
    if (len(command) not in {14, 16} or Path(command[0]) != Path(os.path.abspath(sys.executable))
            or Path(command[1]).resolve() != script or command[2:4] != ["query", "--input"]
            or command[5] != "--snapshot" or command[7] != "--output" or command[9] != "--control-fts"
            or command[10] != "--input-sha256" or command[12] != "--snapshot-sha256"
            or (len(command) == 16 and (command[14] != "--retry-of"
                or re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", command[15]) is None))
            or any(re.fullmatch(r"[0-9a-f]{64}", command[i]) is None for i in (11, 13))):
        raise PermissionError("control FTS requires the fixed digest-bound command")
    request_path, snapshot_path, output = (Path(command[i]) for i in (4, 6, 8))
    if (not request_path.is_absolute() or not snapshot_path.is_absolute() or not output.is_absolute()
            or not request_path.resolve().is_relative_to(workspace)
            or not snapshot_path.resolve().is_relative_to(workspace)
            or len(outputs) != 1 or output.resolve() != (root / outputs[0]).resolve()):
        raise PermissionError("control FTS paths are outside their authorized roots")
    request_raw = _read_regular_input(request_path, 1024 * 1024)
    snapshot_raw = _read_regular_input(snapshot_path, 4 * 1024 * 1024)
    if (hashlib.sha256(request_raw).hexdigest() != command[11]
            or hashlib.sha256(snapshot_raw).hexdigest() != command[13]):
        raise PermissionError("control FTS inputs differ from their digests")
    request, snapshot = json.loads(request_raw), json.loads(snapshot_raw)
    from ..catalog.scoped_snapshot import SCHEMA, validate_scoped_request
    if (not isinstance(request, dict) or request.get("retrieval") != "fts"
            or not isinstance(snapshot, dict) or snapshot.get("schema") != SCHEMA):
        raise PermissionError("control FTS requires a scoped FTS request")
    validate_scoped_request(snapshot, request, model_path=workspace / snapshot.get("model_path", ""),
                            root=workspace, max_records=100)
    if len(command) == 16:
        source_id = command[15]
        if journal is None or run_id is None or source_id == run_id:
            raise PermissionError("FTS retry requires distinct jobs in one journal")
        source = journal.db.execute("SELECT state,artifact_root FROM jobs WHERE run_id=?", (source_id,)).fetchone()
        prior = journal.db.execute("SELECT payload_json FROM job_preflights WHERE run_id=?", (source_id,)).fetchone()
        if (source is None or prior is None or journal.recover(source_id)["state"] not in {"unknown", "failed", "interrupted"}
                or not journal._worker_termination_confirmed(source_id)):
            raise PermissionError("FTS retry requires a confirmed terminated unsuccessful worker")
        preflight = json.loads(prior[0])
        binding = preflight.get("fts_binding") if isinstance(preflight, dict) else None
        old_root = Path(source[1]).resolve(strict=True)
        if (not isinstance(preflight, dict) or preflight.get("entry_point") != "scoped_fts_query" or not isinstance(binding, dict)
                or binding.get("request_path") != command[4] or binding.get("request_sha256") != command[11]
                or root.is_relative_to(old_root) or old_root.is_relative_to(root)):
            raise PermissionError("FTS retry must preserve the request and use a separate artifact directory")


def _rewrite_probe_vram(suite_path: Path) -> int:
    with suite_path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("rewrite suite exceeds its size limit")
    suite = json.loads(raw)
    profile = suite.get("probe_model", "qwen_0_5b") if isinstance(suite, dict) else None
    if not isinstance(profile, str) or profile not in {"qwen_0_5b", "qwen_3b_research"}:
        raise ValueError("unsupported rewrite model profile")
    return (8 if profile == "qwen_3b_research" else 2) * 1024**3


def _validate_neural_command(command: list[str], root: Path, outputs: list[str]) -> None:
    """Allow only bounded GPU-gated embedding or scoped audit query entry points."""
    dense_check = "newera.nlp_flow.components.research.training.data.governance.product.index.dense_check"
    if (len(command) in {7, 8, 9, 10, 11, 16} and command[1:4] == ["-m", dense_check, "--generation-output"]
            and (len(command) == 7 or (len(command) == 8 and command[7] in {
                "--publish-scoped", "--evaluate-scoped", "--collision-evaluate", "--batch-evaluate"})
                 or (len(command) == 9 and command[7] == "--query-scoped")
                 or (len(command) == 10 and command[7:9] == ["--publish-scoped", "--publish-input-sha256"])
                 or (len(command) == 16 and command[7:9] == ["--publish-scoped", "--publish-input-sha256"]
                     and command[10] == "--publish-job-id" and command[12] == "--publish-intent-sha256"
                     and command[14] == "--publish-journal")
                 or (len(command) == 11 and command[7] == "--query-scoped" and command[9] == "--input-sha256")
                 or (len(command) == 11 and command[7] in {"--natural-evaluate", "--rewrite-probe", "--answer-probe", "--blocked-compare"} and command[9] == "--suite-sha256"))
            and command[5] == "--scoped-snapshot"):
        from ..catalog.scoped_snapshot import SCHEMA, SCOPED_QUERY_MAX_RECORDS, validate_scoped_request

        output, snapshot_path = Path(command[4]), Path(command[6])
        if (Path(command[0]) != Path(os.path.abspath(sys.executable)) or len(outputs) != 1
                or not output.is_absolute() or output.resolve() != (root / outputs[0]).resolve()
                or not snapshot_path.is_absolute() or not _snapshot_path_is_confined(snapshot_path, workspace=_workspace_root())
                or snapshot_path.stat().st_size > 4 * 1024 * 1024):
            raise ValueError("scoped GPU generation requires confined output and bounded snapshot")
        snapshot_bytes = _read_regular_input(snapshot_path, 4 * 1024 * 1024)
        if len(command) in {10, 16} and (not re.fullmatch(r"[0-9a-f]{64}", command[9])
                                   or hashlib.sha256(snapshot_bytes).hexdigest() != command[9]):
            raise PermissionError("publication snapshot differs from its bound digest")
        if len(command) == 16:
            from .store import read_index_publication_intent

            journal_path = Path(command[15])
            if not journal_path.is_absolute() or not re.fullmatch(r"[0-9a-f]{64}", command[13]):
                raise ValueError("invalid publication intent reference")
            intent, digest = read_index_publication_intent(journal_path, command[11])
            if (digest != command[13] or intent["snapshot_sha256"] != command[9]
                    or intent["snapshot_path"] != command[6] or intent["artifact_root"] != str(root)
                    or str(root / intent["output_name"]) != command[4]):
                raise PermissionError("publication command differs from immutable intent")
        snapshot = json.loads(snapshot_bytes)
        scope = snapshot.get("scope", {}) if isinstance(snapshot, dict) else {}
        ids, datasets = scope.get("record_ids"), scope.get("dataset_ids")
        max_records = (4 if len(command) == 8 and command[7] == "--batch-evaluate" else
                       2 if len(command) == 7 else
                       SCOPED_QUERY_MAX_RECORDS if len(command) in {9, 11} and command[7] == "--query-scoped" else
                       SCOPED_QUERY_MAX_RECORDS if len(command) == 11 and command[7] in {"--blocked-compare", "--natural-evaluate"} else
                       100 if len(command) == 11 and command[7] in {"--rewrite-probe", "--answer-probe"} else 16)
        if (not isinstance(snapshot, dict) or snapshot.get("schema") != SCHEMA or not isinstance(ids, list)
                or not 1 <= len(ids) <= max_records
                or not isinstance(datasets, list) or len(datasets) != 1):
            raise PermissionError(f"scoped GPU operation requires 1-{max_records} audit/train records")
        request = {"purpose": "audit_content_review", "retrieval": "record_hybrid", "record_ids": ids,
                   "splits": {dataset: "train" for dataset in datasets}}
        workspace = _workspace_root()
        from ...runtime.context import current_runtime_context

        context = current_runtime_context()
        model_path = (context.resolve_project_path(snapshot["model_path"], field="snapshot model path")
                      if context.project_root is not None and context.project_root.resolve() == workspace.resolve()
                      else workspace / snapshot["model_path"])
        validate_scoped_request(snapshot, request, model_path=model_path, root=workspace)
        if len(command) == 11 and command[7] != "--query-scoped":
            suite_path = Path(command[8])
            if (not suite_path.is_absolute() or not suite_path.resolve().is_relative_to(root)
                    or suite_path.stat().st_size > 1024 * 1024
                    or not re.fullmatch(r"[0-9a-f]{64}", command[10])):
                raise ValueError("natural evaluation requires a bounded suite inside the artifact directory and SHA-256")
            with suite_path.open("rb") as stream:
                suite_bytes = stream.read(1024 * 1024 + 1)
            if len(suite_bytes) > 1024 * 1024 or hashlib.sha256(suite_bytes).hexdigest() != command[10]:
                raise PermissionError("natural evaluation suite digest changed")
        if len(command) in {9, 11} and command[7] == "--query-scoped":
            request_path = Path(command[8])
            if (not request_path.is_absolute() or not _snapshot_path_is_confined(request_path, workspace=_workspace_root())
                    or request_path.stat().st_size > 1024 * 1024):
                raise ValueError("scoped query requires a confined bounded request")
            request_bytes = _read_regular_input(request_path, 1024 * 1024)
            if (len(command) == 11 and (not re.fullmatch(r"[0-9a-f]{64}:[0-9a-f]{64}", command[10])
                    or command[10] != hashlib.sha256(request_bytes).hexdigest() + ":" + hashlib.sha256(snapshot_bytes).hexdigest())):
                raise PermissionError("resumed query inputs differ from the recorded intent")
            requested = json.loads(request_bytes)
            if (not isinstance(requested, dict) or set(requested) - {"query", "limit", "source_path", "source_family", "include_graph", "domain_query_view", "exclude_record_ids", "exclude_source_ids", "max_chunks_per_record", "include_record_ids", "expected_snapshot_id", "prefer_definition_headers", "prefer_lexical_dense_consensus", "retrieval_alias", "unique_alias_lexical", "han_path_hint", "tantivy_recall"}
                    or not isinstance(requested.get("query"), str) or not requested["query"].strip()
                    or len(requested["query"]) > 32768):
                raise ValueError("scoped query request is invalid")
            if "tantivy_recall" in requested and type(requested["tantivy_recall"]) is not bool:
                raise ValueError("tantivy_recall must be boolean")
            if "include_graph" in requested and not isinstance(requested["include_graph"], bool):
                raise ValueError("include_graph must be boolean")
            if "expected_snapshot_id" in requested and (not isinstance(requested["expected_snapshot_id"], str)
                    or not 1 <= len(requested["expected_snapshot_id"]) <= 512):
                raise ValueError("expected_snapshot_id must be a bounded snapshot ID")
            if "domain_query_view" in requested and not isinstance(requested["domain_query_view"], bool):
                raise ValueError("domain_query_view must be boolean")
            if "han_path_hint" in requested and (not isinstance(requested["han_path_hint"], bool)
                    or (requested["han_path_hint"] and len(requested["query"]) > 512)):
                raise ValueError("han_path_hint requires a boolean and query of at most 512 characters")
            if "retrieval_alias" in requested and (not isinstance(requested["retrieval_alias"], str)
                    or not requested["retrieval_alias"].strip() or len(requested["retrieval_alias"]) > 512
                    or requested["retrieval_alias"] == requested["query"] or requested.get("domain_query_view", False)):
                raise ValueError("retrieval_alias must be a distinct bounded query without domain_query_view")
            if "unique_alias_lexical" in requested and (
                    not isinstance(requested["unique_alias_lexical"], bool)
                    or (requested["unique_alias_lexical"] and "retrieval_alias" not in requested)):
                raise ValueError("unique_alias_lexical requires a retrieval alias")
            if "max_chunks_per_record" in requested and (isinstance(requested["max_chunks_per_record"], bool)
                    or not isinstance(requested["max_chunks_per_record"], int)
                    or not 1 <= requested["max_chunks_per_record"] <= 10):
                raise ValueError("max_chunks_per_record must be in [1,10]")
            if "prefer_definition_headers" in requested and (
                    not isinstance(requested["prefer_definition_headers"], bool)
                    or (requested["prefer_definition_headers"] and requested.get("max_chunks_per_record") != 1)):
                raise ValueError("prefer_definition_headers requires max_chunks_per_record=1")
            if "prefer_lexical_dense_consensus" in requested and (
                    not isinstance(requested["prefer_lexical_dense_consensus"], bool)
                    or (requested["prefer_lexical_dense_consensus"] and requested.get("max_chunks_per_record") != 1)):
                raise ValueError("prefer_lexical_dense_consensus requires max_chunks_per_record=1")
            if "source_path" in requested:
                from ..search.symbol import validate_source_path

                validate_source_path(requested["source_path"])
            if "source_family" in requested:
                from ..search.symbol import validate_source_family

                validate_source_family(requested["source_family"])
            if "exclude_record_ids" in requested:
                from ..search.symbol import validate_excluded_record_ids

                validate_excluded_record_ids(requested["exclude_record_ids"])
            if "include_record_ids" in requested:
                from ..search.symbol import validate_included_record_ids

                validate_included_record_ids(requested["include_record_ids"])
            if set(requested.get("include_record_ids", [])).intersection(requested.get("exclude_record_ids", [])):
                raise ValueError("included records must not be excluded")
            if "exclude_source_ids" in requested:
                from ..search.symbol import validate_excluded_source_ids

                validate_excluded_source_ids(requested["exclude_source_ids"])
            limit = requested.get("limit", 10)
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
                raise ValueError("scoped query limit must be in [1,100]")
        return
    if len(command) == 5 and command[1:3] == ["-m", dense_check] and command[3] in {"--output", "--generation-output"}:
        output = Path(command[4])
        if (Path(command[0]) != Path(os.path.abspath(sys.executable)) or len(outputs) != 1
                or not output.is_absolute() or output.resolve() != (root / outputs[0]).resolve()):
            raise ValueError("dense comparison requires the declared absolute output path")
        return
    script = (_workspace_root() / "project/scripts/data/corpus/governance_rag.py").resolve()
    if (len(command) < 3 or Path(command[0]) != Path(os.path.abspath(sys.executable))
            or Path(command[1]).resolve() != script or command[2] not in {"embed", "query"}):
        raise PermissionError("neural jobs require an approved ROCm governance entry point")
    options: dict[str, str] = {}
    allowed = {"--max-chunks", "--output", "--device", "--model-path", "--encode-batch-size",
               "--write-batch-size", "--progress-every", "--kgraph", "--reviewer-id", "--snapshot", "--input"}
    args = command[3:]
    if len(args) % 2:
        raise ValueError("neural job options must use explicit option/value pairs")
    for offset in range(0, len(args), 2):
        key, value = args[offset:offset + 2]
        if key not in allowed or key in options or value.startswith("--"):
            raise ValueError("unsupported or repeated neural job option")
        options[key] = value
    try:
        output = Path(options["--output"])
    except KeyError as exc:
        raise ValueError("neural job requires an output path") from exc
    if options.get("--device", "cuda:0") != "cuda:0":
        raise ValueError("neural job requires cuda:0")
    if len(outputs) != 1 or not output.is_absolute() or output.resolve() != (root / outputs[0]).resolve():
        raise ValueError("neural output must match the declared artifact")
    if command[2] == "embed":
        try:
            chunks = int(options["--max-chunks"])
        except (KeyError, ValueError) as exc:
            raise ValueError("embedding requires bounded --max-chunks") from exc
        if not 1 <= chunks <= 100_000 or "--input" in options:
            raise ValueError("embedding requires 1-100000 chunks and no input file")
    else:
        if "--max-chunks" in options or not {"--input", "--snapshot"}.issubset(options):
            raise ValueError("query requires explicit scoped snapshot and input files")
        request_path, snapshot_path = Path(options["--input"]), Path(options["--snapshot"])
        if (not request_path.is_absolute() or not snapshot_path.is_absolute()
                or request_path.stat().st_size > 1024 * 1024 or snapshot_path.stat().st_size > 4 * 1024 * 1024):
            raise ValueError("query input and snapshot must be bounded absolute files")
        request = json.loads(request_path.read_bytes())
        snapshot = json.loads(snapshot_path.read_bytes())
        from ..catalog.scoped_snapshot import SCHEMA, validate_scoped_request

        if not isinstance(snapshot, dict) or snapshot.get("schema") != SCHEMA or not isinstance(request, dict):
            raise PermissionError("GPU query requires a scoped audit snapshot")
        if request.get("retrieval") == "fts":
            raise PermissionError("FTS exceeds the neural workload contract; use controlled FTS")
        workspace = _workspace_root()
        model_path = Path(options.get("--model-path", str(workspace / snapshot.get("model_path", ""))))
        validate_scoped_request(snapshot, request, model_path=model_path, root=workspace, max_records=100)


def _preflight_gpu(expected_name: str, max_vram_bytes: int) -> dict[str, Any]:
    """Require the existing ROCm guard and record shared-device admission evidence."""
    import torch

    from newera.runtime.rocm import check_rocm_device
    from ...runtime.gpu import require_rocm_cuda0

    device = require_rocm_cuda0(torch, "cuda:0")
    _, report = check_rocm_device(0, expected_name=expected_name, allow_gpu_contention=True)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if free_bytes < max_vram_bytes:
        raise RuntimeError("insufficient free GPU memory for the declared budget")
    return {"device": str(device), "free_bytes": free_bytes, "total_bytes": total_bytes,
            "declared_max_vram_bytes": max_vram_bytes, "rocm_report": report,
            "physical_identity": read_device_identity(hip_pci_bus_id(0))}


class PreflightUnresolved(RuntimeError):
    """The owned preflight process did not exit after its timeout signal."""

    def __init__(self, pid: int):
        super().__init__(f"GPU preflight process {pid} did not exit after timeout")
        self.pid = pid


def _run_gpu_preflight(expected_name: str, max_vram_bytes: int, *, budget_seconds: float,
                       inherited_fds: tuple[int, ...] = ()) -> dict[str, Any]:
    """Isolate HIP and ROCm-SMI preflight so a stalled probe cannot block the supervisor."""
    code = ("import json,sys; from newera.nlp_flow.components.research.training.data.governance.product.jobs."
            "supervisor import _preflight_gpu; print(json.dumps(_preflight_gpu(sys.argv[1],int(sys.argv[2]))))")
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen([sys.executable, "-c", code, expected_name, str(max_vram_bytes)],
                                stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True,
                                pass_fds=inherited_fds)
        deadline = time.monotonic() + budget_seconds
        try:
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired as exc:
                    raise PreflightUnresolved(proc.pid) from exc
                raise TimeoutError("GPU preflight exceeded its budget")
            stdout.seek(0, os.SEEK_END)
            if stdout.tell() > 1024 * 1024:
                raise RuntimeError("GPU preflight output exceeded its bound")
            stdout.seek(0)
            if proc.returncode != 0:
                raise RuntimeError(f"GPU preflight failed with exit code {proc.returncode}")
            result = json.load(stdout)
            if not isinstance(result, dict):
                raise RuntimeError("GPU preflight returned an invalid report")
            return result
        except BaseException:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise


def _artifact_receipt(root: Path, paths: list[str], budget: int, run_id: str, command_hash: str,
                      *, exit_code: int = 0, failure_kind: str = "failed_output_v1") -> dict[str, Any]:
    started = time.monotonic()
    artifacts, total = [], 0
    for relative in paths:
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("output artifact is missing or outside its root")
        total += path.stat().st_size
        if total > budget:
            raise ValueError("output artifacts exceed the configured verification budget")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                if time.monotonic() - started > 5:
                    raise TimeoutError("output hashing exceeded its time budget")
                digest.update(block)
        artifacts.append({"path": relative, "sha256": digest.hexdigest()})
    result = {"run_id": run_id, "command_sha256": command_hash, "exit_code": exit_code, "artifacts": artifacts}
    if exit_code:
        result["kind"] = failure_kind
    return result


def run_job(
    journal: JobStore, run_id: str, *, argv: list[str], cwd: Path, artifact_root: Path,
    output_paths: list[str], budget: dict[str, Any], device: str, workload_kind: str,
    expected_gpu_name: str | None = None, cancelled: Callable[[], bool] | None = None,
    adopt_queued: bool = False,
) -> dict[str, Any]:
    """Supervise one job; serialize only index publication for the shared catalog."""
    module = "newera.nlp_flow.components.research.training.data.governance.product.index.dense_check"
    is_publication = (workload_kind == "neural" and isinstance(argv, list) and len(argv) in {8, 10, 16}
                      and argv[1:3] == ["-m", module] and argv[7] == "--publish-scoped")
    fd = _acquire_index_publication_lock() if is_publication else None
    try:
        return _run_job(journal, run_id, argv=argv, cwd=cwd, artifact_root=artifact_root,
            output_paths=output_paths, budget=budget, device=device, workload_kind=workload_kind,
            expected_gpu_name=expected_gpu_name, cancelled=cancelled, adopt_queued=adopt_queued,
            publication_lock_fd=fd)
    finally:
        if fd is not None:
            os.close(fd)


def _run_job(
    journal: JobStore, run_id: str, *, argv: list[str], cwd: Path, artifact_root: Path,
    output_paths: list[str], budget: dict[str, Any], device: str, workload_kind: str,
    expected_gpu_name: str | None = None,
    cancelled: Callable[[], bool] | None = None,
    adopt_queued: bool = False,
    publication_lock_fd: int | None = None,
) -> dict[str, Any]:
    """Execute one trusted command and persist its actual argv/environment hash and outcome.

    This is an internal single-host supervisor, not a sandbox: it admits only
    registered control and ROCm-gated neural entry points. Only this Popen-created process group may
    receive signals. Completed outputs are never deleted on errors.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id):
        raise ValueError("run ID must be a bounded filename-safe identifier")
    if (not isinstance(adopt_queued, bool) or workload_kind not in {"control", "neural"}
            or (workload_kind == "neural" and device != "cuda:0")):
        raise ValueError("neural work requires the ROCm cuda:0 device")
    if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) or not arg or "\0" in arg for arg in argv):
        raise ValueError("argv must contain nonempty strings")
    executable = shutil.which(argv[0])
    if executable is None:
        raise FileNotFoundError("executable not found")
    # Preserve a venv interpreter symlink: resolving it would silently escape the venv.
    command = [os.path.abspath(executable), *argv[1:]]
    if adopt_queued and (workload_kind != "neural" or device != "cuda:0" or len(command) != 11
                         or command[7] != "--query-scoped" or command[9] != "--input-sha256"):
        raise PermissionError("queued recovery requires a digest-bound ROCm query")
    control_fts = (workload_kind == "control" and len(command) > 1
                   and Path(command[1]).resolve() == (_workspace_root() / "project/scripts/data/corpus/governance_rag.py").resolve())
    if workload_kind == "control" and not control_fts:
        _validate_control_command(command)
    root = artifact_root.resolve(strict=True)
    working = cwd.resolve(strict=True)
    if not root.is_dir() or not working.is_dir():
        raise ValueError("artifact root and working directory must exist")
    if (not isinstance(output_paths, list) or not 1 <= len(output_paths) <= 32
            or any(not isinstance(name, str) for name in output_paths) or len(output_paths) != len(set(output_paths))):
        raise ValueError("a job must declare 1-32 distinct output paths")
    for name in output_paths:
        if (not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts
                or name in {f"{run_id}.stdout.log", f"{run_id}.stderr.log"}):
            raise ValueError("invalid output path")
        target = (root / name).resolve()
        if not target.is_relative_to(root) or target.exists() or (root / name).is_symlink():
            raise ValueError("output path must be absent and inside the artifact root")
    if control_fts:
        if device != "none":
            raise ValueError("controlled FTS uses device none")
        _validate_control_fts_command(command, root, output_paths, journal=journal, run_id=run_id)
    if workload_kind == "neural":
        _validate_neural_command(command, root, output_paths)
        if len(command) == 16:
            from .store import read_index_publication_intent

            intent, digest = read_index_publication_intent(Path(command[15]), command[11])
            journal_file = Path(journal.db.execute("PRAGMA database_list").fetchone()[2]).resolve(strict=True)
            if (command[11] != run_id or digest != command[13] or journal_file != Path(command[15]).resolve(strict=True)
                    or intent["expected_gpu_name"] != expected_gpu_name or intent["cwd"] != str(working)
                    or json.loads(intent["budget_json"]) != budget or not journal.owns_index_publication_intent(run_id)):
                raise PermissionError("publication supervisor contract differs from immutable intent")
        if len(command) == 11 and command[7] == "--answer-probe" and (
                not isinstance(budget.get("max_vram_bytes"), int) or budget["max_vram_bytes"] < 4 * 1024**3):
            raise ValueError("answer probe requires a 4 GiB GPU memory budget")
        if len(command) == 11 and command[7] == "--rewrite-probe" and (
                not isinstance(budget.get("max_vram_bytes"), int)
                or budget["max_vram_bytes"] < _rewrite_probe_vram(Path(command[8]))):
            raise ValueError("rewrite probe requires its model-specific GPU memory budget")
    environment = _execution_environment(command, workload_kind)
    gated = _needs_startup_barrier(command, workload_kind)
    identity = json.dumps({"argv": command, "cwd": str(working), "env": environment, "device": device,
                           "output_paths": output_paths,
                           "workload_kind": workload_kind,
                           **({"expected_gpu_name": expected_gpu_name} if workload_kind == "neural" else {}),
                           **({"startup_barrier": "worker_registered_v1"} if gated else {})},
                          sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    command_hash = hashlib.sha256(identity).hexdigest()
    if adopt_queued:
        for channel in ("stdout", "stderr"):
            log = root / f"{run_id}.{channel}.log"
            if log.exists() or log.is_symlink():
                raise PermissionError("queued job has an existing log artifact")
        token = journal.claim_exact_queued(run_id, command_sha256=command_hash, device=device,
                                           budget=budget, artifact_root=root)
    else:
        journal.create(run_id, command_sha256=command_hash, device=device, budget=budget, artifact_root=root)
        token = journal.claim(run_id)
    watchdog = None
    try:
        if device == "cuda:0":
            if not isinstance(expected_gpu_name, str) or not expected_gpu_name:
                raise ValueError("GPU runs require an expected GPU name")
            preflight_kwargs = {"budget_seconds": min(10.0, budget["wall_seconds"])}
            if publication_lock_fd is not None:
                preflight_kwargs["inherited_fds"] = (publication_lock_fd,)
            preflight = _run_gpu_preflight(expected_gpu_name, budget["max_vram_bytes"], **preflight_kwargs)
            watchdog = DeviceWatchdog(preflight["physical_identity"])
        else:
            preflight = None
        journal.db.execute("CREATE TABLE IF NOT EXISTS job_preflights (run_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL)")
        journal.db.execute("CREATE TRIGGER IF NOT EXISTS job_preflights_no_update BEFORE UPDATE ON job_preflights "
                           "BEGIN SELECT RAISE(ABORT,'job preflight is immutable'); END")
        journal.db.execute("CREATE TRIGGER IF NOT EXISTS job_preflights_no_delete BEFORE DELETE ON job_preflights "
                           "BEGIN SELECT RAISE(ABORT,'job preflight is immutable'); END")
        entry_point = command[2] if workload_kind == "control" else "governance_embed"
        fts_binding = None
        if control_fts:
            entry_point = "scoped_fts_query"
            fts_binding = {"request_path": command[4], "request_sha256": command[11],
                           "snapshot_path": command[6], "snapshot_sha256": command[13],
                           "output_path": command[8]}
            if len(command) == 16:
                fts_binding["retry_of"] = command[15]
        import_binding = None
        if workload_kind == "control" and "--commit-preview" in command:
            entry_point = "audit_import_commit"
            try:
                intent_sha = command[command.index("--intent-sha256") + 1]
                preview_sha = command[command.index("--preview-sha256") + 1]
            except (ValueError, IndexError) as error:
                raise ValueError("import command lacks intent or preview binding") from error
            if not re.fullmatch(r"[0-9a-f]{64}", intent_sha) or not re.fullmatch(r"[0-9a-f]{64}", preview_sha):
                raise ValueError("import command has invalid intent or preview digest")
            import_binding = {"intent_sha256": intent_sha, "preview_sha256": preview_sha}
        journal.db.execute("INSERT INTO job_preflights VALUES(?,?)", (run_id, json.dumps(
            {"workload_kind": workload_kind, "gpu": preflight,
             "expected_output_paths": output_paths,
             "max_artifact_bytes": budget["max_artifact_bytes"],
             **({"startup_barrier": "worker_registered_v1"} if gated else {}),
             "entry_point": entry_point, "import_binding": import_binding,
             **({"fts_binding": fts_binding} if fts_binding is not None else {}),
             **({"publish_snapshot_sha256": command[9], "operation": "index_publish_bound_v2" if len(command) == 16 else "index_publish_bound_v1",
                  "publish_snapshot_path": command[6], "publish_output_path": command[4],
                  "publish_expected_gpu_name": expected_gpu_name, "publish_cwd": str(working),
                  **({"publish_intent_sha256": command[13], "publish_journal": command[15], "publish_job_id": command[11]} if len(command) == 16 else {})} if workload_kind == "neural" and len(command) in {10, 16}
                and command[7:9] == ["--publish-scoped", "--publish-input-sha256"] else {})},
            sort_keys=True, allow_nan=False)))
        if gated:
            journal.db.execute("CREATE TABLE IF NOT EXISTS job_startup_gates "
                               "(run_id TEXT PRIMARY KEY, state TEXT NOT NULL CHECK(state IN ('armed','release_started')))")
            journal.db.execute("CREATE TRIGGER IF NOT EXISTS job_startup_gate_no_reset BEFORE UPDATE ON job_startup_gates "
                               "WHEN old.run_id IS NOT new.run_id OR old.state!='armed' OR new.state!='release_started' "
                               "BEGIN SELECT RAISE(ABORT,'invalid startup gate transition'); END")
            journal.db.execute("CREATE TRIGGER IF NOT EXISTS job_startup_gate_no_delete BEFORE DELETE ON job_startup_gates "
                               "BEGIN SELECT RAISE(ABORT,'startup gate is immutable'); END")
            journal.db.execute("INSERT INTO job_startup_gates VALUES(?,'armed')", (run_id,))
    except PreflightUnresolved as exc:
        if watchdog is not None:
            watchdog.close()
        try:
            worker = process_identity(exc.pid)
            journal.db.execute("CREATE TABLE IF NOT EXISTS job_workers (run_id TEXT PRIMARY KEY, pid INTEGER NOT NULL, "
                               "boot_id TEXT NOT NULL, start_ticks INTEGER NOT NULL)")
            journal.db.execute("INSERT INTO job_workers VALUES(?,?,?,?)", (run_id, exc.pid,
                               worker["boot_id"], worker["start_ticks"]))
            journal.db.execute("CREATE TABLE IF NOT EXISTS job_worker_groups "
                               "(run_id TEXT PRIMARY KEY, process_group_id INTEGER NOT NULL)")
            journal.db.execute("INSERT INTO job_worker_groups VALUES(?,?)", (run_id, exc.pid))
            journal.db.execute("CREATE TABLE IF NOT EXISTS job_worker_namespaces "
                               "(run_id TEXT PRIMARY KEY, pid_namespace_inode INTEGER NOT NULL)")
            journal.db.execute("INSERT INTO job_worker_namespaces VALUES(?,?)",
                               (run_id, os.stat(f"/proc/{exc.pid}/ns/pid").st_ino))
        except (OSError, ValueError, IndexError, sqlite3.Error):
            pass
        journal.mark_unknown(run_id, token, "gpu_preflight_did_not_exit")
        raise
    except Exception:
        if watchdog is not None:
            watchdog.close()
        journal.finish(run_id, token, exit_code=127)
        raise
    logs = []
    try:
        for channel in ("stdout", "stderr"):
            logs.append((root / f"{run_id}.{channel}.log").open("xb"))
    except OSError as error:
        for log in logs:
            log.close()
        if watchdog is not None:
            watchdog.close()
        storage_exhausted = error.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", -1)}
        journal.finish(run_id, token, exit_code=127,
                       failure_reason="artifact_storage_exhausted" if storage_exhausted else None)
        raise
    proc: subprocess.Popen[bytes] | None = None
    selector = selectors.DefaultSelector()
    started = time.monotonic()
    deadline = started + budget["wall_seconds"]
    interrupted = False
    interruption_reason: str | None = None
    gpu_fault = None
    termination_at: float | None = None
    killed = False
    truncated = False
    written = 0
    child_exit_seen_at: float | None = None
    log_limit = min(budget["max_artifact_bytes"], 1024 * 1024)
    worker_identity = None
    gate_read = gate_write = None
    try:
        try:
            if gated:
                gate_read, gate_write = os.pipe()
                launch = [sys.executable, "-c", _BARRIER_WRAPPER, str(gate_read), *_worker_launch_command(command)]
            else:
                launch = _worker_launch_command(command)
            proc = subprocess.Popen(launch, cwd=working, env=environment, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                                    pass_fds=tuple(fd for fd in (gate_read, publication_lock_fd) if fd is not None))
            if gate_read is not None:
                os.close(gate_read)
                gate_read = None
        except OSError:
            journal.finish(run_id, token, exit_code=127)
            raise
        try:
            worker_identity = process_identity(proc.pid)
            journal.db.execute("CREATE TABLE IF NOT EXISTS job_workers (run_id TEXT PRIMARY KEY, pid INTEGER NOT NULL, "
                               "boot_id TEXT NOT NULL, start_ticks INTEGER NOT NULL)")
            journal.db.execute("INSERT INTO job_workers VALUES(?,?,?,?)", (run_id, proc.pid,
                               worker_identity["boot_id"], worker_identity["start_ticks"]))
            journal.db.execute("CREATE TABLE IF NOT EXISTS job_worker_groups "
                               "(run_id TEXT PRIMARY KEY, process_group_id INTEGER NOT NULL)")
            # start_new_session=True makes the child the leader of a new process group.
            journal.db.execute("INSERT INTO job_worker_groups VALUES(?,?)", (run_id, proc.pid))
            journal.db.execute("CREATE TABLE IF NOT EXISTS job_worker_namespaces "
                               "(run_id TEXT PRIMARY KEY, pid_namespace_inode INTEGER NOT NULL)")
            try:
                namespace_inode = os.stat(f"/proc/{proc.pid}/ns/pid").st_ino
            except OSError:
                namespace_inode = None
            if namespace_inode is not None:
                journal.db.execute("INSERT INTO job_worker_namespaces VALUES(?,?)", (run_id, namespace_inode))
            elif gated:
                raise OSError("gated worker PID namespace unavailable")
            if gate_write is not None:
                owner_hash = hashlib.sha256(token.encode()).hexdigest()
                updated = journal.db.execute("UPDATE job_startup_gates SET state='release_started' WHERE run_id=? "
                    "AND state='armed' AND EXISTS (SELECT 1 FROM jobs WHERE run_id=? AND state='running' "
                    "AND owner_token_sha256=?)", (run_id, run_id, owner_hash)).rowcount
                if updated != 1:
                    raise OSError("startup gate ownership changed")
                os.write(gate_write, b"1")
                os.close(gate_write)
                gate_write = None
        except (OSError, ValueError, IndexError, sqlite3.Error):
            # The direct Popen handle still identifies our child; retain an unknown outcome.
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            journal.mark_unknown(run_id, token, "worker_identity_unavailable")
            return {"state": "unknown", "pid": proc.pid, "reason": "worker_identity_unavailable"}
        assert proc.stdout is not None and proc.stderr is not None
        for stream, log in zip((proc.stdout, proc.stderr), logs, strict=True):
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, log)
        next_heartbeat = started
        while True:
            now = time.monotonic()
            if now >= next_heartbeat:
                journal.heartbeat(run_id, token)
                next_heartbeat = now + 1
            if device == "cuda:0" and not interrupted:
                gpu_fault = journal.pending_gpu_fault(run_id)
                observed_fault = watchdog.poll() if watchdog is not None else "monitor_unavailable"
                if gpu_fault is None and observed_fault is not None:
                    try:
                        journal.record_gpu_fault(run_id, observed_fault)
                    except RuntimeError:
                        if journal.pending_gpu_fault(run_id) is None:
                            raise
                    gpu_fault = journal.pending_gpu_fault(run_id)
            if proc.poll() is None and not interrupted and (gpu_fault is not None or now >= deadline or (cancelled and cancelled())):
                interruption_reason = ("gpu_" + gpu_fault if gpu_fault is not None else
                                       "wall_budget_exceeded" if now >= deadline else "cancelled_by_request")
                interrupted, termination_at = True, now
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    # The worker group may exit between poll and signal. Continue
                    # draining and reaping; do not infer completion from ESRCH.
                    pass
            if proc.poll() is None and interrupted and not killed and now - termination_at >= 1:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                killed = True
            if proc.poll() is None and interrupted and now - termination_at >= 3:
                journal.mark_unknown(run_id, token, "worker_did_not_exit_after_signal")
                return {"state": "unknown", "pid": proc.pid, "reason": "worker_did_not_exit_after_signal"}
            for key, _ in selector.select(timeout=0.05):
                chunk = os.read(key.fileobj.fileno(), 65536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                else:
                    take = min(len(chunk), max(0, log_limit - written))
                    key.data.write(chunk[:take])
                    if take:
                        key.data.flush()
                    written += take
                    truncated = truncated or take < len(chunk)
            if proc.poll() is not None:
                if selector.get_map():
                    # Allow EOF and buffered bytes to arrive after child exit, but
                    # never wait indefinitely for pipes inherited by descendants.
                    if child_exit_seen_at is None:
                        child_exit_seen_at = time.monotonic()
                    if time.monotonic() - child_exit_seen_at < 1.0:
                        continue
                    journal.mark_unknown(run_id, token, "child_exit_with_open_pipes")
                    return {"state": "unknown", "pid": proc.pid, "reason": "child_exit_with_open_pipes"}
                break
        for log in logs:
            log.flush()
            os.fsync(log.fileno())
        # EOF only proves that the inherited pipes were closed. A descendant
        # can close them and continue writing artifacts or using the GPU.
        # A short-lived descendant can have closed its pipes but still be
        # exiting or awaiting reaping. Recheck within the existing job budget;
        # never infer termination merely because the grace period expired.
        group_deadline = min(deadline, time.monotonic() + 1.0)
        group_terminated = journal._worker_termination_confirmed(run_id)
        while not group_terminated and time.monotonic() < group_deadline:
            time.sleep(min(0.05, max(0.0, group_deadline - time.monotonic())))
            group_terminated = journal._worker_termination_confirmed(run_id)
        if not group_terminated:
            journal.mark_unknown(run_id, token, "worker_group_not_confirmed_terminated")
            return {"state": "unknown", "pid": proc.pid, "reason": "worker_group_not_confirmed_terminated"}
        receipt = None
        import_failed_output = (proc.returncode == 1 and workload_kind == "control" and device == "none"
            and command[1:3] == ["-m", "newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker"]
            and "--commit-preview" in command)
        if import_failed_output:
            try:
                payload = json.loads(_read_regular_input(root / output_paths[0], budget["max_artifact_bytes"]))
                import_failed_output = (len(output_paths) == 1 and isinstance(payload, dict)
                    and payload.get("schema") == "newera-audit-import-commit-v1"
                    and payload.get("status") in {"busy_not_started", "partial_or_uncertain"})
            except (OSError, ValueError, TypeError):
                import_failed_output = False
        publication_busy_output = (proc.returncode == 1 and workload_kind == "neural" and device == "cuda:0"
            and len(command) == 16 and command[1:3] == ["-m", "newera.nlp_flow.components.research.training.data.governance.product.index.dense_check"]
            and command[7:9] == ["--publish-scoped", "--publish-input-sha256"] and len(output_paths) == 1)
        if publication_busy_output:
            try:
                payload = json.loads(_read_regular_input(root / output_paths[0], budget["max_artifact_bytes"]))
                publication_busy_output = (isinstance(payload, dict) and payload.get("schema") == "newera-scoped-index-publication-v1"
                    and payload.get("status") == "busy_not_started" and payload.get("committed") is False
                    and payload.get("training_eligibility") == "not_evaluated"
                    and payload.get("job_binding") == {"run_id": run_id, "intent_sha256": command[13], "snapshot_sha256": command[9]})
            except (OSError, ValueError, TypeError):
                publication_busy_output = False
        if not interrupted and (proc.returncode == 0 or import_failed_output or publication_busy_output):
            try:
                receipt = _artifact_receipt(root, output_paths, budget["max_artifact_bytes"], run_id, command_hash,
                    exit_code=proc.returncode,
                    failure_kind="index_busy_output_v1" if publication_busy_output else "failed_output_v1")
            except (OSError, ValueError, TimeoutError):
                receipt = None
        if device == "cuda:0" and watchdog is not None and journal.pending_gpu_fault(run_id) is None:
            observed_fault = watchdog.poll()
            if observed_fault is not None:
                try:
                    journal.record_gpu_fault(run_id, observed_fault)
                except RuntimeError:
                    if journal.pending_gpu_fault(run_id) is None:
                        raise
        worker_storage_error = not interrupted and proc.returncode == 86
        state = journal.finish(
            run_id, token, exit_code=proc.returncode, receipt=receipt,
            interrupted=interrupted, interruption_reason=interruption_reason,
            failure_reason="artifact_storage_exhausted" if worker_storage_error else None,
        )
        if device == "cuda:0":
            gpu_fault = journal.pending_gpu_fault(run_id)
        return {"state": state, "pid": proc.pid, "exit_code": proc.returncode, "log_truncated": truncated,
                "command_sha256": command_hash, "worker_identity": worker_identity, "gpu_preflight": preflight,
                "gpu_fault": gpu_fault}
    except BaseException as error:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            storage_exhausted = (isinstance(error, OSError)
                                 and error.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", -1)})
            journal.mark_unknown(run_id, token,
                                 "artifact_storage_exhausted" if storage_exhausted else "supervisor_exception")
        except PermissionError:
            pass
        raise
    finally:
        for descriptor in (gate_read, gate_write):
            if descriptor is not None:
                os.close(descriptor)
        selector.close()
        if watchdog is not None:
            watchdog.close()
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    stream.close()
        for log in logs:
            log.close()
