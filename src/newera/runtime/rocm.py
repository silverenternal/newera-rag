"""Fail-closed ROCm device checks and cooperative local device leases."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import torch

from newera.runtime import rocm_device_attribution as _rocm_device_attribution
from newera.runtime.rocm_device_attribution import (
    _check_rocm_target_device,
    rocm_target_device_process_snapshot,
)


def _process_tree_pids(root_pid: int, proc_root: Path = Path("/proc")) -> set[int]:
    """Return a process and its live descendants from Linux procfs."""
    children_by_parent: dict[int, list[int]] = {}
    for stat_path in proc_root.glob("[0-9]*/stat"):
        try:
            contents = stat_path.read_text(encoding="utf-8")
            close_paren = contents.rfind(")")
            pid = int(contents[: contents.find(" ")])
            fields = contents[close_paren + 2 :].split()
            parent_pid = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
        children_by_parent.setdefault(parent_pid, []).append(pid)

    process_tree = {root_pid}
    pending = [root_pid]
    while pending:
        parent_pid = pending.pop()
        for child_pid in children_by_parent.get(parent_pid, ()):
            if child_pid not in process_tree:
                process_tree.add(child_pid)
                pending.append(child_pid)
    return process_tree


def _external_rocm_pids(
    process_report: str,
    *,
    current_pid: int,
    owned_pids: set[int] | None = None,
) -> tuple[int, ...]:
    """Return KFD process IDs outside this caller's process tree."""
    if "No KFD PIDs currently running" in process_report:
        return ()
    process_ids = {
        int(fields[0])
        for line in process_report.splitlines()
        if (fields := line.split()) and fields[0].isdecimal()
    }
    if not process_ids:
        raise RuntimeError("could not parse ROCm target-device process occupancy")
    owned = {current_pid} if owned_pids is None else owned_pids | {current_pid}
    return tuple(sorted(process_id for process_id in process_ids if process_id not in owned))


def _rocm_process_rows(process_report: str) -> tuple[dict[str, object], ...]:
    if "No KFD PIDs currently running" in process_report:
        return ()
    rows = []
    for line in process_report.splitlines():
        fields = line.split()
        if not fields or not fields[0].isdecimal():
            continue
        if len(fields) < 4:
            raise RuntimeError("could not parse ROCm target-device process occupancy")
        rows.append(
            {
                "pid": int(fields[0]),
                "process_name": fields[1],
                "gpu_assignment_raw": fields[2],
                "vram_used_bytes": int(fields[3]) if fields[3].isdecimal() else None,
                "sdma_used": fields[4] if len(fields) > 4 else None,
                "compute_unit_occupancy": fields[5] if len(fields) > 5 else None,
            }
        )
    if not rows:
        raise RuntimeError("could not parse ROCm target-device process occupancy")
    return tuple(rows)


def rocm_device_process_snapshot(index: int) -> dict[str, object]:
    """Compatibility wrapper returning PID-to-device attribution for ``index``."""
    return rocm_target_device_process_snapshot(index)


def _rocm_runtime_source_hashes() -> dict[str, str]:
    repository_root = Path(__file__).resolve().parents[3]
    implementation_paths = (
        Path(__file__).resolve(),
        Path(_rocm_device_attribution.__file__).resolve(),
    )
    return {
        path.relative_to(repository_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in implementation_paths
    }


def _canonical_rocm_lease_directory(lock_directory: str | Path) -> Path:
    """Collapse the historical per-neuron lease path onto the project lock root."""
    directory = Path(lock_directory).expanduser().resolve()
    if (
        directory.name == "rocm_device_leases"
        and directory.parent.name == "neuro"
        and directory.parent.parent.name == ".data"
    ):
        return directory.parent.parent / "device_leases"
    return directory


def _enforce_gpu_contention_policy(external_processes: tuple[dict[str, object], ...], *, allow_gpu_contention: bool) -> None:
    if external_processes and not allow_gpu_contention:
        pids = tuple(int(row["pid"]) for row in external_processes)
        raise RuntimeError(f"ROCm reports external processes {pids} on configured device; refusing the run")


def check_rocm_device(
    index: int,
    *,
    expected_name: str,
    allow_gpu_contention: bool = False,
) -> tuple[torch.device, dict[str, object]]:
    """Check ROCm while retaining the established public runtime evidence keys."""
    try:
        device, report = _check_rocm_target_device(
            index,
            expected_name=expected_name,
            allow_gpu_contention=allow_gpu_contention,
            snapshot_provider=rocm_device_process_snapshot,
        )
    except RuntimeError as error:
        message = str(error).replace(f" using cuda:{index}", " on configured device")
        raise RuntimeError(message) from error

    report = {
        **report,
        "processes_at_start": report["processes"],
        "external_processes_at_start": report["external_processes"],
        "external_processes_at_end": report["external_processes_after_sync"],
        "gpu_utilization_percent_at_start": report["gpu_utilization_percent"],
        "gpu_utilization_percent_after_probe": report["gpu_utilization_percent_after_sync"],
        "vram_used_percent_at_start": report["vram_used_percent"],
        "vram_used_percent_after_probe": report["vram_used_percent_after_sync"],
        "utilization_is_telemetry_only": True,
        "rocm_runtime_source_sha256": _rocm_runtime_source_hashes(),
        "rocm_smi_target_check": (
            f"PID-to-DRM attribution verified for cuda:{index}; "
            f"contention allowed: {allow_gpu_contention}"
        ),
    }
    return device, report


@contextmanager
def rocm_device_lease(lock_directory: str | Path, index: int) -> Iterator[Path]:
    """Hold a non-blocking advisory lease for cooperating local entrypoints.

    The operating system releases the lock when the process exits, including
    exceptions and signals. This does not exclude unrelated ROCm programs.
    """
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("ROCm device index must be a non-negative integer")
    try:
        import fcntl
    except ImportError as error:  # pragma: no cover - ROCm runs are Linux-only
        raise RuntimeError("cooperative ROCm device leases require Linux flock support") from error

    directory = _canonical_rocm_lease_directory(lock_directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / f"rocm_gpu_{index}.lock"
    with lock_path.open("a+") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another NewEra entrypoint holds the lease for ROCm device {index}") from error
        try:
            yield lock_path
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


__all__ = ["check_rocm_device", "rocm_device_lease", "rocm_device_process_snapshot"]
