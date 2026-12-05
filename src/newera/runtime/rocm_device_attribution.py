"""Strict per-device ROCm process attribution for multi-GPU hosts.

``rocm-smi --showpids`` reports the number of DRM devices used by a KFD
process in its ``GPU(s)`` column. That count is not a device index. This
module combines the KFD process table with ``--showpidgpus`` so a run on one
GPU is not rejected because another GPU is busy.
"""

from __future__ import annotations

import re
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch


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


def _parse_kfd_process_rows(report: str) -> tuple[dict[str, object], ...]:
    if "No KFD PIDs currently running" in report:
        return ()
    rows = []
    for line in report.splitlines():
        fields = line.split()
        if not fields or not fields[0].isdecimal():
            continue
        if len(fields) < 4:
            raise RuntimeError("could not parse ROCm KFD process table")
        rows.append({
            "pid": int(fields[0]),
            "process_name": fields[1],
            "gpu_count_raw": fields[2],
            "gpu_assignment_raw": fields[2],  # Deprecated legacy alias: this is a count, not an index.
            "vram_used_bytes": int(fields[3]) if fields[3].isdecimal() else None,
            "sdma_used": fields[4] if len(fields) > 4 else None,
            "compute_unit_occupancy": fields[5] if len(fields) > 5 else None,
        })
    if not rows:
        raise RuntimeError("could not parse ROCm KFD process table")
    return tuple(rows)


def parse_pid_drm_device_indices(report: str) -> dict[int, tuple[int, ...]]:
    """Parse ``rocm-smi --showpidgpus`` without confusing counts for indices."""
    if "No KFD PIDs currently running" in report:
        return {}
    headers = list(re.finditer(
        r"(?m)^\s*PID\s+(\d+)\s+is using\s+(\d+)\s+DRM device\(s\)(?::\s*)?$",
        report,
    ))
    if not headers:
        raise RuntimeError("could not parse ROCm PID-to-device attribution")
    parsed: dict[int, tuple[int, ...]] = {}
    for position, header in enumerate(headers):
        end = headers[position + 1].start() if position + 1 < len(headers) else len(report)
        body = report[header.end():end]
        count = int(header.group(2))
        indices = tuple(
            int(token)
            for line in body.splitlines()
            if (fields := line.split()) and all(field.isdecimal() for field in fields)
            for token in fields
        )
        if count == 0 and indices:
            raise RuntimeError("could not parse ROCm PID-to-device attribution")
        if count == 0:
            indices = ()
        if len(indices) != count or len(set(indices)) != len(indices):
            raise RuntimeError("could not parse ROCm PID-to-device attribution")
        pid = int(header.group(1))
        if pid in parsed:
            raise RuntimeError("duplicate PID in ROCm PID-to-device attribution")
        parsed[pid] = indices
    return parsed


def _attach_live_pid_device_indices(
    rows: tuple[dict[str, object], ...],
    device_indices: dict[int, tuple[int, ...]],
    *,
    is_process_alive: Callable[[int], bool],
) -> tuple[list[dict[str, object]], tuple[int, ...]]:
    """Attach GPU maps, dropping only KFD rows whose process already exited.

    ``--showpids`` and ``--showpidgpus`` are separate snapshots. A short-lived
    process can disappear between them; that PID cannot contend for a device.
    A still-live PID without an explicit device map remains a hard error.
    """
    live_rows: list[dict[str, object]] = []
    exited_unmapped: list[int] = []
    for row in rows:
        pid = int(row["pid"])
        if pid not in device_indices:
            if is_process_alive(pid):
                raise RuntimeError(f"could not attribute live ROCm PID {pid} to a DRM device")
            exited_unmapped.append(pid)
            continue
        annotated = dict(row)
        annotated["gpu_count_raw"] = annotated["gpu_assignment_raw"]
        annotated["drm_device_indices"] = device_indices[pid]
        live_rows.append(annotated)
    return live_rows, tuple(exited_unmapped)


def rocm_target_device_process_snapshot(index: int) -> dict[str, Any]:
    """Return full KFD inventory plus external processes mapped to ``index``.

    If any listed PID cannot be mapped, fail closed. Utilization and memory
    telemetry are queried for the requested device, while process membership
    comes from the explicit per-PID DRM index list.
    """
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("ROCm device index must be a non-negative integer")
    binary = shutil.which("rocm-smi") or "/opt/rocm/bin/rocm-smi"
    if not Path(binary).is_file():
        raise RuntimeError("rocm-smi is required to check target-device process occupancy")

    process_report = subprocess.run(
        [binary, "--showpids"], check=True, capture_output=True, text=True, timeout=30
    ).stdout
    rows = _parse_kfd_process_rows(process_report)
    pid_gpu_report = subprocess.run(
        [binary, "--showpidgpus"], check=True, capture_output=True, text=True, timeout=30
    ).stdout
    device_indices = parse_pid_drm_device_indices(pid_gpu_report)
    rows, exited_unmapped_pids = _attach_live_pid_device_indices(
        rows,
        device_indices,
        is_process_alive=lambda pid: Path(f"/proc/{pid}").exists(),
    )

    metrics_report = subprocess.run(
        [binary, "-d", str(index), "--showuse", "--showmemuse"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    utilization_match = re.search(rf"GPU\[{index}\].*?GPU use \(%\):\s*(\d+)", metrics_report)
    vram_match = re.search(rf"GPU\[{index}\].*?GPU Memory Allocated \(VRAM%\):\s*(\d+)", metrics_report)

    current_pid = os.getpid()
    owned_pids = _process_tree_pids(current_pid) | {current_pid}
    global_external = tuple(row for row in rows if row["pid"] not in owned_pids)
    target_external = tuple(row for row in global_external if index in row["drm_device_indices"])
    return {
        "query_device_index": index,
        "processes": tuple(rows),
        "exited_unmapped_pids": exited_unmapped_pids,
        "external_processes_global": global_external,
        "external_processes": target_external,
        "process_report": process_report,
        "process_gpu_attribution_report": pid_gpu_report,
        "gpu_metrics_report": metrics_report,
        "gpu_utilization_percent": int(utilization_match.group(1)) if utilization_match else None,
        "vram_used_percent": int(vram_match.group(1)) if vram_match else None,
    }


def _check_rocm_target_device(
    index: int,
    *,
    expected_name: str,
    allow_gpu_contention: bool = False,
    snapshot_provider: Callable[[int], dict[str, Any]],
) -> tuple[torch.device, dict[str, Any]]:
    """Fail-closed HIP check using per-PID device attribution."""
    if not isinstance(allow_gpu_contention, bool):
        raise TypeError("allow_gpu_contention must be boolean")
    if not torch.version.hip:
        raise RuntimeError("a HIP-enabled PyTorch runtime is required; refusing CPU fallback")
    snapshot = snapshot_provider(index)
    external = snapshot["external_processes"]
    if external and not allow_gpu_contention:
        pids = tuple(int(row["pid"]) for row in external)
        raise RuntimeError(f"ROCm reports external processes {pids} using cuda:{index}; refusing the run")
    if snapshot["gpu_utilization_percent"] is None:
        raise RuntimeError("could not query utilization for the configured ROCm device")
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise RuntimeError(f"configured ROCm device {index} is unavailable; refusing CPU fallback")
    accelerator = torch.cuda.get_device_name(index)
    if accelerator != expected_name:
        raise RuntimeError(f"device {index} must be {expected_name}, got {accelerator}")

    device = torch.device(f"cuda:{index}")
    left = torch.arange(8192, device=device, dtype=torch.float32).reshape(128, 64)
    right = torch.arange(4096, device=device, dtype=torch.float32).reshape(64, 64)
    checksum = (left @ right).sum()
    torch.cuda.synchronize(device)
    checksum_value = float(checksum.item())
    if not torch.isfinite(checksum).item() or checksum_value == 0.0:
        raise RuntimeError("synchronized ROCm matrix multiplication failed")
    post_sync_snapshot = snapshot_provider(index)
    post_sync_external = post_sync_snapshot["external_processes"]
    if post_sync_external and not allow_gpu_contention:
        pids = tuple(int(row["pid"]) for row in post_sync_external)
        raise RuntimeError(f"ROCm reports external processes {pids} using cuda:{index} after sync; refusing the run")
    properties = torch.cuda.get_device_properties(index)
    return device, {
        **snapshot,
        "device": str(device),
        "accelerator": accelerator,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "gpu_memory_bytes": int(properties.total_memory),
        "synchronized_matmul_checksum": checksum_value,
        "synchronized_device_operation_verified": True,
        "gpu_contention_allowed": allow_gpu_contention,
        "utilization_is_telemetry_only": True,
        "external_processes_after_sync": post_sync_external,
        "gpu_utilization_percent_after_sync": post_sync_snapshot["gpu_utilization_percent"],
        "vram_used_percent_after_sync": post_sync_snapshot["vram_used_percent"],
        "cpu_fallback": False,
    }


def check_rocm_target_device(
    index: int,
    *,
    expected_name: str,
    allow_gpu_contention: bool = False,
) -> tuple[torch.device, dict[str, Any]]:
    """Check and execute on a ROCm device with strict per-PID attribution."""
    return _check_rocm_target_device(
        index,
        expected_name=expected_name,
        allow_gpu_contention=allow_gpu_contention,
        snapshot_provider=rocm_target_device_process_snapshot,
    )


__all__ = [
    "check_rocm_target_device",
    "parse_pid_drm_device_indices",
    "rocm_target_device_process_snapshot",
]
