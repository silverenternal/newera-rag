"""ROCm PCI identity and bounded, read-only device disappearance monitoring."""

from __future__ import annotations

import ctypes
import ctypes.util
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\Z")


def hip_pci_bus_id(index: int = 0) -> str:
    """Ask HIP for the PCI identity of the actual visible device ordinal."""
    library_name = ctypes.util.find_library("amdhip64") or "/opt/rocm/lib/libamdhip64.so"
    library = ctypes.CDLL(library_name)
    function = library.hipDeviceGetPCIBusId
    function.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    function.restype = ctypes.c_int
    output = ctypes.create_string_buffer(32)
    status = function(output, len(output), index)
    if status != 0:
        raise RuntimeError(f"HIP PCI identity query failed with status {status}")
    bdf = output.value.decode("ascii").lower()
    if not _BDF.fullmatch(bdf):
        raise RuntimeError("HIP returned an invalid PCI identity")
    return bdf


def read_device_identity(bdf: str, *, sys_root: Path = Path("/sys")) -> dict[str, Any]:
    """Cross-check a HIP PCI address against PCI, KFD and DRM metadata."""
    if not isinstance(bdf, str) or not _BDF.fullmatch(bdf):
        raise ValueError("PCI identity must be a normalized BDF")
    pci = sys_root / "bus/pci/devices" / bdf
    vendor = (pci / "vendor").read_text(encoding="ascii").strip()
    device = (pci / "device").read_text(encoding="ascii").strip()
    driver = (pci / "driver").resolve(strict=True).name
    if vendor != "0x1002" or driver != "amdgpu":
        raise ValueError("PCI device is not bound to the AMD GPU driver")
    matches = []
    for node in (sys_root / "class/kfd/kfd/topology/nodes").glob("[0-9]*"):
        try:
            gpu_id = int((node / "gpu_id").read_text(encoding="ascii").strip())
            if gpu_id == 0:
                continue
            props = {}
            for line in (node / "properties").read_text(encoding="ascii").splitlines():
                parts = line.split()
                if len(parts) == 2:
                    props[parts[0]] = int(parts[1])
        except FileNotFoundError:
            # Another GPU's topology node can disappear while the directory is enumerated.
            continue
        location, domain = props["location_id"], props["domain"]
        location_bdf = f"{domain:04x}:{(location >> 8) & 0xff:02x}:{(location >> 3) & 0x1f:02x}.{location & 7}"
        if location_bdf == bdf:
            matches.append((gpu_id, props["drm_render_minor"]))
    if len(matches) != 1:
        raise ValueError("HIP PCI identity does not map uniquely to KFD topology")
    gpu_id, minor = matches[0]
    render = sys_root / "class/drm" / f"renderD{minor}" / "device"
    if render.resolve(strict=True) != pci.resolve(strict=True):
        raise ValueError("KFD render node and PCI device disagree")
    return {"bdf": bdf, "vendor": vendor, "device": device, "driver": driver,
            "kfd_gpu_id": gpu_id, "render_minor": minor}


def observe_device(expected: dict[str, Any], *, sys_root: Path = Path("/sys")) -> str:
    """Report only device disappearance, identity change, or inability to observe."""
    try:
        current = read_device_identity(expected["bdf"], sys_root=sys_root)
    except FileNotFoundError:
        return "device_lost"
    except (OSError, ValueError, KeyError, TypeError):
        return "monitor_unavailable"
    return "healthy" if current == expected else "identity_changed"


class DeviceWatchdog:
    """Poll sysfs in a daemon thread; a stalled observer becomes unavailable."""

    def __init__(self, identity: dict[str, Any], *, interval: float = 0.5, stale_after: float = 3.0,
                 observer: Callable[[dict[str, Any]], str] = observe_device):
        self.identity, self.interval, self.stale_after, self.observer = identity, interval, stale_after, observer
        self.stop_event = threading.Event()
        self.messages: queue.Queue[tuple[float, str]] = queue.Queue(maxsize=1)
        self.last_observed = time.monotonic()
        self.thread = threading.Thread(target=self._run, name="governance-gpu-watchdog", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                status = self.observer(self.identity)
            except Exception:
                status = "monitor_unavailable"
            try:
                self.messages.get_nowait()
            except queue.Empty:
                pass
            self.messages.put_nowait((time.monotonic(), status))
            if status != "healthy":
                return
            self.stop_event.wait(self.interval)

    def poll(self) -> str | None:
        while True:
            try:
                observed, status = self.messages.get_nowait()
            except queue.Empty:
                break
            self.last_observed = observed
            if status != "healthy":
                return status if status in {"device_lost", "identity_changed", "monitor_unavailable"} else "monitor_unavailable"
        if time.monotonic() - self.last_observed > self.stale_after or not self.thread.is_alive():
            return "monitor_unavailable"
        return None

    def close(self) -> bool:
        self.stop_event.set()
        self.thread.join(timeout=0.1)
        return not self.thread.is_alive()
