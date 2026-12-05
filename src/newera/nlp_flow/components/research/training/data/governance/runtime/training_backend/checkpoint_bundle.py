"""Safe, content-addressed HF model and optimizer checkpoint bundles."""
from __future__ import annotations

from contextlib import contextmanager
from io import BytesIO
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator
import zipfile

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_SCHEMA = "newera-hf-training-checkpoint-bundle-v1"
_MAX_FILES = 4096
_MAX_UNPACKED_BYTES = 8 * 1024**3


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _torch_bytes(value: Any) -> bytes:
    import torch

    stream = BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def encode_hf_checkpoint_bundle(
    model: Any,
    optimizer: Any,
    scheduler: Any,
    metadata: dict[str, Any],
    *,
    tokenizer: Any,
    tokenizer_artifact_path: Path,
):
    """Serialize standard HF model/tokenizer files, optimizer, scheduler and RNG state."""
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError("HF checkpoint metadata must be a nonempty object")
    tokenizer_sha256 = metadata.get("tokenizer_sha256")
    if not isinstance(tokenizer_sha256, str) or _SHA256.fullmatch(tokenizer_sha256) is None:
        raise ValueError("checkpoint metadata must bind the governed tokenizer SHA-256")
    if (not callable(getattr(model, "save_pretrained", None))
            or not callable(getattr(getattr(tokenizer, "backend_tokenizer", None), "to_str", None))):
        raise TypeError("HF checkpoint encoding requires a standard HF model and fast tokenizer")
    import numpy as np
    import torch
    from ..gpu import require_model_on_rocm_cuda0
    from ..training_snapshot import artifact_sha256, verify_pinned_tokenizer_backend

    require_model_on_rocm_cuda0(torch, model, name="HF checkpoint model")

    with tempfile.TemporaryDirectory(prefix="newera-hf-checkpoint-") as temporary:
        root = Path(temporary)
        model_dir = root / "hf_model"
        tokenizer_dir = root / "tokenizer"
        model_dir.mkdir()
        tokenizer_dir.mkdir()
        model.save_pretrained(model_dir, safe_serialization=True)
        tokenizer_artifact_path = Path(tokenizer_artifact_path)
        if tokenizer_artifact_path.is_symlink():
            raise PermissionError("governed tokenizer artifact cannot be a symlink")
        if artifact_sha256(tokenizer_artifact_path) != tokenizer_sha256:
            raise PermissionError("tokenizer artifact changed from the governed delivery snapshot")
        if tokenizer_artifact_path.is_file():
            target = tokenizer_dir / tokenizer_artifact_path.name
            shutil.copyfile(tokenizer_artifact_path, target)
        elif tokenizer_artifact_path.is_dir():
            for source in sorted(path for path in tokenizer_artifact_path.rglob("*") if path.is_file()):
                if source.is_symlink() or not source.resolve().is_relative_to(tokenizer_artifact_path.resolve()):
                    raise PermissionError("tokenizer artifact contains a symlink or escaped path")
                relative = source.relative_to(tokenizer_artifact_path)
                target = tokenizer_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        else:
            raise ValueError("tokenizer artifact must be a regular file or directory")
        tokenizer_json_paths = sorted(tokenizer_dir.rglob("tokenizer.json"))
        if len(tokenizer_json_paths) != 1:
            raise ValueError("governed tokenizer artifact must contain exactly one tokenizer.json")
        verify_pinned_tokenizer_backend(tokenizer, tokenizer_json_paths[0])
        tokenizer_contract = {
            "schema_version": "newera-hf-tokenizer-contract-v1",
            "artifact_sha256": tokenizer_sha256,
            "tokenizer_class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
            "vocab_size": int(tokenizer.vocab_size),
            "special_tokens_map": {
                name: (value if isinstance(value, str) else getattr(value, "content", str(value)))
                for name, value in tokenizer.special_tokens_map.items()
            },
        }
        (tokenizer_dir / "tokenizer_contract.json").write_bytes(_canonical(tokenizer_contract) + b"\n")
        model_files = sorted(path for path in model_dir.rglob("*") if path.is_file())
        tokenizer_files = sorted(path for path in tokenizer_dir.rglob("*") if path.is_file())
        if (not any(path.suffix == ".safetensors" for path in model_files)
                or not any(path.name == "tokenizer.json" for path in tokenizer_files)):
            raise ValueError("checkpoint must contain safe-tensor weights and a usable tokenizer artifact")
        files: dict[str, bytes] = {}
        for base, paths, prefix in ((model_dir, model_files, "hf_model/"),
                                    (tokenizer_dir, tokenizer_files, "tokenizer/")):
            for path in paths:
                relative = path.relative_to(base).as_posix()
                if path.is_symlink() or relative.startswith("../"):
                    raise ValueError("checkpoint resource tree cannot contain symlinks or path escapes")
                files[prefix + relative] = path.read_bytes()

        numpy_state = np.random.get_state()
        rng_state = {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python": random.getstate(),
            "numpy": {
                "algorithm": numpy_state[0], "keys": torch.from_numpy(numpy_state[1].copy()),
                "position": int(numpy_state[2]), "has_gauss": int(numpy_state[3]),
                "cached_gaussian": float(numpy_state[4]),
            },
        }
        optimizer_bytes = _torch_bytes(optimizer.state_dict())
        scheduler_bytes = _torch_bytes(None if scheduler is None else scheduler.state_dict())
        rng_bytes = _torch_bytes(rng_state)
        files["optimizer_state.pt"] = optimizer_bytes
        files["scheduler_state.pt"] = scheduler_bytes
        files["rng_state.pt"] = rng_bytes

        tensor_files = {name: _sha256(data) for name, data in files.items()
                        if name.startswith("hf_model/") and name.endswith(".safetensors")}
        if len(tensor_files) != 1:
            raise ValueError("governed SmolLM2 checkpoint bundle requires exactly one safetensors weight file")
        manifest = {
            "schema_version": _SCHEMA,
            "metadata": metadata,
            "metadata_sha256": _sha256(_canonical(metadata)),
            "files": {name: _sha256(data) for name, data in sorted(files.items())},
            "model_sha256": _sha256(_canonical(tensor_files)),
            "optimizer_sha256": _sha256(optimizer_bytes),
            "scheduler_sha256": _sha256(scheduler_bytes),
            "rng_sha256": _sha256(rng_bytes),
        }
        files["manifest.json"] = _canonical(manifest) + b"\n"
        stream = BytesIO()
        with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_STORED) as archive:
            for name, data in sorted(files.items()):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = (0o100600 & 0xFFFF) << 16
                archive.writestr(info, data)
        payload_bytes = stream.getvalue()

    from .hf_causal_lm import HFCheckpointPayload

    return HFCheckpointPayload(
        checkpoint_bytes=payload_bytes,
        model_sha256=manifest["model_sha256"],
        optimizer_sha256=manifest["optimizer_sha256"],
        rng_sha256=manifest["rng_sha256"],
        metadata_sha256=manifest["metadata_sha256"],
    )


def inspect_hf_checkpoint_bundle(bundle: bytes | Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Read and verify a bounded, path-safe HF checkpoint bundle."""
    if isinstance(bundle, (str, Path)):
        bundle_path = Path(bundle)
        if bundle_path.is_symlink() or not bundle_path.is_file():
            raise ValueError("HF checkpoint bundle path must be a regular local file")
        raw = bundle_path.read_bytes()
    else:
        raw = bundle
    if not isinstance(raw, bytes) or not raw or len(raw) > _MAX_UNPACKED_BYTES:
        raise ValueError("HF checkpoint bundle must be nonempty and within the configured size limit")
    try:
        archive = zipfile.ZipFile(BytesIO(raw), mode="r")
    except zipfile.BadZipFile as exc:
        raise ValueError("HF checkpoint bundle is not a valid ZIP archive") from exc
    with archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(infos) > _MAX_FILES or len(names) != len(set(names)):
            raise ValueError("HF checkpoint bundle has too many files or duplicate paths")
        if sum(info.file_size for info in infos) > _MAX_UNPACKED_BYTES:
            raise ValueError("HF checkpoint bundle expands beyond the configured size limit")
        for info in infos:
            path = Path(info.filename)
            mode = info.external_attr >> 16
            file_type = mode & 0o170000
            allowed_root = (info.filename.startswith("hf_model/") or info.filename.startswith("tokenizer/")
                            or info.filename in {"optimizer_state.pt", "scheduler_state.pt",
                                                 "rng_state.pt", "manifest.json"})
            if (not allowed_root or path.is_absolute() or ".." in path.parts or chr(92) in info.filename
                    or (file_type and file_type != 0o100000)):
                raise ValueError("HF checkpoint bundle contains an unsafe path or non-regular file")
        if "manifest.json" not in names:
            raise ValueError("HF checkpoint bundle manifest is missing")
        files = {name: archive.read(name) for name in names if name != "manifest.json"}
        manifest = json.loads(archive.read("manifest.json"))
    required = {"schema_version", "metadata", "metadata_sha256", "files",
                "model_sha256", "optimizer_sha256", "scheduler_sha256", "rng_sha256"}
    if not isinstance(manifest, dict) or set(manifest) != required or manifest.get("schema_version") != _SCHEMA:
        raise ValueError("HF checkpoint manifest schema is invalid")
    expected_files = manifest.get("files")
    if (not isinstance(expected_files, dict) or set(expected_files) != set(files)
            or not {"optimizer_state.pt", "scheduler_state.pt", "rng_state.pt",
                    "tokenizer/tokenizer_contract.json"} <= set(files)):
        raise ValueError("HF checkpoint manifest file inventory is incomplete")
    for name, data in files.items():
        if expected_files[name] != _sha256(data):
            raise PermissionError(f"HF checkpoint component digest mismatch: {name}")
    metadata = manifest.get("metadata")
    if not isinstance(metadata, dict) or manifest["metadata_sha256"] != _sha256(_canonical(metadata)):
        raise PermissionError("HF checkpoint metadata digest mismatch")
    try:
        tokenizer_contract = json.loads(files["tokenizer/tokenizer_contract.json"])
    except (KeyError, json.JSONDecodeError) as exc:
        raise ValueError("HF checkpoint tokenizer contract is malformed") from exc
    if (tokenizer_contract.get("artifact_sha256") != metadata.get("tokenizer_sha256")
            or not any(name.startswith("tokenizer/") and name.endswith("tokenizer.json") for name in files)):
        raise PermissionError("HF checkpoint tokenizer files do not match the governed tokenizer identity")
    tensor_files = {name: _sha256(data) for name, data in files.items()
                    if name.startswith("hf_model/") and name.endswith(".safetensors")}
    if (len(tensor_files) != 1 or manifest["model_sha256"] != _sha256(_canonical(tensor_files))
            or manifest["optimizer_sha256"] != _sha256(files.get("optimizer_state.pt", b""))
            or manifest["scheduler_sha256"] != _sha256(files.get("scheduler_state.pt", b""))
            or manifest["rng_sha256"] != _sha256(files.get("rng_state.pt", b""))):
        raise PermissionError("HF checkpoint model/optimizer/RNG digest mismatch")
    return manifest, files


def extract_hf_model_directory(bundle: bytes | Path, destination: Path) -> Path:
    """Materialize only verified standard HF model files into a caller-owned directory."""
    _manifest, files = inspect_hf_checkpoint_bundle(bundle)
    model_files = {name.removeprefix("hf_model/"): data for name, data in files.items()
                   if name.startswith("hf_model/")}
    if "config.json" not in model_files:
        raise ValueError("HF checkpoint bundle does not contain model config.json")
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("HF model extraction destination cannot be a symlink")
    destination.mkdir(parents=True, exist_ok=True)
    for relative, data in model_files.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("HF model resource path escapes its destination")
        output = destination / path
        parent = output.parent
        missing = []
        while parent != destination and not parent.exists():
            if parent.is_symlink():
                raise ValueError("HF model extraction path cannot traverse a symlink")
            missing.append(parent)
            parent = parent.parent
        if parent.is_symlink() or not parent.is_dir():
            raise ValueError("HF model extraction path contains a non-directory or symlink parent")
        for directory in reversed(missing):
            directory.mkdir(exist_ok=True)
            if directory.is_symlink():
                raise ValueError("HF model extraction path cannot traverse a symlink")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(output, flags, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    return destination


def restore_hf_checkpoint_bundle(
    bundle: bytes | Path,
    model: Any,
    optimizer: Any,
    scheduler: Any = None,
    *,
    expected_tokenizer_sha256: str,
) -> dict[str, Any]:
    """Restore model, optimizer, scheduler and RNG from a verified bundle."""
    import numpy as np
    import torch
    from safetensors.torch import load_model
    from ..gpu import require_model_on_rocm_cuda0

    device = require_model_on_rocm_cuda0(torch, model, name="HF restore model")

    manifest, files = inspect_hf_checkpoint_bundle(bundle)
    metadata = manifest["metadata"]
    if metadata.get("tokenizer_sha256") != expected_tokenizer_sha256:
        raise PermissionError("HF checkpoint tokenizer differs from the governed snapshot")
    with tempfile.TemporaryDirectory(prefix="newera-hf-restore-") as temporary:
        model_dir = extract_hf_model_directory(bundle, Path(temporary) / "hf_model")
        weight_paths = sorted(model_dir.rglob("*.safetensors"))
        if len(weight_paths) != 1:
            raise ValueError("HF restore currently requires exactly one safetensors weight file")
        load_model(model, str(weight_paths[0]), strict=True, device=str(device))
    optimizer_state = torch.load(BytesIO(files["optimizer_state.pt"]), map_location=device, weights_only=True)
    scheduler_state = torch.load(BytesIO(files["scheduler_state.pt"]), map_location="cpu", weights_only=True)
    optimizer.load_state_dict(optimizer_state)
    if scheduler is None:
        if scheduler_state is not None:
            raise PermissionError("HF checkpoint contains scheduler state but no scheduler was configured")
    elif scheduler_state is None:
        raise PermissionError("HF checkpoint does not contain the configured scheduler state")
    else:
        scheduler.load_state_dict(scheduler_state)
    rng = torch.load(BytesIO(files["rng_state.pt"]), map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["torch_cpu"])
    if rng["torch_cuda"]:
        if torch.version.hip is None or not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains ROCm RNG state but no ROCm device is available")
        torch.cuda.set_rng_state_all(rng["torch_cuda"])
    random.setstate(tuple(rng["python"]))
    numpy_state = rng["numpy"]
    np.random.set_state((numpy_state["algorithm"], numpy_state["keys"].numpy().astype(np.uint32),
                         numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
    return {"metadata": metadata, "manifest": manifest}


@contextmanager
def materialized_hf_model_directory(checkpoint_path: Path) -> Iterator[Path]:
    """Yield a direct HF directory or a temporary directory from a verified bundle."""
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.is_dir() and not checkpoint_path.is_symlink():
        yield checkpoint_path
        return
    if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
        raise ValueError("HF checkpoint must be a local directory or a regular checkpoint bundle file")
    with tempfile.TemporaryDirectory(prefix="newera-hf-eval-") as temporary:
        yield extract_hf_model_directory(checkpoint_path, Path(temporary) / "hf_model")
