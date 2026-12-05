"""Filesystem contract for governance runtime resources and user-owned state."""
from __future__ import annotations

from dataclasses import dataclass
import base64
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import stat


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ENV_MODE = "NEWERA_RUNTIME_MODE"
_ENV = {
    "project_root": "NEWERA_RUNTIME_PROJECT_ROOT",
    "resource_root": "NEWERA_RUNTIME_RESOURCE_ROOT",
    "data_root": "NEWERA_RUNTIME_DATA_ROOT",
    "model_cache_root": "NEWERA_RUNTIME_MODEL_CACHE_ROOT",
    "artifact_root": "NEWERA_RUNTIME_ARTIFACT_ROOT",
    "registry_path": "NEWERA_RUNTIME_REGISTRY_PATH",
    "access_policy_path": "NEWERA_RUNTIME_ACCESS_POLICY_PATH",
    "implementation_manifest_path": "NEWERA_RUNTIME_IMPLEMENTATION_MANIFEST",
    "implementation_manifest_sha256": "NEWERA_RUNTIME_IMPLEMENTATION_SHA256",
}


def _absolute_path(value: str | Path, field: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"runtime {field} must be an absolute path")
    return path.resolve(strict=False)


def _installed_record_sha256(path: Path) -> str:
    """Read the wheel RECORD anchor for one installed package resource."""
    try:
        distribution = importlib.metadata.distribution("newera-rag")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError("installed governance manifest has no NewEra distribution metadata") from error
    target = path.resolve(strict=True)
    for entry in distribution.files or ():
        if entry.name != path.name:
            continue
        if distribution.locate_file(entry).resolve(strict=True) != target:
            continue
        recorded = entry.hash
        if recorded is None or recorded.mode != "sha256":
            raise PermissionError("wheel RECORD has no SHA-256 anchor for the implementation manifest")
        try:
            digest = base64.urlsafe_b64decode(recorded.value + "==").hex()
        except (ValueError, TypeError) as error:
            raise ValueError("wheel RECORD contains a malformed implementation manifest hash") from error
        if not _SHA256.fullmatch(digest):
            raise ValueError("wheel RECORD contains an invalid implementation manifest hash")
        return digest
    raise PermissionError("wheel RECORD does not contain the installed implementation manifest")


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    """Resolved roots; code resources stay separate from user data and outputs.

    ``project_root`` is present in workspace mode and may be absent in an
    installed deployment. ``resource_root`` is immutable application input;
    data, model cache, and artifact roots are user-owned writable locations.
    """

    resource_root: Path
    data_root: Path
    model_cache_root: Path
    artifact_root: Path
    registry_path: Path
    access_policy_path: Path
    project_root: Path | None = None
    implementation_manifest_path: Path | None = None
    implementation_manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        for field in ("resource_root", "data_root", "model_cache_root", "artifact_root",
                      "registry_path", "access_policy_path"):
            object.__setattr__(self, field, _absolute_path(getattr(self, field), field))
        if self.project_root is not None:
            object.__setattr__(self, "project_root", _absolute_path(self.project_root, "project_root"))
        if self.implementation_manifest_path is not None:
            object.__setattr__(self, "implementation_manifest_path",
                               _absolute_path(self.implementation_manifest_path, "implementation_manifest_path"))
        if self.implementation_manifest_sha256 is not None and not _SHA256.fullmatch(
                self.implementation_manifest_sha256):
            raise ValueError("implementation manifest SHA-256 must be lowercase hex")
        if (self.implementation_manifest_path is None) != (self.implementation_manifest_sha256 is None):
            raise ValueError("implementation manifest path and digest must be configured together")

    @classmethod
    def for_workspace(
        cls,
        project_root: str | Path,
        *,
        resource_root: str | Path | None = None,
        data_root: str | Path | None = None,
        model_cache_root: str | Path | None = None,
        artifact_root: str | Path | None = None,
        registry_path: str | Path | None = None,
        access_policy_path: str | Path | None = None,
        implementation_manifest_path: str | Path | None = None,
        implementation_manifest_sha256: str | None = None,
    ) -> "RuntimeContext":
        """Create the development/workspace adapter from one explicit root."""
        root = _absolute_path(project_root, "project_root")
        if not root.is_dir():
            raise FileNotFoundError(f"runtime project root is not a directory: {root}")
        registry = _absolute_path(registry_path, "registry_path") if registry_path is not None else (
            root / "project/configs/data/training_data_registry.json"
        )
        policy = _absolute_path(access_policy_path, "access_policy_path") if access_policy_path is not None else (
            root / "project/configs/data/governance_access_policy.json"
        )
        if not registry.is_file() or not policy.is_file():
            raise FileNotFoundError("workspace root lacks the registered catalog or access policy")
        state_root = _absolute_path(data_root or root / ".data", "data_root")
        return cls(
            resource_root=_absolute_path(resource_root, "resource_root") if resource_root is not None else root,
            data_root=state_root,
            model_cache_root=_absolute_path(model_cache_root or state_root / "models", "model_cache_root"),
            artifact_root=_absolute_path(artifact_root or state_root / "artifacts", "artifact_root"),
            registry_path=registry.resolve(strict=True),
            access_policy_path=policy.resolve(strict=True),
            project_root=root,
            implementation_manifest_path=implementation_manifest_path,
            implementation_manifest_sha256=implementation_manifest_sha256,
        )

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> "RuntimeContext":
        """Load explicit runtime roots; no source-tree parent guessing is done."""
        env = os.environ if environ is None else environ
        project_text = env.get(_ENV["project_root"])
        if project_text and env.get(_ENV_MODE) == "installed":
            project = _absolute_path(project_text, "project_root")
            if not project.is_dir():
                raise FileNotFoundError("installed runtime project resources must be a directory")
            required = ("resource_root", "data_root", "registry_path", "access_policy_path")
            missing = [key for key in required if not env.get(_ENV[key])]
            if missing:
                raise RuntimeError("installed governance runtime is missing explicit roots: " + ", ".join(missing))
            data_root = _absolute_path(env[_ENV["data_root"]], "data_root")
            registry = _absolute_path(env[_ENV["registry_path"]], "registry_path")
            policy = _absolute_path(env[_ENV["access_policy_path"]], "access_policy_path")
            if not registry.is_file() or not policy.is_file():
                raise FileNotFoundError("runtime registry and policy must be readable files")
            manifest_path_text = env.get(_ENV["implementation_manifest_path"])
            manifest_sha256 = env.get(_ENV["implementation_manifest_sha256"])
            if not manifest_path_text and not manifest_sha256:
                packaged_manifest = Path(__file__).with_name("implementation_manifest.json")
                if packaged_manifest.is_file():
                    manifest_path_text = str(packaged_manifest)
                    manifest_sha256 = _installed_record_sha256(packaged_manifest)
            return cls(
                resource_root=_absolute_path(env[_ENV["resource_root"]], "resource_root"),
                data_root=data_root,
                model_cache_root=env.get(_ENV["model_cache_root"], str(data_root / "models")),
                artifact_root=env.get(_ENV["artifact_root"], str(data_root / "artifacts")),
                registry_path=registry,
                access_policy_path=policy,
                project_root=project,
                implementation_manifest_path=manifest_path_text,
                implementation_manifest_sha256=manifest_sha256,
            )
        if project_text:
            return cls.for_workspace(
                project_text,
                resource_root=env.get(_ENV["resource_root"]),
                data_root=env.get(_ENV["data_root"]),
                model_cache_root=env.get(_ENV["model_cache_root"]),
                artifact_root=env.get(_ENV["artifact_root"]),
                registry_path=env.get(_ENV["registry_path"]),
                access_policy_path=env.get(_ENV["access_policy_path"]),
                implementation_manifest_path=env.get(_ENV["implementation_manifest_path"]),
                implementation_manifest_sha256=env.get(_ENV["implementation_manifest_sha256"]),
            )
        required = ("resource_root", "data_root", "registry_path", "access_policy_path")
        missing = [key for key in required if not env.get(_ENV[key])]
        if missing:
            raise RuntimeError("installed governance runtime is missing explicit roots: " + ", ".join(missing))
        data_root = _absolute_path(env[_ENV["data_root"]], "data_root")
        registry = _absolute_path(env[_ENV["registry_path"]], "registry_path")
        policy = _absolute_path(env[_ENV["access_policy_path"]], "access_policy_path")
        if not registry.is_file() or not policy.is_file():
            raise FileNotFoundError("runtime registry and access policy must be readable files")
        manifest_path_text = env.get(_ENV["implementation_manifest_path"])
        manifest_sha256 = env.get(_ENV["implementation_manifest_sha256"])
        if not manifest_path_text and not manifest_sha256:
            packaged_manifest = Path(__file__).with_name("implementation_manifest.json")
            if packaged_manifest.is_file():
                manifest_path_text = str(packaged_manifest)
                manifest_sha256 = _installed_record_sha256(packaged_manifest)
        return cls(
            resource_root=_absolute_path(env[_ENV["resource_root"]], "resource_root"),
            data_root=data_root,
            model_cache_root=env.get(_ENV["model_cache_root"], str(data_root / "models")),
            artifact_root=env.get(_ENV["artifact_root"], str(data_root / "artifacts")),
            registry_path=registry,
            access_policy_path=policy,
            implementation_manifest_path=manifest_path_text,
            implementation_manifest_sha256=manifest_sha256,
        )

    def require_project_root(self) -> Path:
        if self.project_root is None:
            raise RuntimeError("this operation requires workspace scripts; no project root is configured")
        return self.project_root

    def resolve_project_path(self, value: str | Path, *, field: str = "project path") -> Path:
        """Resolve a logical project path through the resource, data, or artifact mount."""
        relative = PurePosixPath(value.as_posix() if isinstance(value, Path) else value)
        if relative.is_absolute() or not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
            raise ValueError(f"{field} must be a normalized relative path")
        if relative.parts[0] == ".data":
            base, suffix = self.data_root, relative.parts[1:]
        elif relative.parts[0] == "outputs":
            base, suffix = self.artifact_root, relative.parts[1:]
        elif relative.as_posix() == "project/configs/data/training_data_registry.json":
            return self.registry_path
        elif relative.as_posix() == "project/configs/data/governance_access_policy.json":
            return self.access_policy_path
        elif (self.project_root is not None and self.project_root != self.resource_root
              and relative.parts[:2] == ("src", "newera")):
            base, suffix = self.resource_root, relative.parts[1:]
        else:
            base = self.project_root or self.resource_root
            suffix = relative.parts
        if not suffix:
            return base
        resolved = base.joinpath(*suffix).resolve(strict=False)
        if not resolved.is_relative_to(base):
            raise PermissionError(f"{field} escapes its configured root")
        return resolved

    def relative_project_path(self, path: str | Path) -> str:
        """Represent an absolute mounted path with a stable workspace-compatible name."""
        target = _absolute_path(path, "project path")
        for root, prefix in ((self.data_root, ".data"), (self.artifact_root, "outputs")):
            try:
                suffix = target.relative_to(root)
            except ValueError:
                continue
            return PurePosixPath(prefix, *suffix.parts).as_posix()
        if target == self.registry_path:
            return "project/configs/data/training_data_registry.json"
        if target == self.access_policy_path:
            return "project/configs/data/governance_access_policy.json"
        if self.project_root is not None and self.project_root != self.resource_root:
            try:
                suffix = target.relative_to(self.resource_root)
            except ValueError:
                pass
            else:
                if suffix.parts[:1] == ("newera",):
                    return PurePosixPath("src", "newera", *suffix.parts[1:]).as_posix()
        root = self.project_root or self.resource_root
        try:
            return target.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError("path is outside the configured resource, data, and artifact roots") from error

    def environment_bindings(self) -> dict[str, str]:
        """Serialize the resolved, non-secret roots for supervised child processes."""
        bindings = {
            _ENV["resource_root"]: str(self.resource_root),
            _ENV["data_root"]: str(self.data_root),
            _ENV["model_cache_root"]: str(self.model_cache_root),
            _ENV["artifact_root"]: str(self.artifact_root),
            _ENV["registry_path"]: str(self.registry_path),
            _ENV["access_policy_path"]: str(self.access_policy_path),
        }
        if self.project_root is not None:
            bindings[_ENV["project_root"]] = str(self.project_root)
        if self.project_root is not None and self.project_root != self.resource_root:
            bindings[_ENV_MODE] = "installed"
        if self.implementation_manifest_path is not None:
            bindings[_ENV["implementation_manifest_path"]] = str(self.implementation_manifest_path)
            bindings[_ENV["implementation_manifest_sha256"]] = self.implementation_manifest_sha256 or ""
        return bindings

    def implementation_binding(self) -> dict[str, str] | None:
        """Verify and return the pinned implementation manifest identity."""
        if self.implementation_manifest_path is None:
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(self.implementation_manifest_path, flags)
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_size > 8 * 1024 * 1024:
                raise PermissionError("implementation manifest must be a regular file under 8 MiB")
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                raw = stream.read(8 * 1024 * 1024 + 1)
            after = os.fstat(descriptor)
        finally:
            os.close(descriptor)
        digest = hashlib.sha256(raw).hexdigest()
        if (len(raw) > 8 * 1024 * 1024 or digest != self.implementation_manifest_sha256
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
            raise PermissionError("implementation manifest differs from its configured digest")
        manifest = json.loads(raw)
        version = manifest.get("implementation_version") if isinstance(manifest, dict) else None
        if (not isinstance(manifest, dict) or manifest.get("schema") != "newera-governance-implementation-manifest-v1"
                or not isinstance(version, str) or not version or len(version) > 128):
            raise ValueError("invalid governance implementation manifest")
        files = manifest.get("files")
        if files is not None:
            if not isinstance(files, dict) or not 1 <= len(files) <= 10000:
                raise ValueError("invalid implementation file inventory")
            total_bytes = 0
            for relative, expected in files.items():
                rel = PurePosixPath(relative) if isinstance(relative, str) else PurePosixPath("/")
                if (rel.is_absolute() or not rel.parts or any(part in {"", ".", ".."} for part in rel.parts)
                        or not isinstance(expected, str) or not _SHA256.fullmatch(expected)):
                    raise ValueError("invalid implementation file entry")
                path = self.resource_root.joinpath(*rel.parts)
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(self.resource_root):
                    raise PermissionError("implementation file escapes the configured resource root")
                file_fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
                try:
                    file_before = os.fstat(file_fd)
                    if not stat.S_ISREG(file_before.st_mode) or file_before.st_size > 64 * 1024 * 1024:
                        raise PermissionError("implementation file must be a regular file under 64 MiB")
                    file_digest = hashlib.sha256()
                    with os.fdopen(file_fd, "rb", closefd=False) as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            file_digest.update(block)
                    file_after = os.fstat(file_fd)
                finally:
                    os.close(file_fd)
                total_bytes += file_before.st_size
                if (total_bytes > 1024 * 1024 * 1024
                        or (file_before.st_dev, file_before.st_ino, file_before.st_size, file_before.st_mtime_ns)
                        != (file_after.st_dev, file_after.st_ino, file_after.st_size, file_after.st_mtime_ns)
                        or file_digest.hexdigest() != expected):
                    raise PermissionError("installed implementation differs from its release manifest")
        return {"schema": manifest["schema"], "implementation_version": version, "sha256": digest}


def current_runtime_context(*, environ: dict[str, str] | None = None,
                            cwd: str | Path | None = None) -> RuntimeContext:
    """Resolve configured roots, with cwd-only discovery as a development adapter."""
    env = os.environ if environ is None else environ
    if any(env.get(value) for value in _ENV.values()):
        return RuntimeContext.from_environment(dict(env))
    working = _absolute_path(cwd or Path.cwd(), "development cwd")
    if ((working / "project/configs/data/training_data_registry.json").is_file()
            and (working / "project/configs/data/governance_access_policy.json").is_file()):
        return RuntimeContext.for_workspace(working)
    raise RuntimeError(
        "governance runtime roots are not configured; set NEWERA_RUNTIME_* or run from a project workspace"
    )
