"""Setuptools build hooks for the version-bound NewEra release manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPyWithGovernanceManifest(build_py):
    """Write a file-hash manifest into build output, never into the source tree."""

    def run(self) -> None:
        super().run()
        package_root = Path(self.build_lib) / "newera"
        runtime_context = package_root / "nlp_flow/components/research/training/data/governance/runtime/context"
        resources = package_root / "nlp_flow/components/research/training/data/governance/resources"
        templates = resources / "templates"
        templates.mkdir(parents=True, exist_ok=True)
        repository = Path(__file__).resolve().parent
        for name in ("governance_access_policy.json", "governance_operations_policy.json",
                     "governance_route_approval.json"):
            source = repository / "project/configs/data" / name
            shutil.copyfile(source, templates / name)
        runtime_root = resources / "runtime"
        runtime_files = (
            "project/scripts/data/manage_training_data.py",
            "project/scripts/data/corpus/query_governance_graph.py",
            "project/scripts/data/corpus/export_governance_epsilongraph.py",
            "project/scripts/data/corpus/governance_rag.py",
            "project/scripts/data/corpus/governance_tools.py",
            "project/scripts/data/corpus/rag7/query_grounded_governance.py",
            "project/scripts/data/corpus/governance_snapshot.py",
            "project/scripts/data/corpus/ingest_governance_records.py",
            "project/scripts/data/corpus/issue_local_research_authorization.py",
            "project/scripts/data/corpus/governance/manage_route_approval.py",
            "project/configs/data/governance_rag_models.json",
            "project/configs/data/governance_operations_policy.json",
            "project/configs/data/governance_route_approval.json",
            "project/configs/data/sources/nlp_source_registry.json",
            "project/configs/data/sources/nlp_the_stack_smol.json",
            "project/configs/data/corpus/pilots/nlp_code_engineering_preprocessing_v1.json",
        )
        for relative in runtime_files:
            source = repository / relative
            if not source.is_file():
                raise FileNotFoundError(f"required governance runtime resource is missing: {relative}")
            destination = runtime_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        registry_template = resources / "templates/training_data_registry.json"
        registry_template.write_text(
            json.dumps({"schema_version": 1, "datasets": [], "routes": {}}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        registry_destination = runtime_root / "project/configs/data/training_data_registry.json"
        registry_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(registry_template, registry_destination)
        access_policy_destination = runtime_root / "project/configs/data/governance_access_policy.json"
        shutil.copyfile(repository / "project/configs/data/governance_access_policy.json",
                        access_policy_destination)
        manifest_path = runtime_context / "implementation_manifest.json"
        manifest_path.unlink(missing_ok=True)
        paths = sorted(
            path for path in package_root.rglob("*")
            if path.is_file() and path != manifest_path
            and (path.suffix == ".py" or "resources" in path.relative_to(package_root).parts)
        )
        bootstrap = Path(self.build_lib) / "newera_governance_bootstrap.py"
        if bootstrap.is_file():
            paths.append(bootstrap)
        files = {
            path.relative_to(self.build_lib).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        }
        manifest = {
            "schema": "newera-governance-implementation-manifest-v1",
            "implementation_version": self.distribution.get_version(),
            "files": files,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
                                 encoding="utf-8")


setup(cmdclass={"build_py": BuildPyWithGovernanceManifest})
