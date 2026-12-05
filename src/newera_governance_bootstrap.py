"""Launch governance entry points against an explicitly selected source workspace.

The product's snapshots bind source files in a workspace. A wheel installed in
site-packages therefore needs the matching workspace sources, not a guessed
site-packages parent. The launcher selects that source before importing NewEra.
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path


def _doctor(root: Path, arguments: list[str]) -> int:
    """Inspect package discovery without importing models or initializing a GPU."""
    import argparse
    import importlib.metadata
    import importlib.util
    import json

    parser = argparse.ArgumentParser(prog='newera-governance doctor')
    parser.add_argument('--profile', choices=('rag', 'web'), default='rag')
    profile = parser.parse_args(arguments).profile
    packages = [('numpy', 'numpy'), ('torch', 'torch'),
                ('transformers', 'transformers'),
                ('tokenizers', 'tokenizers'), ('safetensors', 'safetensors'),
                ('cryptography', 'cryptography')]
    if profile == 'web':
        packages.extend([('starlette', 'starlette'), ('uvicorn', 'uvicorn')])
    observations = []
    for distribution, module in packages:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        try:
            discoverable = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError, AttributeError):
            discoverable = False
        observations.append({'distribution': distribution, 'version': version, 'module': module,
                             'discoverable': discoverable})
    complete = all(item['version'] is not None and item['discoverable'] for item in observations)
    print(json.dumps({'schema': 'newera-governance-dependency-observation-v1', 'profile': profile,
                      'workspace': str(root), 'python': sys.executable, 'packages': observations,
                      'discovery_complete': complete,
                      'not_checked': ['version_compatibility', 'package_import', 'transitive_dependencies',
                                      'gpu', 'model', 'authorization', 'data']}, indent=2))
    return 0 if complete else 1


def _select_workspace(arguments: list[str]) -> tuple[Path, list[str]]:
    if arguments[:1] == ['--workspace']:
        if len(arguments) < 2 or not arguments[1].strip():
            raise ValueError('--workspace requires a directory')
        candidate, remaining = Path(arguments[1]), arguments[2:]
    elif arguments and arguments[0].startswith('--workspace='):
        value = arguments[0].partition('=')[2]
        if not value.strip():
            raise ValueError('--workspace requires a directory')
        candidate, remaining = Path(value), arguments[1:]
    else:
        candidate, remaining = Path(__file__).resolve().parent.parent, arguments
    try:
        root = candidate.resolve(strict=True)
        required = ('src/newera/__init__.py',
                    'src/newera/nlp_flow/components/research/training/data/governance/product/jobs/cli.py',
                    'project/configs/data/training_data_registry.json',
                    'project/configs/data/governance_access_policy.json')
        if not root.is_dir() or any(not (root / name).resolve(strict=True).is_relative_to(root)
                                    or not (root / name).is_file() for name in required):
            raise ValueError('workspace is incomplete')
    except (OSError, ValueError) as error:
        raise ValueError('a source workspace is required; pass --workspace /path/to/newera before the command') from error
    return root, remaining


def _has_explicit_workspace(arguments: list[str]) -> bool:
    return arguments[:1] == ['--workspace'] or bool(
        arguments and arguments[0].startswith('--workspace=')
    )


def _select_installed_runtime() -> Path | None:
    """Return the installed resource root when all user-owned roots are explicit."""
    required = ('NEWERA_RUNTIME_RESOURCE_ROOT', 'NEWERA_RUNTIME_DATA_ROOT',
                'NEWERA_RUNTIME_REGISTRY_PATH', 'NEWERA_RUNTIME_ACCESS_POLICY_PATH')
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        return None
    resource = Path(os.environ[required[0]]).expanduser().resolve(strict=True)
    data = Path(os.environ[required[1]]).expanduser()
    registry = Path(os.environ[required[2]]).expanduser()
    policy = Path(os.environ[required[3]]).expanduser()
    if (not resource.is_dir() or not data.is_absolute() or not registry.is_absolute() or not policy.is_absolute()
            or not registry.is_file() or not policy.is_file()):
        raise ValueError('installed runtime roots must be absolute and registry/policy must be readable files')
    runtime_root = resource / 'newera/nlp_flow/components/research/training/data/governance/resources/runtime'
    required_assets = ('project/scripts/data/manage_training_data.py',
                       'project/configs/data/governance_rag_models.json',
                       'project/configs/data/governance_route_approval.json')
    if all((runtime_root / item).is_file() for item in required_assets):
        os.environ['NEWERA_RUNTIME_PROJECT_ROOT'] = str(runtime_root)
        os.environ['NEWERA_RUNTIME_MODE'] = 'installed'
    else:
        raise ValueError('installed wheel lacks complete governance runtime resources; reinstall a complete wheel')
    return resource


def _initialize_runtime(arguments: list[str]) -> int:
    """Create private writable roots and validate the explicitly supplied catalog policy."""
    import argparse
    import json

    from newera.nlp_flow.components.research.training.data.governance.runtime.context import current_runtime_context

    parser = argparse.ArgumentParser(prog='newera-governance init')
    parser.add_argument('--check-only', action='store_true', help='validate configuration without creating directories')
    options = parser.parse_args(arguments)
    context = current_runtime_context()
    try:
        registry = json.loads(context.registry_path.read_text(encoding='utf-8'))
        policy = json.loads(context.access_policy_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError('configured registry and access policy must be readable JSON') from error
    if not isinstance(registry, dict) or not isinstance(policy, dict) or policy.get('default_decision') != 'deny':
        raise ValueError('registry and deny-by-default access policy must be JSON objects')
    binding = context.implementation_binding()
    roots = (context.data_root, context.model_cache_root, context.artifact_root)
    if not options.check_only:
        for root in roots:
            _ensure_private_runtime_root(root)
    print(json.dumps({'schema': 'newera-governance-initialization-v1', 'status': 'ready',
                      'check_only': options.check_only, 'runtime_mode': 'installed' if context.project_root
                      and context.project_root != context.resource_root else 'workspace',
                      'catalog_configured': True, 'access_policy_default': policy['default_decision'],
                      'implementation_binding': binding,
                      'created_or_checked_roots': [str(root) for root in roots]}, ensure_ascii=False))
    return 0


def _ensure_private_runtime_root(root: Path) -> None:
    """Create or tighten a runtime root, refusing symlinks and foreign ownership."""
    path = Path(root)
    if not path.is_absolute():
        raise ValueError('runtime state root must be absolute')
    if any(parent.is_symlink() for parent in reversed(path.parents)) or path.is_symlink():
        raise ValueError('runtime state root cannot traverse symlinks')
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or info.st_uid != os.getuid():
        raise ValueError('runtime state root must be a directory owned by the current user')
    os.chmod(path, 0o700, follow_symlinks=False)
    if path.lstat().st_mode & 0o077:
        raise ValueError('runtime state root must be private')


def _launch(http: bool) -> int | None:
    try:
        arguments = sys.argv[1:]
        if _has_explicit_workspace(arguments):
            root, remaining = _select_workspace(arguments)
            if any(name == 'newera' or name.startswith('newera.') for name in sys.modules):
                raise RuntimeError('NewEra was already imported before workspace selection')
            source = str(root / 'src')
            os.environ['NEWERA_RUNTIME_PROJECT_ROOT'] = str(root)
            os.environ['NEWERA_RUNTIME_RESOURCE_ROOT'] = os.environ.get(
                'NEWERA_RUNTIME_RESOURCE_ROOT', str(root))
            os.environ.setdefault('NEWERA_RUNTIME_DATA_ROOT', str(root / '.data'))
            os.environ.setdefault('NEWERA_RUNTIME_MODEL_CACHE_ROOT', str(root / '.data/models'))
            os.environ.setdefault('NEWERA_RUNTIME_ARTIFACT_ROOT', str(root / 'outputs'))
            sys.path.insert(0, source)
            os.environ['PYTHONPATH'] = source + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
            sys.argv = [sys.argv[0], *remaining]
        else:
            root = _select_installed_runtime()
            if root is None:
                raise ValueError('set NEWERA_RUNTIME_RESOURCE_ROOT, DATA_ROOT, REGISTRY_PATH, and ACCESS_POLICY_PATH '
                                 'for an installed runtime, or pass --workspace /path/to/newera')
            os.environ.setdefault('NEWERA_RUNTIME_MODEL_CACHE_ROOT',
                                  str(Path(os.environ['NEWERA_RUNTIME_DATA_ROOT']).expanduser() / 'models'))
            os.environ.setdefault('NEWERA_RUNTIME_ARTIFACT_ROOT',
                                  str(Path(os.environ['NEWERA_RUNTIME_DATA_ROOT']).expanduser() / 'artifacts'))
            remaining = arguments
    except (ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 2
    if not http and remaining[:1] == ['doctor']:
        return _doctor(root, remaining[1:])
    if not http and remaining[:1] == ['init']:
        return _initialize_runtime(remaining[1:])
    if http:
        from newera.nlp_flow.components.research.training.data.governance.product.graph.api import main as run
    else:
        from newera.nlp_flow.components.research.training.data.governance.product.jobs.cli import main as run
    return run()


def main() -> int | None:
    return _launch(False)


def http_main() -> int | None:
    return _launch(True)
