#!/usr/bin/env python3
"""Create or verify a content-addressed governance retrieval snapshot."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from newera.nlp_flow.components.research.training.data.governance.provenance.snapshot import (  # noqa: E402
    check_snapshot,
    write_snapshot,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'check'))
    parser.add_argument('--snapshot', type=Path,
                        default=ROOT / '.data/training_data_catalog/governance_snapshot.json')
    parser.add_argument('--kgraph', type=Path, default=Path('kgraph'))
    parser.add_argument('--local-authorization-profile', type=Path)
    parser.add_argument('--registry', type=Path)
    parser.add_argument('--database', type=Path)
    args = parser.parse_args()
    snapshot_path = args.snapshot if args.snapshot.is_absolute() else ROOT / args.snapshot
    kgraph_root = args.kgraph if (args.kgraph / 'epsilongraph').is_dir() else None
    if args.action == 'build':
        result = write_snapshot(snapshot_path, kgraph_root=kgraph_root,
                                local_authorization_profile=args.local_authorization_profile,
                                registry_path=args.registry, database_path=args.database)
        print(json.dumps({'status': 'built', 'path': str(snapshot_path),
                          'snapshot_id': result['snapshot_id'],
                          'dependencies': len(result['dependencies'])}, indent=2))
        return 0
    if not snapshot_path.is_file():
        print(json.dumps({'status': 'missing', 'path': str(snapshot_path)}, indent=2))
        return 2
    result = check_snapshot(json.loads(snapshot_path.read_text(encoding='utf-8')),
                           kgraph_root=kgraph_root,
                           local_authorization_profile=args.local_authorization_profile,
                           registry_path=args.registry, database_path=args.database)
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'fresh' else 3


if __name__ == '__main__':
    raise SystemExit(main())
