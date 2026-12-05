#!/usr/bin/env python3
"""Run deterministic, non-generative training-data governance queries."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from newera.nlp_flow.components.research.training.data.governance.policy.contract import (  # noqa: E402
    decide_access,
)
from newera.nlp_flow.components.research.training.data.governance.provenance.snapshot import (  # noqa: E402
    current_snapshot,
)
from newera.nlp_flow.components.research.training.data.governance.routing.tools import (  # noqa: E402
    compare_snapshots,
    coverage_report,
    route_explanation,
)
from newera.nlp_flow.components.research.training.data.governance.runtime.store import (  # noqa: E402
    GovernanceStore,
)

MANAGER = ROOT / "project/scripts/data/manage_training_data.py"
DB = ROOT / ".data/training_data_catalog/governance.sqlite"


def catalog() -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("governance_tools_catalog_manager", MANAGER)
    if spec is None or spec.loader is None:
        raise RuntimeError("catalog manager unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    inventory, _routes, errors = module.build_catalog(
        ROOT / "project/configs/data/training_data_registry.json", verify_hashes=False
    )
    if errors:
        raise RuntimeError(f"catalog audit failed: {errors[:12]}")
    return inventory


def read_json(path: Path) -> Any:
    resolved = path if path.is_absolute() else ROOT / path
    return json.loads(resolved.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intent", choices=("coverage", "route", "decision", "checkpoint", "compare"))
    parser.add_argument("--route")
    parser.add_argument("--dataset")
    parser.add_argument("--purpose")
    parser.add_argument("--split")
    parser.add_argument("--reviewer-id")
    parser.add_argument("--allowed-use", action="append", default=[])
    parser.add_argument("--task-route")
    parser.add_argument("--checkpoint")
    parser.add_argument("--input", type=Path, help="compare requires {before_path, after_path}")
    args = parser.parse_args()
    state = current_snapshot()
    inventory = catalog()
    if inventory["registry_sha256"] != state["registry_sha256"]:
        raise PermissionError("catalog changed while resolving governance query")
    if args.intent == "coverage":
        result = coverage_report(inventory)
    elif args.intent == "route":
        if not args.route:
            parser.error("route requires --route")
        result = route_explanation(inventory, args.route, args.dataset)
    elif args.intent == "decision":
        if not args.dataset or not args.purpose:
            parser.error("decision requires --dataset and --purpose")
        dataset = next((item for item in inventory["datasets"] if item["id"] == args.dataset), None)
        result = ({"allowed": False, "reason": "dataset is absent from the current catalog"}
                  if dataset is None else decide_access(
                      dataset, inventory["routes"], args.purpose, split=args.split,
                      reviewer_id=args.reviewer_id, row_allowed_uses=args.allowed_use,
                      task_route=args.task_route,
                  ).__dict__)
    elif args.intent == "checkpoint":
        if not args.checkpoint:
            parser.error("checkpoint requires --checkpoint")
        with GovernanceStore(DB) as store:
            result = store.checkpoint_lineage(args.checkpoint)
    else:
        if args.input is None:
            parser.error("compare requires --input")
        config = read_json(args.input)
        before = read_json(Path(config["before_path"]))
        after = read_json(Path(config["after_path"]))
        result = compare_snapshots(before, after)
    print(json.dumps({"snapshot_id": state["snapshot_id"], "result": result},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
