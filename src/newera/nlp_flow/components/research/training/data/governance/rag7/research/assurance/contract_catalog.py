"""Derive a content-free assurance catalog from the repository's governance contracts.

This reads source-code declarations and executes only their DDL against an
in-memory SQLite database. It never opens the user's governance database or
corpus files. The resulting catalog is a code-contract snapshot, not a claim
about a separately deployed or live KGraph instance.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


_SOURCE_PATHS = (
    "src/newera/nlp_flow/components/research/training/data/governance/runtime/store.py",
    "src/newera/nlp_flow/components/research/training/data/governance/rag5/ledger.py",
    "src/newera/nlp_flow/components/research/training/data/governance/rag5/projection/ontology.py",
    "src/newera/nlp_flow/components/research/training/data/governance/rag7/core/events.py",
    "src/newera/nlp_flow/components/research/training/data/governance/rag7/core/projection.py",
)


def _repository_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    raise RuntimeError("cannot locate repository root for assurance contract catalog")


def _assignment(tree: ast.Module, name: str) -> ast.expr:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return node.value
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and node.target.id == name and node.value is not None):
            return node.value
    raise ValueError(f"source contract does not declare {name}")


def _literal(value: ast.expr) -> Any:
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "frozenset":
        if len(value.args) != 1 or value.keywords:
            raise ValueError("unsupported frozen contract declaration")
        value = value.args[0]
    return ast.literal_eval(value)


def _source(root: Path, relative_path: str) -> tuple[Path, ast.Module, str]:
    path = root / relative_path
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"contract source must be a regular non-symlink file: {relative_path}")
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    return path, ast.parse(contents, filename=relative_path), digest


def _terminal_string_literals(value: ast.expr) -> set[str]:
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return {value.value}
    if isinstance(value, ast.IfExp):
        return _terminal_string_literals(value.body) | _terminal_string_literals(value.orelse)
    if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
        return set().union(*(_terminal_string_literals(item) for item in value.elts))
    return set()


def _graph_vocabulary(tree: ast.Module, *, node_arg: int) -> tuple[set[str], set[str]]:
    node_kinds: set[str] = set()
    predicates: set[str] = set()
    predicate_variables: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id == "add_node" and len(node.args) > node_arg:
            candidate = node.args[node_arg]
            if isinstance(candidate, ast.Constant) and isinstance(candidate.value, str):
                node_kinds.add(candidate.value)
        if node.func.id == "add_edge" and len(node.args) > 1:
            candidate = node.args[1]
            if isinstance(candidate, ast.Constant) and isinstance(candidate.value, str):
                predicates.add(candidate.value)
            elif isinstance(candidate, ast.Name):
                predicate_variables.add(candidate.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if predicate_variables.intersection(targets):
                predicates.update(_terminal_string_literals(node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in predicate_variables and node.value is not None:
                predicates.update(_terminal_string_literals(node.value))
    return node_kinds, predicates


def _ddl_manifest(ddls: list[str]) -> dict[str, Any]:
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        for ddl in ddls:
            connection.executescript(ddl)
        rows = connection.execute(
            "SELECT type,name,tbl_name FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%' AND type IN ('table','index','trigger') "
            "ORDER BY type,name"
        ).fetchall()
        tables: dict[str, Any] = {}
        indexes = []
        triggers = []
        for kind, name, table_name in rows:
            if kind == "table":
                columns = connection.execute(f'PRAGMA table_xinfo("{name}")').fetchall()
                foreign_keys = connection.execute(f'PRAGMA foreign_key_list("{name}")').fetchall()
                tables[name] = {
                    "columns": [
                        {
                            "name": row[1], "type": row[2], "not_null": bool(row[3]),
                            "default": row[4], "primary_key_order": row[5], "hidden": row[6],
                        }
                        for row in columns
                    ],
                    "foreign_keys": [
                        {
                            "target_table": row[2], "source_column": row[3],
                            "target_column": row[4], "on_update": row[5], "on_delete": row[6],
                        }
                        for row in foreign_keys
                    ],
                }
            elif kind == "index":
                indexes.append({"name": name, "table": table_name})
            elif kind == "trigger":
                triggers.append({"name": name, "table": table_name})
        return {"tables": tables, "indexes": indexes, "triggers": triggers}
    finally:
        connection.close()


def build_governance_contract_catalog() -> dict[str, Any]:
    """Return a deterministic manifest of actual source-defined governance contracts."""
    root = _repository_root()
    parsed: dict[str, tuple[ast.Module, str]] = {}
    source_hashes = {}
    for relative_path in _SOURCE_PATHS:
        _path, tree, digest = _source(root, relative_path)
        parsed[relative_path] = (tree, digest)
        source_hashes[relative_path] = digest

    runtime_tree = parsed[_SOURCE_PATHS[0]][0]
    rag5_tree = parsed[_SOURCE_PATHS[1]][0]
    rag5_projection_tree = parsed[_SOURCE_PATHS[2]][0]
    rag7_events_tree = parsed[_SOURCE_PATHS[3]][0]
    rag7_projection_tree = parsed[_SOURCE_PATHS[4]][0]

    ddl = [
        _literal(_assignment(runtime_tree, "DDL")),
        _literal(_assignment(rag5_tree, "RAG5_DDL")),
        _literal(_assignment(rag7_events_tree, "DDL")),
    ]
    schema = _ddl_manifest(ddl)
    state_machine = _literal(_assignment(rag5_tree, "TRANSITIONS"))
    event_types = sorted(_literal(_assignment(rag7_events_tree, "EVENT_TYPES")))
    subject_kinds = _literal(_assignment(rag7_projection_tree, "_SUBJECT_KINDS"))
    if set(event_types) != set(subject_kinds):
        raise ValueError("RAG7 event registry and graph projection subject-kind contract diverged")

    rag5_node_kinds, rag5_predicates = _graph_vocabulary(rag5_projection_tree, node_arg=0)
    rag7_node_kinds, rag7_predicates = _graph_vocabulary(rag7_projection_tree, node_arg=1)
    node_kinds = sorted(rag5_node_kinds | rag7_node_kinds | set(subject_kinds.values()))
    predicates = sorted(rag5_predicates | rag7_predicates)
    receipt_transitions = []
    for previous, successors in state_machine.items():
        previous_label = "start" if previous is None else previous
        for successor in sorted(successors):
            receipt_transitions.append(f"{previous_label}->{successor}")
    receipt_transitions.sort()

    contract_ids = {f"rag7_event:{event_type}" for event_type in event_types}
    contract_ids.add("rag7_event_registry:closed_enum")
    contract_ids.update(f"rag5_receipt_transition:{transition}" for transition in receipt_transitions)
    contract_ids.update(f"graph_predicate:{predicate}" for predicate in predicates)
    contract_ids.update(f"graph_node:{kind}" for kind in node_kinds)
    contract_ids.update(f"sqlite_table:{table}" for table in schema["tables"])
    contract_ids.update(
        f"sqlite_column:{table}.{column['name']}"
        for table, metadata in schema["tables"].items()
        for column in metadata["columns"]
    )
    contract_ids.update(f"sqlite_trigger:{trigger['name']}" for trigger in schema["triggers"])
    body = {
        "schema_version": "newera-rag7-governance-contract-catalog-v1",
        "catalog_scope": "source-defined SQLite schemas, receipt state transitions, bitemporal event types, and graph projection literals",
        "source_sha256": source_hashes,
        "sqlite_schema": schema,
        "rag5_receipt_transitions": receipt_transitions,
        "rag7_event_types": event_types,
        "rag7_event_subject_kinds": subject_kinds,
        "graph_node_kinds": node_kinds,
        "graph_predicates": predicates,
        "contract_ids": sorted(contract_ids),
        "runtime_database_read": False,
        "source_content_read": False,
        "external_kgraph_read": False,
    }
    canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**body, "catalog_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


def verify_contract_bindings(catalog: dict[str, Any], bindings: dict[str, list[str]]) -> bool:
    """Check each frozen assurance mapping cites only contracts in the derived catalog."""
    known = set(catalog.get("contract_ids", []))
    if not known or not isinstance(bindings, dict):
        return False
    return all(
        isinstance(transition_id, str) and transition_id
        and isinstance(references, list) and references
        and references == sorted(set(references))
        and all(isinstance(reference, str) and reference in known for reference in references)
        for transition_id, references in bindings.items()
    )


__all__ = ["build_governance_contract_catalog", "verify_contract_bindings"]
