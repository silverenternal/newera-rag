"""Stable, content-addressed identities and provenance records for governance."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def stable_id(kind: str, key: Any) -> str:
    """Return a stable namespace-scoped ID independent of list ordering."""
    if not kind or not isinstance(kind, str):
        raise ValueError("identity kind must be a non-empty string")
    digest = hashlib.sha256(kind.encode() + b"\0" + canonical_json(key)).hexdigest()
    return f"urn:newera:{kind}:{digest}"


def evidence_id(*, dataset_id: str, gate: str, path: str, pointer: str, sha256: str) -> str:
    return stable_id("evidence", {"dataset_id": dataset_id, "gate": gate, "path": path,
                                  "pointer": pointer, "sha256": sha256})


def statement_id(subject: str, predicate: str, object_id: str, evidence: list[str]) -> str:
    return stable_id("statement", {"subject": subject, "predicate": predicate,
                                   "object": object_id, "evidence": sorted(evidence)})
