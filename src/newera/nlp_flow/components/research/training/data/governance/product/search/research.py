"""Execute explicit, bounded research steps over one live NewEra audit scope."""
from __future__ import annotations

import hashlib
from graphlib import CycleError, TopologicalSorter
from importlib.metadata import version
import re
from typing import Any

from ..index.tantivy_recall import _terms
from . import evidence_pack, preview_ranking
from .preview import authorized_chunks
from .symbol import validate_included_record_ids

_SCHEMA = "newera-evidence-research-v1"
_NODE_ID = re.compile(r"[A-Za-z0-9_-]{1,40}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")


def validate(body: dict) -> tuple[dict, list[dict]]:
    if set(body) - {"dataset_id", "record_ids", "steps", "engine", "diversity", "evidence_budget"}:
        raise ValueError("unknown evidence research field")
    dataset, steps = body.get("dataset_id"), body.get("steps")
    engine, diversity = body.get("engine", "sqlite"), body.get("diversity", 0)
    budget = body.get("evidence_budget", 2048)
    selected = validate_included_record_ids(body.get("record_ids"))
    if (not isinstance(dataset, str) or not dataset.strip() or len(dataset) > 256
            or not isinstance(steps, list) or not 1 <= len(steps) <= 8
            or engine not in ("sqlite", "bm25s", "hybrid")
            or type(diversity) not in (int, float) or not 0 <= diversity <= 1
            or type(budget) is not int or not 256 <= budget <= 8192):
        raise ValueError("invalid research plan or retrieval settings")
    by_id, edges = {}, {}
    for item in steps:
        if not isinstance(item, dict) or set(item) - {"id", "query", "depends_on", "bridge_term",
                                                       "record_ids", "limit", "min_sources"}:
            raise ValueError("invalid research step fields")
        node, query = item.get("id"), item.get("query")
        deps, bridge = item.get("depends_on", []), item.get("bridge_term")
        records = validate_included_record_ids(item["record_ids"]) if "record_ids" in item else selected
        limit, minimum = item.get("limit", 3), item.get("min_sources", 1)
        if (not isinstance(node, str) or not _NODE_ID.fullmatch(node) or node in by_id
                or not isinstance(query, str) or not query.strip() or len(query) > 512
                or not isinstance(deps, list) or not all(isinstance(dep, str) and _NODE_ID.fullmatch(dep) for dep in deps)
                or len(deps) != len(set(deps))
                or (bridge is not None and (not isinstance(bridge, str) or not deps or not 2 <= len(bridge.strip()) <= 64))
                or type(limit) is not int or not 1 <= limit <= 8
                or type(minimum) is not int or not 1 <= minimum <= limit):
            raise ValueError("invalid research step or dependency")
        if not set(records) <= set(selected):
            raise PermissionError("step records must stay within the authorized selection")
        by_id[node] = {"id": node, "query": query.strip(), "depends_on": deps, "record_ids": sorted(records),
                       "bridge_term": bridge.strip() if bridge else None, "limit": limit, "min_sources": minimum}
        edges[node] = deps
    if any(parent not in by_id for deps in edges.values() for parent in deps):
        raise ValueError("research dependency refers to an unknown step")
    try:
        order = list(TopologicalSorter(edges).static_order())
    except CycleError as error:
        raise ValueError("research dependencies contain a cycle") from error
    plan = {"dataset_id": dataset, "record_ids": sorted(selected), "steps": list(by_id.values()),
            "engine": engine, "diversity": diversity, "evidence_budget": budget}
    return plan, [by_id[node] for node in order]


def _diversified(ids: list[str], rows: dict[str, dict], k: int, diversity: float) -> list[str]:
    if len(ids) <= 1 or diversity == 0:
        return ids[:k]
    import numpy as np
    from pyversity import Strategy, diversify

    features = np.zeros((len(ids), 256))
    for index, key in enumerate(ids):
        for token in _terms(rows[key]["content"][:16384]):
            column = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=2).digest(), "big") % 256
            features[index][column] += 1
        if not features[index].any():
            features[index][0] = 1
    scores = np.linspace(1.0, 0.25, num=len(ids))
    chosen = [int(index) for index in diversify(
        embeddings=features, scores=scores, k=min(k, len(ids)), strategy=Strategy.MMR,
        diversity=diversity,
    ).indices]
    if len(chosen) != min(k, len(ids)) or len(set(chosen)) != len(chosen) or any(
        index < 0 or index >= len(ids) for index in chosen
    ):
        raise RuntimeError("external reranker returned an invalid ranking")
    return [ids[index] for index in chosen]


def _rank(store, query: str, chunks: list[dict], engine: str) -> dict[str, list[str]]:
    ranks = (preview_ranking.sqlite_ranks(store, [query], chunks, 32, contextual=False)
             if engine in {"sqlite", "hybrid"} else {})
    if engine in {"bm25s", "hybrid"}:
        from ..index.bm25s_recall import search_batch

        found, _ = search_batch([query], chunks, 32)
        ranks["bm25s"] = found[0]
    return ranks


def _execute(store, steps: list[dict], chunks: list[dict], scope: str, plan: dict) -> list[dict]:
    outcomes, hits = {}, {}
    for step in steps:
        node, query, deps = step["id"], step["query"], step["depends_on"]
        term = step["bridge_term"]
        row = {"id": node, "query_sha256": preview_ranking.digest(query), "depends_on": deps,
               "status": "not_run", "source_count": 0, "branch_counts": {}, "candidate_ids": [],
               "selected_ids": [], "bridge_evidence": [], "evidence": None}
        outcomes[node], hits[node] = row, []
        if any(outcomes[dep]["status"] != "covered" for dep in deps):
            row["status"] = "blocked_dependency"
            continue
        if term:
            literal = re.compile(re.escape(term), re.IGNORECASE)
            anchors = []
            for dep in deps:
                for previous in hits[dep]:
                    match = literal.search(previous["content"])
                    if match:
                        anchors.append({"step_id": dep, **evidence_pack._span(previous, match.group(), match.start())})
                        break
            if not anchors:
                row["status"] = "bridge_not_found"
                continue
            row["bridge_evidence"] = anchors
        records = set(step["record_ids"])
        pool = [chunk for chunk in chunks if chunk["record_stable_id"] in records
                and (not term or literal.search(chunk["content"]))]
        by_id = {chunk["id"]: chunk for chunk in pool}
        ranks = _rank(store, query, pool, plan["engine"])
        scores: dict[str, float] = {}
        for ids in ranks.values():
            if len(ids) != len(set(ids)) or not set(ids) <= by_id.keys():
                raise PermissionError("engine returned a candidate outside the research step")
            for rank, key in enumerate(ids, 1):
                scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
        ids = sorted(scores, key=lambda key: (-scores[key], key))
        selected = _diversified(ids, by_id, step["limit"], plan["diversity"])
        hits[node] = [by_id[key] for key in selected]
        sources = {hit["record_stable_id"] for hit in hits[node]}
        status = "covered" if len(sources) >= step["min_sources"] else "partial" if selected else "no_hits"
        row.update(status=status, source_count=len(sources), selected_ids=selected, candidate_ids=ids,
                   branch_counts={name: len(keys) for name, keys in ranks.items()})
        if selected:
            budget = plan["evidence_budget"] // len(steps)
            row["evidence"] = evidence_pack.build(hits[node], [query, term] if term else [query], scope, budget)
    return list(outcomes.values())


def run(root, database, body: dict[str, Any]) -> dict:
    plan, steps = validate(body)
    with authorized_chunks(root, database, plan["dataset_id"], plan["record_ids"]) as (store, _, chunks, scope):
        rows = _execute(store, steps, chunks, scope, plan)
        engines = {"sparse": plan["engine"]}
        if plan["engine"] in {"bm25s", "hybrid"}:
            engines["bm25s_version"] = version("bm25s")
        if plan["diversity"]:
            engines["pyversity_version"] = version("pyversity")
        report = {"schema": _SCHEMA, "plan_sha256": preview_ranking.digest(plan), "scope_sha256": scope,
                  "engines": engines, "covered_steps": sum(row["status"] == "covered" for row in rows), "steps": rows}
        return {"plan": plan, "report": {**report, "report_sha256": preview_ranking.digest(report)}}


def replay(root, database, envelope: dict) -> dict:
    """Re-run against current source permissions before confirming a saved report."""
    if (set(envelope) != {"plan", "report"} or not isinstance(envelope["plan"], dict)
            or not isinstance(envelope["report"], dict)):
        raise ValueError("invalid saved research envelope")
    report = envelope["report"]
    receipt = report.get("report_sha256")
    if (report.get("schema") != _SCHEMA or not isinstance(receipt, str) or not _SHA.fullmatch(receipt)
            or preview_ranking.digest({key: value for key, value in report.items() if key != "report_sha256"}) != receipt
            or preview_ranking.digest(envelope["plan"]) != report.get("plan_sha256")):
        raise ValueError("saved research report or plan digest does not match")
    old_steps = report.get("steps")
    if (not isinstance(old_steps, list) or not 1 <= len(old_steps) <= 8
            or any(not isinstance(step, dict) or not isinstance(step.get("id"), str) for step in old_steps)):
        raise ValueError("invalid saved research steps")
    current = run(root, database, envelope["plan"])["report"]
    changed = []
    previous = {step["id"]: step for step in old_steps}
    for step in current["steps"]:
        if step != previous.get(step["id"]):
            changed.append(step["id"])
    status = ("verified" if current["report_sha256"] == receipt else
              "scope_changed" if current["scope_sha256"] != report["scope_sha256"] else "results_changed")
    return {"schema": "newera-evidence-research-replay-v1", "status": status, "changed_steps": changed,
            "previous_sha256": receipt, "current_sha256": current["report_sha256"]}
