"""Same-scope comparison of local sparse engines on explicit record judgments."""
from __future__ import annotations

from statistics import mean
from time import monotonic
from typing import Any

from . import preview_ranking
from .judgments import _metrics
from .preview import authorized_chunks
from .symbol import validate_included_record_ids


def engine_names(request: dict) -> list[str]:
    engines = request.get("engines", ["sqlite"])
    if (not isinstance(engines, list) or not engines or len(engines) > 3
            or any(not isinstance(name, str) or name not in {"sqlite", "tantivy", "bm25s"} for name in engines)
            or len(set(engines)) != len(engines)):
        raise ValueError("choose one or more distinct CPU engines")
    return engines


def assess(root, database, request: dict[str, Any]) -> dict:
    """Reuse one authorized corpus and report engine-specific rankings and costs."""
    if set(request) - {"dataset_id", "record_ids", "cases", "cutoff", "engines"}:
        raise ValueError("unknown CPU lab field")
    dataset, cutoff = request.get("dataset_id"), request.get("cutoff", 5)
    if (not isinstance(dataset, str) or not 1 <= len(dataset) <= 256
            or type(cutoff) is not int or not 1 <= cutoff <= 25):
        raise ValueError("invalid CPU lab dataset or cutoff")
    records = validate_included_record_ids(request.get("record_ids"))
    engines = engine_names(request)
    cases = request.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 8:
        raise ValueError("select 1–8 experiment questions")
    selected = set(records)
    questions, grades_list = [], []
    for case in cases:
        if not isinstance(case, dict) or set(case) - {"query", "grades"}:
            raise ValueError("invalid experiment question")
        query, grades = case.get("query"), case.get("grades", {})
        if (not isinstance(query, str) or not query.strip() or len(query) > 512
                or not isinstance(grades, dict) or not grades.keys() <= selected
                or any(type(grade) is not int or not 0 <= grade <= 2 for grade in grades.values())):
            raise ValueError("experiment grades must refer to selected records")
        questions.append(query.strip())
        grades_list.append(grades)
    if len(set(questions)) != len(questions):
        raise ValueError("experiment questions must be distinct")

    with authorized_chunks(root, database, dataset, records) as (store, _, chunks, scope):
        ranks, receipts = {}, {}
        for engine in engines:
            started = monotonic()
            if engine == "sqlite":
                ranks[engine] = list(preview_ranking.sqlite_ranks(
                    store, questions, chunks, 100, contextual=False).values())
                receipt = {"builds": 1}
            elif engine == "bm25s":
                from ..index.bm25s_recall import search_batch

                ranks[engine], receipt = search_batch(questions, chunks, 100)
                receipt["builds"] = 1
            else:
                from ..index.tantivy_recall import search

                hits = [search(query, [(row["id"], row["content"]) for row in chunks], limit=100)
                        for query in questions]
                ranks[engine] = [ids for ids, _ in hits]
                receipt = {**hits[-1][1], "builds": len(questions)}
                receipt.pop("returned_candidates", None)
            receipts[engine] = {**receipt, "elapsed_ms": round((monotonic() - started) * 1000, 2)}
        by_chunk = {row["id"]: row["record_stable_id"] for row in chunks}
        reports = []
        for index, (query, grades) in enumerate(zip(questions, grades_list, strict=True)):
            results = {}
            for engine in engines:
                ids = ranks[engine][index]
                if len(ids) != len(set(ids)) or any(key not in by_chunk for key in ids):
                    raise PermissionError("engine returned invalid authorized chunk identities")
                ranked_records = list(dict.fromkeys(by_chunk[key] for key in ids))[:cutoff]
                results[engine] = {"record_ids": ranked_records,
                                   "metrics": _metrics(ranked_records, grades, cutoff) if grades else None}
            reports.append({"query_sha256": preview_ranking.digest(query), "grades_count": len(grades),
                            "results": results})
        aggregate = {}
        for engine in engines:
            values = [row["results"][engine]["metrics"] for row in reports if row["grades_count"]]
            fields = ("precision_at_k", "pooled_recall_at_k", "reciprocal_rank_at_k", "ndcg_at_k", "judged_at_k")
            aggregate[engine] = {key: mean(found) if (found := [v[key] for v in values if v[key] is not None]) else None
                                 for key in fields}
        return {"schema": "newera-cpu-retrieval-lab-v1", "scope_sha256": scope, "cutoff": cutoff,
                "searched_chunks": len(chunks), "judged_questions": sum(bool(grades) for grades in grades_list),
                "engines": receipts, "aggregate": aggregate, "cases": reports}
