#!/usr/bin/env python3
"""Run read-only, multi-turn governance queries with live RAG5 authorization fences."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))

from newera.nlp_flow.components.research.training.data.governance.policy.contract import (  # noqa: E402
    Purpose,
    decide_access,
    local_reviewer_id,
)
from newera.nlp_flow.components.research.training.data.governance.provenance.snapshot import (  # noqa: E402
    current_snapshot,
)
from newera.nlp_flow.components.research.training.data.governance.rag7.core.conversation import (  # noqa: E402
    GroundedConversation,
    verify_grounded_dossier,
)
from newera.nlp_flow.components.research.training.data.governance.rag7.core.answering import (  # noqa: E402
    render_grounded_answer,
    verify_rendered_answer,
)
from newera.nlp_flow.components.research.training.data.governance.rag7.core.events import (  # noqa: E402
    RAG7EventLedger,
)
from newera.nlp_flow.components.research.training.data.governance.rag7.core.projection import (  # noqa: E402
    project_rag7_events,
)
from newera.nlp_flow.components.research.training.data.governance.rag7.core.query import (  # noqa: E402
    GovernanceQueryService,
)
from newera.nlp_flow.components.research.training.data.governance.rag7.core.nl_query import (  # noqa: E402
    route_governance_question,
)
from newera.nlp_flow.components.research.training.data.governance.rag7.recovery.impact import (  # noqa: E402
    DependencyGraph,
)
from newera.nlp_flow.components.research.training.data.governance.runtime.store import (  # noqa: E402
    GovernanceStore,
)
from newera.nlp_flow.components.research.training.data.governance.provenance.identity import (  # noqa: E402
    stable_id,
)

_trace_spec = importlib.util.spec_from_file_location(
    "rag7_grounded_query_trace_writer", Path(__file__).with_name("query_current_snapshot.py"),
)
if _trace_spec is None or _trace_spec.loader is None:
    raise RuntimeError("RAG7 query trace writer is unavailable")
_trace_module = importlib.util.module_from_spec(_trace_spec)
sys.modules[_trace_spec.name] = _trace_module
_trace_spec.loader.exec_module(_trace_module)
_QueryTrace = _trace_module._QueryTrace
DEFAULT_TRACE_ROOT = _trace_module.DEFAULT_TRACE_ROOT

MANAGER = ROOT / "project/scripts/data/manage_training_data.py"
REGISTRY = ROOT / "project/configs/data/training_data_registry.json"
STORE_DB = ROOT / ".data/training_data_catalog/governance.sqlite"
ALLOWED_TURN_FIELDS = frozenset({
    "view", "question", "knowledge_time_utc", "valid_time_utc", "identifier", "changed_ids", "boundary",
})


def _catalog() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    spec = importlib.util.spec_from_file_location("rag7_grounded_query_catalog", MANAGER)
    if spec is None or spec.loader is None:
        raise RuntimeError("training-data catalog manager is unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    inventory, routes, errors = module.build_catalog(REGISTRY, verify_hashes=False)
    if errors:
        raise RuntimeError(f"training-data catalog audit failed: {errors[:8]}")
    return inventory, routes


def _validate_request(request: Any) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise ValueError("request must be a JSON object")
    if set(request) - {"record_id", "purpose", "task_route", "response_language", "turns"}:
        raise ValueError("request accepts only record, purpose, route, response language, and structured turns")
    response_language = request.get("response_language", "zh")
    if not isinstance(response_language, str) or response_language not in {"zh", "en"}:
        raise ValueError("response_language must be 'zh' or 'en'")
    turns = request.get("turns")
    if not isinstance(turns, list) or not 1 <= len(turns) <= 20:
        raise ValueError("request requires 1-20 structured turns")
    if not isinstance(request.get("record_id"), str) or not request["record_id"]:
        raise ValueError("request requires one stable record_id")
    normalized_turns = []
    for raw_turn in turns:
        turn = dict(raw_turn) if isinstance(raw_turn, dict) else raw_turn
        if not isinstance(turn, dict) or set(turn) - ALLOWED_TURN_FIELDS:
            raise ValueError("turns accept only typed view, time, identifier, and counterfactual fields")
        if "question" in turn:
            if "view" in turn:
                raise ValueError("provide either a natural-language question or a typed view, not both")
            turn["view"] = route_governance_question(
                turn["question"], changed_ids=turn.get("changed_ids"), boundary=turn.get("boundary"),
            )
            turn.pop("question")
        if turn.get("view") not in {"historical", "current", "training_lineage", "counterfactual"}:
            raise ValueError("turn requires a supported view or a high-confidence natural-language intent")
        normalized_turns.append(turn)
    return {**request, "response_language": response_language, "turns": normalized_turns}


def _read_request_text(path: Path | None) -> str:
    return sys.stdin.read() if path is None else path.read_text(encoding="utf-8")


def _event_ledger_fingerprint(events_path: Path) -> str:
    uri = events_path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        rows = connection.execute(
            "SELECT event_id,event_type,subject_id,trace_id,recorded_at_utc,payload_sha256 "
            "FROM rag7_events ORDER BY recorded_at_utc,event_id"
        )
        digest = hashlib.sha256()
        for row in rows:
            for value in row:
                digest.update(str(value).encode("utf-8"))
                digest.update(b"\0")
        return digest.hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _dependency_graph(ledger: RAG7EventLedger, *, knowledge_time_utc: str,
                      valid_time_utc: str) -> DependencyGraph:
    visible_ids = {
        event["event_id"] for event in ledger.events_as_of(
            knowledge_time_utc=knowledge_time_utc, valid_time_utc=valid_time_utc,
        )
    }
    projection = project_rag7_events(ledger.connection)
    edges = tuple(sorted({
        (edge["source"], edge["target"])
        for edge in projection["edges"] if edge["event_id"] in visible_ids
    }))
    nodes = tuple(sorted((node["id"], node["kind"]) for node in projection["nodes"]))
    return DependencyGraph(edges, nodes)


def run(request: dict[str, Any], *, store_path: Path, events_path: Path,
        trace: Any | None = None, trace_root: Path = DEFAULT_TRACE_ROOT) -> dict[str, Any]:
    request_bytes = _canonical(request)
    trace = trace or _QueryTrace(request_bytes.decode("utf-8"))
    if not trace.stages:
        trace.append(stage="request_validation", status="accepted", started=__import__("time").perf_counter(),
                     output={"turn_count": len(request.get("turns", [])),
                             "purpose": request.get("purpose", Purpose.AUDIT_CONTENT_REVIEW.value),
                             "response_language": request.get("response_language", "zh")})
    event_connection: sqlite3.Connection | None = None
    try:
        request = _validate_request(request)
        started = time.perf_counter()
        initial_snapshot = current_snapshot()
        initial_event_fingerprint = _event_ledger_fingerprint(events_path)
        query_snapshot_id = stable_id("rag7_query_snapshot", {
            "service_snapshot_id": initial_snapshot["snapshot_id"],
            "event_ledger_sha256": initial_event_fingerprint,
        })
        inventory, routes = _catalog()
        if inventory["registry_sha256"] != initial_snapshot["registry_sha256"]:
            raise PermissionError("registry changed while building the governed query context")
        trace.append(stage="live_precheck", status="current", started=started,
                     output={"service_snapshot_id": initial_snapshot["snapshot_id"],
                             "query_snapshot_id": query_snapshot_id,
                             "event_ledger_sha256": initial_event_fingerprint,
                             "registry_sha256": inventory["registry_sha256"]})
        datasets = {item["id"]: item for item in inventory["datasets"]}
        purpose_value = request.get("purpose", Purpose.AUDIT_CONTENT_REVIEW.value)
        purpose = Purpose(purpose_value)
        reviewer_id = local_reviewer_id() if purpose == Purpose.AUDIT_CONTENT_REVIEW else None

        def authorization_recheck(record_id: str, requested_purpose: str) -> dict[str, Any]:
            if requested_purpose != purpose.value:
                raise PermissionError("conversation purpose changed during authorization")
            with GovernanceStore(store_path, read_only=True) as store:
                record = store.governance_record_metadata(record_id)
                if record["revoked"]:
                    raise PermissionError("governance query record is revoked")
                dataset = datasets.get(record["dataset_id"])
                if dataset is None:
                    raise PermissionError("governance query dataset is outside the registry")
                scoped = {
                    **dataset,
                    **record,
                    "id": record_id,
                    "dataset_id": record["dataset_id"],
                    "dataset_access_valid_until": dataset.get("access_valid_until"),
                    "content_access": dataset.get("content_access"),
                }
                decision = decide_access(
                    scoped, routes, purpose, split=record["split"], reviewer_id=reviewer_id,
                    row_allowed_uses=record["allowed_uses"], task_route=request.get("task_route"),
                )
                decision.require()
                return store.authorized_governance_binding(decision, record_id=record_id)

        def snapshot_is_current(snapshot_id: str) -> bool:
            service_is_current = current_snapshot()["snapshot_id"] == initial_snapshot["snapshot_id"]
            event_is_current = _event_ledger_fingerprint(events_path) == initial_event_fingerprint
            return snapshot_id == query_snapshot_id and service_is_current and event_is_current

        event_uri = events_path.resolve().as_uri() + "?mode=ro"
        event_connection = sqlite3.connect(event_uri, uri=True)
        event_connection.row_factory = sqlite3.Row
        ledger = RAG7EventLedger(event_connection, initialize=False)
        service = GovernanceQueryService(ledger)
        conversation = GroundedConversation(
            service,
            snapshot_id=query_snapshot_id,
            purpose=purpose.value,
            authorization_recheck=authorization_recheck,
            snapshot_is_current=snapshot_is_current,
        )
        retrieval_started = time.perf_counter()
        now = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
        prepared_turns = []
        resolved_identifier = request["record_id"]
        for turn in request["turns"]:
            knowledge_time = turn.get("knowledge_time_utc", now)
            valid_time = turn.get("valid_time_utc", now)
            view = turn["view"]
            graph = None
            changed_ids = None
            if view == "counterfactual":
                raw_changed = turn.get("changed_ids")
                if (not isinstance(raw_changed, list) or not raw_changed
                        or not all(isinstance(item, str) and item for item in raw_changed)):
                    raise ValueError("counterfactual view requires nonempty changed_ids")
                graph = _dependency_graph(
                    ledger, knowledge_time_utc=knowledge_time, valid_time_utc=valid_time,
                )
                changed_ids = set(raw_changed)
            identifier = turn.get("identifier")
            if identifier is None:
                identifier = resolved_identifier
            resolved_identifier = identifier
            prepared_turns.append({
                "view": view,
                "knowledge_time_utc": knowledge_time,
                "valid_time_utc": valid_time,
                "identifier": identifier,
                **({
                    "graph": graph,
                    "changed_ids": sorted(changed_ids),
                    "boundary": turn.get("boundary"),
                } if view == "counterfactual" else {}),
            })

        dossier = None
        if len(prepared_turns) >= 2 and len({turn["identifier"] for turn in prepared_turns}) == 1:
            dossier = conversation.answer_dossier(prepared_turns)
            if not verify_grounded_dossier(dossier):
                raise RuntimeError("grounded dossier failed independent verification before rendering")
            structured_answers = [step["answer"] for step in dossier["steps"]]
        else:
            structured_answers = [
                conversation.answer(
                    view=turn["view"],
                    knowledge_time_utc=turn["knowledge_time_utc"],
                    valid_time_utc=turn["valid_time_utc"],
                    identifier=turn["identifier"],
                    graph=turn.get("graph"),
                    changed_ids=set(turn["changed_ids"]) if turn["view"] == "counterfactual" else None,
                    boundary=turn.get("boundary"),
                )
                for turn in prepared_turns
            ]

        answers = []
        for answer in structured_answers:
            rendered = render_grounded_answer(answer, language=request["response_language"])
            if not verify_rendered_answer(answer, rendered):
                raise RuntimeError("rendered answer failed claim/citation verification")
            answers.append({**answer, "rendered_answer": rendered})
        event_count = event_connection.execute("SELECT count(*) FROM rag7_events").fetchone()[0]
        trace.append(stage="read_only_retrieval", status="completed", started=retrieval_started,
                     output={"event_count": event_count,
                             "turn_count": len(answers),
                             "atomic_dossier": dossier is not None,
                             "dossier_id": None if dossier is None else dossier["dossier_id"],
                             "answerable_turn_count": sum(answer["answerable"] for answer in answers),
                             "claim_count": sum(len(answer["claims"]) for answer in answers),
                             "rendered_sentence_count": sum(
                                 len(answer["rendered_answer"]["sentences"]) for answer in answers
                             )})

        postcheck_started = time.perf_counter()
        if not snapshot_is_current(query_snapshot_id):
            raise PermissionError("governance or event authority changed before result publication")
        trace.append(stage="live_postcheck", status="current", started=postcheck_started,
                     output={"query_snapshot_id": query_snapshot_id,
                             "event_ledger_sha256": initial_event_fingerprint})
        result = {
            "schema_version": "newera-rag7-grounded-session-v3" if dossier is not None
            else "newera-rag7-grounded-session-v2",
            "snapshot_id": query_snapshot_id,
            "purpose": purpose.value,
            "turns": answers,
            "raw_request_or_source_text_stored": False,
            "event_store_open_mode": "read_only",
        }
        if dossier is not None:
            result["dossier"] = dossier
        publication_started = time.perf_counter()
        answer_sha256 = hashlib.sha256(_canonical(result)).hexdigest()
        trace.append(stage="result_publication", status="released", started=publication_started,
                     output={"answer_sha256": answer_sha256,
                             "answerable_turn_count": sum(answer["answerable"] for answer in answers)})
        trace_path, trace_sha256 = trace.persist(trace_root, final_status="released")
        result["process_trace"] = {
            "trace_id": trace.trace_id,
            "trace_path": trace_path.relative_to(ROOT).as_posix(),
            "trace_sha256": trace_sha256,
            "stage_count": len(trace.stages),
            "final_status": "released",
        }
        return result
    except BaseException as error:
        if not trace.stages or trace.stages[-1].get("stage") != "request_rejected":
            trace.append(stage="request_rejected", status="rejected", started=time.perf_counter(),
                         output={"error_type": type(error).__name__},
                         reason_code=type(error).__name__)
        trace.persist(trace_root, final_status="withheld")
        raise
    finally:
        if event_connection is not None:
            event_connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="structured JSON request; omit to read JSON from stdin")
    parser.add_argument("--store-db", type=Path, default=STORE_DB)
    parser.add_argument("--events-db", type=Path, required=True,
                        help="RAG7 event sink SQLite path, opened in read-only mode")
    args = parser.parse_args()
    raw_request = _read_request_text(args.input)
    trace = _QueryTrace(raw_request)
    try:
        request = _validate_request(json.loads(raw_request))
    except BaseException as error:
        trace.append(stage="request_rejected", status="rejected", started=time.perf_counter(),
                     output={"error_type": type(error).__name__},
                     reason_code=type(error).__name__)
        trace.persist(DEFAULT_TRACE_ROOT, final_status="withheld")
        raise
    trace.append(stage="request_validation", status="accepted", started=time.perf_counter(),
                 output={"turn_count": len(request["turns"]),
                         "purpose": request.get("purpose", Purpose.AUDIT_CONTENT_REVIEW.value),
                         "response_language": request["response_language"]})
    result = run(request, store_path=args.store_db, events_path=args.events_db, trace=trace)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
