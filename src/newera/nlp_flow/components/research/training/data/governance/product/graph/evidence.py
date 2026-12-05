"""Bounded exact quotation checks for authorized record-search evidence."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import sqlite3
import subprocess
import sys
import time
from typing import Any

from ...policy.contract import AccessDecision, Purpose
from ...provenance.identity import canonical_json, stable_id
from ...runtime.store import GovernanceStore


_QUALITY_NAMES = {"benchmark_contamination", "code_parseability", "completeness", "contact_screen", "exact_duplicate",
                  "license_obligations", "near_duplicate", "secret_screen", "source_contract"}


def assemble_verified_context(chunks: list[dict[str, Any]], *, anchor_id: str,
                              definition_symbol: str | None = None) -> dict[str, Any]:
    """Join already source-verified chunks without fabricating bytes across gaps."""
    from ..search.symbol import inspect_definition_excerpt, is_symbol_literal

    if (not isinstance(chunks, list) or not 1 <= len(chunks) <= 65 or not isinstance(anchor_id, str) or not anchor_id
            or (definition_symbol is not None and not is_symbol_literal(definition_symbol))):
        raise ValueError("invalid context assembly request")
    ids = set()
    total = 0
    for item in chunks:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"] or item["id"] in ids
                or type(item.get("start_char")) is not int or type(item.get("end_char")) is not int
                or item["start_char"] < 0 or not isinstance(item.get("content"), str)
                or item["end_char"] - item["start_char"] != len(item["content"])
                or not isinstance(item.get("citation"), dict)
                or hashlib.sha256(item["content"].encode("utf-8")).hexdigest() != item.get("content_sha256")):
            raise ValueError("invalid source-verified context chunk")
        ids.add(item["id"])
        total += len(item["content"].encode("utf-8"))
    if total > 131072:
        raise ValueError("context assembly exceeds its byte budget")
    ordered = sorted(chunks, key=lambda item: (item["start_char"], item["end_char"], item["id"]))
    start, end, content = ordered[0]["start_char"], ordered[0]["end_char"], ordered[0]["content"]
    for item in ordered[1:]:
        if item["start_char"] > end:
            return {"status": "not_contiguous", "definition_status": "not_checked",
                    "definition_completeness": "not_evaluated", "semantic_support": "not_evaluated"}
        overlap = min(end, item["end_char"]) - item["start_char"]
        if content[item["start_char"] - start:item["start_char"] - start + overlap] != item["content"][:overlap]:
            raise PermissionError("overlapping context chunks disagree")
        if item["end_char"] > end:
            content += item["content"][overlap:]
            end = item["end_char"]
    definition_status = "not_requested"
    if definition_symbol is not None:
        anchor = next((item for item in chunks if item["id"] == anchor_id), None)
        is_qualified = re.fullmatch(r"[A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)*", definition_symbol, flags=re.ASCII)
        anchor_term = definition_symbol.rsplit(".", 1)[-1].rsplit("::", 1)[-1] if is_qualified else definition_symbol
        if anchor is None or anchor_term not in anchor["content"]:
            definition_status = "target_not_in_page_anchor"
        else:
            synthetic = {"content": content, "citation": anchor["citation"]}
            definition_status = inspect_definition_excerpt(
                definition_symbol, synthetic, deadline=time.monotonic() + 2.0, max_bytes=131072,
                anchor_range=(anchor["start_char"] - start, anchor["end_char"] - start))
    return {"status": "contiguous_source_verified", "start_char": start, "end_char": end, "content": content,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "chunk_ids": [item["id"] for item in ordered], "definition_symbol": definition_symbol,
            "definition_status": definition_status, "definition_completeness": "not_evaluated",
            "semantic_support": "not_evaluated"}


def _quality_observations(measurement: dict[str, Any]) -> dict[str, str]:
    observations = {}
    for name, value in measurement["measurements"].items():
        if name not in _QUALITY_NAMES:
            continue
        candidate = value.get("status") if isinstance(value, dict) else value
        if isinstance(candidate, str) and re.fullmatch(r"[a-z0-9_]{1,96}", candidate):
            observations[name] = candidate
    return observations


def _prior_quality_change(store: GovernanceStore, record: sqlite3.Row, latest: sqlite3.Row,
                          observations: dict[str, str]) -> dict[str, Any]:
    previous = store.connection.execute(
        "SELECT id,dataset_id,record_content_sha256,measurement_sha256,rule_version,rule_sha256,evidence_path,"
        "evidence_sha256,substr(measurement_json,1,131073) AS measurement_json,length(measurement_json) AS size,"
        "generation,created_at_utc FROM quality_measurements WHERE record_stable_id=? "
        "AND (generation<? OR (generation=? AND id<?)) ORDER BY generation DESC,id DESC LIMIT 1",
        (record["id"], latest["generation"], latest["generation"], latest["id"])).fetchone()
    if previous is None:
        return {"status": "no_prior_measurement"}
    try:
        if previous["size"] > 131072:
            raise ValueError("measurement exceeds view budget")
        measurement = json.loads(previous["measurement_json"])
        digest = hashlib.sha256(canonical_json(measurement)).hexdigest()
        expected_id = stable_id("quality_measurement", {"record_stable_id": record["id"],
            "measurement_sha256": digest, "evidence_path": previous["evidence_path"],
            "evidence_sha256": previous["evidence_sha256"]})
        valid = (isinstance(measurement, dict) and isinstance(measurement.get("measurements"), dict)
                 and previous["id"] == expected_id and previous["measurement_sha256"] == digest
                 and previous["dataset_id"] == record["dataset_id"]
                 and previous["record_content_sha256"] == record["content_sha256"]
                 and measurement.get("dataset_id") == record["dataset_id"]
                 and measurement.get("record_id") == record["record_id"]
                 and measurement.get("split") == record["split"]
                 and measurement.get("content_sha256") == record["content_sha256"]
                 and measurement.get("measurement_rule_version") == previous["rule_version"]
                 and measurement.get("measurement_rule_sha256") == previous["rule_sha256"]
                 and isinstance(previous["rule_version"], str) and 1 <= len(previous["rule_version"]) <= 256
                 and isinstance(previous["rule_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", previous["rule_sha256"])
                 and isinstance(previous["evidence_sha256"], str)
                 and re.fullmatch(r"[0-9a-f]{64}", previous["evidence_sha256"]))
    except (TypeError, ValueError, KeyError):
        valid = False
    if not valid:
        return {"status": "prior_measurement_inconsistent"}
    prior = _quality_observations(measurement)
    return {"status": "compared", "prior_measurement_id": previous["id"], "prior_measurement_sha256": digest,
            "prior_rule_version": previous["rule_version"], "prior_rule_sha256": previous["rule_sha256"],
            "prior_measured_at": previous["created_at_utc"],
            "rule_changed": (previous["rule_version"], previous["rule_sha256"]) !=
                            (latest["rule_version"], latest["rule_sha256"]),
            "observation_changes": [{"name": name, "previous": prior.get(name), "current": observations.get(name)}
                                    for name in sorted(set(prior) | set(observations))
                                    if prior.get(name) != observations.get(name)]}


def quality_views(store: GovernanceStore, sources: list[dict[str, Any]], *,
                  decisions: list[AccessDecision], include_history: bool = False) -> list[dict[str, Any]]:
    """Inspect latest record-bound quality measurements without opening evidence artifacts or corpus text."""
    if not isinstance(sources, list) or len(sources) > 100 or not isinstance(include_history, bool):
        raise ValueError("quality view accepts at most 100 returned records")
    allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    results = []
    for source in sources:
        record_id = source["record_stable_id"]
        row = store.connection.execute(
            "SELECT id,dataset_id,record_id,split,upstream_revision,content_sha256,metadata_json,revoked "
            "FROM records WHERE id=?",
            (record_id,)).fetchone()
        if (row is None or row["revoked"] or allowed.get(record_id) != (row["dataset_id"], "train")
                or source.get("dataset_id") != row["dataset_id"] or source.get("record_id") != row["record_id"]
                or source.get("split") != row["split"] or source.get("upstream_revision") != row["upstream_revision"]
                or source.get("record_sha256") != row["content_sha256"]):
            raise PermissionError("quality view citation is not bound to an authorized record")
        live = json.loads(row["metadata_json"])
        if any(source.get(key) != live.get(key) for key in ("source_url", "upstream_revision", "license", "license_url")):
            raise PermissionError("quality view source citation differs from the authorized record")
        quality = store.connection.execute(
            "SELECT id,dataset_id,record_content_sha256,measurement_sha256,rule_version,rule_sha256,evidence_path,"
            "evidence_sha256,substr(measurement_json,1,131073) AS measurement_json,length(measurement_json) AS size,"
            "generation,created_at_utc FROM quality_measurements WHERE record_stable_id=? "
            "ORDER BY generation DESC,id DESC LIMIT 1", (record_id,)).fetchone()
        base = {"record_id": record_id, "dataset_id": row["dataset_id"], "record_sha256": row["content_sha256"],
                "training_authorization": "not_evaluated", "evidence_artifact": "not_checked"}
        if quality is None:
            legacy = isinstance(live.get("quality_measurement"), dict)
            results.append({**base, "status": "legacy_unassessed" if legacy else "not_recorded"})
            continue
        try:
            if quality["size"] > 131072:
                raise ValueError("measurement exceeds view budget")
            measurement = json.loads(quality["measurement_json"])
            digest = hashlib.sha256(canonical_json(measurement)).hexdigest()
            expected_id = stable_id("quality_measurement", {"record_stable_id": record_id,
                "measurement_sha256": digest, "evidence_path": quality["evidence_path"],
                "evidence_sha256": quality["evidence_sha256"]})
            valid = (isinstance(measurement, dict) and digest == quality["measurement_sha256"]
                and expected_id == quality["id"] and quality["dataset_id"] == row["dataset_id"]
                and quality["record_content_sha256"] == row["content_sha256"]
                and measurement.get("dataset_id") == row["dataset_id"]
                and measurement.get("record_id") == row["record_id"] and measurement.get("split") == row["split"]
                and measurement.get("content_sha256") == row["content_sha256"]
                and measurement.get("measurement_rule_version") == quality["rule_version"]
                and measurement.get("measurement_rule_sha256") == quality["rule_sha256"]
                and isinstance(quality["rule_version"], str) and 1 <= len(quality["rule_version"]) <= 256
                and isinstance(quality["rule_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", quality["rule_sha256"])
                and isinstance(quality["evidence_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", quality["evidence_sha256"])
                and isinstance(measurement.get("measurements"), dict))
        except (ValueError, TypeError, KeyError):
            valid = False
        if not valid:
            results.append({**base, "status": "inconsistent", "reason": "measurement_binding_or_digest_invalid"})
            continue
        observations = _quality_observations(measurement)
        history = _prior_quality_change(store, row, quality, observations) if include_history else None
        results.append({**base, "status": "recorded", "measurement_id": quality["id"],
                        "measurement_sha256": digest, "rule_version": quality["rule_version"],
                        "rule_sha256": quality["rule_sha256"], "evidence_sha256": quality["evidence_sha256"],
                        "measured_at": quality["created_at_utc"], "measurement_generation": quality["generation"],
                        "observations": observations, "previous_measurement": history})
    return results


def verify_record_digests(store: GovernanceStore, hits: list[dict[str, Any]], *,
                          decisions: list[AccessDecision], purpose: Purpose | str,
                          generation: int, evidence_chunks: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Reconstruct returned train records from live-authorized chunks and compare stored hashes.

    This checks internal consistency, not upstream authenticity or semantic support.
    The caller owns the connection and rechecks authorization at publication.
    """
    purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
    if purpose_value != Purpose.AUDIT_CONTENT_REVIEW.value:
        raise PermissionError("record reconstruction is restricted to audit review")
    if not isinstance(hits, list) or len(hits) > 10:
        raise ValueError("record reconstruction accepts at most 10 returned records")
    ids = [hit.get("record_stable_id") for hit in hits]
    if any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("record reconstruction requires unique returned record IDs")
    if evidence_chunks is not None and (not isinstance(evidence_chunks, list) or len(evidence_chunks) > 100
            or any(not isinstance(chunk, dict) or chunk.get("record_stable_id") not in ids for chunk in evidence_chunks)):
        raise ValueError("evidence chunks must belong to requested records")
    if not ids:
        return []
    data_version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
    allowed = store._authorized_record_ids(decisions, purpose_value)
    if (store.generation() != generation
            or any(allowed.get(hit["record_stable_id"]) != (hit.get("dataset_id"), "train")
                   or hit.get("split") != "train" for hit in hits)):
        raise PermissionError("record reconstruction scope is not authorized train data")
    store._set_authorized_scope({record_id: allowed[record_id] for record_id in ids})
    marks = ",".join("?" for _ in ids)
    sql = ("SELECT r.id,r.content_sha256 AS record_sha,c.start_char,c.end_char,c.content,c.content_sha256 "
           "FROM records r JOIN chunks c ON c.record_stable_id=r.id "
           "JOIN governance_authorized_scope s ON s.record_id=r.id AND s.dataset_id=r.dataset_id "
           "AND s.split=r.split AND s.dataset_id=c.dataset_id AND s.split=c.split "
           f"WHERE r.id IN ({marks}) AND r.revoked=0 AND c.revoked=0 "
           "ORDER BY r.id,c.start_char,c.id LIMIT 2001")
    deadline = time.monotonic() + 2.0
    store.connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    built: dict[str, dict[str, Any]] = {}
    total_read = total_unique = 0
    try:
        for count, row in enumerate(store.connection.execute(sql, ids), 1):
            if count > 2000 or time.monotonic() >= deadline:
                raise TimeoutError("record reconstruction exceeds its chunk or time budget")
            record_id, digest, start, end, content, chunk_digest = tuple(row)
            if (not isinstance(content, str) or not isinstance(start, int) or not isinstance(end, int)
                    or start < 0 or end <= start or end - start != len(content)
                    or hashlib.sha256(content.encode("utf-8")).hexdigest() != chunk_digest):
                raise ValueError("record chunk has invalid offsets or digest")
            total_read += len(content)
            if total_read > 8 * 1024 * 1024:
                raise ValueError("record reconstruction exceeds its input character budget")
            current = built.setdefault(record_id, {"body": io.StringIO(), "length": 0, "chunks": 0, "digest": digest})
            length = current["length"]
            if digest != current["digest"] or start > length:
                raise ValueError("record chunks have gaps or inconsistent record digests")
            overlap = min(length, end) - start
            current["body"].seek(start)
            if current["body"].read(overlap) != content[:overlap]:
                raise ValueError("overlapping record chunks disagree")
            if end > length:
                current["body"].seek(0, io.SEEK_END)
                current["body"].write(content[overlap:])
                current["length"] = end
            current["chunks"] += 1
            total_unique += max(0, end - length)
            if total_unique > 4 * 1024 * 1024:
                raise ValueError("record reconstruction exceeds its reconstructed character budget")
        if time.monotonic() >= deadline:
            raise TimeoutError("record reconstruction exceeded its time budget")
    except sqlite3.OperationalError as error:
        if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise TimeoutError("record reconstruction exceeded its time budget") from error
        raise
    finally:
        store.connection.set_progress_handler(None, 0)
    if set(built) != set(ids):
        raise PermissionError("an authorized record has no reconstructable chunks")
    results = []
    for record_id in ids:
        if time.monotonic() >= deadline:
            raise TimeoutError("record reconstruction exceeded its time budget")
        item = built[record_id]
        content = item["body"].getvalue()
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != item["digest"]:
            raise ValueError("reconstructed record does not match its stored digest")
        for chunk in evidence_chunks or []:
            if chunk["record_stable_id"] != record_id:
                continue
            start, end, text = chunk.get("start_char"), chunk.get("end_char"), chunk.get("content")
            if (isinstance(start, bool) or not isinstance(start, int) or isinstance(end, bool)
                    or not isinstance(end, int) or not isinstance(text, str) or start < 0 or end <= start
                    or end > len(content) or content[start:end] != text
                    or hashlib.sha256(text.encode("utf-8")).hexdigest() != chunk.get("content_sha256")):
                raise ValueError("returned evidence does not match reconstructed record")
        results.append({"record_stable_id": record_id, "status": "verified_stored_record_digest",
                        "record_sha256": item["digest"], "chunk_count": item["chunks"],
                        "character_count": item["length"], "upstream_authenticity": "not_evaluated",
                        "semantic_support": "not_evaluated"})
    if time.monotonic() >= deadline:
        raise TimeoutError("record reconstruction exceeded its time budget")
    latest = store._authorized_record_ids(decisions, purpose_value)
    if (store.generation() != generation or any(latest.get(item) != allowed[item] for item in ids)
            or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != data_version):
        raise PermissionError("record authorization or database changed during reconstruction")
    return results


def verify_python_definition_fragments(
    store: GovernanceStore, *, record_id: str, dataset_id: str, decisions: list[AccessDecision],
    generation: int, symbol: str | None = None, limit: int = 50,
) -> dict[str, Any]:
    """Find independently parsed Python definitions within one authorized stored record.

    Offsets are relative to the stored record, not an independently verified
    upstream file. Partial records never establish a complete enclosing scope.
    """
    from ..index.code_chunker import _parse_isolated

    if (not isinstance(record_id, str) or not record_id or not isinstance(dataset_id, str) or not dataset_id
            or type(limit) is not int or not 1 <= limit <= 100
            or (symbol is not None and (not isinstance(symbol, str) or not 1 <= len(symbol) <= 512
                or any(not part.isidentifier() for part in symbol.split('.'))))):
        raise ValueError('invalid Python fragment definition request')
    version = store.connection.execute('PRAGMA data_version').fetchone()[0]
    allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    if allowed.get(record_id) != (dataset_id, 'train') or store.generation() != generation:
        raise PermissionError('fragment record is outside authorized train scope')
    proof = verify_record_digests(store, [{'record_stable_id': record_id, 'dataset_id': dataset_id, 'split': 'train'}],
        decisions=decisions, purpose=Purpose.AUDIT_CONTENT_REVIEW, generation=generation)[0]
    body = io.StringIO()
    covered = total = 0
    rows = store.connection.execute(
        "SELECT c.start_char,c.end_char,CASE WHEN length(CAST(c.content AS BLOB))<=1048576 THEN c.content END "
        "FROM chunks c JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
        "AND s.dataset_id=c.dataset_id AND s.split=c.split "
        "WHERE c.record_stable_id=? AND c.revoked=0 ORDER BY c.start_char,c.id LIMIT 2001", (record_id,),
    )
    for count, (start, end, content) in enumerate(rows, 1):
        if (count > 2000 or type(start) is not int or type(end) is not int or not isinstance(content, str)
                or start < 0 or end <= start or len(content) != end - start or start > covered):
            raise ValueError('invalid or excessive fragment source chunks')
        total += len(content.encode('utf-8'))
        if total > 8 * 1024 * 1024:
            raise ValueError('fragment source exceeds input budget')
        overlap = min(covered, end) - start
        body.seek(start)
        if body.read(overlap) != content[:overlap]:
            raise ValueError('fragment source chunks disagree')
        if end > covered:
            body.seek(0, io.SEEK_END)
            body.write(content[overlap:])
            covered = end
        if covered > 1024 * 1024:
            raise ValueError('fragment source exceeds parser budget')
    text = body.getvalue()
    data = text.encode('utf-8')
    if (len(data) > 1024 * 1024 or len(text) != proof['character_count']
            or hashlib.sha256(data).hexdigest() != proof['record_sha256']):
        raise PermissionError('fragment source differs from the verified record')
    worker_code = ("import ast,sys\ntry: ast.parse(sys.stdin.buffer.read().decode('utf-8')); print('parsed')\n"
                   "except (SyntaxError,ValueError,RecursionError): print('partial')\n")
    try:
        worker = subprocess.run([sys.executable, '-I', '-c', worker_code], input=data,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=2.0, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError('fragment module parser failed or timed out') from error
    if worker.returncode != 0 or worker.stdout.strip() not in {b'parsed', b'partial'}:
        raise ValueError('fragment module parser returned an invalid result')
    complete_module = worker.stdout.strip() == b'parsed'
    parser_status, items = _parse_isolated(data, 'python', timeout=2.0)
    if parser_status not in {'parsed', 'syntax_error'}:
        raise ValueError('fragment definition parser failed or timed out')
    parents: list[tuple[tuple[str, ...], int, int]] = []
    found = []
    for item in items:
        if not isinstance(item, dict) or item.get('node_type') not in {'class_definition', 'function_definition'}:
            raise ValueError('invalid fragment parser definition')
        start, end, ns, ne, parent = (item.get(key) for key in ('start_byte', 'end_byte', 'name_start', 'name_end', 'parent_index'))
        if (any(type(x) is not int for x in (start, end, ns, ne)) or not 0 <= start <= ns < ne <= end <= len(data)
                or (parent is not None and (type(parent) is not int or not 0 <= parent < len(parents)))):
            raise ValueError('invalid fragment parser offsets')
        name = data[ns:ne].decode('utf-8')
        if not name.isidentifier():
            raise ValueError('invalid fragment definition name')
        if parent is not None and not parents[parent][1] <= start < end <= parents[parent][2]:
            raise ValueError('fragment definition parent does not enclose child')
        path = (*(parents[parent][0] if parent is not None else ()), name)
        parents.append((path, start, end))
        observed = '.'.join(path)
        if symbol is None or symbol == name or symbol == observed:
            found.append((observed, name, item['node_type'], start, end, ns, ne))
    selected = found[:limit]
    offsets = sorted({value for item in selected for value in item[3:]})
    positions: dict[int, int] = {}
    previous_byte = previous_char = 0
    for offset in offsets:
        previous_char += len(data[previous_byte:offset].decode('utf-8'))
        positions[offset] = previous_char
        previous_byte = offset
    definitions = [{'observed_path': path, 'name': name, 'kind': kind,
                    'definition_byte_range': [start, end], 'definition_char_range': [positions[start], positions[end]],
                    'name_byte_range': [ns, ne], 'name_char_range': [positions[ns], positions[ne]],
                    'definition_sha256': hashlib.sha256(data[start:end]).hexdigest(),
                    'scope_completeness': 'observed_in_record' if complete_module else 'not_established'}
                   for path, name, kind, start, end, ns, ne in selected]
    if (store.generation() != generation or store.connection.execute('PRAGMA data_version').fetchone()[0] != version
            or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value).get(record_id)
               != (dataset_id, 'train')):
        raise PermissionError('fragment authorization or source changed during inspection')
    return {'schema': 'newera-python-definition-fragments-v1', 'record_id': record_id, 'dataset_id': dataset_id,
            'source_sha256': proof['record_sha256'], 'source_parse_status': 'standalone_python' if complete_module
            else 'partial_or_invalid_module', 'parser_status': parser_status, 'definitions': definitions,
            'truncated': len(found) > limit, 'definition_completeness': 'not_evaluated',
            'upstream_authenticity': 'not_evaluated', 'semantic_support': 'not_evaluated',
            'training_eligibility': 'not_evaluated'}


def verify_python_import_fragment_relation(
    store: GovernanceStore, *, source_record_id: str, target_record_id: str,
    source_symbol: str, target_symbol: str, decisions: list[AccessDecision], generation: int,
) -> dict[str, Any]:
    """Combine bounded import syntax and a target fragment, without claiming runtime resolution."""
    from .projection import _python_imported_calls, code_graph_repository_claim

    if (any(not isinstance(value, str) or not 1 <= len(value) <= 512
            for value in (source_record_id, target_record_id, source_symbol, target_symbol))
            or source_record_id == target_record_id):
        raise ValueError('invalid cross-record fragment request')
    version = store.connection.execute('PRAGMA data_version').fetchone()[0]
    allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    records = {}
    for rid in (source_record_id, target_record_id):
        row = store.connection.execute(
            'SELECT dataset_id,split,upstream_revision,revoked,metadata_json FROM records WHERE id=?', (rid,),
        ).fetchone()
        if (row is None or row['revoked'] or row['split'] != 'train'
                or allowed.get(rid) != (row['dataset_id'], 'train')):
            raise PermissionError('cross-record fragment is outside authorized train scope')
        metadata = json.loads(row['metadata_json'])
        claim = code_graph_repository_claim(metadata.get('source_url') if isinstance(metadata, dict) else None,
                                            row['upstream_revision'])
        if claim is None:
            raise PermissionError('cross-record repository claim is unavailable')
        records[rid] = {'dataset': row['dataset_id'], 'claim': claim}
    source_claim, target_claim = records[source_record_id]['claim'], records[target_record_id]['claim']
    if source_claim[:2] != target_claim[:2] or source_claim[2] == target_claim[2]:
        raise PermissionError('cross-record repository or revision claims differ')
    if store.generation() != generation:
        raise PermissionError('cross-record governance generation changed')
    def module_name(path: str) -> str:
        return path[:-3].replace('/', '.').removesuffix('.__init__')
    source_module, target_module = module_name(source_claim[2]), module_name(target_claim[2])
    if not source_symbol.startswith(source_module + '.') or not target_symbol.startswith(target_module + '.'):
        raise ValueError('cross-record symbol does not belong to its claimed source module')
    source_tail, target_tail = source_symbol[len(source_module) + 1:], target_symbol[len(target_module) + 1:]
    source = verify_python_definition_fragments(store, record_id=source_record_id,
        dataset_id=records[source_record_id]['dataset'], decisions=decisions, generation=generation,
        symbol=source_tail, limit=100)
    target = verify_python_definition_fragments(store, record_id=target_record_id,
        dataset_id=records[target_record_id]['dataset'], decisions=decisions, generation=generation,
        symbol=target_tail, limit=100)
    source_defs = [item for item in source['definitions'] if item['observed_path'] == source_tail]
    target_defs = [item for item in target['definitions'] if item['observed_path'] == target_tail]
    call = None
    if source['source_parse_status'] == 'standalone_python' and source_defs:
        store._set_authorized_scope({source_record_id: (records[source_record_id]['dataset'], 'train')})
        rows = store.connection.execute(
            "SELECT c.start_char,c.end_char,CASE WHEN length(CAST(c.content AS BLOB))<=1048576 THEN c.content END "
            "FROM chunks c JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
            "AND s.dataset_id=c.dataset_id AND s.split=c.split WHERE c.record_stable_id=? AND c.revoked=0 "
            "ORDER BY c.start_char,c.id LIMIT 2001", (source_record_id,),
        )
        text = io.StringIO()
        covered = total = 0
        for count, (start, end, content) in enumerate(rows, 1):
            if (count > 2000 or type(start) is not int or type(end) is not int or not isinstance(content, str)
                    or start < 0 or end <= start or end - start != len(content) or start > covered):
                raise ValueError('invalid cross-record source chunks')
            total += len(content.encode('utf-8'))
            if total > 8 * 1024 * 1024:
                raise ValueError('cross-record source exceeds input budget')
            overlap = min(covered, end) - start
            text.seek(start)
            if text.read(overlap) != content[:overlap]:
                raise ValueError('cross-record source chunks disagree')
            if end > covered:
                text.seek(0, io.SEEK_END)
                text.write(content[overlap:])
                covered = end
            if covered > 1024 * 1024:
                raise ValueError('cross-record source exceeds parser budget')
        body = text.getvalue()
        if hashlib.sha256(body.encode('utf-8')).hexdigest() != source['source_sha256']:
            raise PermissionError('cross-record source differs from verified record')
        lines = body.splitlines(keepends=True)
        line_starts = [0]
        for line in lines:
            line_starts.append(line_starts[-1] + len(line))
        candidates = []
        for owner, destination, line, column, kind in _python_imported_calls(body, source_claim[2]):
            if owner != source_symbol or destination != target_symbol or line > len(lines):
                continue
            encoded = lines[line - 1].encode('utf-8')
            if column > len(encoded):
                raise ValueError('import call witness has invalid source offset')
            try:
                char_offset = line_starts[line - 1] + len(encoded[:column].decode('utf-8'))
            except UnicodeError as error:
                raise ValueError('import call witness splits a UTF-8 character') from error
            if any(item['definition_char_range'][0] <= char_offset < item['definition_char_range'][1]
                   for item in source_defs):
                candidates.append((line, column, kind, char_offset))
        if candidates:
            line, column, kind, offset = min(candidates)
            call = {'line': line, 'column_utf8_bytes': column, 'char_offset': offset, 'kind': kind,
                    'source_sha256': source['source_sha256']}
    if (store.generation() != generation or store.connection.execute('PRAGMA data_version').fetchone()[0] != version
            or any(store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value).get(rid)
                   != (records[rid]['dataset'], 'train') for rid in records)):
        raise PermissionError('cross-record authorization or data changed during inspection')
    ambiguous = len(source_defs) != 1 or len(target_defs) != 1 or source['truncated'] or target['truncated']
    status = ('ambiguous_syntactic_candidate' if ambiguous else 'syntactic_candidate') if call and target_defs else 'insufficient_evidence'
    return {'schema': 'newera-python-import-fragment-relation-v1', 'status': status,
            'source_record_id': source_record_id, 'target_record_id': target_record_id,
            'source_symbol': source_symbol, 'target_symbol': target_symbol,
            'repository_claim': {'repository': source_claim[0], 'revision': source_claim[1]},
            'source_sha256': source['source_sha256'], 'source_call': call,
            'source_definitions': source_defs, 'target': {**target, 'definitions': target_defs},
            'runtime_resolution': 'not_evaluated', 'upstream_authenticity': 'not_evaluated',
            'training_eligibility': 'not_evaluated'}


def verify_spans(hits: list[dict[str, Any]], requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Check user-proposed source-character spans against returned evidence only.

    Callers must use live-authorized hits and revalidate at publication. Exact
    text matching establishes neither source authenticity nor entailment.
    """
    if not isinstance(requests, list) or len(requests) > 50:
        raise ValueError("span verification accepts at most 50 requests")
    evidence: dict[str, dict[str, Any]] = {}
    for hit in hits:
        for chunk in hit["evidence_hits"]:
            chunk_id = chunk["id"]
            if chunk_id in evidence:
                raise ValueError("returned evidence contains duplicate chunk identities")
            evidence[chunk_id] = chunk
    results = []
    for index, request in enumerate(requests):
        if not isinstance(request, dict):
            raise ValueError("span request must be an object")
        chunk_id, quote = request.get("chunk_id"), request.get("quote")
        start, end = request.get("start_char"), request.get("end_char")
        if (not isinstance(chunk_id, str) or not chunk_id or len(chunk_id) > 256
                or not isinstance(quote, str) or not 1 <= len(quote) <= 4096
                or isinstance(start, bool) or not isinstance(start, int) or start < 0
                or isinstance(end, bool) or not isinstance(end, int) or end <= start
                or end - start != len(quote)):
            raise ValueError("span request requires a chunk ID, quote and matching source-character range")
        result = {"request_index": index, "semantic_support": "not_evaluated"}
        chunk = evidence.get(chunk_id)
        if chunk is None:
            result["status"] = "not_in_returned_evidence"
        elif start < chunk["start_char"] or end > chunk["end_char"]:
            result["status"] = "outside_returned_chunk"
        elif chunk["content"][start - chunk["start_char"]:end - chunk["start_char"]] != quote:
            result["status"] = "text_mismatch"
        else:
            result.update(status="verified_exact", chunk_id=chunk_id,
                          record_stable_id=chunk["record_stable_id"],
                          source_char_range=[start, end], chunk_sha256=chunk["content_sha256"],
                          span_sha256=hashlib.sha256(quote.encode("utf-8")).hexdigest())
        results.append(result)
    return results


def compile_evidence_bundle(
    evidence_chain: dict[str, Any],
    dossier: dict[str, Any],
    claims: list[dict[str, Any]],
    *,
    syntactic_relations: list[dict[str, Any]] | None = None,
    capability_metric_links: list[dict[str, Any]] | None = None,
    final_revalidation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile same-publication evidence into a content-minimized typed bundle.

    Exact source facts and registered code-structure relations can be classified
    from their verifier receipts. General semantic claims remain ``unknown``;
    graph connectivity and quality observations never upgrade them.
    """
    if (not isinstance(evidence_chain, dict) or evidence_chain.get("schema") != "newera-scoped-evidence-chain-v1"
            or not isinstance(dossier, dict) or dossier.get("schema") != "newera-query-governance-dossier-v1"
            or evidence_chain.get("publication_id") != dossier.get("publication_id")
            or evidence_chain.get("snapshot_id") != dossier.get("snapshot_id")
            or not isinstance(evidence_chain.get("publication_id"), str)
            or not isinstance(evidence_chain.get("snapshot_id"), str)):
        raise PermissionError("evidence inputs must share a published query and snapshot")
    if (not isinstance(claims, list) or len(claims) > 50
            or not isinstance(evidence_chain.get("results"), list)
            or not isinstance(dossier.get("records"), list)):
        raise ValueError("evidence bundle exceeds its claim or input budget")
    relations = syntactic_relations or []
    if not isinstance(relations, list) or len(relations) > 50:
        raise ValueError("evidence bundle accepts at most 50 syntactic relation receipts")
    metric_links = capability_metric_links or []
    if not isinstance(metric_links, list) or len(metric_links) > 50:
        raise ValueError("evidence bundle accepts at most 50 capability/metric links")

    span_results: dict[int, dict[str, Any]] = {}
    for row in evidence_chain["results"]:
        if not isinstance(row, dict) or type(row.get("request_index")) is not int or row["request_index"] < 0:
            raise ValueError("evidence chain contains an invalid span identity")
        if row["request_index"] in span_results:
            raise ValueError("evidence chain contains duplicate span request identities")
        span_results[row["request_index"]] = row
    records: dict[str, dict[str, Any]] = {}
    for row in dossier["records"]:
        if not isinstance(row, dict) or not isinstance(row.get("source"), dict):
            raise ValueError("dossier contains an invalid source record")
        source = row["source"]
        record_id = source.get("record_stable_id")
        if not isinstance(record_id, str) or not record_id or record_id in records:
            raise ValueError("dossier record identities must be unique")
        records[record_id] = row
    if len(records) > 10:
        raise ValueError("evidence bundle is limited to 10 returned records")
    revalidation_matches = False
    if final_revalidation is not None:
        if (not isinstance(final_revalidation, dict)
                or final_revalidation.get("schema") != "newera-query-governance-dossier-v1"
                or final_revalidation.get("publication_id") != evidence_chain["publication_id"]
                or final_revalidation.get("snapshot_id") != evidence_chain["snapshot_id"]
                or not isinstance(final_revalidation.get("records"), list)):
            raise PermissionError("final live dossier must match the bundle publication and snapshot")
        final_records = {item.get("source", {}).get("record_stable_id"): item
                         for item in final_revalidation["records"] if isinstance(item, dict)
                         and isinstance(item.get("source"), dict)}
        if (len(final_revalidation["records"]) != len(final_records)
                or set(final_records) != set(records)):
            raise PermissionError("record set changed during evidence bundle compilation")

        def _record_fingerprint(rows: dict[str, dict[str, Any]]) -> str:
            values = []
            for record_id, item in sorted(rows.items()):
                source = item["source"]
                quality = item.get("quality") if isinstance(item.get("quality"), dict) else {}
                source_contract = item.get("source_contract") if isinstance(item.get("source_contract"), dict) else {}
                access_review = item.get("access_review") if isinstance(item.get("access_review"), dict) else {}
                values.append({
                    "record_stable_id": record_id,
                    "dataset_id": source.get("dataset_id"),
                    "record_sha256": source.get("record_sha256"),
                    "upstream_revision": source.get("upstream_revision"),
                    "quality_status": quality.get("status"),
                    "measurement_sha256": quality.get("measurement_sha256"),
                    "source_policy_status": source_contract.get("status"),
                    "access_review": access_review.get("status"),
                })
            return hashlib.sha256(canonical_json(values)).hexdigest()

        revalidation_matches = _record_fingerprint(records) == _record_fingerprint(final_records)
        if not revalidation_matches:
            raise PermissionError("record version, quality, source policy, or access changed during bundle compilation")

    sanitized_relations = []
    relation_statuses = []
    for relation in relations:
        if (not isinstance(relation, dict) or relation.get("schema") != "newera-scoped-query-python-relation-v1"
                or relation.get("publication_id") != evidence_chain["publication_id"]
                or relation.get("snapshot_id") != evidence_chain["snapshot_id"]):
            raise PermissionError("syntactic relation receipts must match the bundle publication and snapshot")
        detail = relation.get("relation")
        if not isinstance(detail, dict) or detail.get("schema") != "newera-python-import-fragment-relation-v1":
            raise ValueError("syntactic relation receipt has no typed relation result")
        relation_id = len(sanitized_relations)
        status = detail.get("status")
        source_record = detail.get("source_record_id")
        target_record = detail.get("target_record_id")
        source_defs = detail.get("source_definitions")
        target = detail.get("target")
        target_defs = target.get("definitions") if isinstance(target, dict) else None
        source_call = detail.get("source_call")
        unique_relation = (status == "syntactic_candidate" and isinstance(source_defs, list) and len(source_defs) == 1
                           and isinstance(target_defs, list) and len(target_defs) == 1
                           and isinstance(source_call, dict) and bool(source_call.get("kind"))
                           and source_record in records and target_record in records)
        relation_statuses.append("supports" if unique_relation else "unknown")
        sanitized_relations.append({
            "relation_index": relation_id,
            "status": "unique_syntactic_candidate" if unique_relation else "ambiguous_or_insufficient",
            "source_record_id": source_record if isinstance(source_record, str) else None,
            "target_record_id": target_record if isinstance(target_record, str) else None,
            "source_symbol": detail.get("source_symbol"),
            "target_symbol": detail.get("target_symbol"),
            "source_definition_count": len(source_defs) if isinstance(source_defs, list) else 0,
            "target_definition_count": len(target_defs) if isinstance(target_defs, list) else 0,
            "runtime_resolution": detail.get("runtime_resolution", "not_evaluated"),
            "semantic_support": "not_evaluated",
        })

    claim_rows = []
    for claim in claims:
        if (not isinstance(claim, dict) or not isinstance(claim.get("claim_id"), str) or not claim["claim_id"]
                or not isinstance(claim.get("claim_text"), str) or not claim["claim_text"].strip()
                or len(claim["claim_text"].encode("utf-8")) > 8192):
            raise ValueError("each evidence claim requires a bounded identity and text")
        required_records = claim.get("required_record_ids", [])
        if (not isinstance(required_records, list) or len(required_records) > 10
                or any(not isinstance(item, str) or not item for item in required_records)
                or len(set(required_records)) != len(required_records)):
            raise ValueError("claim record requirements must be unique bounded record identities")
        kind = claim.get("kind")
        claim_status, basis, evidence_refs, reason = "unknown", "none", [], "claim_kind_not_verifiable"
        semantic_support = "not_evaluated"
        if kind == "source_quote":
            index = claim.get("span_request_index")
            if type(index) is int and index in span_results:
                span = span_results[index]
                evidence_refs = [{key: span[key] for key in (
                    "chunk_id", "record_stable_id", "source_char_range", "chunk_sha256", "span_sha256",
                    "stored_record_status", "record_sha256") if key in span}]
                expected = claim.get("expected_span_sha256")
                source_record = records.get(span.get("record_stable_id"))
                source_digest = (source_record.get("source", {}).get("record_sha256")
                                 if source_record is not None else None)
                if source_record is None:
                    reason = "span_record_missing_from_live_dossier"
                elif (span.get("record_sha256") != source_digest
                      or span.get("stored_record_status") != "verified_stored_record_digest"):
                    reason = "span_record_version_differs_from_live_dossier"
                elif (isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected)
                        and span.get("status") == "verified_exact"
                        and span.get("stored_record_status") == "verified_stored_record_digest"):
                    claim_status = "supports" if span.get("span_sha256") == expected else "contradicts"
                    basis, reason = "exact_quote_and_stored_record_digest", "verified_span_matches_claim" if claim_status == "supports" else "verified_span_differs_from_claim"
                elif (span.get("status") == "text_mismatch"
                      and span.get("stored_record_status") == "verified_stored_record_digest"):
                    claim_status, basis, reason = "contradicts", "exact_quote", "source_text_differs_from_requested_quote"
                else:
                    reason = "span_or_stored_record_verification_incomplete"
            else:
                reason = "required_span_verification_missing"
        elif kind == "record_hash":
            record_id, expected = claim.get("record_stable_id"), claim.get("expected_record_sha256")
            row = records.get(record_id) if isinstance(record_id, str) else None
            verified_rows = [item for item in evidence_chain["results"]
                             if item.get("record_stable_id") == record_id
                             and item.get("stored_record_status") == "verified_stored_record_digest"]
            verified = verified_rows[0] if verified_rows else None
            if (row is not None and verified is not None and isinstance(expected, str)
                    and re.fullmatch(r"[0-9a-f]{64}", expected)):
                actual = verified.get("record_sha256")
                dossier_digest = row.get("source", {}).get("record_sha256")
                if (actual != dossier_digest
                        or any(item.get("record_sha256") != dossier_digest for item in verified_rows)):
                    reason = "verified_digest_differs_from_live_dossier"
                else:
                    claim_status = "supports" if actual == expected else "contradicts"
                    basis, reason = "reconstructed_stored_record_digest", "record_digest_verified" if claim_status == "supports" else "record_digest_differs_from_claim"
                    evidence_refs = [{"record_stable_id": record_id, "record_sha256": actual}]
            else:
                reason = "required_record_digest_verification_missing"
        elif kind == "quality_observation":
            record_id, measurement = claim.get("record_stable_id"), claim.get("measurement")
            row = records.get(record_id) if isinstance(record_id, str) else None
            quality = row.get("quality") if row is not None else None
            observations = quality.get("observations") if isinstance(quality, dict) else None
            expected = claim.get("expected_status")
            if (isinstance(observations, dict) and isinstance(measurement, str) and isinstance(expected, str)
                    and quality.get("status") == "recorded" and measurement in observations):
                actual = observations[measurement]
                claim_status = "supports" if actual == expected else "contradicts"
                basis, reason = "record_bound_quality_observation", "quality_observation_matches" if claim_status == "supports" else "quality_observation_conflicts"
                evidence_refs = [{"record_stable_id": record_id, "measurement": measurement, "observed_status": actual}]
            else:
                reason = "quality_observation_missing_or_unverified"
        elif kind == "syntactic_relation":
            index = claim.get("relation_index")
            if type(index) is int and 0 <= index < len(sanitized_relations):
                relation = sanitized_relations[index]
                expected_source = claim.get("source_record_id")
                expected_target = claim.get("target_record_id")
                expected_source_symbol = claim.get("source_symbol")
                expected_target_symbol = claim.get("target_symbol")
                binding_matches = (
                    expected_source == relation.get("source_record_id")
                    and expected_target == relation.get("target_record_id")
                    and expected_source_symbol == relation.get("source_symbol")
                    and expected_target_symbol == relation.get("target_symbol")
                    and isinstance(expected_source, str) and isinstance(expected_target, str)
                    and {expected_source, expected_target}.issubset(set(required_records))
                )
                claim_status = relation_statuses[index] if binding_matches else "unknown"
                basis = "registered_syntax_relation" if claim_status == "supports" else "none"
                reason = ("unique_syntax_relation" if claim_status == "supports" else
                          "claim_relation_binding_mismatch" if not binding_matches else
                          "relation_is_ambiguous_or_incomplete")
                evidence_refs = [relation]
            else:
                reason = "required_syntax_relation_missing"
        elif kind == "semantic":
            reason = "semantic_entailment_not_evaluated"
        else:
            raise ValueError("unsupported evidence claim kind")
        if any(record_id not in records for record_id in required_records):
            claim_status, basis, reason = "unknown", "none", "required_record_missing_from_live_dossier"
        else:
            evidence_record_ids = set()
            for evidence in evidence_refs:
                if not isinstance(evidence, dict):
                    continue
                record_id = evidence.get("record_stable_id")
                if isinstance(record_id, str):
                    evidence_record_ids.add(record_id)
                for endpoint in ("source_record_id", "target_record_id"):
                    record_id = evidence.get(endpoint)
                    if isinstance(record_id, str):
                        evidence_record_ids.add(record_id)
            if (claim_status != "unknown" and evidence_record_ids
                    and set(required_records) != evidence_record_ids):
                claim_status, basis, reason = "unknown", "none", "required_record_evidence_set_mismatch"
        claim_rows.append({
            "claim_id": claim["claim_id"],
            "claim_sha256": hashlib.sha256(claim["claim_text"].encode("utf-8")).hexdigest(),
            "claim_text_status": "not_evaluated",
            "kind": kind,
            "required_record_ids": required_records,
            "status": claim_status,
            "basis": basis,
            "reason": reason,
            "evidence": evidence_refs,
            "semantic_support": semantic_support,
        })
    if len({item["claim_id"] for item in claim_rows}) != len(claim_rows):
        raise ValueError("evidence claim IDs must be unique")

    claim_by_id = {item["claim_id"]: item for item in claim_rows}
    capability_metric_rows = []
    seen_metric_links = set()
    for link in metric_links:
        required = {"capability_id", "metric_id", "metric_value", "metric_unit",
                    "evaluation_artifact_sha256", "claim_ids"}
        if not isinstance(link, dict) or set(link) != required:
            raise ValueError("capability/metric links must use the fixed typed schema")
        capability_id, metric_id = link["capability_id"], link["metric_id"]
        metric_unit, artifact_sha = link["metric_unit"], link["evaluation_artifact_sha256"]
        value, linked_claim_ids = link["metric_value"], link["claim_ids"]
        finite_value = not isinstance(value, bool) and isinstance(value, (int, float))
        if finite_value:
            try:
                finite_value = math.isfinite(value)
            except OverflowError:
                finite_value = False
        if (not isinstance(capability_id, str) or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", capability_id)
                or not isinstance(metric_id, str) or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", metric_id)
                or not finite_value
                or not isinstance(metric_unit, str) or not 1 <= len(metric_unit) <= 64
                or not isinstance(artifact_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", artifact_sha)
                or not isinstance(linked_claim_ids, list) or not linked_claim_ids
                or len(linked_claim_ids) > 50
                or any(not isinstance(item, str) or item not in claim_by_id for item in linked_claim_ids)
                or len(set(linked_claim_ids)) != len(linked_claim_ids)):
            raise ValueError("capability/metric link contains invalid values or unknown claims")
        identity = (capability_id, metric_id, artifact_sha)
        if identity in seen_metric_links:
            raise ValueError("capability/metric links must be unique per evaluation artifact")
        seen_metric_links.add(identity)
        linked_statuses = [claim_by_id[item]["status"] for item in linked_claim_ids]
        evidence_status = ("supports" if linked_statuses and all(item == "supports" for item in linked_statuses)
                           else "contradicts" if "contradicts" in linked_statuses else "unknown")
        capability_metric_rows.append({
            "capability_id": capability_id,
            "metric_id": metric_id,
            "metric_value": value,
            "metric_unit": metric_unit,
            "evaluation_artifact_sha256": artifact_sha,
            "evaluation_artifact_status": "digest_declared_not_opened",
            "claim_ids": linked_claim_ids,
            "linked_claim_evidence_status": evidence_status,
            "link_status": "operator_declared_unverified",
            "capability_metric_semantics": "not_evaluated",
            "causal_effect": "not_evaluated",
        })

    record_rows = []
    for record_id, row in sorted(records.items()):
        source = row["source"]
        source_url = source.get("source_url")
        quality = row.get("quality") if isinstance(row.get("quality"), dict) else {}
        source_contract = row.get("source_contract") if isinstance(row.get("source_contract"), dict) else {}
        access_review = row.get("access_review") if isinstance(row.get("access_review"), dict) else {}
        record_rows.append({
            "record_stable_id": record_id,
            "record_id": source.get("record_id"),
            "dataset_id": source.get("dataset_id"),
            "split": source.get("split"),
            "upstream_revision": source.get("upstream_revision"),
            "record_sha256": source.get("record_sha256"),
            "source_url_sha256": hashlib.sha256(source_url.encode("utf-8")).hexdigest()
            if isinstance(source_url, str) else None,
            "license": source.get("license"),
            "source_policy_status": source_contract.get("status"),
            "quality_status": quality.get("status"),
            "quality_observations": quality.get("observations", {}),
            "current_audit_access": access_review.get("status"),
            "training_authorization": "not_evaluated",
        })
    span_rows = [
        {key: row[key] for key in (
            "request_index", "status", "chunk_id", "record_stable_id", "source_char_range", "chunk_sha256",
            "span_sha256", "stored_record_status", "record_sha256", "semantic_support") if key in row}
        for row in evidence_chain["results"]
    ]
    statuses = [item["status"] for item in claim_rows]
    counts = {status: statuses.count(status) for status in ("supports", "contradicts", "unknown")}
    state = "complete" if statuses and counts["supports"] == len(statuses) else (
        "conflict" if counts["contradicts"] else "incomplete")
    core = {
        "schema": "newera-typed-evidence-bundle-v1",
        "publication_id": evidence_chain["publication_id"],
        "snapshot_id": evidence_chain["snapshot_id"],
        "state": state,
        "claim_status_counts": counts,
        "records": record_rows,
        "verified_spans": span_rows,
        "syntactic_relations": sanitized_relations,
        "claims": claim_rows,
        "capability_metric_links": capability_metric_rows,
        "semantic_support": "not_evaluated",
        "authorization_state": "current_audit_scope_revalidated_after_compilation" if revalidation_matches
        else "inputs_were_publication_bound; requires_final_live_revalidation",
        "limitations": [
            "exact quotes, stored digests, local quality observations, and syntactic code relations are separate evidence types",
            "semantic entailment and upstream source authenticity are not inferred",
            "bundle compilation itself does not grant training authorization",
        ],
    }
    encoded = canonical_json(core)
    if len(encoded) > 256 * 1024:
        raise ValueError("evidence bundle exceeds its serialized byte budget")
    return {**core, "bundle_id": stable_id("typed-evidence-bundle", core),
            "bundle_sha256": hashlib.sha256(encoded).hexdigest()}
