"""Build and traverse a bounded graph from already-authorized search results."""

from __future__ import annotations

from collections import deque
import base64
import binascii
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlsplit

from ...policy.contract import AccessDecision, Purpose
from ...provenance.identity import canonical_json, stable_id
from ...runtime.store import GovernanceStore
from ..search.service import _verify_live_evidence


_PYTHON_CALL_WORKER = r'''
import ast, json, sys
source = sys.stdin.buffer.read(1048577)
if len(source) > 1048576:
    raise ValueError('source exceeds limit')
root = ast.parse(source.decode('utf-8'))
module = sys.argv[1]
class Walker(ast.NodeVisitor):
    def __init__(self):
        self.scope = []
        self.calls = []
        self.output_budget = 0
    def definition(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()
    visit_FunctionDef = definition
    visit_AsyncFunctionDef = definition
    visit_ClassDef = definition
    def visit_Call(self, node):
        if isinstance(node.func, ast.Name):
            if len(self.calls) >= 10000:
                raise ValueError('call limit exceeded')
            owner = module + ('.' + '.'.join(self.scope) if self.scope else '')
            target = module + '.' + node.func.id
            self.output_budget += len(owner.encode('utf-8')) + len(target.encode('utf-8')) + 64
            if self.output_budget > 2 * 1024 * 1024:
                raise ValueError('call output limit exceeded')
            self.calls.append([owner, target, node.func.lineno, node.func.col_offset])
        self.generic_visit(node)
w = Walker()
w.visit(root)
print(json.dumps(w.calls, ensure_ascii=False, separators=(',', ':')))
'''


_PYTHON_IMPORT_CALL_WORKER = r'''
import ast, importlib.util, json, sys
data = sys.stdin.buffer.read(1048577)
if len(data) > 1048576:
    raise ValueError('source exceeds limit')
root = ast.parse(data.decode('utf-8'))
module, is_package = sys.argv[1], sys.argv[2] == '1'
package = module if is_package else module.rpartition('.')[0]
aliases = {}
def bind(local, target):
    aliases.setdefault(local, set()).add(target)
for node in root.body:
    if isinstance(node, ast.ImportFrom):
        try:
            base = importlib.util.resolve_name('.' * node.level + (node.module or ''), package) if node.level else node.module
        except (ImportError, ValueError):
            continue
        if base:
            for alias in node.names:
                if alias.name != '*':
                    bind(alias.asname or alias.name, base + '.' + alias.name)
    elif isinstance(node, ast.Import):
        for alias in node.names:
            bind(alias.asname or alias.name.split('.')[0], alias.name if alias.asname else alias.name.split('.')[0])
class Walker(ast.NodeVisitor):
    def __init__(self):
        self.scope = []
        self.calls = []
        self.output_budget = 0
    def definition(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()
    visit_FunctionDef = definition
    visit_AsyncFunctionDef = definition
    visit_ClassDef = definition
    def visit_Call(self, node):
        part, suffix = node.func, []
        while isinstance(part, ast.Attribute):
            suffix.insert(0, part.attr)
            part = part.value
        if isinstance(part, ast.Name):
            for base in sorted(aliases.get(part.id, ())):
                owner = module + ('.' + '.'.join(self.scope) if self.scope else '')
                target = base + ('.' + '.'.join(suffix) if suffix else '')
                self.output_budget += len(owner.encode()) + len(target.encode()) + 96
                if len(self.calls) >= 10000 or self.output_budget > 2 * 1024 * 1024:
                    raise ValueError('call output limit exceeded')
                self.calls.append([owner, target, node.func.lineno, node.func.col_offset,
                                   'attribute' if suffix else 'name'])
        self.generic_visit(node)
w = Walker()
w.visit(root)
print(json.dumps(w.calls, ensure_ascii=False, separators=(',', ':')))
'''


def _python_imported_calls(source: str, record_path: str) -> set[tuple[str, str, int, int, str]]:
    """Find syntactic calls through top-level imports without resolving runtime bindings."""
    module = record_path[:-3].replace('/', '.')
    is_package = module.endswith('.__init__')
    if is_package:
        module = module[:-len('.__init__')]
    try:
        worker = subprocess.run([sys.executable, '-I', '-c', _PYTHON_IMPORT_CALL_WORKER, module,
                                 '1' if is_package else '0'], input=source.encode('utf-8'),
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=2.0, check=False)
        if worker.returncode != 0 or len(worker.stdout) > 4 * 1024 * 1024:
            raise ValueError('import-call parser failed or exceeded budget')
        values = json.loads(worker.stdout)
        if (not isinstance(values, list) or len(values) > 10000
                or any(not isinstance(item, list) or len(item) != 5
                       or not isinstance(item[0], str) or not isinstance(item[1], str)
                       or type(item[2]) is not int or item[2] < 1 or type(item[3]) is not int or item[3] < 0
                       or item[4] not in {'name', 'attribute'} for item in values)):
            raise ValueError('invalid import-call parser output')
        return {tuple(item) for item in values}
    except (subprocess.TimeoutExpired, OSError, TypeError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError('import-call parser failed or exceeded budget') from error


def _python_direct_calls(source: str, record_path: str) -> set[tuple[str, str, int, int]]:
    """Extract bounded direct-name call syntax in a separate interpreter."""
    module = record_path[:-3].replace('/', '.')
    if module.endswith('.__init__'):
        module = module[:-len('.__init__')]
    try:
        worker = subprocess.run([sys.executable, '-I', '-c', _PYTHON_CALL_WORKER, module],
                                input=source.encode('utf-8'), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=2.0, check=False)
        if worker.returncode != 0 or len(worker.stdout) > 4 * 1024 * 1024:
            raise ValueError('call parser failed or exceeded budget')
        values = json.loads(worker.stdout)
        if (not isinstance(values, list) or len(values) > 10000
                or any(not isinstance(item, list) or len(item) != 4
                       or not isinstance(item[0], str) or not isinstance(item[1], str)
                       or type(item[2]) is not int or item[2] < 1
                       or type(item[3]) is not int or item[3] < 0 for item in values)):
            raise ValueError('invalid call parser output')
        return {tuple(item) for item in values}
    except (subprocess.TimeoutExpired, OSError, TypeError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError('call parser failed or exceeded budget') from error


def code_graph_record_path(record_id: str) -> str:
    """Map a stable record identity to a private, portable Python index path."""
    match = re.fullmatch(r'urn:newera:record:([0-9a-f]{64})', record_id) if isinstance(record_id, str) else None
    if match is None:
        raise ValueError('invalid stable record identity for code graph')
    return f'newera_records/r_{match.group(1)}.py'


def code_graph_repository_claim(source_url: object, revision: object) -> tuple[str, str, str] | None:
    """Parse a narrow GitHub source claim; it is not upstream authenticity proof."""
    if (not isinstance(source_url, str) or len(source_url) > 4096 or not isinstance(revision, str)
            or re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', revision) is None):
        return None
    try:
        url = urlsplit(source_url)
    except ValueError:
        return None
    if url.scheme != 'https' or url.netloc != 'github.com' or url.query or url.fragment or '%' in url.path:
        return None
    parts = url.path.split('/')
    if (len(parts) < 6 or parts[0] != '' or parts[3] != 'blob' or parts[4] != revision
            or any(re.fullmatch(r'[A-Za-z0-9_.-]+', value) is None or value in {'.', '..'}
                   for value in parts[1:3])):
        return None
    source_parts = parts[5:]
    if (not source_parts[-1].endswith('.py') or not source_parts[-1][:-3].isidentifier()
            or any(not part.isidentifier() for part in source_parts[:-1])):
        return None
    return (f'{parts[1]}/{parts[2]}', revision, '/'.join(source_parts))


def _verified_python_graph_symbols(source: str, record_path: str) -> set[str]:
    """Independently parse bounded Python source into qualified definition names."""
    from ..index.code_chunker import _parse_isolated

    parts = record_path.split('/')
    if (not record_path.endswith('.py') or any(part in {'', '.', '..'} for part in parts)
            or any('\\' in part for part in parts)):
        raise ValueError('code graph source path is not a normalized Python module')
    module = record_path[:-3].replace('/', '.')
    if module.endswith('.__init__'):
        module = module[:-len('.__init__')]
    data = source.encode('utf-8')
    if len(data) > 1024 * 1024:
        raise ValueError('code graph source exceeds symbol parser budget')
    try:
        validation = subprocess.run(
            [sys.executable, '-I', '-c', "import ast,sys; ast.parse(sys.stdin.buffer.read().decode('utf-8'))"],
            input=data, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError('code graph standalone Python parser failed or timed out') from error
    if validation.returncode != 0:
        raise ValueError('code graph standalone Python parser rejected the source')
    status, symbols = _parse_isolated(data, 'python', timeout=2.0)
    if status != 'parsed':
        raise ValueError('code graph source symbol parser failed or timed out')
    parents: list[tuple[str, ...]] = []
    qualified = {module}
    for item in symbols:
        if not isinstance(item, dict) or item.get('node_type') not in {'class_definition', 'function_definition'}:
            raise ValueError('code graph symbol parser returned an invalid definition')
        start, end, parent = item.get('name_start'), item.get('name_end'), item.get('parent_index')
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(data)
                or (parent is not None and (type(parent) is not int or not 0 <= parent < len(parents)))):
            raise ValueError('code graph symbol parser returned invalid offsets')
        name = data[start:end].decode('utf-8')
        if not name.isidentifier():
            raise ValueError('code graph symbol parser returned an invalid name')
        path = (*(parents[parent] if parent is not None else ()), name)
        parents.append(path)
        qualified.add(module + '.' + '.'.join(path))
    return qualified


def project_epsilongraph_code_edges(
    store: GovernanceStore, graph: sqlite3.Connection, bindings: list[dict[str, str]], *,
    decisions: list[AccessDecision], generation: int, max_edges: int = 500,
    expected_projection_sha256: str | None = None,
) -> dict[str, Any]:
    """Project an explicitly mapped subset of a query-only EpsilonGraph code index.

    The code index's source must match the authorized record digest and its
    mapped Python definitions must also be confirmed by an independent parser.
    The caller must own both connections and revalidate authorization and the
    external snapshot before publishing any result.
    """
    if (not isinstance(bindings, list) or not 1 <= len(bindings) <= 100
            or type(max_edges) is not int or not 1 <= max_edges <= 500
            or (expected_projection_sha256 is not None and (not isinstance(expected_projection_sha256, str)
                or re.fullmatch(r'[0-9a-f]{64}', expected_projection_sha256) is None))
            or graph.execute('PRAGMA query_only').fetchone()[0] != 1):
        raise ValueError('invalid or writable code graph projection')
    paths: dict[str, dict[str, str]] = {}
    for binding in bindings:
        if (not isinstance(binding, dict) or set(binding) != {'symbol', 'record_id', 'dataset_id', 'revision'}
                or any(not isinstance(value, str) or not 1 <= len(value) <= 512 for value in binding.values())
                or binding['symbol'] in paths):
            raise ValueError('invalid code graph binding')
        paths[binding['symbol']] = binding
    version = store.connection.execute('PRAGMA data_version').fetchone()[0]
    graph_version = graph.execute('PRAGMA data_version').fetchone()[0]
    allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    records: dict[str, tuple[str, str, str, tuple[str, str, str] | None]] = {}
    for binding in bindings:
        record = store.connection.execute(
            'SELECT dataset_id,split,upstream_revision,revoked,record_id,content_sha256,metadata_json FROM records WHERE id=?',
            (binding['record_id'],),
        ).fetchone()
        if (record is None or record['revoked'] or record['split'] != 'train'
                or allowed.get(binding['record_id']) != (binding['dataset_id'], 'train')
                or record['dataset_id'] != binding['dataset_id'] or record['upstream_revision'] != binding['revision']):
            raise PermissionError('code graph binding is outside current authorized revision')
        metadata = json.loads(record['metadata_json'])
        claim = code_graph_repository_claim(metadata.get('source_url') if isinstance(metadata, dict) else None,
                                            record['upstream_revision'])
        records[binding['record_id']] = (record['dataset_id'], record['record_id'], record['content_sha256'], claim)
    if len(records) > 10:
        raise ValueError('code graph projection exceeds record verification budget')
    if store.generation() != generation:
        raise PermissionError('governance generation changed')
    from .evidence import verify_record_digests
    verify_record_digests(store, [{'record_stable_id': rid, 'dataset_id': entry[0], 'split': 'train'}
                                  for rid, entry in records.items()], decisions=decisions,
                          purpose=Purpose.AUDIT_CONTENT_REVIEW, generation=generation)
    marks = ','.join('?' for _ in paths)
    symbols = sorted(paths)
    found = dict(graph.execute(f'SELECT path,layer FROM notes WHERE path IN ({marks})', symbols))
    if set(found) != set(paths):
        raise ValueError('a mapped symbol is missing from the code index')
    verified_sources: dict[str, tuple[str, set[str], str]] = {}
    for symbol in symbols:
        record_id = paths[symbol]['record_id']
        _, original_path, digest, claim = records[record_id]
        record_path = found[symbol]
        allowed_paths = {original_path, code_graph_record_path(record_id)} | ({claim[2]} if claim else set())
        if record_path not in allowed_paths:
            raise PermissionError('code graph source cache path differs from the authorized record')
        if record_path in verified_sources:
            if verified_sources[record_path][0] != digest:
                raise PermissionError('code graph source cache maps to conflicting record digests')
        else:
            size_row = graph.execute('SELECT length(CAST(payload AS BLOB)) FROM extract WHERE rel=?', (record_path,)).fetchone()
            if size_row is None or type(size_row[0]) is not int or not 1 <= size_row[0] <= 8 * 1024 * 1024:
                raise PermissionError('code graph source cache is missing or exceeds budget')
            payload_row = graph.execute('SELECT payload FROM extract WHERE rel=?', (record_path,)).fetchone()
            try:
                payload = json.loads(payload_row[0])
                source = payload['src']
                if (not isinstance(source, str) or payload['rel'] != record_path
                        or hashlib.sha256(source.encode('utf-8')).hexdigest() != digest):
                    raise ValueError('cache mismatch')
            except (TypeError, ValueError, KeyError, IndexError) as error:
                raise PermissionError('code graph source cache does not match the authorized record') from error
            verified_sources[record_path] = (digest, _verified_python_graph_symbols(source, record_path), source)
        if symbol not in verified_sources[record_path][1]:
            raise PermissionError('code graph symbol definition is absent from the authorized source')
    rows = graph.execute(
        f'SELECT a.path,e.bucket,b.path FROM edges e JOIN notes a ON a.id=e.src '
        f'JOIN notes b ON b.id=e.dst WHERE a.path IN ({marks}) AND b.path IN ({marks}) '
        'ORDER BY a.path,e.bucket,b.path LIMIT ?', (*symbols, *symbols, max_edges + 1),
    ).fetchall()
    known = {'Calls', 'Inherits', 'Imports', 'Defines', 'Owns', 'Tests'}
    edges = [{'source': row[0], 'predicate': row[1], 'target': row[2]} for row in rows[:max_edges]
             if row[1] in known]
    def same_repository_claim(edge: dict[str, str]) -> bool:
        source, target = edge['source'], edge['target']
        src_claim = records[paths[source]['record_id']][3]
        dst_claim = records[paths[target]['record_id']][3]
        uses_claim = ((src_claim is not None and found[source] == src_claim[2])
                      or (dst_claim is not None and found[target] == dst_claim[2]))
        return not uses_claim or (src_claim is not None and dst_claim is not None and src_claim[:2] == dst_claim[:2])
    filtered_edges = sum(not same_repository_claim(edge) for edge in edges)
    edges = [edge for edge in edges if same_repository_claim(edge)]
    call_indexes: dict[str, set[tuple[str, str, int, int]]] = {}
    import_call_indexes: dict[str, set[tuple[str, str, int, int, str]]] = {}
    edge_syntax = []
    for edge in edges:
        source_path = found[edge['source']]
        target_path = found[edge['target']]
        witness = None
        witness_status = 'not_observed_or_unsupported'
        if edge['predicate'] == 'Calls' and source_path == target_path:
            if source_path not in call_indexes:
                call_indexes[source_path] = _python_direct_calls(verified_sources[source_path][2], source_path)
            matches = sorted((line, col) for src, dst, line, col in call_indexes[source_path]
                             if (src, dst) == (edge['source'], edge['target']))
            witness = matches[0] if matches else None
            if witness:
                witness_status = 'direct_name_call_present'
        elif edge['predicate'] == 'Calls':
            src_claim = records[paths[edge['source']]['record_id']][3]
            dst_claim = records[paths[edge['target']]['record_id']][3]
            if (src_claim is not None and dst_claim is not None and src_claim[:2] == dst_claim[:2]
                    and source_path == src_claim[2] and target_path == dst_claim[2]):
                if source_path not in import_call_indexes:
                    import_call_indexes[source_path] = _python_imported_calls(verified_sources[source_path][2], source_path)
                matches = sorted((line, col, kind) for src, dst, line, col, kind in import_call_indexes[source_path]
                                 if (src, dst) == (edge['source'], edge['target']))
                if matches:
                    line, column, kind = matches[0]
                    witness = (line, column)
                    witness_status = f'imported_{kind}_call_present'
        edge_syntax.append({**edge, 'status': witness_status,
                            'source_sha256': verified_sources[source_path][0],
                            'line': witness[0] if witness else None, 'column_utf8_bytes': witness[1] if witness else None})
    result = {'schema': 'newera-epsilongraph-code-projection-v1',
              'nodes': [{**paths[key], 'index_source_path': found[key]} for key in symbols],
              'edges': edges, 'truncated': len(rows) > max_edges, 'max_edges': max_edges,
              'filtered_cross_repository_edges': filtered_edges, 'upstream_authenticity': 'not_evaluated',
              'source_records': [{'record_id': rid, 'dataset_id': records[rid][0], 'source_path': records[rid][1],
                                  'content_sha256': records[rid][2]} for rid in sorted(records)],
              'governance_generation': generation, 'binding_provenance': 'source_module_or_definition_verified',
              'edge_syntax_evidence': edge_syntax, 'source_cache_integrity': 'verified_against_authorized_record',
              'external_snapshot_identity': 'not_evaluated', 'training_eligibility': 'not_evaluated'}
    projection_sha256 = hashlib.sha256(canonical_json(result)).hexdigest()
    if expected_projection_sha256 is not None and projection_sha256 != expected_projection_sha256:
        raise PermissionError('code graph projection fingerprint changed')
    if (store.generation() != generation or store.connection.execute('PRAGMA data_version').fetchone()[0] != version
            or graph.execute('PRAGMA data_version').fetchone()[0] != graph_version
            or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed):
        raise PermissionError('code graph or authorization changed during projection')
    return {**result, 'projection_sha256': projection_sha256}


def project_search_graph(
    store: GovernanceStore, hits: list[dict[str, Any]], *, decisions: list[AccessDecision],
    purpose: Purpose | str, generation: int, snapshot_id: str, related_limit: int = 0,
    include_embeddings: bool = False,
) -> dict[str, Any]:
    """Project only returned records and evidence, with a live scope recheck.

    This is a bounded provenance view, not the complete catalog or an authority
    that grants permission. Caller must revalidate again before publication.
    """
    if not isinstance(hits, list) or len(hits) > 100 or not isinstance(snapshot_id, str) or not snapshot_id:
        raise ValueError("invalid graph projection inputs")
    if isinstance(related_limit, bool) or not isinstance(related_limit, int) or not 0 <= related_limit <= 50:
        raise ValueError("related_limit must be an integer in [0,50]")
    if not isinstance(include_embeddings, bool):
        raise ValueError("include_embeddings must be boolean")
    purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
    if purpose_value == Purpose.METADATA_DISCOVERY.value:
        raise PermissionError("content graph requires a content-authorized purpose")
    data_version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
    allowed = store._authorized_record_ids(decisions, purpose_value)
    if store.generation() != generation:
        raise PermissionError("store changed before graph projection")
    if any(allowed.get(hit.get("record_stable_id")) != (hit.get("dataset_id"), hit.get("split")) for hit in hits):
        raise PermissionError("graph record is outside current authorized scope")
    record_ids = [hit["record_stable_id"] for hit in hits]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("graph records must be unique")
    if record_ids:
        placeholders = ",".join("?" for _ in record_ids)
        rows = store.connection.execute(
            "SELECT id,dataset_id,split,upstream_revision FROM records "
            f"WHERE revoked=0 AND id IN ({placeholders})", record_ids,
        ).fetchall()
        live = {row["id"]: (row["dataset_id"], row["split"], row["upstream_revision"]) for row in rows}
        if any(live.get(hit["record_stable_id"]) != (hit["dataset_id"], hit["split"], hit["upstream_revision"])
               for hit in hits):
            raise PermissionError("graph source revision differs from the live authorized record")
    _verify_live_evidence(store, hits, decisions, purpose)
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    for hit in hits:
        record_id, dataset_id = hit["record_stable_id"], hit["dataset_id"]
        evidence = hit["evidence_hits"]
        if not evidence:
            raise ValueError("record graph requires chunk evidence")
        dataset_node = stable_id("product-graph-dataset", dataset_id)
        record_node = stable_id("product-graph-record", record_id)
        nodes[dataset_node] = {"id": dataset_node, "kind": "dataset", "dataset_id": dataset_id}
        nodes[record_node] = {"id": record_node, "kind": "record", "record_stable_id": record_id,
                              "dataset_id": dataset_id, "split": hit["split"],
                              "upstream_revision": hit["upstream_revision"], "in_search_results": True}
        citation = {"record_stable_id": record_id, "dataset_id": dataset_id, "split": hit["split"],
                    "upstream_revision": hit["upstream_revision"], "snapshot_id": snapshot_id}
        relation = (dataset_node, "contains_record", record_node)
        edges[relation] = {"source": relation[0], "predicate": relation[1], "target": relation[2],
                           "citation": citation}
        for chunk in evidence:
            if chunk["record_stable_id"] != record_id or chunk["citation"]["upstream_revision"] != hit["upstream_revision"]:
                raise ValueError("graph evidence has inconsistent record or revision")
            chunk_node = stable_id("product-graph-chunk", chunk["id"])
            nodes[chunk_node] = {"id": chunk_node, "kind": "chunk", "chunk_id": chunk["id"],
                                 "content_sha256": chunk["content_sha256"]}
            relation = (record_node, "contains_chunk", chunk_node)
            edges[relation] = {"source": relation[0], "predicate": relation[1], "target": relation[2],
                               "citation": {**citation, "chunk_id": chunk["id"],
                                            "content_sha256": chunk["content_sha256"],
                                            "char_range": [chunk["start_char"], chunk["end_char"]]}}
        if len(nodes) > 500 or len(edges) > 500:
            raise ValueError("graph projection exceeds its node or edge budget")
    related_truncated = False
    if related_limit and hits:
        store._set_authorized_scope(allowed)
        datasets = sorted({hit["dataset_id"] for hit in hits})
        dataset_marks = ",".join("?" for _ in datasets)
        record_marks = ",".join("?" for _ in record_ids)
        deadline = time.monotonic() + 2.0
        store.connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        try:
            related = store.connection.execute(
                "SELECT r.id,r.dataset_id,r.split,r.upstream_revision FROM records r "
                "JOIN governance_authorized_scope s ON s.record_id=r.id AND s.dataset_id=r.dataset_id "
                "AND s.split=r.split WHERE r.revoked=0 "
                f"AND r.dataset_id IN ({dataset_marks}) AND r.id NOT IN ({record_marks}) "
                "ORDER BY r.dataset_id,r.id LIMIT ?", [*datasets, *record_ids, related_limit + 1],
            ).fetchall()
            if time.monotonic() >= deadline:
                raise TimeoutError("related graph search exceeded its budget")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise TimeoutError("related graph search exceeded its budget") from exc
            raise
        finally:
            store.connection.set_progress_handler(None, 0)
        related_truncated = len(related) > related_limit
        for row in related[:related_limit]:
            dataset_node = stable_id("product-graph-dataset", row["dataset_id"])
            record_node = stable_id("product-graph-record", row["id"])
            nodes[record_node] = {"id": record_node, "kind": "record", "record_stable_id": row["id"],
                                  "dataset_id": row["dataset_id"], "split": row["split"],
                                  "upstream_revision": row["upstream_revision"], "in_search_results": False}
            relation = (dataset_node, "contains_record", record_node)
            edges[relation] = {"source": relation[0], "predicate": relation[1], "target": relation[2],
                               "citation": {"record_stable_id": row["id"], "dataset_id": row["dataset_id"],
                                            "split": row["split"], "upstream_revision": row["upstream_revision"],
                                            "snapshot_id": snapshot_id}}
        if len(nodes) > 500 or len(edges) > 500:
            raise ValueError("graph projection exceeds its node or edge budget")
    embedding_truncated = False
    if include_embeddings and hits:
        chunks = {chunk["id"]: (hit, chunk) for hit in hits for chunk in hit["evidence_hits"]}
        chunk_ids = sorted(chunks)
        store._set_authorized_scope(allowed)
        remaining = max(0, min(100, 500 - len(nodes), 500 - len(edges)))
        rows = []
        deadline = time.monotonic() + 2.0
        store.connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        try:
            for offset in range(0, len(chunk_ids), 400):
                subset = chunk_ids[offset:offset + 400]
                marks = ",".join("?" for _ in subset)
                rows.extend(store.connection.execute(
                    "SELECT e.chunk_id,e.model_revision,e.dimensions FROM chunk_embeddings e "
                    "JOIN chunks c ON c.id=e.chunk_id JOIN records r ON r.id=c.record_stable_id "
                    "JOIN governance_authorized_scope s ON s.record_id=r.id AND s.dataset_id=c.dataset_id "
                    "AND s.split=c.split WHERE c.revoked=0 AND r.revoked=0 "
                    f"AND e.chunk_id IN ({marks}) ORDER BY e.chunk_id,e.model_revision LIMIT ?",
                    [*subset, remaining + 1 - len(rows)],
                ).fetchall())
                if len(rows) > remaining:
                    break
            if time.monotonic() >= deadline:
                raise TimeoutError("embedding graph projection exceeded its budget")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise TimeoutError("embedding graph projection exceeded its budget") from exc
            raise
        finally:
            store.connection.set_progress_handler(None, 0)
        embedding_truncated = len(rows) > remaining
        for row in rows[:remaining]:
            hit, chunk = chunks[row["chunk_id"]]
            chunk_node = stable_id("product-graph-chunk", row["chunk_id"])
            embedding_node = stable_id("product-graph-embedding", {"chunk_id": row["chunk_id"],
                                                                   "model_revision": row["model_revision"]})
            nodes[embedding_node] = {"id": embedding_node, "kind": "embedding", "chunk_id": row["chunk_id"],
                                     "model_revision": row["model_revision"], "dimensions": row["dimensions"],
                                     "vector_integrity": "not_evaluated"}
            relation = (chunk_node, "indexed_as", embedding_node)
            edges[relation] = {"source": relation[0], "predicate": relation[1], "target": relation[2],
                               "citation": {"record_stable_id": hit["record_stable_id"], "dataset_id": hit["dataset_id"],
                                            "split": hit["split"], "upstream_revision": hit["upstream_revision"],
                                            "snapshot_id": snapshot_id, "chunk_id": chunk["id"],
                                            "content_sha256": chunk["content_sha256"]}}
    current = store._authorized_record_ids(decisions, purpose_value)
    if (store.generation() != generation or current != allowed
            or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != data_version):
        raise PermissionError("governance scope changed during graph projection")
    scope = "returned_records_and_authorized_related" if related_limit else "returned_records_only"
    return {"status": "partial", "scope": scope, "snapshot_id": snapshot_id,
            "store_generation": generation, "nodes": [nodes[key] for key in sorted(nodes)],
            "edges": [edges[key] for key in sorted(edges)],
            "related_truncated": related_truncated, "embedding_truncated": embedding_truncated,
            "embeddings_included": include_embeddings, "_connection_data_version": data_version,
            "limitation": "only search results and requested authorized same-dataset metadata are included"}


def find_impact(graph: dict[str, Any], source: str, *, max_hops: int = 3, max_nodes: int = 100) -> dict[str, Any]:
    """Traverse known dependency edges forward within this partial authorized graph."""
    if (not isinstance(source, str) or not source or isinstance(max_hops, bool) or not isinstance(max_hops, int)
            or not 1 <= max_hops <= 5 or isinstance(max_nodes, bool) or not isinstance(max_nodes, int)
            or not 1 <= max_nodes <= 500):
        raise ValueError("invalid impact traversal inputs")
    nodes = {node["id"]: node for node in graph["nodes"]}
    if len(nodes) != len(graph["nodes"]) or source not in nodes:
        raise ValueError("impact source is outside the projected graph or nodes are duplicated")
    outgoing: dict[str, list[dict[str, Any]]] = {node: [] for node in nodes}
    for edge in graph["edges"]:
        if edge["source"] not in nodes or edge["target"] not in nodes:
            raise ValueError("graph edge endpoint is absent")
        if edge["predicate"] in {"contains_record", "contains_chunk", "indexed_as"}:
            outgoing[edge["source"]].append(edge)
    for edges in outgoing.values():
        edges.sort(key=lambda edge: (edge["predicate"], edge["target"]))
    seen, queue, selected_edges = {source}, deque([(source, 0)]), []
    node_limit_reached = hop_limit_reached = False
    while queue:
        current, depth = queue.popleft()
        for edge in outgoing[current]:
            target = edge["target"]
            if depth >= max_hops:
                if target not in seen:
                    hop_limit_reached = True
                continue
            if target not in seen:
                if len(seen) >= max_nodes:
                    node_limit_reached = True
                    continue
                seen.add(target)
                queue.append((target, depth + 1))
            selected_edges.append(edge)
    return {"source": source, "nodes": [nodes[key] for key in sorted(seen)], "edges": selected_edges,
            "node_limit_reached": node_limit_reached, "hop_limit_reached": hop_limit_reached,
            "scope": graph["scope"], "completeness": "partial_graph_only",
            "limitation": "registered edges in this projection only; no claim about external copies or model effects"}


def find_paths(
    graph: dict[str, Any], source: str, target: str, *, max_hops: int = 3,
    max_paths: int = 20, max_expansions: int = 5000,
) -> dict[str, Any]:
    """Find bounded simple paths, traversing typed provenance edges in either direction."""
    if (isinstance(max_hops, bool) or not isinstance(max_hops, int) or not 1 <= max_hops <= 5
            or isinstance(max_paths, bool) or not isinstance(max_paths, int) or not 1 <= max_paths <= 100
            or isinstance(max_expansions, bool) or not isinstance(max_expansions, int)
            or not 1 <= max_expansions <= 10000):
        raise ValueError("invalid path search budget")
    nodes = {node["id"] for node in graph["nodes"]}
    if source not in nodes or target not in nodes:
        raise ValueError("path endpoints are outside the projected graph")
    adjacency: dict[str, list[tuple[str, dict[str, Any], str]]] = {node: [] for node in nodes}
    for edge in graph["edges"]:
        if edge["source"] not in nodes or edge["target"] not in nodes:
            raise ValueError("graph edge endpoint is absent")
        adjacency[edge["source"]].append((edge["target"], edge, "forward"))
        adjacency[edge["target"]].append((edge["source"], edge, "reverse"))
    for values in adjacency.values():
        values.sort(key=lambda item: (item[0], item[1]["predicate"], item[2]))
    queue = deque([(source, [source], [])])
    paths, expansions, hop_limit_reached = [], 0, False
    while queue and len(paths) < max_paths and expansions < max_expansions:
        node, visited, steps = queue.popleft()
        if node == target:
            paths.append({"nodes": visited, "steps": steps})
            continue
        if len(steps) == max_hops:
            hop_limit_reached = hop_limit_reached or any(neighbor not in visited for neighbor, _, _ in adjacency[node])
            continue
        for neighbor, edge, direction in adjacency[node]:
            expansions += 1
            if expansions > max_expansions:
                break
            if neighbor not in visited:
                queue.append((neighbor, [*visited, neighbor], [*steps, {"edge": edge, "direction": direction}]))
    return {"paths": paths, "truncated": bool(queue) or expansions > max_expansions,
            "hop_limit_reached": hop_limit_reached, "max_hops": max_hops,
            "expansions": min(expansions, max_expansions), "scope": graph["scope"]}


def project_scoped_index_graph(
    store: GovernanceStore, hits: list[dict[str, Any]], *, snapshot: dict[str, Any],
    decisions: list[AccessDecision],
) -> dict[str, Any]:
    """Project authorized returned product-index chunks and their actual dense vectors.

    The caller must recheck external snapshot dependencies before and after this
    projection. It describes returned evidence only, not full source lineage.
    """
    import hashlib
    import json
    from ..search.fusion import group_returned_evidence

    records = group_returned_evidence(hits)
    scope = snapshot.get("scope", {})
    if (not isinstance(scope, dict) or scope.get("purpose") != Purpose.AUDIT_CONTENT_REVIEW.value
            or scope.get("split") != "train" or not isinstance(snapshot.get("snapshot_id"), str)):
        raise PermissionError("graph requires an audit/train scoped snapshot")
    core = {key: value for key, value in snapshot.items() if key not in {"snapshot_id", "created_at_utc"}}
    if stable_id("snapshot", core) != snapshot["snapshot_id"]:
        raise PermissionError("graph snapshot identity is invalid")
    ids = scope.get("record_ids")
    if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
        raise ValueError("invalid graph scope")
    lexical = {row["record_id"]: row["generation_id"] for row in snapshot["lexical_generations"]}
    dense = {row["record_id"]: row["generation_id"] for row in snapshot["dense_generations"]}
    if set(lexical) != set(ids) or set(dense) != set(ids):
        raise PermissionError("graph index mappings do not match snapshot scope")
    conn = store.connection
    version = conn.execute("PRAGMA data_version").fetchone()[0]
    generation = store.generation()
    allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    if generation != snapshot.get("governance_database", {}).get("generation"):
        raise PermissionError("graph snapshot generation is stale")
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in records:
        source = record["source"]
        record_id, dataset = source["record_stable_id"], source["dataset_id"]
        if record_id not in ids or allowed.get(record_id) != (dataset, "train"):
            raise PermissionError("graph record is outside authorized scope")
        row = conn.execute("SELECT metadata_json,content_sha256 FROM records WHERE id=? AND revoked=0", (record_id,)).fetchone()
        if row is None:
            raise PermissionError("graph record is unavailable")
        live = json.loads(row["metadata_json"])
        for field in ("record_id", "source_url", "upstream_revision", "license", "license_url"):
            if live.get(field) != source.get(field):
                raise PermissionError("graph source citation differs from the live record")
        if row["content_sha256"] != source.get("record_sha256"):
            raise PermissionError("graph record digest differs from citation")
        dataset_node = stable_id("product-graph-dataset", dataset)
        record_node = stable_id("product-graph-record", record_id)
        nodes[dataset_node] = {"id": dataset_node, "kind": "dataset", "dataset_id": dataset}
        nodes[record_node] = {"id": record_node, "kind": "record", "record_stable_id": record_id,
                              "dataset_id": dataset, "split": "train", "upstream_revision": source["upstream_revision"]}
        edge = (dataset_node, "contains_record", record_node)
        edges[edge] = {"source": edge[0], "predicate": edge[1], "target": edge[2],
                       "citation": {"snapshot_id": snapshot["snapshot_id"], "record_stable_id": record_id}}
    for hit in hits:
        record_id, chunk_id = hit["record_stable_id"], hit["id"]
        row = conn.execute(
            "SELECT c.content,c.content_sha256,c.start_char,c.end_char,v.vector,v.vector_sha256,g.model_revision "
            "FROM product_lexical_active l JOIN product_lexical_chunks c ON c.generation_id=l.generation_id "
            "JOIN product_dense_active d ON d.record_id=l.record_id "
            "JOIN product_dense_generations g ON g.id=d.generation_id AND g.lexical_generation_id=l.generation_id "
            "LEFT JOIN product_dense_vectors v ON v.generation_id=d.generation_id AND v.chunk_id=c.id "
            "WHERE l.record_id=? AND l.generation_id=? AND d.generation_id=? AND g.state='active' AND c.id=?",
            (record_id, lexical[record_id], dense[record_id], chunk_id),
        ).fetchone()
        if (row is None or row["content"] != hit["content"] or row["content_sha256"] != hit["content_sha256"]
                or row["start_char"] != hit["start_char"] or row["end_char"] != hit["end_char"]):
            raise PermissionError("graph chunk differs from active indexed evidence")
        record_node = stable_id("product-graph-record", record_id)
        chunk_node = stable_id("product-graph-product-index-chunk", {"generation": lexical[record_id], "chunk": chunk_id})
        nodes[chunk_node] = {"id": chunk_node, "kind": "index_chunk", "chunk_id": chunk_id,
                             "lexical_generation_id": lexical[record_id], "content_sha256": hit["content_sha256"]}
        citation = {"snapshot_id": snapshot["snapshot_id"], "record_stable_id": record_id,
                    "chunk_id": chunk_id, "content_sha256": hit["content_sha256"],
                    "char_range": [hit["start_char"], hit["end_char"]]}
        edge = (record_node, "contains_chunk", chunk_node)
        edges[edge] = {"source": edge[0], "predicate": edge[1], "target": edge[2], "citation": citation}
        if row["vector"] is not None:
            if hashlib.sha256(row["vector"]).hexdigest() != row["vector_sha256"]:
                raise ValueError("graph vector digest differs from indexed bytes")
            vector_node = stable_id("product-graph-dense-vector", {"generation": dense[record_id], "chunk": chunk_id})
            nodes[vector_node] = {"id": vector_node, "kind": "dense_vector", "dense_generation_id": dense[record_id],
                                  "model_revision": row["model_revision"], "vector_sha256": row["vector_sha256"]}
            edge = (chunk_node, "indexed_as", vector_node)
            edges[edge] = {"source": edge[0], "predicate": edge[1], "target": edge[2], "citation": citation}
    if len(nodes) > 400 or len(edges) > 400:
        raise ValueError("graph exceeds its evidence budget")
    if (store.generation() != generation or conn.execute("PRAGMA data_version").fetchone()[0] != version
            or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed
            or conn.execute("PRAGMA data_version").fetchone()[0] != version or store.generation() != generation):
        raise PermissionError("graph authorization or index changed during projection")
    return {"schema": "newera-scoped-index-graph-v1", "status": "partial", "scope": "returned_chunks_only",
            "snapshot_id": snapshot["snapshot_id"], "nodes": list(nodes.values()), "edges": list(edges.values()),
            "semantic_relations": "not_evaluated", "external_copies": "not_evaluated"}


def registered_record_activity(store: GovernanceStore, record_id: str, *, decisions: list[AccessDecision],
                               snapshot_id: str, limit: int = 50, cursor: str | None = None) -> dict[str, Any]:
    """Read bounded recorded activity references for one live-authorized train record.

    References are historical database assertions, not independent proof of
    training, permission to train, causal model effects, or checkpoint contents.
    """
    if (not isinstance(record_id, str) or not record_id or not isinstance(snapshot_id, str) or not snapshot_id
            or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50):
        raise ValueError("activity inspection requires a record and limit in [1,50]")
    allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    if record_id not in allowed or allowed[record_id][1] != "train":
        raise PermissionError("activity record is outside the authorized train scope")
    conn = store.connection
    generation = store.generation()
    version = conn.execute("PRAGMA data_version").fetchone()[0]
    token = None
    if cursor is not None:
        if not isinstance(cursor, str) or not 1 <= len(cursor) <= 8192:
            raise ValueError("invalid activity cursor")
        try:
            token = json.loads(base64.b64decode(cursor.encode("ascii"), altchars=b"-_", validate=True))
        except (ValueError, UnicodeError, binascii.Error) as exc:
            raise ValueError("invalid activity cursor") from exc
        if not isinstance(token, dict):
            raise ValueError("invalid activity cursor")
        core = {key: value for key, value in token.items() if key != "cursor_id"}
        required = {"snapshot_id", "record_id", "consumption_upper", "checkpoint_upper",
                    "consumption_after", "checkpoint_after", "consumption_digest", "checkpoint_digest"}
        if (set(core) != required or token.get("cursor_id") != stable_id("record-activity-cursor", core)
                or core["snapshot_id"] != snapshot_id or core["record_id"] != record_id
                or any(isinstance(core[key], bool) or not isinstance(core[key], int) or core[key] < 0
                       for key in ("consumption_upper", "checkpoint_upper", "consumption_after", "checkpoint_after"))
                or core["consumption_after"] > core["consumption_upper"]
                or core["checkpoint_after"] > core["checkpoint_upper"]
                or any(not isinstance(core[key], str) or len(core[key]) != 64
                       for key in ("consumption_digest", "checkpoint_digest"))):
            raise PermissionError("activity cursor does not match the authorized snapshot")
    deadline = time.monotonic() + 2.0
    conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    try:
        definitions = (
            ("consumption", "run_consumption",
             "c.rowid AS activity_rowid,c.run_id,c.checkpoint_id,c.snapshot_id,c.step_start,c.step_end,c.tokens,c.state,c.event_id,"),
            ("checkpoint", "checkpoint_sources",
             "c.rowid AS activity_rowid,c.checkpoint_id,c.run_id,c.snapshot_id,c.max_step,c.event_id,"),
        )
        pages = {}
        next_core: dict[str, Any] = {"snapshot_id": snapshot_id, "record_id": record_id}
        total_bytes = 0
        for name, table, fields in definitions:
            upper = (token[f"{name}_upper"] if token is not None else conn.execute(
                f"SELECT COALESCE(MAX(rowid),0) FROM {table} WHERE record_id=?", (record_id,)).fetchone()[0])
            after = token[f"{name}_after"] if token is not None else 0
            digest = hashlib.sha256()
            selected = []
            count = 0
            rows = conn.execute(
                f"SELECT {fields} e.event_type,e.subject_id,e.created_at_utc, "
                "substr(e.payload_json,1,65537) AS event_payload "
                f"FROM {table} c LEFT JOIN events e ON e.id=c.event_id "
                "WHERE c.record_id=? AND c.rowid<=? ORDER BY c.rowid LIMIT 5001", (record_id, upper))
            for row in rows:
                count += 1
                if count > 5000:
                    raise ValueError("activity history exceeds the 5000-row fingerprint budget")
                event_payload = row["event_payload"]
                if event_payload is not None and len(event_payload.encode("utf-8")) > 65536:
                    raise ValueError("activity event payload exceeds the fingerprint budget")
                encoded = canonical_json(list(row))
                total_bytes += len(encoded)
                if total_bytes > 8 * 1024 * 1024:
                    raise ValueError("activity history exceeds the fingerprint byte budget")
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
                if row["activity_rowid"] > after and len(selected) <= limit:
                    selected.append(row)
                if time.monotonic() >= deadline:
                    raise TimeoutError("activity inspection exceeded its time budget")
            fingerprint = digest.hexdigest()
            if token is not None and token[f"{name}_digest"] != fingerprint:
                raise PermissionError("activity history changed within the frozen page range")
            pages[name] = selected
            next_core[f"{name}_upper"] = upper
            next_core[f"{name}_after"] = selected[min(len(selected), limit) - 1]["activity_rowid"] if selected else after
            next_core[f"{name}_digest"] = fingerprint
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise TimeoutError("activity inspection exceeded its time budget") from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)
    consumption, checkpoints = pages["consumption"], pages["checkpoint"]
    def describe(row: sqlite3.Row, expected_type: str, subject: str) -> dict[str, Any]:
        value = dict(row)
        value.pop("activity_rowid")
        kind, actual_subject = value.pop("event_type"), value.pop("subject_id")
        raw_payload = value.pop("event_payload")
        reference = ("missing" if kind is None else "type_and_subject_match"
                     if kind == expected_type and actual_subject == subject else "mismatch")
        value["event_reference_status"] = reference
        value["event_payload_binding"] = "not_checked"
        value["event_identity"] = "not_evaluated"
        if reference != "type_and_subject_match":
            return value
        try:
            if not isinstance(raw_payload, str) or len(raw_payload.encode("utf-8")) > 65536:
                raise ValueError("event payload is missing or too large")
            payload = json.loads(raw_payload)
            if not isinstance(payload, dict):
                raise ValueError("event payload must be an object")
        except (ValueError, UnicodeError):
            value["event_payload_binding"] = "invalid"
            return value
        if expected_type == "training_consumption":
            expected = {"snapshot_id": value["snapshot_id"], "state": value["state"],
                        "checkpoint_id": value["checkpoint_id"]}
        else:
            expected = {"snapshot_id": value["snapshot_id"], "run_id": value["run_id"],
                        "checkpoint_id": value["checkpoint_id"], "step": value["max_step"], "state": "saved"}
        matches = all(key in payload and type(payload[key]) is type(expected_value) and payload[key] == expected_value
                      for key, expected_value in expected.items())
        value["event_payload_binding"] = "matches" if matches else "mismatch"
        if expected_type == "checkpoint_saved":
            digest = payload.get("checkpoint_sha256")
            if isinstance(digest, str) and len(digest) == 64 and all(char in "0123456789abcdef" for char in digest):
                value["declared_checkpoint_sha256"] = digest
                if isinstance(value["created_at_utc"], str):
                    identity = stable_id("checkpoint_event", {**payload, "created_at_utc": value["created_at_utc"]})
                    value["event_identity"] = "matches" if identity == value["event_id"] else "mismatch"
        return value
    result = {"scope": "one_authorized_record", "consumption": [
        describe(row, "training_consumption", row["run_id"]) for row in consumption[:limit]],
        "checkpoint_sources": [describe(row, "checkpoint_saved", row["checkpoint_id"]) for row in checkpoints[:limit]],
        "consumption_truncated": len(consumption) > limit, "checkpoint_sources_truncated": len(checkpoints) > limit,
        "evidence_status": "database_references_only", "checkpoint_content": "not_verified",
        "causal_effect": "not_evaluated"}
    if (store.generation() != generation or conn.execute("PRAGMA data_version").fetchone()[0] != version
            or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed
            or conn.execute("PRAGMA data_version").fetchone()[0] != version or store.generation() != generation):
        raise PermissionError("activity scope changed during inspection")
    has_more = result["consumption_truncated"] or result["checkpoint_sources_truncated"]
    if has_more:
        next_token = {**next_core, "cursor_id": stable_id("record-activity-cursor", next_core)}
        result["next_cursor"] = base64.urlsafe_b64encode(canonical_json(next_token)).decode("ascii")
    else:
        result["next_cursor"] = None
    return result
