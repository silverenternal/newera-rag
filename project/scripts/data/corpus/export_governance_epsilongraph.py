#!/usr/bin/env python3
"""Export an isolated governance snapshot to EpsilonGraph's Markdown vault format."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import uuid
from datetime import UTC, datetime
from collections import defaultdict
from pathlib import Path

import query_governance_graph as governance

ROOT = Path(__file__).resolve().parents[4]
BUCKETS = {
    'has_gate': ('Governed by', 'conformance'),
    'supported_by': ('Evidence', 'evidence'),
    'has_manifest': ('Source', 'source'),
    'has_source_contract': ('Source', 'source'),
    'has_split': ('Broader', 'context'),
    'has_decision': ('Governed by', 'conformance'),
    'decision_for_route': ('Governed by', 'conformance'),
    'considered_gate': ('Governed by', 'conformance'),
    'has_artifact': ('Source', 'source'),
    'contains_record': ('Applied in', 'procedure'),
    'sourced_from': ('Source', 'source'),
    'uses_snapshot': ('Applied in', 'procedure'),
    'consumed_record': ('Applied in', 'procedure'),
    'produced_checkpoint': ('Applied in', 'procedure'),
    'governed_by_license': ('Governed by', 'conformance'),
    'has_obligation': ('Governed by', 'conformance'),
    'reviewed_dataset': ('Governed by', 'conformance'),
    'review_supported_by': ('Evidence', 'evidence'),
    'has_technical_claim': ('Broader', 'context'),
    'claim_supported_by': ('Evidence', 'evidence'),
    'claim_opposed_by': ('Evidence', 'evidence'),
    'has_quality_measurement': ('Evidence', 'evidence'),
    'measurement_supported_by': ('Evidence', 'evidence'),
    'has_record': ('Source', 'source'),
    'has_quality_version': ('Evidence', 'evidence'),
    'quality_version_supported_by': ('Evidence', 'evidence'),
    'revoked_by': ('Governed by', 'conformance'),
    'affects_checkpoint': ('Applied in', 'procedure'),
    'has_rag5_record': ('Source', 'source'),
    'authorizes_record': ('Governed by', 'conformance'),
    'has_authorization': ('Governed by', 'conformance'),
    'revoked_by_grant_revocation': ('Governed by', 'conformance'),
    'has_quality_measurement_version': ('Evidence', 'evidence'),
    'includes_quality_measurement_version': ('Evidence', 'evidence'),
    'summarizes_grant': ('Governed by', 'conformance'),
    'has_source_revision': ('Source', 'source'),
    'authorized_by': ('Governed by', 'conformance'),
    'quality_assessed_by': ('Evidence', 'evidence'),
    'depends_on': ('Evidence', 'evidence'),
    'included_in': ('Applied in', 'procedure'),
    'generated_bundle': ('Applied in', 'procedure'),
    'cites_chunk': ('Evidence', 'evidence'),
    'evidence_for_record': ('Source', 'source'),
    'compiled_as': ('Applied in', 'procedure'),
    'consumed_by': ('Applied in', 'procedure'),
    'receipt_consumes_record': ('Applied in', 'procedure'),
    'saved_as': ('Applied in', 'procedure'),
    'followed_by': ('Applied in', 'procedure'),
    'changes_dependency': ('Governed by', 'conformance'),
    'record_changed_by': ('Governed by', 'conformance'),
    'invalidates': ('Governed by', 'conformance'),
    'rag7_records_event': ('Applied in', 'procedure'),
    'rag7_invalidates': ('Governed by', 'conformance'),
    'rag7_has_historical_use_state': ('Governed by', 'conformance'),
    'rag7_has_source_revision': ('Source', 'source'),
    'rag7_has_quality_state': ('Evidence', 'evidence'),
    'rag7_included_in': ('Applied in', 'procedure'),
    'rag7_supports': ('Evidence', 'evidence'),
    'rag7_consumed_by': ('Applied in', 'procedure'),
    'rag7_contains_batch': ('Applied in', 'procedure'),
    'rag7_feeds_optimizer_update': ('Applied in', 'procedure'),
    'rag7_influences_optimizer_update': ('Applied in', 'procedure'),
    'rag7_committed_as_checkpoint': ('Applied in', 'procedure'),
}
BUCKET_ROLE_CONTRACT = {
    'Governed by': 'conformance', 'Evidence': 'evidence', 'Source': 'source',
    'Broader': 'context', 'Applied in': 'procedure',
}


def validate_bucket_mapping(*, buckets: dict | None = None, schema_module=None) -> None:
    """Check the exporter’s predicate roles against NewEra and EpsilonGraph contracts."""
    mapping = BUCKETS if buckets is None else buckets
    for predicate, (bucket, role) in mapping.items():
        if BUCKET_ROLE_CONTRACT.get(bucket) != role:
            raise ValueError(f'{predicate} maps to invalid EpsilonGraph bucket/role {bucket!r}/{role!r}')
    schema_payload = {'version': 1,
                      'buckets': {bucket: role for bucket, role in mapping.values()}}
    if schema_module is not None:
        schema_module.validate(schema_payload, path='NewEra governance export schema')


def safe_json(value: object) -> str:
    source = json.dumps(value, ensure_ascii=False, sort_keys=True)
    marker = 'NEWERA_ESCAPED_MARKER_' + hashlib.sha256(source.encode('utf-8')).hexdigest()
    while marker in source:
        marker += '_x'

    def sanitize(item):
        if isinstance(item, str):
            return item.replace('[', marker + 'L').replace(']', marker + 'R').replace('`', marker + 'T')
        if isinstance(item, list):
            return [sanitize(value) for value in item]
        if isinstance(item, dict):
            return {sanitize(key): sanitize(value) for key, value in item.items()}
        return item

    sanitized = json.dumps(sanitize(value), ensure_ascii=False, sort_keys=True)
    return (sanitized.replace(marker + 'L', r'\u005b')
            .replace(marker + 'R', r'\u005d')
            .replace(marker + 'T', r'\u0060'))


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def edge_assertion_fingerprint(edges: list[dict]) -> str:
    """Hash the multiset of typed edge assertions, retaining duplicate occurrences."""
    assertion_hashes = sorted(
        hashlib.sha256(canonical_json(edge).encode('utf-8')).digest() for edge in edges
    )
    digest = hashlib.sha256()
    for assertion_hash in assertion_hashes:
        digest.update(assertion_hash)
    return digest.hexdigest()


def grouped_edge_assertions(edges: list[dict]) -> dict[tuple[str, str, str], list[dict]]:
    """Group the graph's multiedges by EpsilonGraph's unique typed-link key.

    EpsilonGraph's SQLite edge table is keyed by source, bucket, and target.
    Preserve every NewEra edge assertion and citation in the relation gloss so
    repeated links cannot silently replace one another during indexing.
    """
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for edge in edges:
        predicate = edge.get('predicate')
        if predicate not in BUCKETS:
            raise ValueError(f'unrecognized governance predicate: {predicate!r}')
        key = (edge['subject'], BUCKETS[predicate][0], edge['object'])
        grouped[key].append(edge)
    return grouped


def build_rag7_training_lineage(graph: dict) -> dict:
    """Extract replayable source→read batch→committed update→checkpoint evidence paths."""
    node_map = {node['id']: node for node in graph['nodes']}
    events = {
        node['event_id']: node for node in graph['nodes']
        if node.get('type') == 'rag7_event' and isinstance(node.get('event_id'), str)
    }
    by_predicate: dict[str, list[dict]] = defaultdict(list)
    for edge in graph['edges']:
        by_predicate[edge['predicate']].append(edge)

    dataset_by_record: dict[str, list[dict]] = defaultdict(list)
    for edge in by_predicate['has_rag5_record']:
        # RAG5's projected source node and RAG7's runtime record ID have
        # different namespaces. The authoritative records.row_id citation is
        # the bridge between them; comparing edge.object to an event record ID
        # silently produces an empty lineage graph.
        row_id = edge.get('citation', {}).get('row_id')
        if not isinstance(row_id, str) or not row_id:
            row_id = edge['object']
        dataset_by_record[row_id].append(edge)
    batches_by_record: dict[str, list[dict]] = defaultdict(list)
    for edge in by_predicate['rag7_consumed_by']:
        event = events.get(edge.get('citation', {}).get('event_id'))
        if event and event.get('event_type') == 'batch_read':
            batches_by_record[edge['subject']].append(edge)
    updates_by_batch: dict[str, list[dict]] = defaultdict(list)
    for edge in by_predicate['rag7_feeds_optimizer_update']:
        event = events.get(edge.get('citation', {}).get('event_id'))
        if event and event.get('event_type') == 'optimizer_update_committed':
            updates_by_batch[edge['subject']].append(edge)
    checkpoints_by_update: dict[str, list[dict]] = defaultdict(list)
    for edge in by_predicate['rag7_committed_as_checkpoint']:
        event = events.get(edge.get('citation', {}).get('event_id'))
        if event and event.get('event_type') == 'checkpoint_saved':
            checkpoints_by_update[edge['subject']].append(edge)

    paths = []
    for record_id, dataset_edges in sorted(dataset_by_record.items()):
        for read_edge in sorted(batches_by_record.get(record_id, []), key=canonical_json):
            for update_edge in sorted(updates_by_batch.get(read_edge['object'], []), key=canonical_json):
                update_event = events[update_edge['citation']['event_id']]
                checkpoint_edges = checkpoints_by_update.get(update_edge['object'], [])
                # The receipt copy carries a monotone sequence; prefer it over
                # the object-saved mirror when both describe the same checkpoint.
                checkpoint_edges = sorted(
                    checkpoint_edges,
                    key=lambda edge: (
                        events.get(edge['citation'].get('event_id'), {}).get('receipt_sequence', -1),
                        edge['citation'].get('event_id', ''),
                    ),
                    reverse=True,
                )
                for dataset_edge in dataset_edges:
                    for checkpoint_edge in checkpoint_edges[:1]:
                        if record_id not in node_map:
                            raise ValueError(
                                f'RAG5 row_id does not resolve to a RAG7 source record node: {record_id}'
                            )
                        source_content_sha256 = node_map[record_id].get('content_sha256')
                        catalog_content_sha256 = dataset_edge.get('citation', {}).get('sha256')
                        if (not isinstance(source_content_sha256, str)
                                or source_content_sha256 != catalog_content_sha256):
                            raise ValueError(
                                f'RAG5 catalog content digest differs from RAG7 source record: {record_id}'
                            )
                        edges = [dataset_edge, read_edge, update_edge, checkpoint_edge]
                        nodes = [node_map[dataset_edge['subject']], node_map[record_id],
                                 node_map[read_edge['object']], node_map[update_edge['object']],
                                 node_map[checkpoint_edge['object']]]
                        citations = []
                        for edge in edges:
                            event_id = edge.get('citation', {}).get('event_id')
                            event = events.get(event_id)
                            citations.append({
                                'predicate': edge['predicate'],
                                'subject': edge['subject'], 'object': edge['object'],
                                'event_id': event_id,
                                'event_payload_sha256': event.get('payload_sha256') if event else None,
                                'evidence_sha256': edge.get('citation', {}).get('sha256'),
                                'receipt_sequence': event.get('receipt_sequence') if event else None,
                            })
                        identity = {'citations': citations, 'node_ids': [node['id'] for node in nodes]}
                        paths.append({
                            'path_id': 'urn:newera:rag7:lineage:' + hashlib.sha256(
                                canonical_json(identity).encode('utf-8')
                            ).hexdigest(),
                            'dataset_id': nodes[0].get('name'),
                            'source_record_id': record_id,
                            'rag5_source_record_node_id': dataset_edge['object'],
                            'record_identity_bridge': {
                                'catalog_row_id': dataset_edge.get('citation', {}).get('row_id'),
                                'basis': 'RAG5 records.row_id equals the RAG7 consumed source record ID',
                            },
                            'split': nodes[1].get('split'),
                            'source_content_sha256': source_content_sha256,
                            'node_ids': [node['id'] for node in nodes],
                            'citations': citations,
                            'actual_device': update_event.get('actual_device'),
                            'authorization': 'historical lineage only; current policy recheck required',
                        })
    paths.sort(key=lambda row: row['path_id'])
    return {
        'schema_version': 'newera-rag7-training-lineage-v1',
        'path_count': len(paths),
        'paths': paths,
        'source_text_included': False,
        'authority': 'RAG5/RAG7 SQLite ledgers are authoritative; graph path is evidence only',
    }


def edge_assertion_payload(subject: str, object_id: str, assertions: list[dict]) -> dict:
    metadata = [
        {k: v for k, v in assertion.items() if k not in {'subject', 'object'}}
        for assertion in assertions
    ]
    full_assertions = [
        {**item, 'subject': subject, 'object': object_id} for item in metadata
    ]
    return {
        'schema_version': 'newera-governance-edge-assertions-v1',
        'assertion_count': len(metadata),
        'assertion_sha256': edge_assertion_fingerprint(full_assertions),
        'assertions': metadata,
    }


def file_sha256(path: Path) -> str:
    """Hash large immutable index artifacts without loading them entirely into RAM."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tree_sha256(root: Path) -> str:
    """Fingerprint all relative vault paths and file bytes without loading them into memory."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'EpsilonGraph vault cannot contain symlinks: {path}')
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode('utf-8') + b'\0')
            digest.update(file_sha256(path).encode('ascii') + b'\0')
    return digest.hexdigest()


def checkout_fingerprint(kgraph: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((kgraph / 'epsilongraph').rglob('*.py')):
        digest.update(path.relative_to(kgraph).as_posix().encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def publish_current_pointer(output_root: Path, pointer: dict) -> Path:
    """Atomically switch readers to a complete, immutable graph generation."""
    output_root = output_root.resolve()
    pointer_path = output_root / "current.json"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output_root,
                                         prefix=".current-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(pointer, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, pointer_path)
        directory_fd = os.open(output_root, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return pointer_path
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_current_pointer(output_root: Path, *, expected_registry_sha256: str | None = None,
                         expected_store_generation: int | None = None,
                         expected_projection_revision: str | None = None,
                         expected_kgraph_sha256: str | None = None,
                         verify_payloads: bool = True) -> dict:
    """Resolve the committed graph generation before a reader opens it.

    ``verify_payloads=False`` is for latency-sensitive read-only queries that
    bracket retrieval with live authority checks. It still verifies pointer and
    manifest bindings, safe in-root paths, and optional live fingerprints, but
    leaves the full index/vault byte audit to the independent snapshot verifier.
    """
    output_root = output_root.resolve(strict=True)
    pointer_path = output_root / "current.json"
    if pointer_path.is_symlink() or not pointer_path.is_file():
        raise ValueError("graph generation pointer must be a regular file")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("schema_version") != "newera-epsilongraph-current-v1":
        raise ValueError("unsupported EpsilonGraph generation pointer")
    relative = Path(pointer.get("snapshot_path", ""))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("graph generation pointer escapes the output root")
    unresolved_snapshot_root = output_root / relative
    if unresolved_snapshot_root.is_symlink():
        raise ValueError("graph generation pointer cannot target a symbolic link")
    snapshot_root = unresolved_snapshot_root.resolve(strict=True)
    if not snapshot_root.is_relative_to(output_root):
        raise ValueError("graph generation path is not an immutable child snapshot")
    manifest_path = snapshot_root / "snapshot.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("graph generation manifest must be a regular file")
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != pointer.get("snapshot_manifest_sha256"):
        raise ValueError("graph generation manifest does not match its committed pointer")
    manifest = json.loads(manifest_bytes)
    if manifest.get("snapshot_id") != pointer.get("snapshot_id"):
        raise ValueError("graph generation ID does not match its committed pointer")
    for name, expected in manifest.get("artifacts", {}).items():
        unresolved_artifact_path = snapshot_root / name
        if unresolved_artifact_path.is_symlink():
            raise ValueError(f"graph generation artifact cannot be a symbolic link: {name}")
        artifact_path = unresolved_artifact_path.resolve(strict=True)
        if not artifact_path.is_relative_to(snapshot_root):
            raise ValueError(f"graph generation artifact is missing or changed: {name}")
        if verify_payloads and file_sha256(artifact_path) != expected:
            raise ValueError(f"graph generation artifact is missing or changed: {name}")
    legacy_vault_binding = 'vault_path' not in manifest
    vault_relative = Path(manifest.get('vault_path', 'vault'))
    if vault_relative.is_absolute() or '..' in vault_relative.parts:
        raise ValueError('graph generation vault escapes the output root')
    unresolved_vault = output_root / vault_relative
    if unresolved_vault.is_symlink():
        raise ValueError('graph generation vault cannot be a symbolic link')
    vault = unresolved_vault.resolve(strict=True)
    if not vault.is_relative_to(output_root) or not vault.is_dir():
        raise ValueError('graph generation vault is missing or outside the output root')
    if (verify_payloads and not legacy_vault_binding
            and tree_sha256(vault) != manifest.get('vault_tree_sha256')):
        raise ValueError('graph generation vault is missing or changed')
    if (expected_registry_sha256 is not None
            and manifest.get("registry_sha256") != expected_registry_sha256):
        raise PermissionError("graph generation is stale against the current registry")
    if (expected_store_generation is not None
            and manifest.get("store_generation") != expected_store_generation):
        raise PermissionError("graph generation is stale against the current governance store")
    if (expected_projection_revision is not None
            and manifest.get("graph_projection_revision") != expected_projection_revision):
        raise PermissionError("graph generation is stale against current lifecycle facts")
    if (expected_kgraph_sha256 is not None
            and manifest.get("epsilongraph_python_tree_sha256") != expected_kgraph_sha256):
        raise PermissionError("graph generation is stale against the current EpsilonGraph checkout")
    return {"pointer": pointer, "manifest": manifest, "snapshot_root": snapshot_root,
            "index_path": snapshot_root / "index.sqlite"}


def export(graph: dict, vault: Path) -> int:
    validate_bucket_mapping()
    vault.mkdir(parents=True, exist_ok=False)
    os.chmod(vault, 0o700)
    config = vault / '.epsilongraph'
    config.mkdir()
    os.chmod(config, 0o700)
    (config / 'schema.json').write_text(json.dumps({
        'version': 1, 'buckets': {name: role for name, role in BUCKETS.values()},
    }, indent=2) + '\n', encoding='utf-8')
    os.chmod(config / 'schema.json', 0o600)
    names = {node['id']: 'node_' + hashlib.sha256(node['id'].encode()).hexdigest()
             for node in graph['nodes']}
    grouped = grouped_edge_assertions(graph['edges'])
    outgoing: dict[str, list[tuple[str, str, list[dict]]]] = defaultdict(list)
    for (subject, bucket, object_id), assertions in grouped.items():
        if object_id not in names or subject not in names:
            raise ValueError('unrecognized or dangling graph edge')
        outgoing[subject].append((bucket, object_id, assertions))
    for node in graph['nodes']:
        node_id = node['id']
        lines = [f'# {safe_json(node_id)}', '',
                 f'> [!summary] Governance {node["type"]}: {safe_json(node_id)}', '',
                 'Registry SHA256: ' + graph['registry_sha256'], '',
                 'Metadata: ' + safe_json(node), '', '## Relations', '']
        for bucket, object_id, assertions in sorted(outgoing[node_id], key=lambda row: (row[0], row[1])):
            payload = edge_assertion_payload(node_id, object_id, assertions)
            lines.extend([f'**{bucket}:**',
                          f'- [[{names[object_id]}]] - {safe_json(payload)}', ''])
        note_path = vault / (names[node_id] + '.md')
        note_path.write_text('\n'.join(lines), encoding='utf-8')
        os.chmod(note_path, 0o600)
    return len(grouped)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kgraph', type=Path, default=Path('kgraph'))
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs/governance_epsilongraph')
    parser.add_argument('--query', default='tokenizer provenance causal pretraining')
    parser.add_argument('--budget', type=int, default=2048)
    args = parser.parse_args()
    kgraph = args.kgraph.resolve()
    if not (kgraph / 'epsilongraph' / '__main__.py').is_file():
        raise FileNotFoundError(f'EpsilonGraph checkout unavailable: {kgraph}')
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.staging-', dir=output_root)).resolve()
    vault = output_root / f'vault-{uuid.uuid4().hex}'
    try:
        index = staging / 'index.sqlite'
        initial_inventory = governance.catalog()
        graph = governance.make_graph(initial_inventory)
        graph['store_generation'] = initial_inventory.get('store_generation', 0)
        graph_errors = governance.validate_graph(graph)
        if graph_errors:
            raise RuntimeError(f'governance graph schema validation failed: {graph_errors[:12]}')
        initial_kgraph_sha256 = checkout_fingerprint(kgraph)
        sys.path.insert(0, str(kgraph))
        from epsilongraph import schema as eg_schema
        validate_bucket_mapping(schema_module=eg_schema)
        edge_group_count = export(graph, vault)
        vault_digest = tree_sha256(vault)
        from epsilongraph import index as eg_index
        from epsilongraph import retrieve as eg_retrieve
        from epsilongraph import tokens as eg_tokens
        from tokenizers import Tokenizer

        eg_index.build(str(vault), str(index))
        model_config = json.loads((ROOT / 'project/configs/data/governance_rag_models.json')
                                  .read_text(encoding='utf-8'))
        tokenizer_path = ROOT / model_config['generation']['local_path'] / 'tokenizer.json'
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        counter_name = 'qwen2.5-0.5b-instruct-' + model_config['generation']['revision']
        eg_tokens.register(counter_name, lambda text: len(tokenizer.encode(text).ids), exact=True)
        conn = eg_index.connect(str(index))
        try:
            path_record = eg_retrieve.path(
                conn, args.query, budget_tokens=args.budget, full_body=True,
                counter_name=counter_name, require_exact=True,
            )
        finally:
            conn.close()
        retrieval_path = staging / 'retrieval.json'
        retrieval_path.write_text(json.dumps(path_record, ensure_ascii=False, indent=2) + '\n',
                                  encoding='utf-8')
        os.chmod(retrieval_path, 0o600)
        lineage = build_rag7_training_lineage(graph)
        if lineage['path_count'] == 0:
            raise RuntimeError('RAG7 graph did not produce a source-to-checkpoint lineage path')
        lineage_path = staging / 'training_lineage.json'
        lineage_path.write_text(json.dumps(lineage, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
                                encoding='utf-8')
        os.chmod(lineage_path, 0o600)
        os.chmod(index, 0o600)
        with sqlite3.connect(index) as check:
            integrity = check.execute('PRAGMA integrity_check').fetchone()[0]
        if integrity != 'ok':
            raise RuntimeError(f'EpsilonGraph index integrity check failed: {integrity}')
        artifacts = {
            'index.sqlite': file_sha256(index),
            'retrieval.json': file_sha256(retrieval_path),
            'training_lineage.json': file_sha256(lineage_path),
        }
        core = {
            'registry_sha256': graph['registry_sha256'],
            'store_generation': graph['store_generation'],
            'graph_projection_revision': graph['graph_projection_revision'],
            'nodes': len(graph['nodes']), 'edges': len(graph['edges']),
            'edge_assertion_sha256': edge_assertion_fingerprint(graph['edges']),
            'epsilon_typed_edge_groups': edge_group_count,
            'edge_assertions_preserved_in_relation_glosses': True,
            'epsilongraph_checkout': str(kgraph),
            'epsilongraph_python_tree_sha256': initial_kgraph_sha256,
            'query': args.query, 'budget_tokens': args.budget,
            'token_counter': counter_name, 'exact_counter': True,
            'index_integrity_check': integrity, 'artifacts': artifacts,
            'rag7_lineage_path_count': lineage['path_count'],
            'rag7_lineage_sha256': artifacts['training_lineage.json'],
            'rag7_cuda0_lineage_path_count': sum(
                path['actual_device'] == 'cuda:0' for path in lineage['paths']),
            'vault_path': vault.relative_to(output_root).as_posix(),
            'vault_tree_sha256': vault_digest,
            'authority': 'catalog remains the sole route authority',
        }
        snapshot_id = hashlib.sha256(json.dumps(
            core, ensure_ascii=False, sort_keys=True, separators=(',', ':')
        ).encode('utf-8')).hexdigest()
        manifest = {'schema_version': 'newera-epsilongraph-snapshot-v1',
                    'snapshot_id': snapshot_id, 'created_at_utc': datetime.now(UTC).isoformat(),
                    **core}
        manifest_path = staging / 'snapshot.json'
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                 encoding='utf-8')
        os.chmod(manifest_path, 0o600)

        current_inventory = governance.catalog()
        current_kgraph_sha256 = checkout_fingerprint(kgraph)
        if (current_inventory['registry_sha256'] != graph['registry_sha256']
                or current_inventory.get('store_generation', 0) != graph['store_generation']
                or current_inventory.get('graph_projection_revision') != graph['graph_projection_revision']
                or current_kgraph_sha256 != initial_kgraph_sha256):
            raise PermissionError('governance registry/store or EpsilonGraph changed during snapshot build')
        if tree_sha256(vault) != vault_digest:
            raise PermissionError('EpsilonGraph vault changed during snapshot build')

        final_snapshot = output_root / f'snapshot-{snapshot_id}'
        if final_snapshot.exists():
            previous = json.loads((final_snapshot / 'snapshot.json').read_text(encoding='utf-8'))
            if previous.get('snapshot_id') != snapshot_id or previous.get('artifacts') != artifacts:
                raise FileExistsError('snapshot ID already exists with different contents')
            shutil.rmtree(staging)
        else:
            os.replace(staging, final_snapshot)
        pointer = {
            'schema_version': 'newera-epsilongraph-current-v1',
            'snapshot_id': snapshot_id,
            'snapshot_path': final_snapshot.name,
            'snapshot_manifest_sha256': hashlib.sha256(
                (final_snapshot / 'snapshot.json').read_bytes()
            ).hexdigest(),
            'registry_sha256': graph['registry_sha256'],
            'store_generation': graph['store_generation'],
            'graph_projection_revision': graph['graph_projection_revision'],
            'epsilongraph_python_tree_sha256': initial_kgraph_sha256,
            'published_at_utc': datetime.now(UTC).isoformat(timespec='seconds'),
        }
        pointer_path = publish_current_pointer(output_root, pointer)
        print(json.dumps({'status': 'published', 'snapshot_id': snapshot_id,
                          'snapshot': str(final_snapshot), 'nodes': len(graph['nodes']),
                          'edges': len(graph['edges']),
                          'retrieval': str(final_snapshot / 'retrieval.json'),
                          'training_lineage': str(final_snapshot / 'training_lineage.json'),
                          'vault': str(vault),
                          'rag7_lineage_path_count': lineage['path_count'],
                          'current_pointer': str(pointer_path)}, ensure_ascii=False, indent=2))
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if vault.exists():
            shutil.rmtree(vault, ignore_errors=True)
        raise


if __name__ == '__main__':
    main()
