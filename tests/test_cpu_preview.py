"""Read authorized corpus chunks using a model-free, isolated catalog."""
from datetime import UTC, datetime, timedelta
import hashlib
import json
from pathlib import Path
import shutil

import pytest
from starlette.testclient import TestClient

from newera.nlp_flow.components.research.training.data.governance.policy.contract import (
    Purpose, decide_access, local_reviewer_id,
)
from newera.nlp_flow.components.research.training.data.governance.product.graph import api
from newera.nlp_flow.components.research.training.data.governance.provenance.records import chunk_record
from newera.nlp_flow.components.research.training.data.governance.runtime.store import GovernanceStore


def populate(root, monkeypatch, *, code=False, samples=None):
    config = root / "project/configs/data"
    config.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "project/configs/data/governance_access_policy.json",
                    config / "governance_access_policy.json")
    data = root / "data"
    database = data / "training_data_catalog/governance.sqlite"
    database.parent.mkdir(parents=True)
    monkeypatch.setenv("NEWERA_RUNTIME_PROJECT_ROOT", str(root))
    monkeypatch.setenv("NEWERA_RUNTIME_RESOURCE_ROOT", str(root))
    monkeypatch.setenv("NEWERA_RUNTIME_DATA_ROOT", str(data))
    monkeypatch.setenv("NEWERA_RUNTIME_REGISTRY_PATH", str(config / "training_data_registry.json"))
    expiry = (datetime.now(UTC) + timedelta(days=1)).isoformat(timespec="seconds")
    datasets = [{"id": "local", "content_access": "local_review_only", "access_valid_until": expiry}]
    (config / "training_data_registry.json").write_text(json.dumps({"datasets": datasets, "routes": {}}))
    with GovernanceStore(database) as store:
        records = []
        if samples is None:
            samples = (("selected.py", "normalization 梯度裁剪用于稳定训练"), ("outside.py", "outside secret"))
        if code:
            samples = (("src/normalization.py", "def normalize_batch(values):\n    return values\n\n"
                       "# " + "implementation " * 14 + "\n"),
                       ("other.py", "def example():\n    return normalize_batch([1])\n"))
        for name, content in samples:
            record = {
                "dataset_id": "local", "record_id": name, "content": content,
                "source_url": "https://example.test/" + name, "upstream_revision": "v1",
                "license": "MIT", "license_url": "https://example.test/license", "split": "train",
                "domain": "code", "task": "test", "language": "python", "source_grant_evidence": "urn:test",
                "source_grant_sha256": "e" * 64, "allowed_uses": [Purpose.AUDIT_CONTENT_REVIEW.value],
                "access_valid_until": expiry,
            }
            chunks = chunk_record(record, kind="document", max_chars=128, overlap_chars=0)
            decision = decide_access({**record, "content_access": "local_review_only",
                                      "dataset_access_valid_until": expiry}, {}, Purpose.AUDIT_CONTENT_REVIEW,
                                     split="train", reviewer_id=local_reviewer_id())
            store.ingest_record(record, decision, chunks)
            records.append(record["id"])
    return database, records


def test_cpu_preview_requires_current_record_authorization(tmp_path, monkeypatch):
    database, records = populate(tmp_path, monkeypatch)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(mode=0o700)
    token = "a" * 64
    headers = {"Authorization": f"Bearer {token}"}
    app = api.create_app(artifact_dir=artifacts, snapshot_path=None, token=token, expected_gpu_name="",
                         catalog_database=database)
    with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 1234)) as client:
        payload = {"dataset_id": "local", "record_ids": [records[0]], "query": "normalization"}
        assert client.post("/v1/query/preview", json=payload).status_code == 403
        result = client.post("/v1/query/preview", headers=headers, json=payload).json()
        hit, = result["hits"]
        assert hit["citation"]["chunk_sha256"] == hashlib.sha256(hit["content"].encode()).hexdigest()
        assert hit["record_stable_id"] == records[0] and hit["branch_ranks"] == {"sqlite_fts": 1}
        assert client.post("/v1/query/preview", headers=headers,
                           json={**payload, "query": "outside"}).json()["hits"] == []
        missing_snapshot = client.post("/v1/query", headers=headers, json={})
        assert missing_snapshot.status_code == 422
        assert missing_snapshot.json()["error"] == "hybrid_snapshot_not_configured"
        with GovernanceStore(database) as store:
            store.revoke(records[0], "test", "preview-revoke", datetime.now(UTC).isoformat())
        denied = client.post("/v1/query/preview", headers=headers, json=payload)
        assert denied.status_code == 403 and "hits" not in denied.json()


def test_optional_tantivy_brings_chinese_partial_words_into_cpu_results(tmp_path, monkeypatch):
    pytest.importorskip("tantivy")
    from newera.nlp_flow.components.research.training.data.governance.product.search.preview import search

    database, records = populate(tmp_path, monkeypatch)
    query = {"dataset_id": "local", "record_ids": [records[0]], "query": "梯度裁剪"}
    assert search(tmp_path, database, query)["hits"] == []
    result = search(tmp_path, database, {**query, "tantivy_recall": True})
    assert result["hits"][0]["branch_ranks"] == {"tantivy_sparse": 1}
    assert result["supplemental_retrieval"]["indexed_chunks"] == 1


def test_name_lookup_preserves_ranked_provenance_and_adjacent_context(tmp_path, monkeypatch):
    from newera.nlp_flow.components.research.training.data.governance.product.search.preview import search

    database, records = populate(tmp_path, monkeypatch, code=True)
    scope = {"dataset_id": "local", "record_ids": records, "limit": 5}
    path = search(tmp_path, database, {**scope, "lookup_mode": "path", "query": "normalization"})
    assert len(path["hits"]) == 1 and path["hits"][0]["lookup"]["kind"] == "path_exact"
    result = search(tmp_path, database, {**scope, "lookup_mode": "symbol", "query": "normalize_batch",
                                         "include_context": True})
    first, second = result["hits"][:2]
    assert first["lookup"]["kind"] == "definition" and second["lookup"]["kind"] == "mention"
    assert first["context"] and all(part["record_stable_id"] == records[0] for part in first["context"])
    assert first["citation"]["chunk_sha256"] == hashlib.sha256(first["content"].encode()).hexdigest()


def test_fuzzy_path_and_symbol_recall_returns_authorized_source_names(tmp_path, monkeypatch):
    pytest.importorskip("rapidfuzz")
    from newera.nlp_flow.components.research.training.data.governance.product.search.preview import search

    database, records = populate(tmp_path, monkeypatch, code=True)
    scope = {"dataset_id": "local", "record_ids": records[:1], "fuzzy_lookup": True}
    files = search(tmp_path, database, {**scope, "lookup_mode": "path", "query": "normalizaton.py"})
    assert files["hits"][0]["lookup"]["kind"] == "path_similar"
    symbols = search(tmp_path, database, {**scope, "lookup_mode": "symbol", "query": "normalze_batch"})
    assert symbols["hits"][0]["lookup"]["name"] == "normalize_batch"
    assert all(hit["record_stable_id"] == records[0] for hit in symbols["hits"])


def test_context_and_aliases_add_recall_without_changing_the_quoted_excerpt(tmp_path, monkeypatch):
    from newera.nlp_flow.components.research.training.data.governance.product.search.preview import search

    database, records = populate(tmp_path, monkeypatch, code=True)
    request = {"dataset_id": "local", "record_ids": records[:1], "query": "normalization"}
    baseline = search(tmp_path, database, request)
    assert baseline["hits"] == []
    contextual = search(tmp_path, database, {**request, "contextual_index": True})
    assert contextual["hits"] and "normalization" not in contextual["hits"][0]["content"]
    alias = search(tmp_path, database, {**request, "query_aliases": ["normalize_batch", "normalize_batch"]})
    assert alias["hits"][0]["branch_ranks"] == {"sqlite_alias_1": 1}
    assert alias["retrieval_receipt"]["query_count"] == 2
    assert alias["retrieval_receipt"]["scope_sha256"] == contextual["retrieval_receipt"]["scope_sha256"]
    assert alias["retrieval_receipt"]["query_sha256"] != baseline["retrieval_receipt"]["query_sha256"]
    assert alias["retrieval_receipt"]["elapsed_ms"] >= 0


def test_cpu_postprocessing_replenishes_top_k_after_overlap_or_record_caps():
    from newera.nlp_flow.components.research.training.data.governance.product.search.preview_ranking import select

    chunks = {"a": {"record_stable_id": "first", "start_char": 0, "end_char": 100},
              "b": {"record_stable_id": "first", "start_char": 10, "end_char": 110},
              "c": {"record_stable_id": "first", "start_char": 200, "end_char": 300},
              "d": {"record_stable_id": "second", "start_char": 0, "end_char": 100}}
    assert select(list(chunks), chunks, 2, per_record=None, suppress_overlap=True) == (["a", "c"], {"overlap": 1})
    assert select(list(chunks), chunks, 2, per_record=1, suppress_overlap=False) == (["a", "d"], {"per_record": 2})
