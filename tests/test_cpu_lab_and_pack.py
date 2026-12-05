"""Compare sparse engines and recheck evidence on a real local audit catalog."""
import copy
from datetime import UTC, datetime
import hashlib

import pytest
from starlette.testclient import TestClient

from test_cpu_preview import populate
from newera.nlp_flow.components.research.training.data.governance.product.graph import api
from newera.nlp_flow.components.research.training.data.governance.product.search.evidence_pack import build
from newera.nlp_flow.components.research.training.data.governance.runtime.store import GovernanceStore


@pytest.fixture
def catalog_client(tmp_path, monkeypatch):
    database, ids = populate(tmp_path, monkeypatch)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(mode=0o700)
    token = "a" * 64
    app = api.create_app(artifact_dir=artifacts, snapshot_path=None, token=token, expected_gpu_name="",
                         catalog_database=database)
    with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 1234),
                    headers={"Authorization": f"Bearer {token}"}) as client:
        yield client, database, ids


def test_bm25s_joins_native_rank_fusion_and_reuses_index_for_aliases(catalog_client):
    pytest.importorskip("bm25s")
    client, _, ids = catalog_client
    payload = {"dataset_id": "local", "record_ids": ids[:1], "query": "梯度裁剪", "query_aliases": ["normalization"]}
    report = client.post("/v1/query/preview", json={**payload, "bm25s_recall": True})
    assert report.status_code == 200, report.text
    hit, = report.json()["hits"]
    assert {"bm25s", "bm25s_alias_1", "sqlite_alias_1"} <= hit["branch_ranks"].keys()
    assert hit["record_stable_id"] == ids[0]
    assert report.json()["engine_receipts"][0]["query_count"] == 2
    absent = client.post("/v1/query/preview", json={**payload, "query": "unknownword", "query_aliases": [],
                                                   "bm25s_recall": True}).json()
    assert absent["hits"] == []


def test_cpu_lab_compares_three_engines_on_one_scope_and_scores_explicit_labels(catalog_client):
    pytest.importorskip("bm25s")
    pytest.importorskip("tantivy")
    client, _, ids = catalog_client
    payload = {"dataset_id": "local", "record_ids": ids, "cutoff": 1, "engines": ["sqlite", "tantivy", "bm25s"],
               "cases": [{"query": "梯度裁剪", "grades": {ids[0]: 2}},
                         {"query": "outside", "grades": {ids[1]: 1}}]}
    response = client.post("/v1/query/cpu-lab", json=payload)
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["searched_chunks"] == 2 and report["judged_questions"] == 2
    assert report["cases"][0]["results"]["sqlite"]["record_ids"] == []
    assert report["cases"][0]["results"]["bm25s"]["record_ids"] == [ids[0]]
    assert report["aggregate"]["sqlite"]["ndcg_at_k"] == 0.5
    assert report["aggregate"]["tantivy"]["ndcg_at_k"] == report["aggregate"]["bm25s"]["ndcg_at_k"] == 1
    assert report["engines"]["bm25s"]["builds"] == 1 and report["engines"]["tantivy"]["builds"] == 2
    assert "outside secret" not in response.text
    assert client.post("/v1/query/cpu-lab", json={**payload, "record_ids": ids[1:]}).status_code == 400
    no_grades = client.post("/v1/query/cpu-lab", json={**payload, "cases": [{"query": "梯度裁剪"}]}).json()
    assert no_grades["judged_questions"] == 0 and no_grades["aggregate"]["bm25s"]["ndcg_at_k"] is None


def test_pack_rechecks_excerpts_and_revocation_through_public_api(catalog_client):
    client, database, ids = catalog_client
    scope = {"dataset_id": "local", "record_ids": ids}
    response = client.post("/v1/query/preview", json={**scope, "query": "normalization",
                                                    "query_aliases": ["outside"], "evidence_budget": 256})
    assert response.status_code == 200, response.text
    pack = response.json()["evidence_pack"]
    assert pack["excerpt_bytes"] <= 256 and len(pack["source_groups"]) == 2
    checked = client.post("/v1/query/verify-evidence-pack", json={**scope, "pack": pack})
    assert checked.json()["verified_spans"] == 2
    mutated = copy.deepcopy(pack)
    mutated["spans"][0]["start_char"] += 1
    assert client.post("/v1/query/verify-evidence-pack", json={**scope, "pack": mutated}).status_code == 403
    with GovernanceStore(database) as store:
        store.revoke(ids[0], "test", "pack-test-revoke", datetime.now(UTC).isoformat())
    assert client.post("/v1/query/verify-evidence-pack", json={**scope, "pack": pack}).status_code == 403


def test_pack_budget_keeps_late_matches_and_exact_unicode_offsets():
    def row(key: str, record: str):
        text = "前文" * 250 + "优化器状态" + "后文" * 200
        return {"id": key, "record_stable_id": record, "content": text, "start_char": 17,
                "content_sha256": hashlib.sha256(text.encode()).hexdigest(), "citation": {"record_id": record}}

    rows = [row("a", "first"), row("b", "first"), row("c", "second")]
    pack = build(rows, ["优化器状态"], "scope", 256)
    assert [item["chunk_id"] for item in pack["spans"][:2]] == ["a", "c"]
    assert pack["excerpt_bytes"] <= 256
    for span in pack["spans"]:
        source = next(item for item in rows if item["id"] == span["chunk_id"])
        assert "优化器状态" in span["excerpt"]
        assert span["excerpt"] == source["content"][span["start_char"] - 17:span["end_char"] - 17]
