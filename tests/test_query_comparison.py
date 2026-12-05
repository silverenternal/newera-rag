"""Comparisons only use data from two freshly authorized publications."""
import json
import math

from starlette.testclient import TestClient

from newera.nlp_flow.components.research.training.data.governance.product.graph import api


def test_compare_published_queries_rechecks_access_and_exports_only_metadata(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(mode=0o700)
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text("{}")
    token = "a" * 64
    baseline_id, candidate_id = "b" * 32, "c" * 32

    def hit(chunk, branch):
        return {"id": chunk, "record_stable_id": "record-" + chunk, "content": "private excerpt",
                "branch_ranks": {branch: 1}, "citation": {"record_id": chunk + ".py"}}

    initial = {"snapshot_id": "snapshot", "query_sha256": "query",
               "hits": [hit("a", "dense_global"), hit("b", "dense_global")]}
    revised = {**initial, "hits": [hit("b", "dense_global"), hit("c", "tantivy_sparse")],
               "effective_config": {"supplemental_retrieval": {"engine": "tantivy"}}}
    results = {baseline_id: initial, candidate_id: revised}
    reads = []

    def read(publication_id, *, artifact_root):
        assert artifact_root == artifacts
        reads.append(publication_id)
        if publication_id not in results:
            raise PermissionError("revoked")
        return json.dumps(results[publication_id]).encode()

    monkeypatch.setattr(api.service, "read_scoped_query_by_publication", read)
    app = api.create_app(artifact_dir=artifacts, snapshot_path=snapshot, token=token,
                         expected_gpu_name="fixture", catalog_database=tmp_path / "catalog.sqlite")
    request = {"baseline": {"request_id": "d" * 32, "publication_id": baseline_id},
               "candidate": {"request_id": "e" * 32, "publication_id": candidate_id}}
    authorized = {"Authorization": f"Bearer {token}"}
    with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 1234)) as client:
        assert client.post("/v1/query/compare", json=request).status_code == 403
        assert not reads
        response = client.post("/v1/query/compare", json=request, headers=authorized)
        assert response.status_code == 200
        assert reads == [baseline_id, candidate_id]
        assert "private excerpt" not in response.text
        report = response.json()
        assert report["same_query"] and report["jaccard"] == 1 / 3
        assert report["changed_settings"] == ["supplemental_retrieval"]
        rows = {row["chunk_id"]: row for row in report["changes"]}
        assert rows["b"]["baseline"]["rank"] == 2 and rows["b"]["candidate"]["rank"] == 1
        assert rows["a"]["candidate"] is None and rows["c"]["baseline"] is None
        review = client.post("/v1/query/review", json=request, headers=authorized)
        assert review.status_code == 200
        pool = review.json()["pool"]
        assert len(pool) == 3
        assert all(set(item) == {"chunk_id", "source", "excerpt", "excerpt_truncated"} for item in pool)
        partial = client.post("/v1/query/review", headers=authorized,
                              json={**request, "grades": {"c": 2}, "cutoff": 2}).json()
        assert partial["labeled"] == 1 and not partial["complete_pool"]
        assert partial["baseline"]["judged_at_k"] == 0
        assert partial["candidate"]["judged_at_k"] == 0.5
        assert partial["candidate"]["precision_at_k"] == 0.5
        assert partial["candidate"]["reciprocal_rank_at_k"] == 0.5
        assert partial["candidate"]["pooled_recall_at_k"] == 1
        assert math.isclose(partial["candidate"]["ndcg_at_k"], 1 / math.log2(3))
        assert partial["trec"]["qrels"] == "review 0 c 2\n"
        assert client.post("/v1/query/review", headers=authorized,
                           json={**request, "grades": {"other": 2}}).status_code == 400
        revised["query_sha256"] = "different"
        assert client.post("/v1/query/review", headers=authorized, json=request).status_code == 400
        revised["query_sha256"] = "query"
        revised["snapshot_id"] = "different"
        response = client.post("/v1/query/compare", json=request, headers=authorized)
        assert response.status_code == 403 and "changes" not in response.json()
        del results[candidate_id]
        response = client.post("/v1/query/compare", json=request, headers=authorized)
        assert response.status_code == 403 and "changes" not in response.json()
        assert client.post("/v1/query/review", headers=authorized, json=request).status_code == 403
