"""Measure paired rankings and bound benchmark inputs at the API."""
import json

import pytest
from starlette.testclient import TestClient

from newera.nlp_flow.components.research.training.data.governance.product.graph import api


def publication(query, order, snapshot="snapshot"):
    return {"snapshot_id": snapshot, "query_sha256": query,
            "hits": [{"id": key, "record_stable_id": key, "citation": {"record_id": f"{key}.py"},
                      "content": "private evidence"} for key in order]}


def test_paired_benchmark_gates_coverage_preserves_slices_and_exports_trec(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    root.mkdir(mode=0o700)
    request = {"cutoff": 1, "min_delta": 0.1, "min_coverage": 1, "cases": []}
    results = {}
    for index, tags in enumerate(("code", "中文")):
        query, positive, negative = f"query-{index}", f"relevant-{index}", f"irrelevant-{index}"
        left, right = f"{2 * index + 1:032x}", f"{2 * index + 2:032x}"
        results[left] = publication(query, [negative, positive])
        results[right] = publication(query, [positive, negative])
        request["cases"].append({"baseline": {"request_id": left, "publication_id": left},
                                 "candidate": {"request_id": right, "publication_id": right},
                                 "grades": {positive: 2, negative: 0}, "tag": tags})

    def read(publication_id, **_):
        if publication_id not in results:
            raise PermissionError("revoked")
        return json.dumps(results[publication_id]).encode()

    monkeypatch.setattr(api.service, "read_scoped_query_by_publication", read)
    token = "a" * 64
    headers = {"Authorization": f"Bearer {token}"}
    app = api.create_app(artifact_dir=root, snapshot_path=None, token=token, expected_gpu_name="",
                         catalog_database=tmp_path / "catalog.sqlite")
    with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 1234)) as client:
        def post(request):
            return client.post("/v1/query/benchmark", json=request, headers=headers)

        response = post(request)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["case_count"] == 2 and report["gate"]["verdict"] == "pass"
        assert report["aggregate"]["ndcg_at_k"]["paired_ci95"] == [1, 1]
        assert report["slices"]["中文"]["ndcg_at_k"]["cases"] == 1
        assert report["slices"]["code"]["ndcg_at_k"]["paired_ci95"] is None
        assert {line.split()[0] for line in report["trec"]["qrels"].splitlines()} == {"review-1", "review-2"}
        assert "private evidence" not in response.text
        assert post({**request, "cases": [request["cases"][0]] * 2}).status_code == 400
        assert post({**request, "cases": request["cases"][:1]}).json()["gate"]["verdict"] == "insufficient_evidence"
        reversed_cases = [{**case, "baseline": case["candidate"], "candidate": case["baseline"]}
                          for case in request["cases"]]
        assert post({**request, "cases": reversed_cases}).json()["gate"]["verdict"] == "regression"

        try:
            import ir_measures  # noqa: F401
        except ImportError:
            assert post({**request, "external_check": True}).status_code == 422
        else:
            checked = post({**request, "external_check": True})
            assert checked.status_code == 200, checked.text
            assert checked.json()["external_check"]["agrees"] is True

        request["cases"][0]["grades"].pop("relevant-0")
        assert post(request).json()["gate"]["verdict"] == "insufficient_evidence"
        del results[f"{3:032x}"]
        assert post(request).status_code == 403
