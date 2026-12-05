"""Research on real ingested chunks and freshly rechecked authorization."""
import copy
from datetime import UTC, datetime
import json

import pytest
from starlette.testclient import TestClient

from test_cpu_preview import populate
from newera.nlp_flow.components.research.training.data.governance.product.graph import api
from newera.nlp_flow.components.research.training.data.governance.product.search.research import _diversified
from newera.nlp_flow.components.research.training.data.governance.runtime.store import GovernanceStore

SAMPLES = (("finding.py", "normalization requires an optimizer review before rollout."),
           ("recovery.py", "The checkpoint stores optimizer state for recovery."),
           ("decoy.py", "The checkpoint is unrelated to account recovery."))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    database, records = populate(tmp_path, monkeypatch, samples=SAMPLES)
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir(mode=0o700)
    token = "e" * 64
    app = api.create_app(artifact_dir=artifact_dir, snapshot_path=None, token=token, expected_gpu_name="",
                         catalog_database=database)
    with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 1234),
                    headers={"Authorization": f"Bearer {token}"}) as client:
        yield client, database, records


def test_research_routes_dependencies_and_returns_only_grounded_followup(workspace):
    client, _, ids = workspace
    request = {"dataset_id": "local", "record_ids": ids, "steps": [
        {"id": "followup", "query": "checkpoint", "depends_on": ["root"], "bridge_term": "optimizer",
         "record_ids": [ids[1], ids[2]]},
        {"id": "missing", "query": "checkpoint", "depends_on": ["root"], "bridge_term": "fictional"},
        {"id": "blocked", "query": "checkpoint", "depends_on": ["missing"]},
        {"id": "root", "query": "normalization", "record_ids": [ids[0]]},
        {"id": "partial", "query": "normalization", "min_sources": 2},
        {"id": "none", "query": "unicorn"},
    ]}
    response = client.post("/v1/query/research", json=request)
    assert response.status_code == 200, response.text
    report = response.json()["report"]
    rows = {row["id"]: row for row in report["steps"]}
    order = list(rows)
    assert order.index("root") < order.index("followup") < order.index("blocked")
    assert rows["missing"]["status"] == "bridge_not_found"
    assert rows["blocked"]["status"] == "blocked_dependency"
    assert rows["partial"]["status"] == "partial"
    assert rows["none"]["status"] == "no_hits"
    assert report["covered_steps"] == 2
    bridge, = rows["followup"]["bridge_evidence"]
    assert bridge["step_id"] == "root" and bridge["record_stable_id"] == ids[0]
    assert bridge["excerpt"] == "optimizer" and bridge["end_char"] - bridge["start_char"] == 9
    anchor, = rows["followup"]["evidence"]["spans"]
    assert anchor["record_stable_id"] == ids[1] and "checkpoint" in anchor["excerpt"]
    assert "unrelated" not in response.text
    unrestricted = client.post("/v1/query/research", json={
        "dataset_id": "local", "record_ids": ids,
        "steps": [{"id": "flat", "query": "checkpoint"}],
    }).json()["report"]["steps"][0]
    assert unrestricted["source_count"] == 2
    assert rows["followup"]["source_count"] == 1

    assert client.post("/v1/query/research", json={**request, "record_ids": ids[:1]}).status_code == 403
    request["steps"][3]["depends_on"] = ["followup"]
    assert client.post("/v1/query/research", json=request).status_code == 400


def test_export_replay_rechecks_scope_and_detects_tampering(workspace, tmp_path):
    client, database, ids = workspace
    request = {"dataset_id": "local", "record_ids": ids, "steps": [{"id": "a", "query": "checkpoint"}]}
    saved = client.post("/v1/query/research", json=request).json()
    assert client.post("/v1/query/research/replay", json=saved).json()["status"] == "verified"
    tampered = copy.deepcopy(saved)
    tampered["report"]["steps"][0]["source_count"] = 99
    assert client.post("/v1/query/research/replay", json=tampered).status_code == 400
    registry = tmp_path / "project/configs/data/training_data_registry.json"
    value = json.loads(registry.read_text())
    value["datasets"][0]["routes"] = {"training": {"status": "not_evaluated"}}
    registry.write_text(json.dumps(value))
    changed = client.post("/v1/query/research/replay", json=saved)
    assert changed.status_code == 200 and changed.json()["status"] == "scope_changed"
    assert changed.json()["changed_steps"] == ["a"]
    with GovernanceStore(database) as store:
        store.revoke(ids[0], "test", "research-revoke", datetime.now(UTC).isoformat())
    assert client.post("/v1/query/research/replay", json=saved).status_code == 403


def test_hybrid_ranking_and_mmr_remain_scoped(workspace):
    pytest.importorskip("bm25s")
    pytest.importorskip("pyversity")
    client, _, ids = workspace
    request = {"dataset_id": "local", "record_ids": ids, "engine": "hybrid", "diversity": 0.8,
               "steps": [{"id": "a", "query": "checkpoint", "record_ids": ids[1:], "limit": 2}]}
    response = client.post("/v1/query/research", json=request)
    assert response.status_code == 200, response.text
    report = response.json()["report"]
    assert report["engines"]["bm25s_version"] and report["engines"]["pyversity_version"]
    assert report["steps"][0]["branch_counts"] == {"sqlite_fts": 2, "bm25s": 2}
    rows = {"a": {"content": "optimizer optimizer latency"}, "b": {"content": "optimizer optimizer latency"},
            "c": {"content": "measure wall clock runtime"}}
    assert _diversified(list(rows), rows, 2, 0) == ["a", "b"]
    assert _diversified(list(rows), rows, 2, 0.8) == ["a", "c"]
