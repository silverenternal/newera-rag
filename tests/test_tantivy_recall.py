"""Supplemental recall with real scoped indexes and a synthetic dense encoder."""
from datetime import UTC, datetime, timedelta
import hashlib

import numpy as np
import pytest
import torch

from newera.nlp_flow.components.research.training.data.governance.policy.contract import Purpose, decide_access, local_reviewer_id
from newera.nlp_flow.components.research.training.data.governance.product.index import dense_check
from newera.nlp_flow.components.research.training.data.governance.product.index.dense_check import (
    activate_hybrid_generation, search_scoped_hybrid_generations, verify_dense_generation,
)
from newera.nlp_flow.components.research.training.data.governance.product.index.fts import (
    _ids_digest, stage_code_generation, verify_code_generation,
)
from newera.nlp_flow.components.research.training.data.governance.product.index.tantivy_recall import search
from newera.nlp_flow.components.research.training.data.governance.provenance.identity import stable_id
from newera.nlp_flow.components.research.training.data.governance.provenance.records import chunk_record
from newera.nlp_flow.components.research.training.data.governance.runtime.store import GovernanceStore


@pytest.mark.parametrize("query", ["normalizaton", "梯度裁剪"])
def test_tantivy_adds_cited_results_and_respects_scope(tmp_path, monkeypatch, query):
    pytest.importorskip("tantivy")
    expiry = (datetime.now(UTC) + timedelta(days=1)).isoformat(timespec="seconds")
    template = {"dataset_id": "d", "source_url": "https://example.test/source.py", "upstream_revision": "r",
                "license": "MIT", "license_url": "https://example.test/license", "split": "train",
                "domain": "code", "task": "test", "language": "python", "source_grant_evidence": "urn:test",
                "source_grant_sha256": "e" * 64, "allowed_uses": [Purpose.AUDIT_CONTENT_REVIEW.value],
                "access_valid_until": expiry}
    with GovernanceStore(tmp_path / "ranking.sqlite") as store:
        records, decisions = [], []
        for filename, symbol in (("target.py", "target_one"), ("other.py", "other_one")):
            body = "0" if filename == "other.py" else "1"
            family = "repo/target" if filename == "target.py" else "repo/other"
            record = {**template, "source_family": family, "record_id": filename,
                      "source_id": filename.replace(".py", ""),
                      "content": f"def {symbol}():\n    return {body}  # {('learning schedule' if filename == 'other.py' else 'normalization 梯度裁剪用于稳定训练')}\n"}
            chunks = chunk_record(record, kind="python", max_chars=128, overlap_chars=0)
            decision = decide_access({**record, "content_access": "local_review_only",
                                      "dataset_access_valid_until": expiry}, {}, Purpose.AUDIT_CONTENT_REVIEW,
                                     split="train", reviewer_id=local_reviewer_id())
            store.ingest_record(record, decision, chunks)
            records.append(record)
            decisions.append(decision)
        pairs = []
        for index, (record, decision) in enumerate(zip(records, decisions, strict=True)):
            lexical = stage_code_generation(store, record_id=record["id"], dataset_id="d", decisions=[decision],
                                            language="python", count_tokens=len, tokenizer_fingerprint="fixture")
            verify_code_generation(store, lexical, decisions=[decision])
            eligible = [row["id"] for row in store.connection.execute(
                "SELECT id,content FROM product_lexical_chunks WHERE generation_id=? ORDER BY ordinal", (lexical,)
            ) if row["content"].strip()]
            vector = np.zeros(384, dtype="<f4")
            vector[1 - index] = 1
            raw = vector.tobytes()
            dense = f"dense-{index}"
            store.connection.execute("INSERT INTO product_dense_generations VALUES(?,?,?,?,?,?,?)", (
                dense, lexical, "fixture-model", 384, _ids_digest(eligible), len(eligible), "building"))
            store.connection.executemany("INSERT INTO product_dense_vectors VALUES(?,?,?,?)", [
                (dense, item, raw, hashlib.sha256(raw).hexdigest()) for item in eligible
            ])
            store.connection.commit()
            verify_dense_generation(store, dense, decisions=[decision])
            activate_hybrid_generation(store, dense, decisions=[decision])
            pairs.append((record["id"], lexical, dense))
        pairs.sort()
        core = {"schema": "newera-scoped-audit-snapshot-v1", "scope": {"purpose": "audit_content_review",
            "split": "train", "dataset_ids": ["d"], "record_ids": [a for a, _, _ in pairs]},
            "governance_database": {"generation": store.generation()},
            "lexical_generations": [{"record_id": a, "generation_id": b} for a, b, _ in pairs],
            "dense_generations": [{"record_id": a, "generation_id": c} for a, _, c in pairs]}
        snapshot = {**core, "snapshot_id": stable_id("snapshot", core)}
        class FakeEncoder:
            device = "cpu"
            model_revision = "fixture-model"
            _model = object()
            _tokenizer = staticmethod(lambda text, **kwargs: {"input_ids": list(text)})
            def encode_queries_device(self, texts):
                vector = torch.zeros((len(texts), 384))
                vector[0, 0] = 1
                if len(texts) > 1:
                    vector[1:, 1] = 1
                return vector
        monkeypatch.setattr(dense_check, "LocalE5Embedder", FakeEncoder)
        monkeypatch.setattr(dense_check, "require_model_on_rocm_cuda0", lambda *args, **kwargs: torch.device("cpu"))
        encoder = FakeEncoder()
        options = {"decisions": decisions, "embedder": encoder, "dense_candidates": 1, "limit": 2}
        baseline = search_scoped_hybrid_generations(store, snapshot, query, **options)
        assert [hit["record_stable_id"] for hit in baseline] == [records[1]["id"]]
        receipt = {}
        fused = search_scoped_hybrid_generations(
            store, snapshot, query, **options, tantivy_recall=True, _tantivy_receipt=receipt,
        )
        hit = next(hit for hit in fused if hit["record_stable_id"] == records[0]["id"])
        assert hit["branch_ranks"]["tantivy_sparse"] == 1
        assert hit["citation"]["chunk_sha256"] == hashlib.sha256(hit["content"].encode()).hexdigest()
        assert receipt["indexed_chunks"] == 2
        restricted_receipt = {}
        restricted = search_scoped_hybrid_generations(
            store, snapshot, query, **options, tantivy_recall=True, _tantivy_receipt=restricted_receipt,
            source_family="repo/other",
        )
        assert all(hit["record_stable_id"] == records[1]["id"] for hit in restricted)
        assert restricted_receipt["indexed_chunks"] == 1
        assert restricted_receipt["returned_candidates"] == 0


def test_tantivy_ties_are_stable_and_query_is_literal():
    pytest.importorskip("tantivy")
    chunks = [("z", "optimizer"), ("a", "optimizer"), ("b", "learning")]
    assert search("optimizer", chunks, limit=1)[0] == ["a"]
    assert search("AND *", chunks, limit=3)[0] == []


def test_http_validates_optional_engine_before_starting_job(tmp_path, monkeypatch):
    from starlette.testclient import TestClient
    from newera.nlp_flow.components.research.training.data.governance.product.graph import api

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(mode=0o700)
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text("{}")
    token = "a" * 64
    app = api.create_app(artifact_dir=artifacts, snapshot_path=snapshot, token=token,
                         expected_gpu_name="fixture", catalog_database=tmp_path / "catalog.sqlite")
    request_id = "b" * 32
    headers = {"Authorization": f"Bearer {token}"}
    body = {"request_id": request_id, "request": {"query": "normalizaton", "tantivy_recall": "yes"}}
    with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 1234)) as client:
        assert client.post("/v1/query", headers=headers, json=body).status_code == 400
        body["request"]["tantivy_recall"] = True
        monkeypatch.setattr(api, "find_spec", lambda _: None)
        response = client.post("/v1/query", headers=headers, json=body)
        assert response.status_code == 422
        assert response.json() == {"error": "tantivy_not_installed"}
        assert not (artifacts / f"{request_id}.request.json").exists()

        def submit(**kwargs):
            import json

            assert json.loads(kwargs["request_path"].read_text()) == body["request"]
            return {"state": "succeeded", "publication_state": "published", "publication_id": "c" * 32}

        monkeypatch.setattr(api, "find_spec", lambda _: object())
        monkeypatch.setattr(api.service, "submit_scoped_query", submit)
        assert client.post("/v1/query", headers=headers, json=body).json()["publication_state"] == "published"
