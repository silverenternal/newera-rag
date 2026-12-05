"""Exercise the local-document lifecycle through the HTTP interface."""
import base64
from io import BytesIO
import json
from pathlib import Path
import shutil

import pytest
from starlette.testclient import TestClient

from newera.nlp_flow.components.research.training.data.governance.product.catalog import local_upload
from newera.nlp_flow.components.research.training.data.governance.product.graph.api import create_app
from newera.nlp_flow.components.research.training.data.governance.runtime.store import GovernanceStore


def local_workspace(root, setenv):
    config = root / "project/configs/data"
    config.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "project/configs/data/governance_access_policy.json",
                    config / "governance_access_policy.json")
    registry = config / "training_data_registry.json"
    registry.write_text('{"datasets": [], "routes": {}}')
    data = root / "data"
    data.mkdir(mode=0o700)
    artifacts = root / "artifacts"
    artifacts.mkdir(mode=0o700)
    for name, value in (("PROJECT_ROOT", root), ("RESOURCE_ROOT", root),
                        ("DATA_ROOT", data), ("REGISTRY_PATH", registry)):
        setenv(f"NEWERA_RUNTIME_{name}", str(value))
    local_upload.register("lab", 30)
    return artifacts, data / "training_data_catalog/governance.sqlite"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    artifacts, database = local_workspace(tmp_path, monkeypatch.setenv)
    token = "c" * 64
    app = create_app(artifact_dir=artifacts, snapshot_path=None, token=token, expected_gpu_name="",
                     catalog_database=database)
    with TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 1234),
                    headers={"Authorization": "Bearer " + token}) as client:
        yield client, database


def file(name, data):
    return {"name": name, "base64": base64.b64encode(data).decode()}


def post(client, command, **body):
    return client.post("/v1/local-upload/" + command, json={"dataset_id": "lab", **body})


def checked(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def stage(client, **payload):
    plan = checked(post(client, "review", **payload))
    return plan, {**payload, "approval": plan["approval"]}


def test_upload_update_replay_withdraw_and_retrieve(workspace):
    client, database = workspace
    assert client.get("/v1/local-upload/collections", headers={"Authorization": ""}).status_code == 403
    assert checked(client.get("/v1/local-upload/collections"))["collections"][0]["dataset_id"] == "lab"
    original = file("guide/field.md", b"An ultramarine conclusion")
    plan, body = stage(client, files=[original])
    assert plan["changes"][0]["operation"] == "add"
    assert not database.exists()
    receipt = checked(post(client, "apply", **body))
    old = receipt["records"][0]["record_id"]
    assert checked(post(client, "apply", **body)) == {**receipt, "replayed": True}
    query = {"dataset_id": "lab", "record_ids": [old], "query": "ultramarine"}
    result = checked(client.post("/v1/query/preview", json=query))
    assert result["hits"][0]["content"] == "An ultramarine conclusion"
    identical, repeat = stage(client, files=[original])
    assert identical["changes"][0]["operation"] == "unchanged"
    no_change = checked(post(client, "apply", **repeat))
    assert not no_change["records"] and no_change["catalog_generation"] == receipt["catalog_generation"]
    updated = file("guide/field.md", b"A vermilion conclusion")
    change, update = stage(client, files=[updated])
    assert change["changes"][0]["retire"] == [old]
    stale = post(client, "apply", **{**update, "files": [original]})
    assert checked(stale, 409)["error"] == "local_upload_review_changed"
    applied = checked(post(client, "apply", **update))
    new = applied["records"][0]["record_id"]
    assert new != old
    checked(client.post("/v1/query/preview", json=query), 403)
    records = checked(client.post("/v1/scope", json={"dataset_id": "lab"}))["records"]
    assert [record["id"] for record in records] == [new]
    _, withdrawal = stage(client, withdraw=["guide/field.md"])
    assert checked(post(client, "apply", **withdrawal))["retired"] == 1
    assert not checked(client.post("/v1/scope", json={"dataset_id": "lab"}))["records"]
    with GovernanceStore(database, read_only=True) as store:
        assert store.connection.execute("SELECT count(*) FROM records WHERE revoked=1").fetchone()[0] == 2


def test_atomic_rollback_and_stale_reviews(workspace, monkeypatch):
    client, database = workspace
    files = [file("a.rs", b"first sample"), file("b.txt", b"second sample")]
    _, body = stage(client, files=files)
    _, competing = stage(client, files=[file("another.txt", b"competing write")])
    ingest = GovernanceStore.ingest_record

    def fail_second(self, record, *args, **kwargs):
        if record["record_id"] == "b.txt":
            raise RuntimeError("simulated interrupted transaction")
        return ingest(self, record, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(GovernanceStore, "ingest_record", fail_second)
        checked(post(client, "apply", **body), 503)
    with GovernanceStore(database, read_only=True) as store:
        assert store.generation() == 0
        assert store.connection.execute("SELECT count(*) FROM records").fetchone()[0] == 0
    assert len(checked(post(client, "apply", **body))["records"]) == 2
    assert checked(post(client, "apply", **competing), 409)["error"] == "local_upload_review_changed"
    checked(post(client, "review", files=[file("../private.txt", b"denied")]), 422)
    checked(post(client, "review", files=[file("large.txt", b"x" * (512 * 1024 + 1))]), 422)


def pdf(*texts):
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = pypdf.PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=200, height=200)
        if text is None:
            continue
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 15 110 Td ({text}) Tj ET".encode())
        page.replace_contents(stream)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_page_provenance_and_unchanged_page_identity(workspace):
    client, _ = workspace
    _, first = stage(client, files=[file("paper.pdf", pdf("Reference", None, "Orange finding"))])
    receipt = checked(post(client, "apply", **first))
    original = {row["source"]: row["record_id"] for row in receipt["records"]}
    assert list(original) == ["paper.pdf#page=1", "paper.pdf#page=3"]
    hit, = checked(client.post("/v1/query/preview", json={
        "dataset_id": "lab", "record_ids": [original["paper.pdf#page=3"]], "query": "Orange"
    }))["hits"]
    assert hit["content"].strip() == "Orange finding"
    assert hit["record_stable_id"] == original["paper.pdf#page=3"]
    plan, change = stage(client, files=[file("paper.pdf", pdf("Reference", "Green finding"))])
    review = plan["changes"][0]
    assert review["keep"] == ["paper.pdf#page=1"]
    assert review["write"] == ["paper.pdf#page=2"]
    assert review["retire"] == [original["paper.pdf#page=3"]]
    receipt = checked(post(client, "apply", **change))
    assert receipt["unchanged_parts"] == 1 and receipt["retired"] == 1
    checked(post(client, "review", files=[file("blank.pdf", pdf(None))]), 422)

def test_collection_permissions_are_current(workspace, tmp_path):
    client, _ = workspace
    _, pending = stage(client, files=[file("notes.txt", b"authorized only before expiry")])
    registry = tmp_path / "project/configs/data/training_data_registry.json"
    value = json.loads(registry.read_text())
    value["datasets"][0]["access_valid_until"] = "2000-01-01T00:00:00+00:00"
    value["datasets"].append({"id": "ordinary", "content_access": "local_review_only"})
    registry.write_text(json.dumps(value))
    assert not checked(client.get("/v1/local-upload/collections"))["collections"]
    checked(post(client, "apply", **pending), 403)
    checked(post(client, "review", dataset_id="ordinary", files=[file("draft.md", b"text")]), 403)
