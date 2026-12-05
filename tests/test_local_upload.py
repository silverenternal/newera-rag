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


def mixed_document():
    from PIL import Image, ImageDraw, ImageFont
    from pypdf import PdfReader, PdfWriter

    raster = Image.new("RGB", (1040, 410), "white")
    draw = ImageDraw.Draw(raster)
    try:
        font = ImageFont.load_default(size=64)
    except TypeError:
        pytest.skip("scalable Pillow test font required")
    draw.text((65, 130), "Vermilion protocol 2026", font=font, fill="black")
    draw.text((65, 230), "Calibration accepted", font=font, fill="black")
    image_pdf = BytesIO()
    raster.save(image_pdf, format="PDF", resolution=130)
    writer = PdfWriter()
    writer.append(PdfReader(BytesIO(pdf("Digital handbook"))))
    writer.append(PdfReader(image_pdf))
    result = BytesIO()
    writer.write(result)
    return result.getvalue()


def test_ocr_page_evidence_survives_unrelated_import_and_fails_after_withdrawal(workspace):
    pytest.importorskip("pypdf")
    pytest.importorskip("PIL")
    client, _ = workspace
    observed = checked(client.get("/v1/local-upload/capabilities"))
    languages = [name for name in ("eng", "afr") if name in observed["ocr_languages"]]
    if not languages:
        pytest.skip("Poppler and English or Afrikaans Tesseract data required")
    upload = file("scan.pdf", mixed_document())
    plain, _ = stage(client, files=[upload])
    assert plain["changes"][0]["page_report"][1]["warnings"] == ["no_text_layer"]
    settings = {"ocr_languages": languages[:1]}
    plan, staged = stage(client, files=[upload], pdf_options=settings)
    report = plan["changes"][0]
    assert [page["method"] for page in report["page_report"]] == ["pdf_text", "tesseract"]
    scan = report["extractions"][1]
    assert scan["source"]["page"] == 2 and 0 < scan["source"]["mean_word_confidence"] <= 100
    assert scan["source"]["bbox_units"] == "page_fraction" and "Vermilion" in scan["sample"]
    receipt = checked(post(client, "apply", **staged))
    ids = [row["record_id"] for row in receipt["records"]]
    query = {"dataset_id": "lab", "record_ids": ids, "query": "Vermilion",
             "document_kind": "tesseract", "evidence_budget": 512}
    evidence = checked(client.post("/v1/query/preview", json=query))
    assert len(evidence["hits"]) == 1
    pack = evidence["evidence_pack"]
    assert pack["spans"][0]["citation"]["document_source"] == scan["source"]
    descriptor = {"dataset_id": "lab", "record_ids": ids, "pack": pack}
    verify = "/v1/query/verify-evidence-pack"
    _, unrelated = stage(client, files=[file("aside.txt", b"Added separately")])
    checked(post(client, "apply", **unrelated))
    assert checked(client.post(verify, json=descriptor))["verified_spans"] == 1
    checked(post(client, "review", files=[upload]), 422)
    _, withdraw = stage(client, withdraw=["scan.pdf"])
    checked(post(client, "apply", **withdraw))
    checked(client.post(verify, json=descriptor), 403)


def table_pdf(value=b"94 percent"):
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject

    writer = PdfWriter(clone_from=PdfReader(BytesIO(pdf("Sheet"))))
    page = writer.pages[0]
    stream = DecodedStreamObject()
    stream.set_data(b"""0.6 w
10 20 m 180 20 l S 10 45 m 180 45 l S 10 70 m 180 70 l S
10 20 m 10 70 l S 100 20 m 100 70 l S 180 20 m 180 70 l S
BT /F1 10 Tf 15 54 Td (Material) Tj ET
BT /F1 10 Tf 109 54 Td (Yield) Tj ET
BT /F1 10 Tf 15 29 Td (Indigo) Tj ET
BT /F1 10 Tf 109 29 Td (94 percent) Tj ET
""".replace(b"(94 percent)", b"("+value+b")"))
    page.replace_contents(stream)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_table_is_searchable_and_reconstructed_through_authorized_endpoint(workspace):
    pytest.importorskip("pypdf")
    pytest.importorskip("pdfplumber")
    client, _ = workspace
    assert checked(client.get("/v1/local-upload/capabilities"))["pdf_tables"]
    upload = file("measurements.pdf", table_pdf())
    plan, staged = stage(client, files=[upload], pdf_options={"tables": True})
    page, table = plan["changes"][0]["extractions"]
    assert page["source"]["method"] == "pdf_text"
    assert table["source"]["page"] == 1 and table["source"]["table"] == 1
    receipt = checked(post(client, "apply", **staged))
    ids = [row["record_id"] for row in receipt["records"]]
    result = checked(client.post("/v1/query/preview", json={"dataset_id": "lab", "record_ids": ids,
                                                            "query": "Indigo", "document_kind": "pdfplumber"}))
    hit, = result["hits"]
    assert hit["citation"]["document_source"]["bbox_units"] == "pdf_points"
    ref = {"dataset_id": "lab", "record_id": hit["record_stable_id"]}
    rows = checked(client.post("/v1/query/table", json=ref))["rows"]
    assert rows == [["Material", "Yield"], ["Indigo", "94 percent"]]
    _, same = stage(client, files=[upload], pdf_options={"tables": True})
    unchanged = checked(post(client, "apply", **same))
    assert [row["record_id"] for row in unchanged["kept_records"]] == ids
    checked(post(client, "review", files=[upload]), 422)
    _, withdraw = stage(client, withdraw=["measurements.pdf"])
    checked(post(client, "apply", **withdraw))
    checked(client.post("/v1/query/table", json=ref), 403)


def scanned_tables_pdf(*, partial=False):
    """Build a raster-only fixture, with grid geometry known independently of OCR."""
    from PIL import Image, ImageDraw, ImageFont

    raster = Image.new("L", (1150, 840), 255)
    draw = ImageDraw.Draw(raster)
    try:
        font = ImageFont.load_default(size=39)
    except TypeError:
        pytest.skip("scalable Pillow test font required")

    def table(xs, ys, rows, broken=False):
        for y in ys:
            draw.line((xs[0], y, xs[-1], y), fill=0, width=4)
        for index, x in enumerate(xs):
            top = ys[1] if broken and index == 1 else ys[0]
            draw.line((x, top, x, ys[-1]), fill=0, width=4)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                if value:
                    draw.text((xs[c] + 16, ys[r] + 20), value, fill=0, font=font)

    table([106, 382, 640, 1020], [88, 184, 280, 376],
          [["Material", "Yield", "Status"], ["Copper", "94 percent", "Accepted"], ["Indigo", "", "Pending"]],
          broken=partial)
    if not partial:
        table([155, 470, 820], [500, 590, 680], [["Metric", "Score"], ["Titanium", "81 points"]])
    result = BytesIO()
    raster.save(result, format="PDF", resolution=144)
    return result.getvalue()


def scan_options(client):
    pytest.importorskip("pypdf")
    pytest.importorskip("PIL")
    capabilities = checked(client.get("/v1/local-upload/capabilities"))
    languages = [lang for lang in ("eng", "afr") if lang in capabilities["ocr_languages"]]
    if not capabilities["scan_tables"] or not languages:
        pytest.skip("scan tables require Poppler and English or Afrikaans Tesseract data")
    return {"scan_tables": True, "ocr_languages": languages[:1]}


def test_scanned_grids_link_cells_from_preview_to_portable_evidence(workspace):
    client, _ = workspace
    fixture = file("lab-grid.pdf", scanned_tables_pdf())
    pdf_options = scan_options(client)
    plan, payload = stage(client, files=[fixture], pdf_options=pdf_options)
    change = plan["changes"][0]
    assert change["page_report"][0]["tables"] == 2
    first, second = [part for part in change["extractions"] if part["source"]["method"] == "scan_grid"]
    assert [[value.casefold() for value in row] for row in first["preview_rows"]] == [
        ["material", "yield", "status"], ["copper", "94 percent", "accepted"], ["indigo", "", "pending"]
    ]
    assert second["preview_rows"] == [["Metric", "Score"], ["Titanium", "81 points"]]
    assert first["source"]["bbox"] == pytest.approx([106 / 1150, 88 / 840, 1020 / 1150, 376 / 840], abs=0.005)
    receipt = checked(post(client, "apply", **payload))
    selected = [row["record_id"] for row in receipt["records"]]
    query = {"dataset_id": "lab", "record_ids": selected, "query": "Copper", "document_kind": "table"}
    hit, = checked(client.post("/v1/query/preview", json=query))["hits"]
    assert hit["citation"]["document_source"]["method"] == "scan_grid"
    ref = {"dataset_id": "lab", "record_id": hit["record_stable_id"]}
    table = checked(client.post("/v1/query/table", json=ref))
    assert table["rows"] == first["preview_rows"]
    evidence = "/v1/query/table/evidence"
    checked(client.post(evidence, json={**ref, "cells": [[3, 2]]}), 400)
    pack = checked(client.post(evidence, json={**ref, "cells": [[2, 2], [1, 2]]}))
    assert [cell["text"] for cell in pack["cells"]] == ["Yield", "94 percent"]
    cell = pack["cells"][1]
    assert cell["bbox"] == pytest.approx([382 / 1150, 184 / 840, 640 / 1150, 280 / 840], abs=0.005)
    assert 0 < cell["mean_word_confidence"] <= 100

    verify = "/v1/query/verify-evidence-pack"
    descriptor = {"dataset_id": "lab", "record_ids": [ref["record_id"]], "pack": pack}
    assert checked(client.post(verify, json=descriptor))["verified_cells"] == 2
    tampered = json.loads(json.dumps(descriptor))
    tampered["pack"]["cells"][1]["bbox"][0] += 0.1
    checked(client.post(verify, json=tampered), 403)
    checked(post(client, "review", files=[fixture], pdf_options={"ocr_languages": pdf_options["ocr_languages"]}), 422)
    _, repeat = stage(client, files=[fixture], pdf_options=pdf_options)
    assert len(checked(post(client, "apply", **repeat))["kept_records"]) == 3
    assert checked(client.post(verify, json=descriptor))["verified_cells"] == 2
    _, revocation = stage(client, withdraw=["lab-grid.pdf"])
    checked(post(client, "apply", **revocation))
    checked(client.post(verify, json=descriptor), 403)


def test_incomplete_scanned_grid_retains_page_ocr_without_asserting_cells(workspace):
    client, _ = workspace
    options = scan_options(client)
    plan, _ = stage(client, files=[file("merged.pdf", scanned_tables_pdf(partial=True))], pdf_options=options)
    change = plan["changes"][0]
    assert [part["source"]["method"] for part in change["extractions"]] == ["tesseract"]
    assert "incomplete_scan_grid" in change["page_report"][0]["warnings"]


def test_scanned_grid_with_existing_text_layer_preserves_native_page(workspace):
    from pypdf import PdfReader, PdfWriter, Transformation

    client, _ = workspace
    options = scan_options(client)
    writer = PdfWriter(clone_from=PdfReader(BytesIO(scanned_tables_pdf())))
    note = PdfReader(BytesIO(pdf("Source cover line"))).pages[0]
    writer.pages[0].merge_transformed_page(note, Transformation().translate(tx=54, ty=-101))
    buffer = BytesIO()
    writer.write(buffer)
    plan, _ = stage(client, files=[file("searchable-scan.pdf", buffer.getvalue())], pdf_options=options)
    parts = plan["changes"][0]["extractions"]
    assert parts[0]["source"]["method"] == "pdf_text"
    assert parts[0]["sample"] == "Source cover line"
    assert sum(part["source"]["method"] == "scan_grid" for part in parts) == 2


def complex_raster_pdf(*styles):
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=44)
    except TypeError:
        pytest.skip("scalable Pillow test font required")
    pages = []
    for style in styles:
        image = Image.new("L", (1200, 850), 255)
        draw = ImageDraw.Draw(image)
        xs = [108, 408, 716, 1092]
        top = 501 if style == "continuation-start" else 88
        ys = [top + i * 92 for i in range(4)]
        values = [["Material", "Yield", "Status"], ["Copper", "94", "Accepted"], ["Indigo", "87", "Pending"]]
        if style == "continuation-end":
            values = [values[0], ["Silver", "72", "Accepted"], ["Carbon", "71", "Pending"]]
        if style == "prose":
            values = [["First words", "Other words", "Status"], ["Copper", "High", "Accepted"], ["Indigo", "Low", "Pending"]]
        if style not in {"aligned", "prose"}:
            for y in ys:
                draw.line((xs[0], y, xs[-1], y), fill=0, width=5)
            for x in xs:
                draw.line((x, ys[0], x, ys[-1]), fill=0, width=5)
        for r, row in enumerate(values):
            for c, value in enumerate(row):
                draw.text((xs[c] + 20, ys[r] + 15), value, fill=0, font=font)
        if style == "skew":
            image = image.rotate(3, resample=Image.Resampling.BILINEAR, fillcolor=255)
        pages.append(image)
    result = BytesIO()
    pages[0].save(result, format="PDF", save_all=True, append_images=pages[1:], resolution=144)
    return result.getvalue()


def test_advanced_scan_recovers_merged_aligned_and_skewed_tables(workspace):
    client, _ = workspace
    options = {**scan_options(client), "advanced_tables": True}
    aligned = file("aligned.pdf", complex_raster_pdf("aligned", "prose"))
    merged = file("merged.pdf", scanned_tables_pdf(partial=True))
    skewed = file("skewed.pdf", complex_raster_pdf("skew"))
    plan, pending = stage(client, files=[aligned, merged, skewed], pdf_options=options)
    changes = {item["name"]: item for item in plan["changes"]}
    inferred, = [part for part in changes["aligned.pdf"]["extractions"] if part["source"].get("layout") == "aligned"]
    assert inferred["source"]["page"] == 1
    assert inferred["preview_rows"][1][1] == "94"
    assert "aligned_table_review" in changes["aligned.pdf"]["page_report"][0]["warnings"]
    assert changes["aligned.pdf"]["page_report"][1]["tables"] == 0
    span, = [part for part in changes["merged.pdf"]["extractions"] if part["source"].get("layout") == "merged"]
    assert span["preview_spans"][0][0]["column_span"] == 2
    assert span["preview_spans"][0][1]["covered_by"] == [1, 1]
    rectified, = [part for part in changes["skewed.pdf"]["extractions"] if part["source"].get("table")]
    assert rectified["source"]["deskew_degrees"] == pytest.approx(-3, abs=0.5)
    assert len(rectified["source"]["quad"]) == 4

    receipt = checked(post(client, "apply", **pending))
    records = [row["record_id"] for row in receipt["records"] if "&table=" in row["source"]]
    hits = checked(client.post("/v1/query/preview", json={"dataset_id": "lab", "record_ids": records,
                                   "query": "Copper", "document_kind": "complex_scan"}))["hits"]
    assert {hit["record_stable_id"] for hit in hits} == set(records)
    skew_id = next(row["record_id"] for row in receipt["records"] if row["source"] == "skewed.pdf#page=1&table=1")
    pack = checked(client.post("/v1/query/table/evidence",
                              json={"dataset_id": "lab", "record_id": skew_id, "cells": [[2, 2]]}))
    cell, = pack["cells"]
    assert cell["text"] == "94" and len(cell["quad"]) == 4 and cell["quad"][0][1] != cell["quad"][1][1]
    checked(post(client, "review", files=[aligned], pdf_options=scan_options(client)), 422)


def test_adjacent_table_candidates_and_cross_page_evidence(workspace):
    client, _ = workspace
    options = {**scan_options(client), "advanced_tables": True}
    pdf = file("continued.pdf", complex_raster_pdf("continuation-start", "continuation-end"))
    plan, payload = stage(client, files=[pdf], pdf_options=options)
    assert plan["changes"][0]["continuation_candidates"] == [
        {"previous": "continued.pdf#page=1&table=1", "following": "continued.pdf#page=2&table=1"}
    ]
    receipt = checked(post(client, "apply", **payload))
    first, second = [row["record_id"] for row in receipt["records"] if "&table=" in row["source"]]
    request = {"dataset_id": "lab", "record_id": first}
    result = checked(client.post("/v1/query/table", json={**request, "record_ids": [first, second]}))
    assert result["continuations"] == [{"record_id": second, "page": 2, "table": 1,
                                       "basis": "adjacent_page_repeated_header"}]
    assert checked(client.post("/v1/query/table", json={**request, "record_ids": [first]}))["continuations"] == []
    sections = [{"record_id": second, "cells": [[2, 2]]}, {"record_id": first, "cells": [[2, 2]]}]
    pack = checked(client.post("/v1/query/table/evidence", json={"dataset_id": "lab", "sections": sections}))
    assert pack["schema"] == "newera-multi-page-cells-v1"
    assert [(part["source"]["page"], part["cells"][0]["text"]) for part in pack["sections"]] == [(1, "94"), (2, "72")]
    verify = "/v1/query/verify-evidence-pack"
    descriptor = {"dataset_id": "lab", "record_ids": [first, second], "pack": pack}
    assert checked(client.post(verify, json=descriptor))["verified_cells"] == 2
    checked(client.post(verify, json={**descriptor, "record_ids": [first]}), 403)
    tampered = json.loads(json.dumps(descriptor))
    tampered["pack"]["sections"][1]["source"]["page"] = 1
    checked(client.post(verify, json=tampered), 403)
    _, revoke = stage(client, withdraw=["continued.pdf"])
    checked(post(client, "apply", **revoke))
    checked(client.post(verify, json=descriptor), 403)


def test_document_rows_match_terms_within_one_authorized_row(workspace):
    pytest.importorskip("pypdf")
    pytest.importorskip("pdfplumber")
    client, _ = workspace
    _, draft = stage(client, files=[file("design.pdf", table_pdf())], pdf_options={"tables": True})
    receipt = checked(post(client, "apply", **draft))
    ids = [entry["record_id"] for entry in receipt["records"]]
    scope = {"dataset_id": "lab", "record_ids": ids}
    path = "/v1/query/table/rows"
    assert not checked(client.post(path, json={**scope, "query": "Material Indigo"}))["rows"]
    row, = checked(client.post(path, json={**scope, "query": "Indigo 94"}))["rows"]
    assert [(cell["row"], cell["column"], cell["text"]) for cell in row["cells"]] == [
        (2, 1, "Indigo"), (2, 2, "94 percent"),
    ]
    _, withdraw = stage(client, withdraw=["design.pdf"])
    checked(post(client, "apply", **withdraw))
    checked(client.post(path, json={**scope, "query": "Indigo"}), 403)

def test_parameter_options_respect_exact_labels_types_and_scope(workspace):
    pytest.importorskip("pypdf")
    pytest.importorskip("pdfplumber")
    client, _ = workspace
    _, draft = stage(client, files=[file("numbers.pdf", table_pdf(b"94")),
                                   file("switches.pdf", table_pdf(b"TRUE")),
                                   file("units.pdf", table_pdf())], pdf_options={"tables": True})
    receipt = checked(post(client, "apply", **draft))
    ids = [entry["record_id"] for entry in receipt["records"]]
    scope = {"dataset_id": "lab", "record_ids": ids}
    path = "/v1/query/table/rows"
    numeric = checked(client.post(path, json={**scope, "parameter": "Indigo"}))
    choice, = numeric["options"]
    assert numeric["schema"] == "newera-table-parameter-options-v1"
    assert choice["label"] == "numbers.pdf#page=1&table=1"
    assert choice["value"] == "94" and choice["coordinates"] == [[2, 1], [2, 2]]
    boolean = checked(client.post(path, json={**scope, "parameter": "Indigo", "value_kind": "boolean"}))
    assert [entry["value"] for entry in boolean["options"]] == ["true"]
    assert checked(client.post(path, json={**scope, "parameter": "indigo"}))["options"] == []
    checked(client.post(path, json={**scope, "query": "Indigo", "parameter": "Indigo"}), 400)
