"""Select exact cells from authorized tables and verify their portable evidence."""
from __future__ import annotations

from collections import defaultdict

from .preview import authorized_chunks, read_table, reconstruct_table
from .preview_ranking import digest
from .symbol import validate_included_record_ids


CELL_PACK_SCHEMA = "newera-table-cell-evidence-v1"
MULTI_CELL_PACK_SCHEMA = "newera-multi-page-cells-v1"
_MAX_CELLS = 16


def _coordinates(coordinates):
    if (not isinstance(coordinates, list) or not 1 <= len(coordinates) <= _MAX_CELLS
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(value) is not int or value < 1 for value in pair) for pair in coordinates)):
        raise ValueError("select between 1 and 16 cells by row and column")
    unique = sorted({tuple(pair) for pair in coordinates})
    if len(unique) != len(coordinates):
        raise ValueError("repeat cell coordinates are not allowed")
    return unique


def _pack_table(table, dataset, record_id, coordinates):
    rows, positions = table["rows"], table["cell_locations"]
    cells = []
    for row, column in coordinates:
        if row > len(rows) or column > len(rows[row - 1]):
            raise ValueError("cell coordinates are outside the table")
        text = rows[row - 1][column - 1]
        if not text.strip():
            raise ValueError("choose a cell with extracted text")
        position = positions[row - 1][column - 1] if positions is not None else {}
        cells.append({"row": row, "column": column, "text": text, **position})
    citation = {key: table["citation"][key] for key in ("record_id", "source_url", "upstream_revision", "license")}
    pack = {"schema": CELL_PACK_SCHEMA, "dataset_id": dataset,
            "record_stable_id": record_id, "source": table["source"], "citation": citation,
            "table_sha256": table["content_sha256"], "cells": cells}
    return {**pack, "cell_pack_sha256": digest(pack)}


def build_cells(root, database, body: dict) -> dict:
    if set(body) == {"dataset_id", "sections"}:
        return _build_multi(root, database, body["dataset_id"], body["sections"])
    if set(body) != {"dataset_id", "record_id", "cells"}:
        raise ValueError("provide a dataset, a table record and one-based cell coordinates")
    coordinates = _coordinates(body["cells"])
    reference = {"dataset_id": body["dataset_id"], "record_id": body["record_id"]}
    table = read_table(root, database, reference)
    return _pack_table(table, body["dataset_id"], body["record_id"], coordinates)


def _build_multi(root, database, dataset, sections):
    if (not isinstance(dataset, str) or not isinstance(sections, list) or not 2 <= len(sections) <= 4
            or any(not isinstance(section, dict) or set(section) != {"record_id", "cells"} for section in sections)):
        raise ValueError("provide two to four distinct page sections")
    record_ids = validate_included_record_ids([section["record_id"] for section in sections])
    selections = {section["record_id"]: _coordinates(section["cells"]) for section in sections}
    if sum(len(coords) for coords in selections.values()) > _MAX_CELLS:
        raise ValueError("select up to 16 cells across all pages")
    with authorized_chunks(root, database, dataset, record_ids) as (store, _, chunks, _):
        grouped = defaultdict(list)
        for chunk in chunks:
            grouped[chunk["record_stable_id"]].append(chunk)
        packs = [_pack_table(reconstruct_table(store, dataset, key, grouped[key]), dataset, key, selections[key])
                 for key in record_ids]
        pages = {pack["source"]["page"] for pack in packs}
        docs = {pack["citation"]["record_id"].rsplit("#page=", 1)[0] for pack in packs}
        if len(docs) != 1 or len(pages) != len(packs):
            raise ValueError("multi-page evidence requires different pages of one document")
        pack = {"schema": MULTI_CELL_PACK_SCHEMA, "dataset_id": dataset,
                "sections": sorted(packs, key=lambda item: item["source"]["page"])}
        return {**pack, "cell_pack_sha256": digest(pack)}


def _submitted_section(pack):
    cells = pack.get("cells")
    if (not isinstance(cells, list) or not 1 <= len(cells) <= _MAX_CELLS
            or any(not isinstance(cell, dict) for cell in cells)):
        raise ValueError("invalid cell evidence")
    return {"record_id": pack.get("record_stable_id"),
            "cells": [[cell.get("row"), cell.get("column")] for cell in cells]}


def verify_cells(root, database, pack: dict, dataset, record_ids) -> dict:
    if pack.get("dataset_id") != dataset:
        raise PermissionError("cell evidence is outside the submitted dataset")
    if pack["schema"] == MULTI_CELL_PACK_SCHEMA:
        sections = pack.get("sections")
        if not isinstance(sections, list) or not 2 <= len(sections) <= 4 or not all(isinstance(item, dict) for item in sections):
            raise ValueError("invalid multi-page table evidence")
        submitted = [_submitted_section(section) for section in sections]
    else:
        submitted = [_submitted_section(pack)]
    cited = validate_included_record_ids([item["record_id"] for item in submitted])
    if not set(cited).issubset(record_ids):
        raise PermissionError("cell evidence is outside the submitted selection")
    request = {"dataset_id": dataset, **(submitted[0] if len(submitted) == 1 else {"sections": submitted})}
    live = build_cells(root, database, request)
    if live != pack:
        raise PermissionError("table cell text, location or evidence digest changed")
    return {"schema": "newera-table-cell-verification-v1", "status": "verified",
            "cell_pack_sha256": live["cell_pack_sha256"], "verified_cells": sum(len(item["cells"]) for item in submitted)}
