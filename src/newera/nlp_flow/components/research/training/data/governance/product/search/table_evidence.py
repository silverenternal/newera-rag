"""Select exact cells from an authorized table and verify their portable evidence."""
from __future__ import annotations

from .preview import read_table
from .preview_ranking import digest


CELL_PACK_SCHEMA = "newera-table-cell-evidence-v1"
_MAX_CELLS = 16


def build_cells(root, database, body: dict) -> dict:
    if set(body) != {"dataset_id", "record_id", "cells"}:
        raise ValueError("provide a dataset, a table record and one-based cell coordinates")
    coordinates = body["cells"]
    if (not isinstance(coordinates, list) or not 1 <= len(coordinates) <= _MAX_CELLS
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(value) is not int or value < 1 for value in pair) for pair in coordinates)):
        raise ValueError("select between 1 and 16 cells by row and column")
    unique = {tuple(pair) for pair in coordinates}
    if len(unique) != len(coordinates):
        raise ValueError("repeat cell coordinates are not allowed")

    reference = {"dataset_id": body["dataset_id"], "record_id": body["record_id"]}
    table = read_table(root, database, reference)
    rows, positions = table["rows"], table["cell_locations"]
    cells = []
    for row, column in sorted(unique):
        if row > len(rows) or column > len(rows[row - 1]):
            raise ValueError("cell coordinates are outside the table")
        text = rows[row - 1][column - 1]
        if not text.strip():
            raise ValueError("choose a cell with extracted text")
        position = positions[row - 1][column - 1] if positions is not None else {}
        cells.append({"row": row, "column": column, "text": text, **position})
    immutable_citation = {key: table["citation"][key] for key in ("record_id", "source_url", "upstream_revision", "license")}
    pack = {"schema": CELL_PACK_SCHEMA, "dataset_id": body["dataset_id"],
            "record_stable_id": body["record_id"], "source": table["source"], "citation": immutable_citation,
            "table_sha256": table["content_sha256"], "cells": cells}
    return {**pack, "cell_pack_sha256": digest(pack)}


def verify_cells(root, database, pack: dict) -> dict:
    cells = pack.get("cells")
    if (not isinstance(cells, list) or not 1 <= len(cells) <= _MAX_CELLS
            or any(not isinstance(cell, dict) for cell in cells)):
        raise ValueError("invalid cell evidence")
    request = {"dataset_id": pack["dataset_id"], "record_id": pack["record_stable_id"],
               "cells": [[cell.get("row"), cell.get("column")] for cell in cells]}
    live = build_cells(root, database, request)
    if live != pack:
        raise PermissionError("table cell text, location or evidence digest changed")
    return {"schema": "newera-table-cell-verification-v1", "status": "verified",
            "cell_pack_sha256": live["cell_pack_sha256"], "verified_cells": len(live["cells"])}
