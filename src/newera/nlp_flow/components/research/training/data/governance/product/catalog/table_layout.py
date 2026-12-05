"""Geometry and repeated headers used to propose, never merge, adjacent sections."""
from statistics import median


def _columns(locations, count):
    if not locations:
        return []
    anchors = []
    for index in range(count):
        samples = [row[index]["bbox"][0] for row in locations if index < len(row)
                   and row[index].get("bbox") and row[index].get("column_span", 1) == 1]
        anchors.append(median(samples) if samples else None)
    return anchors


def adjacent_sections(left, left_header, left_locations, right, right_header, right_locations):
    """Require repeated headers, page edges and aligned per-column anchors."""
    if (right["page"] - left["page"] != 1 or left.get("method") != "scan_grid" or right.get("method") != "scan_grid"
            or left.get("bbox_units") != "page_fraction" or right.get("bbox_units") != "page_fraction"
            or left["columns"] != right["columns"]
            or left["bbox"][3] < 0.72 or right["bbox"][1] > 0.28
            or any(abs(left["bbox"][i] - right["bbox"][i]) > 0.07 for i in (0, 2))):
        return False
    header = [" ".join(value.split()).casefold() for value in left_header]
    if sum(bool(value) for value in header) < 2 or header != [" ".join(value.split()).casefold() for value in right_header]:
        return False
    anchors = [(x, y) for x, y in zip(_columns(left_locations, left["columns"]), _columns(right_locations, right["columns"]))
               if x is not None and y is not None]
    return len(anchors) >= 2 and all(abs(x - y) <= 0.04 for x, y in anchors)
