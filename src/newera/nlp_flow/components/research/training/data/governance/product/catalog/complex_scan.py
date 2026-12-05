"""Bounded, opt-in scan geometry for rotated, merged and aligned tables."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import cos, radians, sin
import re
from statistics import median

from .scan_grid import Rule, Word, normalized_box, reading


def deskew(image):
    """Correct a small rotation only when projection evidence improves materially."""
    from PIL import Image

    probe = image.copy()
    probe.thumbnail((480, 480))
    width, height = probe.size
    # A dark, horizontal rule or text baseline concentrates ink across a row.
    lookup = [255] * 145 + [0] * 111

    def strength(angle):
        shifted = probe.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        mask = shifted.point(lookup).tobytes()
        counts = sorted((mask[i:i + width].count(255) for i in range(0, height * width, width)), reverse=True)
        return sum(count ** 2 for count in counts[:12])

    base = strength(0)
    if base < (width * 0.12) ** 2:
        return image, 0.0
    score, angle = max((strength(step / 2), step / 2) for step in range(-8, 9))
    if not angle or score < 1.20 * base:
        return image, 0.0
    return image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255), angle


def source_geometry(box, size, correction=0):
    """Map a rectified box into the original raster; keep its quadrilateral."""
    if not correction:
        return {"bbox": normalized_box(box, size)}
    width, height = size
    xl, yt, xr, yb = box
    c, s = cos(radians(correction)), sin(radians(correction))
    quad = []
    for x, y in ((xl, yt), (xr, yt), (xr, yb), (xl, yb)):
        dx, dy = x - width / 2, y - height / 2
        quad.append([round((width / 2 + c * dx - s * dy) / width, 5),
                     round((height / 2 + s * dx + c * dy) / height, 5)])
    extent = [min(point[0] for point in quad), min(point[1] for point in quad),
              max(point[0] for point in quad), max(point[1] for point in quad)]
    return {"bbox": [max(0, min(1, value)) for value in extent], "quad": quad}


@dataclass
class MergedGrid:
    rows: list[int]
    columns: list[int]
    rules: tuple[list[Rule], list[Rule]]
    spans: list[tuple[int, int, int, int]]


def _group_rules(rules):
    groups = []
    for rule in rules:
        if groups and rule.at - groups[-1][0].at <= 5:
            groups[-1].append(rule)
        else:
            groups.append([rule])
    return groups, [round(median(rule.at for rule in group)) for group in groups]


def _edge(group, start, stop):
    # Rule endpoints on a true divider may differ by a few pixels at joins.
    cursor = start + 6
    overlap = False
    for rule in sorted(group, key=lambda rule: rule.start):
        if rule.start >= stop - 6 or rule.end <= start + 6:
            continue
        overlap = True
        if rule.start <= cursor + 3:
            cursor = max(cursor, rule.end)
    return "present" if cursor >= stop - 6 else "uncertain" if overlap else "absent"


def merged_grid(rows, columns):
    """Recover rectangular merged anchors when a closed frame proves topology."""
    hrules, ys = _group_rules(rows)
    vrules, xs = _group_rules(columns)
    height, width = len(ys) - 1, len(xs) - 1
    if not (2 <= height <= 100 and 2 <= width <= 24 and height * width <= 320):
        return None
    if any(b - a < 22 for axis in (xs, ys) for a, b in zip(axis, axis[1:])):
        return None
    h = [[_edge(group, left, right) for left, right in zip(xs, xs[1:])] for group in hrules]
    v = [[_edge(group, top, bottom) for group in vrules] for top, bottom in zip(ys, ys[1:])]
    if any(edge != "present" for edge in [*h[0], *h[-1], *(row[0] for row in v), *(row[-1] for row in v)]):
        return None
    if any("uncertain" in edges for edges in h + v):
        return None
    parents = list(range(height * width))

    def root(index):
        while index != parents[index]:
            index = parents[index]
        return index

    for r in range(height):
        for c in range(width):
            index = r * width + c
            if c and v[r][c] == "absent":
                parents[root(index)] = root(index - 1)
            if r and h[r][c] == "absent":
                parents[root(index)] = root(index - width)
    components = defaultdict(list)
    for index in range(len(parents)):
        components[root(index)].append(divmod(index, width))
    spans = []
    for component in components.values():
        top, left = min(r for r, _ in component), min(c for _, c in component)
        bottom, right = max(r for r, _ in component) + 1, max(c for _, c in component) + 1
        if len(component) != (bottom - top) * (right - left):
            return None
        # Every slot joined inside the rectangle must actually share an open edge.
        if (any(v[r][c] != "absent" for r in range(top, bottom) for c in range(left + 1, right))
                or any(h[r][c] != "absent" for r in range(top + 1, bottom) for c in range(left, right))):
            return None
        spans.append((top, left, bottom, right))
    return MergedGrid(ys, xs, (rows, columns), spans)


def merged_cells(grid: MergedGrid, words: list[Word], size, correction):
    height, width = len(grid.rows) - 1, len(grid.columns) - 1
    rows = [[""] * width for _ in range(height)]
    locations = [[{} for _ in range(width)] for _ in range(height)]
    ambiguous = 0
    for y, x, bottom, right in grid.spans:
        box = (grid.columns[x], grid.rows[y], grid.columns[right], grid.rows[bottom])
        chosen = []
        for word in words:
            x0, y0, x1, y1 = word.box
            if not (box[0] <= (x0 + x1) / 2 < box[2] and box[1] <= (y0 + y1) / 2 < box[3]):
                continue
            overlap = (min(x1, box[2]) - max(x0, box[0])) * (min(y1, box[3]) - max(y0, box[1]))
            if overlap >= 0.8 * (x1 - x0) * (y1 - y0):
                chosen.append(word)
            else:
                ambiguous += 1
        rows[y][x] = reading(sorted(chosen, key=lambda word: (word.line, word.box[0])))
        location = {**source_geometry(box, size, correction),
                    "mean_word_confidence": round(sum(word.confidence for word in chosen) / len(chosen), 1) if chosen else None}
        if (bottom - y, right - x) != (1, 1):
            location.update(row_span=bottom - y, column_span=right - x)
            for r in range(y, bottom):
                for c in range(x, right):
                    locations[r][c] = {"covered_by": [y + 1, x + 1]}
        locations[y][x] = location
    return rows, locations, ambiguous


def aligned_tables(words: list[Word], size, correction=0):
    """Propose strongly aligned table blocks from OCR word positions and gutters."""
    if not words:
        return []
    width = size[0]
    text_height = median(word.box[3] - word.box[1] for word in words)
    rows, centers = [], []
    center = lambda word: (word.box[1] + word.box[3]) / 2
    for word in sorted(words, key=center):
        if not centers or center(word) - centers[-1] > text_height * 0.6:
            centers.append(center(word))
            rows.append([])
        rows[-1].append(word)
    candidates, consecutive = [], []
    tolerance = max(12, width * 0.022)
    gutter = max(width * 0.034, text_height * 1.34)
    for words_in_row, y in zip(rows, centers):
        columns = []
        for word in sorted(words_in_row, key=lambda item: item.box[0]):
            if not columns or word.box[0] - columns[-1][-1].box[2] >= gutter:
                columns.append([])
            columns[-1].append(word)
        previous = consecutive[-1][0] if consecutive else None
        extends = (previous is not None and len(previous) == len(columns)
                   and y - consecutive[-1][1] <= text_height * 4.8
                   and all(abs(left[0].box[0] - right[0].box[0]) <= tolerance
                           for left, right in zip(consecutive[0][0], columns)))
        if not extends:
            if consecutive:
                candidates.append(consecutive)
            consecutive = []
        if 2 <= len(columns) <= 10:
            consecutive.append((columns, y))
    candidates.append(consecutive)

    result = []
    number = re.compile(r"^[+\-−]?[\d.,]+(?:\s*[%\w]+)?$")
    for block in candidates:
        if not 3 <= len(block) <= 50:
            continue
        values = [[" ".join(word.text for word in group) for group in row] for row, _ in block]
        numeric = [any(number.fullmatch(row[col]) for row in values[1:]) for col in range(1, len(values[0]))]
        if (not any(numeric) or any(number.fullmatch(value) for value in values[0])
                or any(not any(number.fullmatch(value) for value in row[1:]) for row in values[1:])
                or len({value.casefold() for value in values[0]}) != len(values[0])):
            continue
        locations, boxes = [], []
        for line, _ in block:
            cell_locations = []
            for group in line:
                box = (min(word.box[0] for word in group), min(word.box[1] for word in group),
                       max(word.box[2] for word in group), max(word.box[3] for word in group))
                boxes.append(box)
                cell_locations.append({**source_geometry(box, size, correction), "location_kind": "recognized_text",
                                       "mean_word_confidence": round(sum(word.confidence for word in group) / len(group), 1)})
            locations.append(cell_locations)
        extent = (min(box[0] for box in boxes), min(box[1] for box in boxes),
                  max(box[2] for box in boxes), max(box[3] for box in boxes))
        result.append((values, locations, source_geometry(extent, size, correction)))
    return result
