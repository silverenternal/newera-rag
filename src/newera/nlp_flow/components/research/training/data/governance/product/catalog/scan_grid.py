"""Detect connected, completely ruled raster grids and map OCR words to cells.

The detector intentionally requires every row and column rule to span the full
grid. The surrounding page OCR remains available when structure is ambiguous.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re


@dataclass
class Rule:
    first: int
    last: int
    start: int
    end: int

    @property
    def at(self) -> int:
        return (self.first + self.last) // 2


@dataclass(frozen=True)
class Word:
    line: tuple[int, int, int]
    text: str
    box: tuple[int, int, int, int]
    confidence: float


def _rules(image, minimum: int) -> list[Rule]:
    runs = re.compile(rb"\xff{%d,}" % minimum)
    data = image.tobytes()
    width, height = image.size
    finished: list[Rule] = []
    active: list[Rule] = []
    for y in range(height):
        next_row = []
        for match in runs.finditer(data, y * width, (y + 1) * width):
            start, end = match.start() % width, match.end() - y * width - 1
            matching = next((rule for rule in active
                             if abs(rule.start - start) <= 6 and abs(rule.end - end) <= 6), None)
            if matching is None:
                next_row.append(Rule(y, y, start, end))
            else:
                active.remove(matching)
                matching.last = y
                matching.start = min(start, matching.start)
                matching.end = max(end, matching.end)
                next_row.append(matching)
        finished.extend(active)
        active = next_row
        if len(finished) + len(active) > 120:
            return []
    return [rule for rule in [*finished, *active] if rule.last - rule.first <= 16]


def detect(image, *, recover=None) -> tuple[list, bool]:
    """Return complete grids and whether any candidate had incomplete structure."""
    from PIL import Image

    mask = image.convert("L").point(lambda value: 255 if value <= 145 else 0)
    minimum = max(32, min(image.size) // 18)
    horizontal = _rules(mask, minimum)
    vertical = _rules(mask.transpose(Image.Transpose.TRANSPOSE), minimum)
    neighbors = defaultdict(set)
    for i, row in enumerate(horizontal):
        for j, column in enumerate(vertical):
            if (row.start - 4 <= column.at <= row.end + 4 and column.start - 4 <= row.at <= column.end + 4):
                neighbors[(0, i)].add((1, j))
                neighbors[(1, j)].add((0, i))

    grids, seen = [], set()
    incomplete = False
    for node in neighbors:
        if node in seen:
            continue
        component, pending = [], [node]
        seen.add(node)
        while pending:
            here = pending.pop()
            component.append(here)
            for neighbor in neighbors[here] - seen:
                seen.add(neighbor)
                pending.append(neighbor)
        rows = sorted((horizontal[index] for axis, index in component if axis == 0), key=lambda rule: rule.at)
        cols = sorted((vertical[index] for axis, index in component if axis == 1), key=lambda rule: rule.at)
        if len(rows) < 3 or len(cols) < 3:
            continue
        height, width = len(rows) - 1, len(cols) - 1
        ruled = all(len(neighbors[key]) == (len(cols) if key[0] == 0 else len(rows)) for key in component)
        spaced = all(right.at - left.at >= 14 for rules in (rows, cols) for left, right in zip(rules, rules[1:]))
        if not ruled or not spaced or height > 100 or width > 24 or height * width > 320:
            merged = recover(rows, cols) if recover else None
            if merged is None:
                incomplete = True
            else:
                grids.append(merged)
            continue
        grids.append((rows, cols))
    grids.sort(key=lambda grid: (grid[0][0].at, grid[1][0].at) if isinstance(grid, tuple)
               else (grid.rows[0], grid.columns[0]))
    return grids, incomplete


def erase(image, grids):
    """Remove only accepted grid rules before passing the page to OCR."""
    from PIL import ImageDraw

    cleaned = image.copy()
    draw = ImageDraw.Draw(cleaned)
    for grid in grids:
        rows, cols = grid if isinstance(grid, tuple) else grid.rules
        for axis, rules in enumerate((rows, cols)):
            for rule in rules:
                x0, y0, x1, y1 = rule.start, rule.first - 1, rule.end, rule.last + 1
                draw.rectangle((y0, x0, y1, x1) if axis else (x0, y0, x1, y1), fill=255)
    return cleaned


def normalized_box(box, size):
    width, height = size
    return [round(value / (width if index % 2 == 0 else height), 5) for index, value in enumerate(box)]


def reading(words: list[Word]) -> str:
    lines = defaultdict(list)
    for word in words:
        lines[word.line].append(word.text)
    return "\n".join(" ".join(line) for line in lines.values())


def cells(grid, words: list[Word], size) -> tuple[list[list[str]], list[list[dict]], int]:
    """Assign a word only when most of its area lies inside one cell."""
    from bisect import bisect_right

    xs = [rule.at for rule in grid[1]]
    ys = [rule.at for rule in grid[0]]
    assigned = defaultdict(list)
    ambiguous = 0
    for word in words:
        x0, y0, x1, y1 = word.box
        x = bisect_right(xs, (x0 + x1) / 2) - 1
        y = bisect_right(ys, (y0 + y1) / 2) - 1
        if not (0 <= y < len(ys) - 1 and 0 <= x < len(xs) - 1):
            continue
        overlap = (min(x1, xs[x + 1]) - max(x0, xs[x])) * (min(y1, ys[y + 1]) - max(y0, ys[y]))
        if overlap < 0.8 * (x1 - x0) * (y1 - y0):
            ambiguous += 1
            continue
        assigned[(y, x)].append(word)
    values, locations = [], []
    for y in range(len(ys) - 1):
        row, row_locations = [], []
        for x in range(len(xs) - 1):
            items = sorted(assigned[(y, x)], key=lambda item: (item.line, item.box[0]))
            row.append(reading(items))
            confidence = round(sum(word.confidence for word in items) / len(items), 1) if items else None
            row_locations.append({"bbox": normalized_box((xs[x], ys[y], xs[x + 1], ys[y + 1]), size),
                                  "mean_word_confidence": confidence})
        values.append(row)
        locations.append(row_locations)
    return values, locations, ambiguous
