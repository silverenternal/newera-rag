"""Exact dependency-scoped invalidation with an independently coded closure oracle."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ChangeImpactGraph:
    """Directed dependency graph; edges point from changed input to dependent output."""

    edges: tuple[tuple[str, str], ...]
    node_kinds: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        seen: set[tuple[str, str]] = set()
        for source, target in self.edges:
            if not source or not target or source == target or (source, target) in seen:
                raise ValueError("dependency edges must be unique, directed, and non-self-referential")
            seen.add((source, target))
        known = dict(self.node_kinds)
        if len(known) != len(self.node_kinds) or any(not key or not value for key, value in known.items()):
            raise ValueError("node kinds must be unique nonempty pairs")
        for source, target in self.edges:
            if known and (source not in known or target not in known):
                raise ValueError("every dependency edge endpoint needs a declared node type")

    def descendants(self, changed: Iterable[str]) -> set[str]:
        adjacency: dict[str, list[str]] = defaultdict(list)
        for source, target in self.edges:
            adjacency[source].append(target)
        seen = set(changed)
        queue = deque(sorted(seen))
        while queue:
            source = queue.popleft()
            for target in adjacency.get(source, ()):
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
        return seen


def independent_full_closure(changed: Iterable[str], edges: Iterable[tuple[str, str]]) -> set[str]:
    """Relational fixed-point oracle; intentionally does not call graph traversal code."""
    relation = set(edges)
    reached = set(changed)
    while True:
        expanded = reached | {target for source, target in relation if source in reached}
        if expanded == reached:
            return reached
        reached = expanded


def compare_incremental_with_oracle(graph: ChangeImpactGraph,
                                    changed: Iterable[str]) -> dict[str, object]:
    seeds = set(changed)
    actual = graph.descendants(seeds)
    expected = independent_full_closure(seeds, graph.edges)
    return {
        "precision": len(actual & expected) / max(len(actual), 1),
        "recall": len(actual & expected) / max(len(expected), 1),
        "actual": sorted(actual),
        "oracle": sorted(expected),
        "false_positive": sorted(actual - expected),
        "false_negative": sorted(expected - actual),
        "exact": actual == expected,
    }


def schema_valid_randomized_edges(edges: list[tuple[str, str, str]],
                                  node_types: dict[str, str], *, seed: int) -> list[tuple[str, str, str]]:
    """Rewire only declared same-domain/range predicates; preserve relation-degree counts."""
    import random

    if seed < 0:
        raise ValueError("randomization seed must be nonnegative")
    rng = random.Random(seed)
    grouped: dict[tuple[str, str, str], list[tuple[str, str, str]]] = defaultdict(list)
    for edge in edges:
        if len(edge) != 3:
            raise ValueError("typed edges are subject, predicate, object triples")
        source, predicate, target = edge
        if source not in node_types or target not in node_types:
            raise ValueError("randomization input contains an unknown node")
        if source == target:
            raise ValueError("randomization input contains a self-loop")
        grouped[(predicate, node_types[source], node_types[target])].append(edge)
    output: list[tuple[str, str, str]] = []
    for (predicate, source_type, target_type), rows in sorted(grouped.items()):
        pairs = [(row[0], row[2]) for row in rows]
        if len(set(pairs)) != len(pairs):
            raise ValueError("randomization input contains duplicate typed edges")
        pair_set = set(pairs)
        # A 2-switch preserves each source and target degree while changing only endpoints.
        attempts = max(64, len(pairs) * len(pairs) * 16)
        for _ in range(attempts):
            if len(pairs) < 2:
                break
            left, right = rng.sample(range(len(pairs)), 2)
            source_left, target_left = pairs[left]
            source_right, target_right = pairs[right]
            if source_left == source_right or target_left == target_right:
                continue
            replacements = ((source_left, target_right), (source_right, target_left))
            if (any(source == target for source, target in replacements)
                    or any(pair in pair_set - {pairs[left], pairs[right]} for pair in replacements)):
                continue
            pair_set.remove(pairs[left])
            pair_set.remove(pairs[right])
            pairs[left], pairs[right] = replacements
            pair_set.update(replacements)
        rewired = [(source, predicate, target) for source, target in pairs]
        if any(node_types[source] != source_type or node_types[target] != target_type
               for source, _predicate, target in rewired):
            raise RuntimeError("random edge control violated the typed graph schema")
        output.extend(rewired)
    return sorted(output)


def validate_typed_graph(edges: Iterable[tuple[str, str, str]],
                         node_types: dict[str, str],
                         domains: dict[str, tuple[str, str]]) -> list[str]:
    errors = []
    seen = set()
    for edge in edges:
        if len(edge) != 3:
            errors.append("edge_arity")
            continue
        source, predicate, target = edge
        if edge in seen:
            errors.append("duplicate_edge")
        seen.add(edge)
        domain_range = domains.get(predicate)
        if domain_range is None:
            errors.append("unknown_predicate")
            continue
        if source not in node_types or target not in node_types:
            errors.append("unknown_endpoint")
            continue
        if (node_types[source], node_types[target]) != domain_range:
            errors.append("domain_range_violation")
        if source == target:
            errors.append("self_loop")
    return errors
