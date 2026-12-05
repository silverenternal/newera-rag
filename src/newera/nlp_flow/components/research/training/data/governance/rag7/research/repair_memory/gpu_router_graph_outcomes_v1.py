"""Synthetic repair episodes scored from paired randomized outcomes.

This cohort separates graph retrieval features from the outcome-generating
mechanism. The simulator propagates a candidate intervention through typed
capability relations, then estimates target and protected effects from matched
randomized pairs. It does not consume graph-similarity feature values.
"""
from __future__ import annotations

import random
import statistics
from typing import Any

from newera.nlp_flow.components.research.training.data.governance.rag7.research.repair_memory import (
    gpu_router_graph_v4 as structure,
)

base = structure.base
MOTIF_EDGES = structure.MOTIF_EDGES
RELATIONS = ("depends", "enables", "supports", "conflicts", "revises")
PROTECTED_CAPABILITIES = ("regression_control", "security_safety")
PATH_FEATURE_NAMES = tuple(
    [f"target_direct_path:{relation}" for relation in RELATIONS]
    + [f"target_two_hop_path:{first}:{second}" for first in RELATIONS for second in RELATIONS]
    + [f"protected_{capability}_direct_path:{relation}"
       for capability in PROTECTED_CAPABILITIES for relation in RELATIONS]
    + [f"protected_{capability}_two_hop_path:{first}:{second}"
       for capability in PROTECTED_CAPABILITIES for first in RELATIONS for second in RELATIONS]
)
FEATURE_NAMES = structure.FEATURE_NAMES + PATH_FEATURE_NAMES
TEMPLATE_IDS = structure.TEMPLATE_IDS
CANDIDATE_COUNT = structure.CANDIDATE_COUNT
TARGET_UTILITY_WEIGHT = 0.75
PROTECTED_UTILITY_WEIGHT = 0.25


def _edge_path_effect(snapshot: dict[str, Any], source: int, target: int, contract: dict[str, Any]) -> float:
    relation_effect = contract["relation_effect"]
    two_hop_scale = float(contract["two_hop_scale"])
    per_motif: list[float] = []
    for motif_id in snapshot["motifs"]:
        edges = MOTIF_EDGES[int(motif_id)]
        direct = sum(float(relation_effect[r]) for left, r, right in edges if left == source and right == target)
        two_hop = 0.0
        for first_source, first_relation, middle in edges:
            if first_source != source:
                continue
            for second_source, second_relation, second_target in edges:
                if second_source == middle and second_target == target:
                    two_hop += float(relation_effect[first_relation]) * float(relation_effect[second_relation])
        per_motif.append(direct + two_hop_scale * two_hop)
    return statistics.fmean(per_motif) if per_motif else 0.0


def _paired_effects(world: dict[str, Any], candidate: dict[str, Any], inputs: dict[str, Any]) -> dict[str, float]:
    contract = inputs["randomized_outcome_contract"]
    node_maps = contract["capability_node_map"]
    source_node = int(node_maps["task_family"][candidate["task_family"]])
    target_node = int(node_maps["target_capability"][world["state"]["target_capability"]])
    candidate_graph = candidate["graph_snapshot"]
    query_graph = world["query_graph_snapshot"]
    target_path = 0.5 * (
        _edge_path_effect(candidate_graph, source_node, target_node, contract)
        + _edge_path_effect(query_graph, source_node, target_node, contract)
    )
    source_reliability = float(contract["source_reliability"].get(candidate["source_families"][0], 1.0))
    target_effect = float(contract["target_effect_intercept"]) + source_reliability * target_path
    protected_effects: dict[str, float] = {}
    for capability in candidate["protected_lcbs"]:
        protected_node = int(node_maps["protected_capability"][capability])
        protected_path = 0.5 * (
            _edge_path_effect(candidate_graph, source_node, protected_node, contract)
            + _edge_path_effect(query_graph, source_node, protected_node, contract)
        )
        protected_effects[capability] = (
            float(contract["protected_effect_intercept"]) + source_reliability * protected_path
        )
    return {"target": target_effect, **{f"protected:{key}": value for key, value in protected_effects.items()}}


def _simulate_randomized_pairs(
    world: dict[str, Any], candidate: dict[str, Any], inputs: dict[str, Any]
) -> list[dict[str, Any]]:
    contract = inputs["randomized_outcome_contract"]
    effects = _paired_effects(world, candidate, inputs)
    identity = {"world_id": world["world_id"], "episode_id": candidate["episode_id"],
                "seed_salt": int(contract["randomization_seed_salt"])}
    rng = random.Random(int(base.sha256_json(identity)[:16], 16))
    pairs: list[dict[str, Any]] = []
    sigma = float(contract["measurement_noise_sd"])
    baseline = float(contract["outcome_baseline"])
    for pair_id in range(int(contract["matched_pair_count"])):
        treatment_first = bool(rng.getrandbits(1))
        treatment = {"target": baseline + effects["target"] + rng.gauss(0.0, sigma)}
        control = {"target": baseline + rng.gauss(0.0, sigma)}
        for key, value in effects.items():
            if not key.startswith("protected:"):
                continue
            capability = key.split(":", 1)[1]
            treatment[capability] = baseline + value + rng.gauss(0.0, sigma)
            control[capability] = baseline + rng.gauss(0.0, sigma)
        first, second = (treatment, control) if treatment_first else (control, treatment)
        pairs.append({
            "pair_id": pair_id,
            "randomized_order": ["treatment", "control"] if treatment_first else ["control", "treatment"],
            "first_outcome": first,
            "second_outcome": second,
        })
    return pairs


def summarize_randomized_pairs(pairs: list[dict[str, Any]], inputs: dict[str, Any]) -> dict[str, Any]:
    if len(pairs) < 2:
        raise ValueError("paired randomized outcome estimate requires at least two pairs")
    z_value = float(inputs["randomized_outcome_contract"]["confidence_z"])
    outcome_fields = sorted(set(pairs[0]["first_outcome"]) - {"target"})
    deltas: dict[str, list[float]] = {"target": []}
    deltas.update({field: [] for field in outcome_fields})
    for pair in pairs:
        first, second = pair["first_outcome"], pair["second_outcome"]
        treatment, control = (first, second) if pair["randomized_order"] == ["treatment", "control"] else (second, first)
        for field in deltas:
            deltas[field].append(float(treatment[field]) - float(control[field]))
    estimates: dict[str, dict[str, float]] = {}
    for field, values in deltas.items():
        mean = statistics.fmean(values)
        standard_error = statistics.stdev(values) / len(values) ** 0.5
        estimates[field] = {
            "mean_delta": mean,
            "standard_error": standard_error,
            "lower_95": mean - z_value * standard_error,
            "upper_95": mean + z_value * standard_error,
        }
    return {"paired_n": len(pairs), "estimates": estimates}


def outcome_label(world: dict[str, Any], candidate: dict[str, Any]) -> tuple[int, float]:
    relevance, _ = base.label_candidate(world, candidate)
    if not base.hard_eligible(world, candidate):
        return int(relevance), -1.0
    summary = candidate.get("randomized_outcome_summary")
    if not summary:
        raise ValueError("eligible episode is missing randomized outcome evidence")
    estimates = summary["estimates"]
    target_lcb = float(estimates["target"]["lower_95"])
    protected_lcbs = [float(value["lower_95"]) for key, value in estimates.items() if key != "target"]
    worst_protected_lcb = min(protected_lcbs) if protected_lcbs else 0.0
    cost_fraction = candidate["token_cost"] / max(world["state"]["token_budget"], 1)
    utility = TARGET_UTILITY_WEIGHT * target_lcb + PROTECTED_UTILITY_WEIGHT * worst_protected_lcb - 0.05 * cost_fraction
    return int(relevance), max(-1.0, min(1.0, utility))


def _typed_anchored_path_counts(snapshot: dict[str, Any], source: int, target: int) -> list[float]:
    per_motif: list[list[float]] = []
    relation_index = {relation: index for index, relation in enumerate(RELATIONS)}
    for motif_id in snapshot["motifs"]:
        edges = MOTIF_EDGES[int(motif_id)]
        counts = [0.0] * (len(RELATIONS) + len(RELATIONS) ** 2)
        for left, relation, right in edges:
            if left == source and right == target:
                counts[relation_index[relation]] += 1.0
        for left, first_relation, middle in edges:
            if left != source:
                continue
            for second_left, second_relation, right in edges:
                if second_left == middle and right == target:
                    pair_index = len(RELATIONS) + relation_index[first_relation] * len(RELATIONS) \
                        + relation_index[second_relation]
                    counts[pair_index] += 1.0
        per_motif.append(counts)
    if not per_motif:
        return [0.0] * (len(RELATIONS) + len(RELATIONS) ** 2)
    return [statistics.fmean(values) for values in zip(*per_motif, strict=True)]


def anchored_path_features(
    world: dict[str, Any], candidate: dict[str, Any], inputs: dict[str, Any]
) -> list[float]:
    node_maps = inputs["randomized_outcome_contract"]["capability_node_map"]
    source = int(node_maps["task_family"][candidate["task_family"]])
    target = int(node_maps["target_capability"][world["state"]["target_capability"]])
    snapshots = (world["query_graph_snapshot"], candidate["graph_snapshot"])
    path_width = len(RELATIONS) + len(RELATIONS) ** 2
    values = [
        statistics.fmean(vector[index] for vector in
                         [_typed_anchored_path_counts(snapshot, source, target) for snapshot in snapshots])
        for index in range(path_width)
    ]
    for capability in PROTECTED_CAPABILITIES:
        protected = int(node_maps["protected_capability"][capability])
        protected_vectors = [
            _typed_anchored_path_counts(snapshot, source, protected) for snapshot in snapshots
        ]
        values.extend(statistics.fmean(vector[index] for vector in protected_vectors)
                      for index in range(path_width))
    return values


def metadata_features(world: dict[str, Any], candidate: dict[str, Any], inputs: dict[str, Any]) -> list[float]:
    return (structure.metadata_features(world, candidate)
            + anchored_path_features(world, candidate, inputs))


def generate_split(split: str, seed: int, count: int, inputs: dict[str, Any]) -> list[dict[str, Any]]:
    worlds = structure.generate_split(split, seed, count, inputs)
    for world in worlds:
        for candidate in world["candidates"]:
            if base.hard_eligible(world, candidate):
                pairs = _simulate_randomized_pairs(world, candidate, inputs)
                candidate["randomized_pair_outcomes"] = pairs
                candidate["randomized_outcome_summary"] = summarize_randomized_pairs(pairs, inputs)
            else:
                candidate["randomized_pair_outcomes"] = []
                candidate["randomized_outcome_summary"] = None
            candidate["episode_sha256"] = base.sha256_json(
                {key: value for key, value in candidate.items() if key != "episode_sha256"}
            )
        world["world_sha256"] = base.sha256_json(
            {key: value for key, value in world.items() if key != "world_sha256"}
        )
    return worlds


graph_relation_features = structure.graph_relation_features
graph_similarity = structure.graph_similarity
qualification_tier = structure.qualification_tier
qualification_score = structure.qualification_score
structural_rule_score = structure.structural_rule_score
