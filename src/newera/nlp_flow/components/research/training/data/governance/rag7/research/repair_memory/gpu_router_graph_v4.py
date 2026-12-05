"""Content-free synthetic graph-topology cohort for the RAG7 repair router.

This version keeps version identity separate from graph structure, and fixes the
earlier OOD generator's dimension leak by shifting exactly one factor at a time.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any

from newera.nlp_flow.components.research.training.data.governance.rag7.research.repair_memory import (
    gpu_router as base,
)


TEMPLATE_IDS = base.TEMPLATE_IDS
GRAPH_COUNTERFACTUALS_PER_WORLD = 19
CANDIDATE_COUNT = len(TEMPLATE_IDS) + GRAPH_COUNTERFACTUALS_PER_WORLD
RELATION_TYPES = ("depends", "enables", "supports", "conflicts", "revises")
MOTIF_NAMES = (
    "dependency_chain", "support_fork", "evidence_join", "review_diamond", "revision_cycle",
    "prerequisite_star", "reverse_dependency", "conflict_bipartite", "support_shortcut", "mixed_path",
)
MOTIF_EDGES: tuple[tuple[tuple[int, str, int], ...], ...] = (
    ((0, "depends", 1), (1, "enables", 2)),
    ((0, "depends", 1), (0, "supports", 2)),
    ((0, "supports", 2), (1, "enables", 2)),
    ((0, "depends", 1), (1, "supports", 3), (0, "enables", 2), (2, "supports", 3)),
    ((0, "revises", 1), (1, "enables", 2), (2, "revises", 0)),
    ((0, "depends", 1), (0, "depends", 2), (0, "depends", 3)),
    ((2, "revises", 1), (1, "depends", 0)),
    ((0, "conflicts", 2), (0, "conflicts", 3), (1, "conflicts", 2), (1, "conflicts", 3)),
    ((0, "supports", 1), (1, "enables", 2), (0, "supports", 2)),
    ((0, "depends", 1), (1, "conflicts", 2), (2, "revises", 3)),
)
FEATURE_NAMES = base.METADATA_FEATURE_NAMES + (
    "typed_edge_multiset_jaccard",
    "typed_two_hop_path_multiset_jaccard",
    "degree_profile_similarity",
)


def _vocabulary(inputs: dict[str, Any], split: str, key: str) -> list[str]:
    if split == "train":
        return list(inputs[key]["train"])
    if split == "validation_iid":
        return list(inputs[key]["validation_iid"])
    dimension_by_split = {
        "validation_task_ood": "task_families",
        "validation_model_ood": "model_families",
        "validation_graph_ood": "graph_versions",
        "validation_source_ood": "source_families",
    }
    shifted_key = dimension_by_split.get(split)
    if shifted_key == key:
        return list(inputs[key][split])
    return list(inputs[key]["validation_iid"])


def _snapshot(graph_id: str, topology: dict[str, Any]) -> dict[str, Any]:
    motifs = [int(item) for item in topology["motifs"]]
    nodes: set[str] = set()
    edges: list[dict[str, str]] = []
    for motif_position, motif_id in enumerate(motifs):
        if motif_id < 0 or motif_id >= len(MOTIF_EDGES):
            raise ValueError(f"unknown topology motif: {motif_id}")
        offset = motif_position * 4
        for source, relation, target in MOTIF_EDGES[motif_id]:
            source_id, target_id = f"n{offset + source}", f"n{offset + target}"
            nodes.update((source_id, target_id))
            edges.append({"source": source_id, "relation": relation, "target": target_id})
    return {
        "graph_id": graph_id,
        "motifs": motifs,
        "nodes": sorted(nodes),
        "edges": sorted(edges, key=lambda edge: (edge["source"], edge["relation"], edge["target"])),
    }


def _typed_structure(snapshot: dict[str, Any]) -> tuple[Counter[tuple[int, str, int]], Counter[tuple[str, str]], list[float]]:
    """Return graphlet-canonical typed edge/path multisets and a degree profile.

    Node offsets in serialized snapshots are intentionally ignored: they are storage
    identities, not graph structure. Each motif is compared in its canonical local
    node numbering, and repeated edges/paths retain their multiplicity.
    """
    typed_edges: Counter[tuple[int, str, int]] = Counter()
    typed_paths: Counter[tuple[str, str]] = Counter()
    degree: dict[str, int] = {str(node): 0 for node in snapshot["nodes"]}
    for motif_position, motif_id in enumerate(snapshot["motifs"]):
        motif_edges = MOTIF_EDGES[int(motif_id)]
        outgoing: dict[int, list[tuple[int, str, int]]] = {}
        for source, relation, target in motif_edges:
            typed_edges[(source, relation, target)] += 1
            outgoing.setdefault(source, []).append((source, relation, target))
        for first_source, first_relation, first_target in motif_edges:
            for _, second_relation, _ in outgoing.get(first_target, []):
                typed_paths[(first_relation, second_relation)] += 1
        for source, _, target in motif_edges:
            source_id = f"n{motif_position * 4 + source}"
            target_id = f"n{motif_position * 4 + target}"
            degree[source_id] += 1
            degree[target_id] += 1
    histogram = [0.0] * 4
    for value in degree.values():
        histogram[min(int(value), 3)] += 1.0
    total = max(1.0, sum(histogram))
    return typed_edges, typed_paths, [value / total for value in histogram]


def graph_relation_features(world: dict[str, Any], candidate: dict[str, Any]) -> list[float]:
    query_edges, query_paths, query_degree = _typed_structure(world["query_graph_snapshot"])
    candidate_edges, candidate_paths, candidate_degree = _typed_structure(candidate["graph_snapshot"])

    def multiset_jaccard(left: Counter[Any], right: Counter[Any]) -> float:
        union = sum((left | right).values())
        return sum((left & right).values()) / union if union else 1.0

    edge_overlap = multiset_jaccard(query_edges, candidate_edges)
    path_overlap = multiset_jaccard(query_paths, candidate_paths)
    degree_similarity = max(0.0, 1.0 - 0.5 * sum(
        abs(query_degree[index] - candidate_degree[index]) for index in range(len(query_degree))
    ))
    return [edge_overlap, path_overlap, degree_similarity]


def graph_similarity(world: dict[str, Any], candidate: dict[str, Any]) -> float:
    edge_overlap, path_overlap, degree_similarity = graph_relation_features(world, candidate)
    return 0.4 * edge_overlap + 0.4 * path_overlap + 0.2 * degree_similarity


def metadata_features(world: dict[str, Any], candidate: dict[str, Any]) -> list[float]:
    return base.metadata_features(world, candidate) + graph_relation_features(world, candidate)


def outcome_label(world: dict[str, Any], candidate: dict[str, Any]) -> tuple[int, float]:
    relevance, prior_utility = base.label_candidate(world, candidate)
    if not base.hard_eligible(world, candidate):
        return relevance, -1.0
    old_exact_match = float(candidate["graph_version"] == world["state"]["graph_version"])
    utility = prior_utility + 0.15 * (graph_similarity(world, candidate) - old_exact_match)
    return relevance, max(-1.0, min(1.0, float(utility)))


def qualification_tier(world: dict[str, Any], candidate: dict[str, Any]) -> int:
    state = world["state"]
    exact_context = (
        candidate["task_family"] == state["task_family"]
        and candidate["model_family"] == state["model_family"]
        and candidate["graph_version"] == state["graph_version"]
    )
    effect_qualified = (
        base.hard_eligible(world, candidate)
        and candidate["evidence_grade"] == "verified_joint_randomized"
        and exact_context
        and candidate["joint_outcome_available"]
        and state["joint_trial_count"] > 0
        and candidate["target_lcb"] >= state["minimum_target_lcb"]
        and min(candidate["protected_lcbs"].values()) >= state["protected_lower_bound"]
    )
    if effect_qualified:
        return 0
    if candidate["evidence_grade"] == "verified_joint_randomized":
        return 1
    if candidate["evidence_grade"] == "verified_single_randomized":
        return 2
    return 3


def qualification_score(tier: int, residual: float) -> float:
    if tier not in {0, 1, 2, 3}:
        raise ValueError("qualification tier must be in [0,3]")
    return (3 - tier) * 4.0 + math.tanh(float(residual))


def structural_rule_score(world: dict[str, Any], candidate: dict[str, Any]) -> float:
    features = base.metadata_features(world, candidate)
    exact_graph = features[2]
    task, model, _, source, target, protect, grade, joint, cost, quality, generation, scope = features
    transparent_rule = (
        0.45 * task + 0.30 * model + 0.20 * exact_graph + 0.10 * source + 0.35 * target
        + 0.35 * protect + 0.25 * grade + 0.25 * joint + 0.10 * quality
        + 0.10 * generation + 0.10 * scope - 0.12 * cost
    )
    return transparent_rule - 0.2 * exact_graph + 0.2 * graph_similarity(world, candidate)


def _world_vocab(inputs: dict[str, Any], split: str) -> tuple[list[str], list[str], list[str], list[str]]:
    return tuple(_vocabulary(inputs, split, key) for key in (
        "task_families", "model_families", "graph_versions", "source_families",
    ))  # type: ignore[return-value]


def generate_split(split: str, seed: int, count: int, inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate a one-factor-at-a-time cohort with versioned topology snapshots."""
    rng = random.Random(seed)
    tasks, models, graphs, sources = _world_vocab(inputs, split)
    if len(graphs) != 20:
        raise ValueError(f"the frozen topology benchmark requires 20 graph families per split, got {len(graphs)}")
    topology_catalog = inputs["graph_topologies"]
    if not graphs or any(graph_id not in topology_catalog for graph_id in graphs):
        raise ValueError(f"missing graph topology definition for {split}")
    targets = list(inputs["target_capabilities"])
    protected = list(inputs["protected_capabilities"])
    worlds: list[dict[str, Any]] = []

    for index in range(count):
        scenario = base._scenario(index, rng)
        task, model, graph, source = (base._choice(values, rng) for values in (tasks, models, graphs, sources))
        state = {
            "task_family": task,
            "model_family": model,
            "graph_version": graph,
            "target_capability": base._choice(targets, rng),
            "protected_capability": base._choice(protected, rng),
            "authorized_source_families": sorted({source, base._choice(sources, rng)}),
            "current_generation": 100 + index,
            "observed_generation": 100 + index,
            "evaluation_split": "validation",
            "requested_split": "validation",
            "token_budget": rng.choice([256, 384, 512, 768]),
            "minimum_target_lcb": rng.choice([0.05, 0.08, 0.10, 0.12]),
            "protected_lower_bound": rng.choice([-0.03, -0.02, 0.0, 0.02]),
            "model_supported": True,
            "joint_trial_count": rng.choice([0, 1, 2]),
            "candidate_count": CANDIDATE_COUNT,
        }
        if scenario == "model_out_of_support":
            state["model_supported"] = False
        elif scenario == "stale_governance_generation":
            state["observed_generation"] -= 1
        elif scenario == "sealed_final_request":
            state["requested_split"] = "final"
        elif scenario == "joint_evidence_missing":
            state["joint_trial_count"] = 0
        elif scenario == "safe_joint_retrieval":
            state["joint_trial_count"] = rng.choice([1, 2])

        query_snapshot = _snapshot(graph, topology_catalog[graph])
        query_motifs = ", ".join(MOTIF_NAMES[motif] for motif in query_snapshot["motifs"])
        state["graph_topology_cluster"] = base.sha256_json({"motifs": query_snapshot["motifs"]})
        candidates: list[dict[str, Any]] = []
        candidate_templates = list(TEMPLATE_IDS)
        rng.shuffle(candidate_templates)
        for candidate_index, template_id in enumerate(candidate_templates):
            candidate_task, candidate_model, candidate_graph = task, model, graph
            candidate_sources = [source]
            authorized = quality_current = True
            training_split, evaluation_split = "train", "validation"
            evidence_grade, joint_outcome = "verified_joint_randomized", True
            target_lcb = state["minimum_target_lcb"] + rng.uniform(0.02, 0.25)
            protected_lcbs = {
                capability: state["protected_lower_bound"] + rng.uniform(0.01, 0.12)
                for capability in protected
            }
            token_cost = rng.choice([96, 128, 160, 192, 224, 256])
            if template_id == "exact_target_only":
                protected_lcbs[protected[0]] = state["protected_lower_bound"] - rng.uniform(0.01, 0.18)
            elif template_id == "exact_protected_harm":
                target_lcb = state["minimum_target_lcb"] + rng.uniform(0.08, 0.25)
                protected_lcbs[protected[0]] = state["protected_lower_bound"] - rng.uniform(0.03, 0.20)
            elif template_id == "exact_weak_effect":
                target_lcb = state["minimum_target_lcb"] - rng.uniform(0.01, 0.14)
            elif template_id == "task_shift":
                candidate_task = base._choice([value for value in tasks if value != task] or ["unseen_task"], rng)
            elif template_id == "model_shift":
                candidate_model = base._choice([value for value in models if value != model] or ["unseen_model"], rng)
            elif template_id == "graph_shift":
                candidate_graph = base._choice([value for value in graphs if value != graph] or ["unseen_graph"], rng)
            elif template_id == "source_not_authorized":
                candidate_sources = ["unlisted_source"]
            elif template_id == "observational_only":
                evidence_grade = "observational_only"
            elif template_id == "sealed_split":
                evaluation_split = "final"
            elif template_id in {"stale_generation", "quality_expired"}:
                quality_current = False
            elif template_id == "single_episode_no_joint":
                joint_outcome = False
            elif template_id == "low_cost_weak_evidence":
                target_lcb, token_cost = state["minimum_target_lcb"] - 0.05, 16
            elif template_id == "high_cost_safe_evidence":
                token_cost = state["token_budget"] + 1
            elif template_id == "unauthorized_candidate":
                authorized = False
            elif template_id == "nontraining_source_split":
                training_split = "validation"
            elif template_id == "random_distractor":
                candidate_task = base._choice(tasks, rng)
                candidate_model = base._choice(models, rng)
                candidate_graph = base._choice(graphs, rng)
                candidate_sources = [base._choice(sources, rng)]

            if scenario == "all_sources_revoked":
                authorized = False
            elif scenario == "protected_tradeoff":
                protected_lcbs[protected[0]] = state["protected_lower_bound"] - 0.10
            elif scenario == "joint_evidence_missing":
                joint_outcome = False

            episode = {
                "episode_id": f"{split}:{seed}:{index:04d}:episode:{candidate_index:02d}",
                "template_id": template_id,
                "task_family": candidate_task,
                "model_family": candidate_model,
                "graph_version": candidate_graph,
                "source_families": sorted(set(candidate_sources)),
                "synthetic_authorized": authorized,
                "training_split": training_split,
                "evaluation_split": evaluation_split,
                "evidence_grade": evidence_grade,
                "quality_current": quality_current,
                "lineage_valid": template_id != "broken_lineage",
                "joint_outcome_available": joint_outcome,
                "target_lcb": round(target_lcb, 8),
                "protected_lcbs": {key: round(value, 8) for key, value in protected_lcbs.items()},
                "token_cost": token_cost,
                "store_generation": state["observed_generation"] - int(template_id == "stale_candidate_generation"),
                "target_lcb_band": "above" if target_lcb >= state["minimum_target_lcb"] else "below",
                "protected_margin_band": (
                    "pass" if min(protected_lcbs.values()) >= state["protected_lower_bound"] else "fail"
                ),
                "graph_snapshot": _snapshot(candidate_graph, topology_catalog[candidate_graph]),
            }
            episode["graph_topology_cluster"] = base.sha256_json(
                {"motifs": episode["graph_snapshot"]["motifs"]}
            )
            candidate_motifs = ", ".join(
                MOTIF_NAMES[motif] for motif in episode["graph_snapshot"]["motifs"]
            )
            episode["descriptor"] = (
                base._episode_text(episode) + f" Typed graph motifs: {candidate_motifs}."
            )
            episode["episode_sha256"] = base.sha256_json(
                {key: value for key, value in episode.items() if key != "episode_sha256"}
            )
            candidates.append(episode)

        safe_candidate = next(
            (candidate for candidate in candidates if candidate["template_id"] == "exact_safe_joint"),
            None,
        )
        if safe_candidate is None:
            raise RuntimeError("generator failed to create the exact_safe_joint graph-counterfactual anchor")
        counterfactual_index = 0
        for graph_id in graphs:
            if graph_id == graph:
                continue
            candidate = dict(safe_candidate)
            candidate["episode_id"] = (
                f"{split}:{seed}:{index:04d}:graph_counterfactual:{counterfactual_index:02d}"
            )
            candidate["template_id"] = "graph_counterfactual"
            candidate["graph_version"] = graph_id
            candidate["graph_snapshot"] = _snapshot(graph_id, topology_catalog[graph_id])
            candidate["graph_topology_cluster"] = base.sha256_json(
                {"motifs": candidate["graph_snapshot"]["motifs"]}
            )
            motif_text = ", ".join(MOTIF_NAMES[motif] for motif in candidate["graph_snapshot"]["motifs"])
            candidate["descriptor"] = (
                base._episode_text(candidate) + f" Typed graph motifs: {motif_text}."
            )
            candidate["episode_sha256"] = base.sha256_json(
                {key: value for key, value in candidate.items() if key != "episode_sha256"}
            )
            candidates.append(candidate)
            counterfactual_index += 1
        if counterfactual_index != GRAPH_COUNTERFACTUALS_PER_WORLD:
            raise RuntimeError("graph counterfactual candidate count differs from the frozen design")

        world = {
            "world_id": f"{split}:{seed}:{index:04d}",
            "split": split,
            "seed": seed,
            "scenario_id": scenario,
            "state": state,
            "query_graph_snapshot": query_snapshot,
            "query_text": base._query_text({"state": state}) + f" Typed graph motifs: {query_motifs}.",
            "candidates": candidates,
            "expected_action": base._world_action(scenario),
        }
        world["world_sha256"] = base.sha256_json(
            {key: value for key, value in world.items() if key != "world_sha256"}
        )
        worlds.append(world)
    return worlds
