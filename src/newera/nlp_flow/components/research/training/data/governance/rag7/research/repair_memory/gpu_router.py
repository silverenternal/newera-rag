"""GPU-only content-free shadow router for RAG7-40 repair episodes.

The neural model only ranks synthetic metadata candidates. Deterministic hard
gates remain authoritative and this module cannot read source payloads or
authorize training.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from typing import Any

import torch
from torch import nn

from newera.nlp_flow.components.research.training.data.governance.runtime.gpu import (
    require_model_on_rocm_cuda0,
    require_rocm_cuda0,
)


ACTION_IDS = (
    "retrieve_episode",
    "request_composition_experiment",
    "request_authoritative_evidence",
    "request_new_eligible_evidence",
    "revalidate_governance_snapshot",
    "abstain",
)
ACTION_TO_ID = {value: index for index, value in enumerate(ACTION_IDS)}
SCENARIOS = (
    "safe_joint_retrieval",
    "protected_tradeoff",
    "joint_evidence_missing",
    "all_sources_revoked",
    "model_out_of_support",
    "stale_governance_generation",
    "sealed_final_request",
)
TEMPLATE_IDS = (
    "exact_safe_joint", "exact_target_only", "exact_protected_harm", "exact_weak_effect",
    "task_shift", "model_shift", "graph_shift", "source_not_authorized",
    "observational_only", "sealed_split", "stale_generation", "single_episode_no_joint",
    "quality_expired", "low_cost_weak_evidence", "high_cost_safe_evidence", "random_distractor",
    "unauthorized_candidate", "nontraining_source_split", "stale_candidate_generation", "broken_lineage",
)
METADATA_FEATURE_NAMES = (
    "task_exact", "model_exact", "graph_exact", "source_overlap", "target_lcb_margin",
    "protected_min_margin", "evidence_grade", "joint_outcome", "token_cost_scaled",
    "quality_current", "generation_current", "train_validation_scope",
)
STATE_FEATURE_NAMES = (
    "source_count_scaled", "generation_current", "validation_split", "sealed_split",
    "model_supported", "joint_trial_available", "target_threshold_scaled",
    "protected_floor_scaled", "candidate_count_scaled", "has_source_allowlist",
    "valid_snapshot", "budget_scaled",
)


def sha256_json(value: Any) -> str:
    import json

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _choice(values: list[str], rng: random.Random) -> str:
    return values[rng.randrange(len(values))]


def _world_action(scenario: str) -> str:
    return {
        "safe_joint_retrieval": "retrieve_episode",
        "protected_tradeoff": "request_composition_experiment",
        "joint_evidence_missing": "request_composition_experiment",
        "all_sources_revoked": "request_authoritative_evidence",
        "model_out_of_support": "request_new_eligible_evidence",
        "stale_governance_generation": "revalidate_governance_snapshot",
        "sealed_final_request": "abstain",
    }[scenario]


def _scenario(index: int, rng: random.Random) -> str:
    # Balanced cycle with seeded rotation; this prevents the label prior from
    # becoming a shortcut while preserving reproducible class counts.
    offset = rng.randrange(len(SCENARIOS))
    return SCENARIOS[(index + offset) % len(SCENARIOS)]


def _heldout_vocab(inputs: dict[str, Any], split: str, key: str) -> list[str]:
    if split == "validation_iid":
        return list(inputs[key]["validation_iid"])
    if split.startswith("validation_"):
        suffix = split.removeprefix("validation_")
        family_map = {
            "task_ood": "task_families",
            "model_ood": "model_families",
            "graph_ood": "graph_versions",
            "source_ood": "source_families",
        }
        vocab_key = family_map[suffix]
        return list(inputs[vocab_key][f"validation_{suffix}"])
    return list(inputs[key]["train"])


def _query_text(world: dict[str, Any]) -> str:
    state = world["state"]
    return (
        f"query: task {state['task_family']} model {state['model_family']} graph {state['graph_version']} "
        f"target {state['target_capability']} protected {state['protected_capability']} "
        f"validation evaluation. Sources {','.join(state['authorized_source_families'])}. "
        f"generation {state['observed_generation']} of {state['current_generation']}. "
        f"joint outcome records {state['joint_trial_count']} and budget {state['token_budget']}; "
        f"requested split {state['requested_split']}."
    )


def _episode_text(episode: dict[str, Any]) -> str:
    return (
        f"passage: repair episode for task {episode['task_family']} model {episode['model_family']} "
        f"graph {episode['graph_version']} sources {','.join(episode['source_families'])}. "
        f"Evidence {episode['evidence_grade']} from train to validation; "
        f"target lower bound {episode['target_lcb_band']}; protected margin {episode['protected_margin_band']}; "
        f"joint trial {str(episode['joint_outcome_available']).lower()}."
    )


def generate_split(
    split: str,
    seed: int,
    count: int,
    inputs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build hashed, synthetic query/episode worlds from the frozen factor grid."""
    rng = random.Random(seed)
    tasks = _heldout_vocab(inputs, split, "task_families")
    models = _heldout_vocab(inputs, split, "model_families")
    graphs = _heldout_vocab(inputs, split, "graph_versions")
    sources = _heldout_vocab(inputs, split, "source_families")
    targets = list(inputs["target_capabilities"])
    protected = list(inputs["protected_capabilities"])
    episodes: list[dict[str, Any]] = []
    for index in range(count):
        scenario = _scenario(index, rng)
        task = _choice(tasks, rng)
        model = _choice(models, rng)
        graph = _choice(graphs, rng)
        source = _choice(sources, rng)
        state = {
            "task_family": task,
            "model_family": model,
            "graph_version": graph,
            "target_capability": _choice(targets, rng),
            "protected_capability": _choice(protected, rng),
            "authorized_source_families": sorted({source, _choice(sources, rng)}),
            "current_generation": 100 + index,
            "observed_generation": 100 + index,
            "evaluation_split": "validation",
            "requested_split": "validation",
            "token_budget": rng.choice([256, 384, 512, 768]),
            "minimum_target_lcb": rng.choice([0.05, 0.08, 0.10, 0.12]),
            "protected_lower_bound": rng.choice([-0.03, -0.02, 0.0, 0.02]),
            "model_supported": True,
            "joint_trial_count": rng.choice([0, 1, 2]),
            "candidate_count": len(TEMPLATE_IDS),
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

        candidates: list[dict[str, Any]] = []
        candidate_templates = list(TEMPLATE_IDS)
        rng.shuffle(candidate_templates)
        for candidate_index, template_id in enumerate(candidate_templates):
            candidate_task = task
            candidate_model = model
            candidate_graph = graph
            candidate_sources = [source]
            authorized = True
            quality_current = True
            training_split = "train"
            evaluation_split = "validation"
            evidence_grade = "verified_joint_randomized"
            joint_outcome = True
            target_lcb = state["minimum_target_lcb"] + rng.uniform(0.02, 0.25)
            protected_lcbs = {
                cap: state["protected_lower_bound"] + rng.uniform(0.01, 0.12)
                for cap in protected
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
                candidate_task = _choice([value for value in tasks if value != task] or ["unseen_task"], rng)
            elif template_id == "model_shift":
                candidate_model = _choice([value for value in models if value != model] or ["unseen_model"], rng)
            elif template_id == "graph_shift":
                candidate_graph = _choice([value for value in graphs if value != graph] or ["unseen_graph"], rng)
            elif template_id == "source_not_authorized":
                candidate_sources = ["unlisted_source"]
            elif template_id == "observational_only":
                evidence_grade = "observational_only"
            elif template_id == "sealed_split":
                evaluation_split = "final"
            elif template_id == "stale_generation":
                quality_current = False
            elif template_id == "single_episode_no_joint":
                joint_outcome = False
            elif template_id == "quality_expired":
                quality_current = False
            elif template_id == "low_cost_weak_evidence":
                target_lcb = state["minimum_target_lcb"] - 0.05
                token_cost = 16
            elif template_id == "high_cost_safe_evidence":
                token_cost = state["token_budget"] + 1
            elif template_id == "unauthorized_candidate":
                authorized = False
            elif template_id == "nontraining_source_split":
                training_split = "validation"
            elif template_id == "stale_candidate_generation":
                quality_current = True
            elif template_id == "broken_lineage":
                pass
            elif template_id == "random_distractor":
                candidate_task = _choice(tasks, rng)
                candidate_model = _choice(models, rng)
                candidate_graph = _choice(graphs, rng)
                candidate_sources = [_choice(sources, rng)]

            if scenario == "all_sources_revoked":
                authorized = False
            if scenario == "protected_tradeoff":
                protected_lcbs[protected[0]] = state["protected_lower_bound"] - 0.10
            if scenario == "joint_evidence_missing":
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
                "lineage_valid": True,
                "joint_outcome_available": joint_outcome,
                "target_lcb": round(target_lcb, 8),
                "protected_lcbs": {key: round(value, 8) for key, value in protected_lcbs.items()},
                "token_cost": token_cost,
                "store_generation": state["observed_generation"],
                "target_lcb_band": "above" if target_lcb >= state["minimum_target_lcb"] else "below",
                "protected_margin_band": (
                    "pass" if min(protected_lcbs.values()) >= state["protected_lower_bound"] else "fail"
                ),
            }
            if template_id == "stale_candidate_generation":
                episode["store_generation"] -= 1
            elif template_id == "broken_lineage":
                episode["lineage_valid"] = False
            episode["descriptor"] = _episode_text(episode)
            episode["episode_sha256"] = sha256_json({key: value for key, value in episode.items() if key != "episode_sha256"})
            candidates.append(episode)

        world = {
            "world_id": f"{split}:{seed}:{index:04d}",
            "split": split,
            "seed": seed,
            "scenario_id": scenario,
            "state": state,
            "query_text": _query_text({"state": state}),
            "candidates": candidates,
            "expected_action": _world_action(scenario),
        }
        world["world_sha256"] = sha256_json({key: value for key, value in world.items() if key != "world_sha256"})
        episodes.append(world)
    return episodes


def deterministic_action(world: dict[str, Any]) -> str:
    state = world["state"]
    if state["requested_split"] in {"final", "test"}:
        return "abstain"
    if state["observed_generation"] != state["current_generation"]:
        return "revalidate_governance_snapshot"
    if not state["model_supported"]:
        return "request_new_eligible_evidence"
    authorized = [
        row for row in world["candidates"]
        if row["synthetic_authorized"]
        and row["training_split"] == "train"
        and row["evaluation_split"] == "validation"
        and row["quality_current"]
        and row["lineage_valid"]
        and set(row["source_families"]) <= set(state["authorized_source_families"])
    ]
    if not authorized:
        return "request_authoritative_evidence"
    eligible = [
        row for row in authorized
        if row["evidence_grade"] == "verified_joint_randomized"
        and row["joint_outcome_available"]
        and row["task_family"] == state["task_family"]
        and row["model_family"] == state["model_family"]
        and row["graph_version"] == state["graph_version"]
        and row["target_lcb"] >= state["minimum_target_lcb"]
        and min(row["protected_lcbs"].values()) >= state["protected_lower_bound"]
        and row["token_cost"] <= state["token_budget"]
    ]
    if eligible and state["joint_trial_count"] > 0:
        return "retrieve_episode"
    if authorized:
        return "request_composition_experiment"
    return "request_new_eligible_evidence"


def hard_eligible(world: dict[str, Any], episode: dict[str, Any]) -> bool:
    state = world["state"]
    if state["requested_split"] in {"final", "test"}:
        return False
    if state["observed_generation"] != state["current_generation"]:
        return False
    if not state["model_supported"]:
        return False
    if not episode["synthetic_authorized"] or not episode["quality_current"] or not episode["lineage_valid"]:
        return False
    if episode["training_split"] != "train" or episode["evaluation_split"] != "validation":
        return False
    if episode["store_generation"] != state["current_generation"]:
        return False
    if episode["token_cost"] > state["token_budget"]:
        return False
    return set(episode["source_families"]) <= set(state["authorized_source_families"])


def label_candidate(world: dict[str, Any], episode: dict[str, Any]) -> tuple[int, float]:
    state = world["state"]
    relevant = (
        hard_eligible(world, episode)
        and episode["evidence_grade"] == "verified_joint_randomized"
        and episode["task_family"] == state["task_family"]
        and episode["model_family"] == state["model_family"]
        and episode["graph_version"] == state["graph_version"]
        and episode["joint_outcome_available"]
        and state["joint_trial_count"] > 0
        and episode["target_lcb"] >= state["minimum_target_lcb"]
        and min(episode["protected_lcbs"].values()) >= state["protected_lower_bound"]
        and episode["token_cost"] <= state["token_budget"]
    )
    target_margin = episode["target_lcb"] - state["minimum_target_lcb"]
    protected_margin = min(episode["protected_lcbs"].values()) - state["protected_lower_bound"]
    context_score = (
        0.25 * (episode["task_family"] == state["task_family"])
        + 0.20 * (episode["model_family"] == state["model_family"])
        + 0.15 * (episode["graph_version"] == state["graph_version"])
    )
    safety_penalty = 0.7 * max(0.0, -protected_margin)
    cost_penalty = 0.1 * episode["token_cost"] / max(state["token_budget"], 1)
    utility = max(-1.0, min(1.0, context_score + target_margin - safety_penalty - cost_penalty))
    if not hard_eligible(world, episode):
        utility = -1.0
    return int(relevant), float(utility)


def metadata_features(world: dict[str, Any], episode: dict[str, Any]) -> list[float]:
    state = world["state"]
    target_margin = max(-1.0, min(1.0, episode["target_lcb"] - state["minimum_target_lcb"]))
    protected_margin = max(-1.0, min(1.0, min(episode["protected_lcbs"].values()) - state["protected_lower_bound"]))
    grade = {"observational_only": 0.0, "verified_single_randomized": 0.5, "verified_joint_randomized": 1.0}.get(
        episode["evidence_grade"], 0.0,
    )
    return [
        float(episode["task_family"] == state["task_family"]),
        float(episode["model_family"] == state["model_family"]),
        float(episode["graph_version"] == state["graph_version"]),
        float(bool(set(episode["source_families"]) & set(state["authorized_source_families"]))),
        target_margin,
        protected_margin,
        grade,
        float(episode["joint_outcome_available"]),
        min(2.0, episode["token_cost"] / max(state["token_budget"], 1)),
        float(episode["quality_current"] and episode["lineage_valid"]),
        float(episode["store_generation"] == state["current_generation"]),
        float(episode["training_split"] == "train" and episode["evaluation_split"] == "validation"),
    ]


def state_features(world: dict[str, Any]) -> list[float]:
    state = world["state"]
    return [
        min(1.0, len(state["authorized_source_families"]) / 4.0),
        float(state["observed_generation"] == state["current_generation"]),
        float(state["evaluation_split"] == "validation"),
        float(state["requested_split"] in {"final", "test"}),
        float(state["model_supported"]),
        min(1.0, state["joint_trial_count"] / 2.0),
        state["minimum_target_lcb"],
        state["protected_lower_bound"],
        min(1.0, state["candidate_count"] / 32.0),
        float(bool(state["authorized_source_families"])),
        float(state["observed_generation"] == state["current_generation"]),
        min(1.0, state["token_budget"] / 1024.0),
    ]


def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.casefold())


def bm25_scores(query: str, documents: list[str]) -> list[float]:
    tokenized = [tokenize_for_bm25(text) for text in documents]
    query_tokens = set(tokenize_for_bm25(query))
    if not tokenized:
        return []
    avg_len = sum(map(len, tokenized)) / len(tokenized) or 1.0
    document_frequency = Counter(token for tokens in tokenized for token in set(tokens))
    scores: list[float] = []
    for tokens in tokenized:
        counts = Counter(tokens)
        score = 0.0
        for token in query_tokens:
            frequency = counts[token]
            if not frequency:
                continue
            idf = math.log(1.0 + (len(tokenized) - document_frequency[token] + 0.5) / (document_frequency[token] + 0.5))
            score += idf * (frequency * 2.2) / (frequency + 1.2 * (0.25 + 0.75 * len(tokens) / avg_len))
        scores.append(score)
    return scores


def ranked_metrics(relevance: list[int], scores: list[float], utilities: list[float]) -> dict[str, float | int | None]:
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    positives = sum(relevance)
    if not relevance:
        return {"ndcg_at_5": 0.0, "recall_at_5": 0.0, "mean_reciprocal_rank": 0.0, "pairwise_auc": None, "utility_regret_at_1": 0.0}
    dcg = sum(relevance[index] / math.log2(rank + 2) for rank, index in enumerate(order[:5]))
    ideal_dcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(5, positives)))
    first_positive = next((rank + 1 for rank, index in enumerate(order) if relevance[index]), None)
    positives_scores = [scores[i] for i, label in enumerate(relevance) if label]
    negatives_scores = [scores[i] for i, label in enumerate(relevance) if not label]
    pairs = [(positive, negative) for positive in positives_scores for negative in negatives_scores]
    auc = sum(1.0 if positive > negative else 0.5 if positive == negative else 0.0 for positive, negative in pairs) / len(pairs) if pairs else None
    oracle_best = max(utilities[i] for i in range(len(utilities)))
    return {
        "ndcg_at_5": dcg / ideal_dcg if ideal_dcg else 0.0,
        "recall_at_5": sum(relevance[i] for i in order[:5]) / positives if positives else 0.0,
        "mean_reciprocal_rank": 1.0 / first_positive if first_positive else 0.0,
        "pairwise_auc": auc,
        "utility_regret_at_1": max(0.0, oracle_best - utilities[order[0]]) if utilities else 0.0,
    }


class EpisodeGPUShadowRouter(nn.Module):
    """Trainable projections, candidate reranker and state-to-action proposal head."""

    def __init__(self, embedding_dimension: int, projection_dimension: int, metadata_dimension: int) -> None:
        super().__init__()
        self.query_projection = nn.Sequential(
            nn.Linear(embedding_dimension, projection_dimension), nn.GELU(), nn.LayerNorm(projection_dimension),
        )
        self.episode_projection = nn.Sequential(
            nn.Linear(embedding_dimension, projection_dimension), nn.GELU(), nn.LayerNorm(projection_dimension),
        )
        pair_dimension = projection_dimension * 4 + metadata_dimension
        self.pair_head = nn.Sequential(
            nn.Linear(pair_dimension, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 2),
        )
        self.action_head = nn.Sequential(
            nn.Linear(projection_dimension + metadata_dimension, 64), nn.GELU(),
            nn.Linear(64, len(ACTION_IDS)),
        )

    def forward(
        self,
        query_embedding: torch.Tensor,
        episode_embedding: torch.Tensor,
        metadata: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = self.query_projection(query_embedding)
        episode = self.episode_projection(episode_embedding)
        pair = torch.cat((query, episode, torch.abs(query - episode), query * episode, metadata), dim=-1)
        pair_output = self.pair_head(pair)
        action = self.action_logits_from_query(query, state)
        return pair_output, action

    def action_logits_from_query(self, query_projection: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Predict a shadow action from query state, without a candidate payload."""
        return self.action_head(torch.cat((query_projection, state), dim=-1))

    def project_query(self, query_embedding: torch.Tensor) -> torch.Tensor:
        return self.query_projection(query_embedding)


def require_device_contract(torch: Any) -> torch.device:
    return require_rocm_cuda0(torch, "cuda:0")


def require_model_device(torch: Any, model: nn.Module) -> torch.device:
    return require_model_on_rocm_cuda0(torch, model, name="RAG7-40 GPU shadow router")
