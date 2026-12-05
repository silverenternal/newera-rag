"""GPU-only state/event-conditioned joint-batch utility proposal network."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ...runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from .capability_coverage import (
    coverage_rows,
    normalize_candidate_support,
    normalize_floors,
    request_protected_pairs,
    support_receipt_digest,
)
from ..core.training_demand.capability_request import verify_capability_request


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256(_canonical(sorted(ids))).hexdigest()


def _candidate_records_sha256(
    candidate_ids: list[str], source_families: list[str], token_costs: torch.Tensor,
    content_sha256: list[str],
) -> str:
    rows = [
        {
            "record_id": record_id,
            "source_family": source_family,
            "token_cost": int(token_costs[index].item()),
            "content_sha256": content_sha256[index],
        }
        for index, (record_id, source_family) in enumerate(zip(candidate_ids, source_families, strict=True))
    ]
    rows.sort(key=lambda row: row["record_id"])
    return hashlib.sha256(_canonical(rows)).hexdigest()


@dataclass(frozen=True)
class UtilityPrediction:
    mean: torch.Tensor
    variance: torch.Tensor
    pairwise_utility: torch.Tensor


class RAG7JointBatchController(nn.Module):
    """Estimate state/event-conditioned sample and pair utility for eligible rows."""

    def __init__(self, *, state_features: int, candidate_features: int,
                 event_features: int = 8, relation_count: int = 32,
                 hidden_size: int = 64, attention_heads: int = 4,
                 max_event_length: int = 128):
        super().__init__()
        if hidden_size % attention_heads:
            raise ValueError("hidden_size must be divisible by attention_heads")
        if (state_features <= 0 or candidate_features <= 0 or event_features <= 0
                or relation_count <= 1 or max_event_length <= 0):
            raise ValueError("feature dimensions, relation vocabulary, and event length must be positive")
        self.state_features = state_features
        self.candidate_features = candidate_features
        self.event_features = event_features
        self.relation_count = relation_count
        self.max_event_length = max_event_length
        self.state_encoder = nn.GRU(state_features, hidden_size, batch_first=True)
        self.event_content_encoder = nn.Sequential(
            nn.Linear(event_features, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
        )
        self.relation_embedding = nn.Embedding(relation_count, hidden_size)
        self.event_time_projection = nn.Linear(1, hidden_size, bias=False)
        self.event_position_embeddings = nn.Parameter(
            torch.empty(1, max_event_length, hidden_size),
        )
        nn.init.normal_(self.event_position_embeddings, std=0.02)
        event_block = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=attention_heads,
            dim_feedforward=hidden_size * 2,
            batch_first=True,
            norm_first=True,
            dropout=0.0,
            activation="gelu",
        )
        self.event_encoder = nn.TransformerEncoder(
            event_block, num_layers=2, enable_nested_tensor=False,
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_features, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
        )
        block = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=attention_heads,
            dim_feedforward=hidden_size * 2,
            batch_first=True,
            norm_first=True,
            dropout=0.0,
            activation="gelu",
        )
        self.set_encoder = nn.TransformerEncoder(block, num_layers=2, enable_nested_tensor=False)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
        )
        self.utility_mean = nn.Linear(hidden_size, 1)
        self.utility_raw_variance = nn.Linear(hidden_size, 1)
        self.pair_query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.pair_key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.pair_scale = hidden_size ** -0.5

    def forward(self, state_history: torch.Tensor, event_features: torch.Tensor,
                event_relation_ids: torch.Tensor, event_time_features: torch.Tensor,
                event_mask: torch.Tensor, candidate_features: torch.Tensor,
                eligible_mask: torch.Tensor) -> UtilityPrediction:
        device = require_rocm_cuda0(torch, "cuda:0")
        require_model_on_rocm_cuda0(torch, self, name="RAG7 joint-batch controller")
        tensors = (state_history, event_features, event_relation_ids, event_time_features,
                   event_mask, candidate_features, eligible_mask)
        if any(tensor.device != device for tensor in tensors):
            raise RuntimeError("RAG7 controller tensors must all be on ROCm cuda:0")
        if state_history.ndim != 3 or event_features.ndim != 3 or candidate_features.ndim != 3:
            raise ValueError("state, event, and candidate inputs must be rank-three sequences/sets")
        if (state_history.shape[0] != candidate_features.shape[0]
                or event_features.shape[0] != candidate_features.shape[0]
                or state_history.shape[-1] != self.state_features
                or event_features.shape[-1] != self.event_features
                or candidate_features.shape[-1] != self.candidate_features):
            raise ValueError("RAG7 controller input dimensions do not match its registered contract")
        if (event_relation_ids.shape != event_features.shape[:2]
                or event_relation_ids.dtype != torch.long):
            raise ValueError("event_relation_ids must be int64 [batch,events]")
        if (event_time_features.shape != (*event_features.shape[:2], 1)
                or not event_time_features.is_floating_point()):
            raise ValueError("event_time_features must be floating point [batch,events,1]")
        if event_mask.shape != event_features.shape[:2] or event_mask.dtype != torch.bool:
            raise ValueError("event_mask must be boolean [batch,events]")
        if event_features.shape[1] > self.max_event_length:
            raise ValueError("event sequence exceeds the registered maximum length")
        if not bool(event_mask.any(dim=1).all().item()):
            raise ValueError("each controller example must contain at least one valid event")
        if (event_relation_ids.numel() == 0 or bool((event_relation_ids < 0).any().item())
                or bool((event_relation_ids >= self.relation_count).any().item())):
            raise ValueError("event relation IDs must be members of the registered vocabulary")
        if eligible_mask.shape != candidate_features.shape[:2] or eligible_mask.dtype != torch.bool:
            raise ValueError("eligible_mask must be a boolean [batch,items] gate result")
        if not bool(eligible_mask.all().item()):
            raise PermissionError("ineligible rows must be removed before neural feature construction")
        if (not bool(torch.isfinite(state_history).all().item())
                or not bool(torch.isfinite(event_features).all().item())
                or not bool(torch.isfinite(event_time_features).all().item())
                or not bool(torch.isfinite(candidate_features).all().item())):
            raise ValueError("RAG7 controller features must be finite")
        if bool((event_time_features < 0).any().item()):
            raise ValueError("event time features must be nonnegative and monotonically encoded by the caller")
        if event_features.shape[1] > 1:
            adjacent_valid = event_mask[:, 1:] & event_mask[:, :-1]
            time_differences = event_time_features[:, 1:, 0] - event_time_features[:, :-1, 0]
            if bool(((time_differences < 0) & adjacent_valid).any().item()):
                raise ValueError("valid events must be ordered by nondecreasing event time")

        _encoded_state, hidden = self.state_encoder(state_history)
        state = hidden[-1].unsqueeze(1).expand(-1, candidate_features.shape[1], -1)
        event_tokens = (
            self.event_content_encoder(event_features)
            + self.relation_embedding(event_relation_ids)
            + self.event_time_projection(event_time_features)
            + self.event_position_embeddings[:, :event_features.shape[1], :]
        )
        encoded_events = self.event_encoder(event_tokens, src_key_padding_mask=~event_mask)
        event_weights = event_mask.unsqueeze(-1).to(encoded_events.dtype)
        event_summary = (encoded_events * event_weights).sum(dim=1) / event_weights.sum(dim=1)
        events = event_summary.unsqueeze(1).expand(-1, candidate_features.shape[1], -1)
        candidates = self.candidate_encoder(candidate_features)
        contextual_set = self.set_encoder(candidates)
        contextual = self.fusion(torch.cat((contextual_set, state, events), dim=-1))
        mean = self.utility_mean(contextual).squeeze(-1)
        variance = F.softplus(self.utility_raw_variance(contextual).squeeze(-1)) + 1e-5
        query = self.pair_query(contextual)
        key = self.pair_key(contextual)
        pairwise = torch.matmul(query, key.transpose(-1, -2)) * self.pair_scale
        pairwise = 0.5 * (pairwise + pairwise.transpose(-1, -2))
        diagonal = torch.eye(pairwise.shape[-1], dtype=torch.bool, device=device).unsqueeze(0)
        pairwise = pairwise.masked_fill(diagonal, 0.0)
        return UtilityPrediction(mean=mean, variance=variance, pairwise_utility=pairwise)


def build_gpu_controller(*, state_features: int, candidate_features: int,
                         event_features: int = 8, relation_count: int = 32,
                         hidden_size: int = 64,
                         max_event_length: int = 128) -> RAG7JointBatchController:
    """Construct a controller only after the mandatory ROCm device check."""
    device = require_rocm_cuda0(torch, "cuda:0")
    model = RAG7JointBatchController(
        state_features=state_features,
        candidate_features=candidate_features,
        event_features=event_features,
        relation_count=relation_count,
        hidden_size=hidden_size,
        max_event_length=max_event_length,
    ).to(device)
    require_model_on_rocm_cuda0(torch, model, name="RAG7 joint-batch controller")
    return model


@torch.no_grad()
def propose_token_bounded_batch(
    predictions: UtilityPrediction,
    *,
    candidate_ids: list[str],
    token_costs: torch.Tensor,
    token_budget: int,
    risk_aversion: float = 0.0,
) -> dict[str, Any]:
    """Greedily rank proposals with learned pair utility; never reads or authorizes data."""
    device = require_rocm_cuda0(torch, "cuda:0")
    tensors = (predictions.mean, predictions.variance, predictions.pairwise_utility, token_costs)
    if any(tensor.device != device for tensor in tensors):
        raise RuntimeError("batch selection tensors must remain on ROCm cuda:0")
    if predictions.mean.ndim != 2 or predictions.mean.shape[0] != 1:
        raise ValueError("batch proposal currently accepts one authorized candidate pool")
    count = predictions.mean.shape[1]
    if (count < 1 or predictions.variance.shape != predictions.mean.shape
            or predictions.pairwise_utility.shape != (1, count, count)
            or len(candidate_ids) != count or token_costs.shape != (count,)):
        raise ValueError("candidate identities and token costs must align with neural scores")
    if any(not tensor.is_floating_point() for tensor in (
        predictions.mean, predictions.variance, predictions.pairwise_utility,
    )):
        raise ValueError("batch utility predictions must be real floating-point tensors")
    if (any(not isinstance(item, str) or not item for item in candidate_ids)
            or len(candidate_ids) != len(set(candidate_ids))):
        raise ValueError("batch candidate IDs must be nonempty and unique")
    if (isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0
            or isinstance(risk_aversion, bool) or not isinstance(risk_aversion, (float, int))
            or not math.isfinite(float(risk_aversion)) or risk_aversion < 0):
        raise ValueError("token budget must be positive and risk aversion nonnegative")
    if token_costs.dtype == torch.bool or token_costs.is_complex():
        raise ValueError("token costs must be integer-valued numeric quantities")
    if not bool(torch.isfinite(predictions.mean).all().item()) or not bool(
        torch.isfinite(predictions.variance).all().item()
    ) or not bool(torch.isfinite(predictions.pairwise_utility).all().item()):
        raise ValueError("batch utility predictions must be finite")
    if bool((token_costs <= 0).any().item()) or not bool(torch.isfinite(token_costs).all().item()):
        raise ValueError("eligible candidate token costs must be finite and positive")
    if token_costs.is_floating_point() and not bool((token_costs == token_costs.round()).all().item()):
        raise ValueError("eligible candidate token costs must be whole token counts")

    remaining = token_budget
    selected: list[int] = []
    available = set(range(count))
    means = predictions.mean[0]
    standard_deviations = predictions.variance[0].sqrt()
    pairwise = predictions.pairwise_utility[0]
    while available:
        choices: list[tuple[float, int]] = []
        for index in sorted(available):
            cost = int(token_costs[index].item())
            if cost > remaining:
                continue
            complement = 0.0 if not selected else float(pairwise[index, selected].mean().item())
            value = float(means[index].item()) - risk_aversion * float(standard_deviations[index].item())
            choices.append(((value + complement) / cost, index))
        if not choices:
            break
        _score, best = max(choices, key=lambda item: (item[0], -item[1]))
        selected.append(best)
        remaining -= int(token_costs[best].item())
        available.remove(best)

    return {
        "status": "proposal_only",
        "candidate_ids": [candidate_ids[index] for index in selected],
        "estimated_utility": [float(means[index].item()) for index in selected],
        "estimated_standard_deviation": [float(standard_deviations[index].item()) for index in selected],
        "token_cost": token_budget - remaining,
        "token_budget": token_budget,
        "authorization": "eligibility must be rechecked by the authoritative loader and update fence",
        "device": str(device),
    }


def _seed_source_and_capability_coverage(
    *,
    candidate_ids: list[str],
    source_families: list[str],
    token_costs: torch.Tensor,
    means: torch.Tensor,
    deviations: torch.Tensor,
    pairwise: torch.Tensor,
    token_budget: int,
    minimum_source_families: int,
    floors: list[dict[str, Any]],
    support_by_id: dict[str, set[tuple[str, str]]],
    risk_aversion: float,
) -> tuple[list[int] | None, int, str | None]:
    """Greedily seed all hard coverage constraints before utility-only filling."""
    family_minimum_cost: dict[str, int] = {}
    for index, family in enumerate(source_families):
        cost = int(token_costs[index].item())
        family_minimum_cost[family] = min(family_minimum_cost.get(family, cost), cost)

    selected: list[int] = []
    selected_families: set[str] = set()
    selected_coverage = {(row["capability_id"], row["metric_id"]): 0 for row in floors}
    remaining = token_budget
    while (len(selected_families) < minimum_source_families
           or any(selected_coverage[(row["capability_id"], row["metric_id"])] < row["minimum_records"]
                  for row in floors)):
        choices: list[tuple[int, float, str, int]] = []
        for index, record_id in enumerate(candidate_ids):
            if index in selected:
                continue
            cost = int(token_costs[index].item())
            if cost > remaining:
                continue
            needs_family = len(selected_families) < minimum_source_families
            family_gain = int(needs_family and source_families[index] not in selected_families)
            capability_gain = sum(
                selected_coverage[(floor["capability_id"], floor["metric_id"])] < floor["minimum_records"]
                and (floor["capability_id"], floor["metric_id"]) in support_by_id.get(record_id, set())
                for floor in floors
            )
            gain = family_gain + capability_gain
            if gain == 0:
                continue

            family_deficit_after = max(
                0,
                minimum_source_families - len(selected_families) - family_gain,
            )
            remaining_family_costs = sorted(
                minimum_cost
                for family, minimum_cost in family_minimum_cost.items()
                if family not in selected_families and family != source_families[index]
            )
            if (len(remaining_family_costs) < family_deficit_after
                    or sum(remaining_family_costs[:family_deficit_after]) > remaining - cost):
                continue

            synergy = (
                float(pairwise[index, selected].mean().item()) if selected else 0.0
            )
            utility_per_token = (
                float(means[index].item())
                - risk_aversion * float(deviations[index].item())
                + synergy
            ) / cost
            choices.append((gain, utility_per_token, record_id, index))
        if not choices:
            if len(selected_families) < minimum_source_families:
                return None, token_budget, "infeasible_token_or_source_diversity"
            return None, token_budget, "protected_capability_floor_unmet"
        _gain, _utility, _record_id, best_index = min(
            choices, key=lambda row: (-row[0] / int(token_costs[row[3]].item()), -row[1], row[2]),
        )
        selected.append(best_index)
        selected_families.add(source_families[best_index])
        remaining -= int(token_costs[best_index].item())
        for floor in floors:
            key = (floor["capability_id"], floor["metric_id"])
            if key in support_by_id.get(candidate_ids[best_index], set()):
                selected_coverage[key] += 1
    return selected, remaining, None


@torch.no_grad()
def propose_source_shock_recourses(
    *,
    controller: RAG7JointBatchController,
    state_history: torch.Tensor,
    event_features: torch.Tensor,
    event_relation_ids: torch.Tensor,
    event_time_features: torch.Tensor,
    event_mask: torch.Tensor,
    candidate_features: torch.Tensor,
    candidate_ids: list[str],
    source_families: list[str],
    candidate_content_sha256: list[str],
    token_costs: torch.Tensor,
    token_budget: int,
    scenarios: list[dict[str, Any]],
    minimum_source_families: int,
    capability_request: dict[str, Any] | None = None,
    protected_capability_floors: list[dict[str, Any]] | None = None,
    candidate_capability_support: dict[str, list[dict[str, str]]] | None = None,
    pool_binding: dict[str, Any],
    scoring_binding: dict[str, Any],
    risk_aversion: float = 0.0,
) -> dict[str, Any]:
    """Re-plan a GPU-scored batch under source-loss scenarios, without executing it.

    Candidates must already come from a current governed train-split pool. Each
    scenario removes source families and re-runs the token-bounded joint-batch
    selector over the surviving candidates. This is a proposal/fragility
    analysis; it grants no access, reads no source payload, and cannot mutate a
    model. RAG5 must revalidate the exact candidate set immediately before use.
    """
    device = require_rocm_cuda0(torch, "cuda:0")
    tensors = (
        state_history, event_features, event_relation_ids, event_time_features,
        event_mask, candidate_features, token_costs,
    )
    if any(tensor.device != device for tensor in tensors):
        raise RuntimeError("source-shock controller inputs and costs must stay on ROCm cuda:0")
    if candidate_features.ndim != 3 or candidate_features.shape[0] != 1:
        raise ValueError("source-shock planner accepts one governed candidate pool")
    if controller.training:
        raise ValueError("source-shock scoring requires an evaluation-mode controller")
    candidate_count = candidate_features.shape[1]
    if (candidate_count < 1 or len(candidate_ids) != candidate_count
            or len(source_families) != candidate_count
            or len(candidate_content_sha256) != candidate_count
            or token_costs.shape != (candidate_count,)):
        raise ValueError("source-shock candidates, source families, and token costs must align")
    if (any(not isinstance(item, str) or not item for item in candidate_ids)
            or len(candidate_ids) != len(set(candidate_ids))
            or any(not isinstance(item, str) or not item for item in source_families)
            or any(not isinstance(item, str) or _SHA256.fullmatch(item) is None
                   for item in candidate_content_sha256)):
        raise ValueError("source-shock candidate identities and content digests must be valid")
    if token_costs.dtype == torch.bool or token_costs.is_complex():
        raise ValueError("source-shock token costs must be integer-valued numeric quantities")
    if any(not bool(torch.isfinite(tensor).all().item()) for tensor in tensors):
        raise ValueError("source-shock controller inputs and costs must be finite")
    if bool((token_costs <= 0).any().item()):
        raise ValueError("source-shock token costs must be positive")
    if token_costs.is_floating_point() and not bool((token_costs == token_costs.round()).all().item()):
        raise ValueError("source-shock token costs must be whole token counts")
    if (isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 1
            or isinstance(minimum_source_families, bool)
            or not isinstance(minimum_source_families, int) or minimum_source_families < 1
            or isinstance(risk_aversion, bool) or not isinstance(risk_aversion, (float, int))
            or not math.isfinite(float(risk_aversion)) or risk_aversion < 0):
        raise ValueError("source-shock budget, source-diversity floor, or risk aversion is invalid")

    floors = normalize_floors(
        [] if protected_capability_floors is None else protected_capability_floors,
    )
    if capability_request is None:
        if floors:
            raise PermissionError("protected capability floors require a validated capability request")
        capability_request_sha256 = None
    else:
        if not verify_capability_request(capability_request):
            raise PermissionError("source-shock capability request failed its integrity check")
        request_protected = request_protected_pairs(capability_request)
        floor_pairs = {(item["capability_id"], item["metric_id"]) for item in floors}
        if request_protected != floor_pairs:
            raise PermissionError("protected sample-coverage floors must cover the exact requested protected capabilities")
        capability_request_sha256 = capability_request["request_sha256"]
    support_rows = normalize_candidate_support(candidate_ids, floors, candidate_capability_support)
    support_sha256 = support_receipt_digest(support_rows)
    support_by_id = {
        row["record_id"]: {(item["capability_id"], item["metric_id"]) for item in row["capabilities"]}
        for row in support_rows or []
    }

    candidate_digest = _ids_sha256(candidate_ids)
    candidate_records_digest = _candidate_records_sha256(
        candidate_ids, source_families, token_costs, candidate_content_sha256,
    )
    required_pool_fields = {
        "governance_snapshot_id", "store_generation", "route_fingerprint_sha256",
        "split", "candidate_ids_sha256", "candidate_records_sha256",
    }
    if not isinstance(pool_binding, dict) or set(pool_binding) != required_pool_fields:
        raise ValueError("source-shock pool binding must match the fixed governed-pool schema")
    if (not isinstance(pool_binding["governance_snapshot_id"], str)
            or not pool_binding["governance_snapshot_id"]
            or isinstance(pool_binding["store_generation"], bool)
            or not isinstance(pool_binding["store_generation"], int)
            or pool_binding["store_generation"] < 0
            or pool_binding["split"] != "train"
            or pool_binding["candidate_ids_sha256"] != candidate_digest
            or pool_binding["candidate_records_sha256"] != candidate_records_digest
            or not isinstance(pool_binding["route_fingerprint_sha256"], str)
            or _SHA256.fullmatch(pool_binding["route_fingerprint_sha256"]) is None
            or not isinstance(pool_binding["candidate_records_sha256"], str)
            or _SHA256.fullmatch(pool_binding["candidate_records_sha256"]) is None):
        raise PermissionError("source-shock pool must bind current train candidates, route, and store generation")

    required_score_fields = {
        "controller_model_sha256", "controller_config_sha256", "score_artifact_sha256",
        "candidate_ids_sha256", "candidate_records_sha256", "governance_snapshot_id",
        "store_generation", "device",
        "rocm_hip_version", "gpu_name", "forward_examples", "forward_tokens",
    }
    if not isinstance(scoring_binding, dict) or set(scoring_binding) != required_score_fields:
        raise ValueError("source-shock scoring binding must match the fixed GPU inference schema")
    for key in ("controller_model_sha256", "controller_config_sha256", "score_artifact_sha256",
                "candidate_ids_sha256", "candidate_records_sha256"):
        if not isinstance(scoring_binding[key], str) or _SHA256.fullmatch(scoring_binding[key]) is None:
            raise ValueError(f"source-shock scoring binding has an invalid {key}")
    actual_hip = getattr(torch.version, "hip", None)
    actual_gpu = torch.cuda.get_device_name(device)
    if (scoring_binding["candidate_ids_sha256"] != candidate_digest
            or scoring_binding["candidate_records_sha256"] != candidate_records_digest
            or scoring_binding["governance_snapshot_id"] != pool_binding["governance_snapshot_id"]
            or isinstance(scoring_binding["store_generation"], bool)
            or not isinstance(scoring_binding["store_generation"], int)
            or scoring_binding["store_generation"] != pool_binding["store_generation"]
            or scoring_binding["device"] != "cuda:0"
            or not actual_hip or scoring_binding["rocm_hip_version"] != str(actual_hip)
            or scoring_binding["gpu_name"] != actual_gpu):
        raise PermissionError("source-shock GPU inference does not bind the live ROCm device and governed pool")
    for key in ("forward_examples", "forward_tokens"):
        if (isinstance(scoring_binding[key], bool) or not isinstance(scoring_binding[key], int)
                or scoring_binding[key] < 1):
            raise ValueError(f"source-shock scoring telemetry requires positive {key}")
    if scoring_binding["forward_examples"] != candidate_count:
        raise ValueError("source-shock score telemetry must cover the exact candidate pool")

    if not isinstance(scenarios, list) or not scenarios or len(scenarios) > 128:
        raise ValueError("source-shock analysis requires 1..128 registered scenarios")
    known_families = set(source_families)
    parsed_scenarios: list[dict[str, Any]] = []
    seen_scenarios: set[str] = set()
    for scenario in scenarios:
        if (not isinstance(scenario, dict)
                or set(scenario) != {"scenario_id", "removed_source_families", "probability"}):
            raise ValueError("each source-shock scenario must use the fixed ID/removal/probability schema")
        scenario_id = scenario["scenario_id"]
        removed = scenario["removed_source_families"]
        probability = scenario["probability"]
        if not isinstance(scenario_id, str) or not scenario_id or scenario_id in seen_scenarios:
            raise ValueError("source-shock scenario IDs must be nonempty and unique")
        if (not isinstance(removed, list) or any(not isinstance(item, str) or not item for item in removed)
                or len(removed) != len(set(removed)) or not set(removed) <= known_families):
            raise ValueError("source-shock scenario names unknown or duplicate source families")
        if (isinstance(probability, bool) or not isinstance(probability, (float, int))
                or not math.isfinite(float(probability)) or not 0.0 <= probability <= 1.0):
            raise ValueError("source-shock scenario probability must be finite and in [0, 1]")
        seen_scenarios.add(scenario_id)
        parsed_scenarios.append({
            "scenario_id": scenario_id,
            "removed_source_families": sorted(removed),
            "probability": float(probability),
        })
    if not math.isclose(sum(item["probability"] for item in parsed_scenarios), 1.0,
                        rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("source-shock scenario probabilities must sum to one")

    scenario_outputs: list[dict[str, Any]] = []
    scenario_gpu_forward_ms = 0.0
    scenario_gpu_forward_count = 0
    for scenario in parsed_scenarios:
        removed = set(scenario["removed_source_families"])
        surviving_indices = [index for index, family in enumerate(source_families) if family not in removed]
        surviving_families = {source_families[index] for index in surviving_indices}
        if len(surviving_families) < minimum_source_families:
            scenario_outputs.append({
                **scenario,
                "status": "infeasible_source_diversity",
                "selected_record_ids": [],
                "selected_source_families": [],
                "token_cost": 0,
                "risk_adjusted_joint_utility_proxy": None,
                "excluded_candidate_count": candidate_count - len(surviving_indices),
                "selected_capability_coverage": coverage_rows([], floors, support_rows),
                "gpu_forward_performed": False,
            })
            continue

        scenario_ids = [candidate_ids[index] for index in surviving_indices]
        scenario_families = [source_families[index] for index in surviving_indices]
        family_minimum_cost: dict[str, int] = {}
        for index in surviving_indices:
            family = source_families[index]
            cost = int(token_costs[index].item())
            family_minimum_cost[family] = min(family_minimum_cost.get(family, cost), cost)
        cheapest_family_floor = sorted(family_minimum_cost.values())[:minimum_source_families]
        if sum(cheapest_family_floor) > token_budget:
            scenario_outputs.append({
                **scenario,
                "status": "infeasible_token_or_source_diversity",
                "selected_record_ids": [],
                "selected_source_families": [],
                "token_cost": 0,
                "risk_adjusted_joint_utility_proxy": None,
                "excluded_candidate_count": candidate_count - len(surviving_indices),
                "selected_capability_coverage": coverage_rows([], floors, support_rows),
                "gpu_forward_performed": False,
            })
            continue

        index_tensor = torch.tensor(surviving_indices, dtype=torch.long, device=device)
        scenario_costs = token_costs.index_select(0, index_tensor)
        scenario_candidate_features = candidate_features.index_select(1, index_tensor)
        scenario_eligible_mask = torch.ones(
            scenario_candidate_features.shape[:2], dtype=torch.bool, device=device,
        )
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        scenario_prediction = controller(
            state_history,
            event_features,
            event_relation_ids,
            event_time_features,
            event_mask,
            scenario_candidate_features,
            scenario_eligible_mask,
        )
        end_event.record()
        torch.cuda.synchronize(device)
        elapsed_ms = max(0.001, float(start_event.elapsed_time(end_event)))
        scenario_gpu_forward_ms += elapsed_ms
        scenario_gpu_forward_count += 1

        means = scenario_prediction.mean[0]
        deviations = scenario_prediction.variance[0].sqrt()
        if floors:
            scenario_support = {record_id: support_by_id[record_id] for record_id in scenario_ids}
            seed_indices, remaining_tokens, seed_failure = _seed_source_and_capability_coverage(
                candidate_ids=scenario_ids,
                source_families=scenario_families,
                token_costs=scenario_costs,
                means=means,
                deviations=deviations,
                pairwise=scenario_prediction.pairwise_utility[0],
                token_budget=token_budget,
                minimum_source_families=minimum_source_families,
                floors=floors,
                support_by_id=scenario_support,
                risk_aversion=float(risk_aversion),
            )
        else:
            # Preserve the source-diversity baseline when no capability floor is registered.
            seed_indices = []
            seeded_families: set[str] = set()
            remaining_tokens = token_budget
            while len(seeded_families) < minimum_source_families:
                choices: list[tuple[float, str, str, int]] = []
                for index, family in enumerate(scenario_families):
                    if family in seeded_families:
                        continue
                    cost = int(scenario_costs[index].item())
                    if cost > remaining_tokens:
                        continue
                    remaining_family_costs = sorted(
                        family_minimum_cost[name]
                        for name in family_minimum_cost
                        if name not in seeded_families and name != family
                    )[:minimum_source_families - len(seeded_families) - 1]
                    if cost + sum(remaining_family_costs) > remaining_tokens:
                        continue
                    score = (float(means[index].item())
                             - risk_aversion * float(deviations[index].item())) / cost
                    choices.append((score, family, scenario_ids[index], index))
                if not choices:
                    seed_indices = []
                    break
                _score, family, _record_id, best_index = max(
                    choices, key=lambda item: (item[0], item[1], item[2]),
                )
                seed_indices.append(best_index)
                seeded_families.add(family)
                remaining_tokens -= int(scenario_costs[best_index].item())
            seed_failure = (
                None if len(seed_indices) == minimum_source_families
                else "infeasible_token_or_source_diversity"
            )

        if seed_failure is not None or seed_indices is None:
            scenario_outputs.append({
                **scenario,
                "status": seed_failure or "protected_capability_floor_unmet",
                "selected_record_ids": [],
                "selected_source_families": [],
                "token_cost": 0,
                "risk_adjusted_joint_utility_proxy": None,
                "excluded_candidate_count": candidate_count - len(surviving_indices),
                "selected_capability_coverage": coverage_rows([], floors, support_rows),
                "gpu_forward_performed": True,
            })
            continue

        remaining_indices = [index for index in range(len(scenario_ids)) if index not in seed_indices]
        fill_ids: list[str] = []
        fill_cost = 0
        if remaining_indices and remaining_tokens > 0:
            remaining_tensor = torch.tensor(remaining_indices, dtype=torch.long, device=device)
            fill_mean = scenario_prediction.mean.index_select(1, remaining_tensor)
            if seed_indices:
                seed_tensor = torch.tensor(seed_indices, dtype=torch.long, device=device)
                seed_pairwise = scenario_prediction.pairwise_utility[0].index_select(0, remaining_tensor)
                seed_pairwise = seed_pairwise.index_select(1, seed_tensor)
                fill_mean = fill_mean + seed_pairwise.mean(dim=1).unsqueeze(0)
            fill_predictions = UtilityPrediction(
                mean=fill_mean,
                variance=scenario_prediction.variance.index_select(1, remaining_tensor),
                pairwise_utility=(scenario_prediction.pairwise_utility[0]
                                  .index_select(0, remaining_tensor)
                                  .index_select(1, remaining_tensor).unsqueeze(0)),
            )
            fill_result = propose_token_bounded_batch(
                fill_predictions,
                candidate_ids=[scenario_ids[index] for index in remaining_indices],
                token_costs=scenario_costs.index_select(0, remaining_tensor),
                token_budget=remaining_tokens,
                risk_aversion=risk_aversion,
            )
            fill_ids = fill_result["candidate_ids"]
            fill_cost = fill_result["token_cost"]

        selected_local = seed_indices + [scenario_ids.index(record_id) for record_id in fill_ids]
        selected_tensor = torch.tensor(selected_local, dtype=torch.long, device=device)
        selected_pairwise = scenario_prediction.pairwise_utility[0].index_select(0, selected_tensor)
        selected_pairwise = selected_pairwise.index_select(1, selected_tensor)
        joint_mean = scenario_prediction.mean[0].index_select(0, selected_tensor).sum()
        joint_pairwise = torch.triu(selected_pairwise, diagonal=1).sum()
        joint_uncertainty = scenario_prediction.variance[0].index_select(0, selected_tensor).sqrt().sum()
        utility_proxy = float((joint_mean + joint_pairwise - risk_aversion * joint_uncertainty).item())
        seed_cost = token_budget - remaining_tokens
        selected_ids = [scenario_ids[index] for index in selected_local]
        selected_source_families = sorted({scenario_families[index] for index in selected_local})
        scenario_outputs.append({
            **scenario,
            "status": "proposal_only",
            "selected_record_ids": selected_ids,
            "selected_source_families": selected_source_families,
            "token_cost": seed_cost + fill_cost,
            "risk_adjusted_joint_utility_proxy": utility_proxy,
            "excluded_candidate_count": candidate_count - len(surviving_indices),
            "selected_capability_coverage": coverage_rows(selected_ids, floors, support_rows),
            "gpu_forward_performed": True,
        })

    robust = all(item["status"] == "proposal_only" for item in scenario_outputs)
    if robust:
        expected_utility_proxy = sum(
            item["probability"] * item["risk_adjusted_joint_utility_proxy"]
            for item in scenario_outputs
        )
        worst_case_utility_proxy = min(
            item["risk_adjusted_joint_utility_proxy"] for item in scenario_outputs
        )
    else:
        expected_utility_proxy = None
        worst_case_utility_proxy = None
    body = {
        "schema_version": 2,
        "plan_type": "source_shock_training_recourse_proposal",
        "status": "robust_scenario_proposal" if robust else "infeasible_scenario_present",
        "pool_binding": pool_binding,
        "scoring_binding": scoring_binding,
        "candidate_capability_support_sha256": support_sha256,
        "capability_request_sha256": capability_request_sha256,
        "protected_capability_floors": floors,
        "token_budget": token_budget,
        "minimum_source_families": minimum_source_families,
        "risk_aversion": float(risk_aversion),
        "scenarios": scenario_outputs,
        "scenario_gpu_forward_count": scenario_gpu_forward_count,
        "scenario_gpu_forward_ms": scenario_gpu_forward_ms,
        "expected_risk_adjusted_utility_proxy": expected_utility_proxy,
        "worst_case_risk_adjusted_utility_proxy": worst_case_utility_proxy,
        "execution": "scenario_recompile_proposal_only",
        "authorization_state": "must_recheck_current_governance_before_use",
        "model_mutation_allowed": False,
        "source_payload_read_by_selector": False,
        "required_downstream_controls": [
            "rebuild_the_current_eligible_pool_after_each_source_shock",
            "recheck_route_row_license_quality_split_and_content_hashes",
            "rerun_RAG5_snapshot_and_optimizer_fences_before_any_read_or_update",
            "evaluate_target_and_protected_capabilities_after_training",
        ],
    }
    plan = {**body, "plan_sha256": hashlib.sha256(_canonical(body)).hexdigest()}
    if not verify_source_shock_recourses(plan):
        raise RuntimeError("source-shock proposal failed its integrity contract")
    return plan


def verify_source_shock_recourses(plan: dict[str, Any]) -> bool:
    """Verify proposal integrity and enforce the no-mutation contract."""
    if not isinstance(plan, dict):
        return False
    digest = plan.get("plan_sha256")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        return False
    body = dict(plan)
    body.pop("plan_sha256", None)
    try:
        if hashlib.sha256(_canonical(body)).hexdigest() != digest:
            return False
        floors = normalize_floors(plan.get("protected_capability_floors"))
        if floors != plan.get("protected_capability_floors"):
            return False
        support_sha256 = plan.get("candidate_capability_support_sha256")
        if (floors and (not isinstance(support_sha256, str) or _SHA256.fullmatch(support_sha256) is None)):
            return False
        if not floors and support_sha256 is not None:
            return False
        request_sha256 = plan.get("capability_request_sha256")
        if (request_sha256 is not None
                and (not isinstance(request_sha256, str) or _SHA256.fullmatch(request_sha256) is None)):
            return False
        if floors and request_sha256 is None:
            return False
        scenarios = plan.get("scenarios")
        if (not isinstance(scenarios, list)
                or any(not isinstance(item, dict)
                       or not isinstance(item.get("selected_capability_coverage"), list)
                       or not isinstance(item.get("gpu_forward_performed"), bool)
                       for item in scenarios)):
            return False
    except (TypeError, ValueError):
        return False
    return (
        plan.get("schema_version") == 2
        and plan.get("plan_type") == "source_shock_training_recourse_proposal"
        and plan.get("execution") == "scenario_recompile_proposal_only"
        and plan.get("model_mutation_allowed") is False
        and plan.get("source_payload_read_by_selector") is False
        and plan.get("authorization_state") == "must_recheck_current_governance_before_use"
    )
