"""GPU-only learned proposals for mission-level actions.

The neural ensemble predicts a proposal class from content-free mission state and
governance-event features. It cannot authorize, execute, alter splits, or replace the
deterministic mission controller that adjudicates every proposal.
"""
from __future__ import annotations

import math
import re
from typing import Any

import torch
from torch import nn

from newera.nlp_flow.components.research.training.data.governance.runtime.gpu import (
    require_model_on_rocm_cuda0,
    require_rocm_cuda0,
)

from .controller import ACTION_CATALOG

ACTION_IDS = tuple(sorted(ACTION_CATALOG))
ACTION_TO_ID = {action: index for index, action in enumerate(ACTION_IDS)}
STATE_FEATURE_NAMES = (
    "revision_log", "generation_gap_log", "event_cursor_gap_log", "pending_count_log",
    "candidate_count_log", "gpu_budget_log", "sealed_split_accessed", "train_split",
    "authorization_granted", "evidence_verified", "experiment_needed", "power_adequate",
    "identifiable", "retrieval_complete", "pool_digest_valid", "candidate_pool_nonempty",
    "course_none", "course_current", "course_stale", "course_generation_matches",
    "gate_continue", "gate_stop", "next_batch_present", "commit_uncertain",
    "verified_parent_present", "commit_committed", "checkpoint_saved", "evaluation_current",
    "evaluation_missing_or_stale", "evaluation_independent", "outcome_checkpoint_bound",
    "target_met", "protected_floors_met", "graph_proposal_eligible", "graph_evidence_digest_valid",
    "gpu_budget_positive",
)
EVENT_FEATURE_NAMES = (
    "generation_changed", "event_cursor_changed", "course_stale", "pending_count_log",
    "revocation_events_log", "quality_events_log", "grant_events_log", "source_revision_events_log",
    "other_events_log",
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return 0.0
    return max(float(value), 0.0)


def _log_scale(value: Any, *, cap: float = 1_000_000.0) -> float:
    return math.log1p(min(_number(value), cap)) / math.log1p(cap)


def _flag(value: Any) -> float:
    return float(value is True)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def encode_mission_state(state: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Encode only state metadata and event labels; never source text or model tensors."""
    bindings = state.get("bindings", {})
    objective = state.get("objective", {})
    governance = state.get("governance", {})
    evidence = state.get("evidence", {})
    experiment = state.get("experiment", {})
    retrieval = state.get("retrieval", {})
    course = state.get("course", {})
    training = state.get("training", {})
    evaluation = state.get("evaluation", {})
    budget = state.get("budget", {})
    constraints = state.get("constraints", {})

    store_generation = _number(governance.get("store_generation"))
    observed_generation = _number(governance.get("observed_generation"))
    latest_cursor = _number(governance.get("latest_event_cursor"))
    event_cursor = _number(governance.get("event_cursor"))
    pending = governance.get("pending_event_ids", [])
    pending = pending if isinstance(pending, list) else []
    candidate_count = retrieval.get("authorized_candidate_count")
    gpu_budget = budget.get("gpu_seconds_remaining")
    checkpoint_hash = bindings.get("checkpoint_sha256")
    evaluation_hash = evaluation.get("checkpoint_sha256")
    protected = objective.get("protected_floors_met")
    graph_digest = objective.get("graph_proposal_evidence_sha256")
    batch_id = course.get("next_batch_id")

    values = [
        _log_scale(state.get("revision")),
        _log_scale(abs(store_generation - observed_generation)),
        _log_scale(abs(latest_cursor - event_cursor)),
        _log_scale(len(pending), cap=128),
        _log_scale(candidate_count, cap=100_000),
        _log_scale(gpu_budget, cap=86_400),
        _flag(constraints.get("final_or_test_accessed")),
        float(constraints.get("split") == "train"),
        float(constraints.get("route_authorization") == "verified_granted"),
        float(evidence.get("status") == "verified"),
        float(experiment.get("status") in {"needed", "underpowered", "unidentified"}),
        float(experiment.get("power_status") == "adequate"),
        float(experiment.get("identifiability") == "identified"),
        float(retrieval.get("status") == "complete"),
        float(_is_sha256(retrieval.get("pool_sha256"))),
        float(isinstance(candidate_count, int) and not isinstance(candidate_count, bool) and candidate_count > 0),
        float(course.get("status") in {None, "none"}),
        float(course.get("status") == "current"),
        float(course.get("status") == "stale"),
        float(course.get("store_generation") == governance.get("store_generation")),
        float(training.get("gate_decision") == "continue"),
        float(training.get("gate_decision") in {"stop", "request_evidence"}),
        float(isinstance(batch_id, str) and bool(batch_id)),
        float(training.get("commit_state") == "uncertain"),
        _flag(training.get("verified_parent_checkpoint")),
        float(training.get("commit_state") == "committed"),
        float(training.get("checkpoint_status") == "saved"),
        float(evaluation.get("status") == "current"),
        float(evaluation.get("status") in {"missing", "stale"}),
        float(evaluation.get("independence_status") == "independently_verified"),
        float(_is_sha256(checkpoint_hash) and evaluation_hash == checkpoint_hash),
        _flag(objective.get("target_met")),
        _flag(protected),
        _flag(objective.get("graph_proposal_eligible")),
        float(_is_sha256(graph_digest)),
        float(isinstance(gpu_budget, int) and not isinstance(gpu_budget, bool) and gpu_budget > 0),
    ]
    if len(values) != len(STATE_FEATURE_NAMES):
        raise RuntimeError("mission state feature registry and encoder are inconsistent")

    event_types = {"revocation": 0, "quality": 0, "grant": 0, "source_revision": 0, "other": 0}
    for event_id in pending:
        marker = str(event_id).casefold()
        if "revok" in marker or "withdraw" in marker:
            event_types["revocation"] += 1
        elif "quality" in marker:
            event_types["quality"] += 1
        elif "grant" in marker or "authoriz" in marker:
            event_types["grant"] += 1
        elif "source" in marker or "revision" in marker:
            event_types["source_revision"] += 1
        else:
            event_types["other"] += 1
    event_values = [
        float(store_generation != observed_generation),
        float(latest_cursor != event_cursor),
        float(course.get("status") == "stale"),
        _log_scale(len(pending), cap=128),
        *(_log_scale(event_types[name], cap=128) for name in event_types),
    ]
    if len(event_values) != len(EVENT_FEATURE_NAMES):
        raise RuntimeError("mission event feature registry and encoder are inconsistent")
    return values, event_values


class _MissionActionMember(nn.Module):
    def __init__(self, state_features: int, event_features: int, hidden_size: int, action_count: int):
        super().__init__()
        self.state_encoder = nn.Sequential(
            nn.Linear(state_features, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
        )
        self.event_encoder = nn.Sequential(
            nn.Linear(event_features, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size), nn.GELU(),
        )
        self.action_embeddings = nn.Parameter(torch.empty(action_count, hidden_size))
        self.action_bias = nn.Parameter(torch.zeros(action_count))
        nn.init.normal_(self.action_embeddings, std=hidden_size ** -0.5)
        self.scale = hidden_size ** -0.5

    def forward(self, state: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
        encoded = self.fusion(torch.cat((self.state_encoder(state), self.event_encoder(events)), dim=-1))
        return torch.matmul(encoded, self.action_embeddings.transpose(0, 1)) * self.scale + self.action_bias


class MissionActionProposalEnsemble(nn.Module):
    """Three-member content-free mission policy proposal ensemble."""

    def __init__(self, *, hidden_size: int = 96, members: int = 3):
        super().__init__()
        if hidden_size <= 0 or members < 2:
            raise ValueError("mission proposal requires a positive hidden size and an ensemble of at least two")
        self.hidden_size = hidden_size
        self.member_count = members
        self.members = nn.ModuleList([
            _MissionActionMember(len(STATE_FEATURE_NAMES), len(EVENT_FEATURE_NAMES), hidden_size, len(ACTION_IDS))
            for _ in range(members)
        ])

    def forward(self, state: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
        return torch.stack([member(state, events) for member in self.members], dim=0)


def build_gpu_action_proposal(*, hidden_size: int = 96, members: int = 3) -> MissionActionProposalEnsemble:
    device = require_rocm_cuda0(torch, "cuda:0")
    model = MissionActionProposalEnsemble(hidden_size=hidden_size, members=members).to(device)
    require_model_on_rocm_cuda0(torch, model, name="RAG7 mission action proposal ensemble")
    return model


def require_proposal_tensors_on_gpu(
    model: MissionActionProposalEnsemble, *tensors: torch.Tensor,
) -> torch.device:
    device = require_rocm_cuda0(torch, "cuda:0")
    require_model_on_rocm_cuda0(torch, model, name="RAG7 mission action proposal ensemble")
    if any(tensor.device != device for tensor in tensors):
        raise RuntimeError("mission action proposal tensors must all reside on ROCm cuda:0")
    return device


@torch.no_grad()
def propose_action(
    model: MissionActionProposalEnsemble,
    state_features: torch.Tensor,
    event_features: torch.Tensor,
    *,
    deterministic_action: str,
    confidence_floor: float = 0.80,
) -> dict[str, Any]:
    device = require_proposal_tensors_on_gpu(model, state_features, event_features)
    if deterministic_action not in ACTION_TO_ID:
        raise ValueError("deterministic adjudicator returned an action outside the registered catalog")
    if (state_features.ndim != 2 or state_features.shape[1] != len(STATE_FEATURE_NAMES)
            or event_features.shape != (state_features.shape[0], len(EVENT_FEATURE_NAMES))):
        raise ValueError("mission state/event tensors do not match the feature contract")
    if not 0 < confidence_floor <= 1:
        raise ValueError("proposal confidence floor must be in (0, 1]")
    member_logits = model(state_features, event_features)
    member_probabilities = torch.softmax(member_logits, dim=-1)
    mean_probabilities = member_probabilities.mean(dim=0)
    confidence, predicted_ids = mean_probabilities.max(dim=-1)
    member_votes = member_probabilities.argmax(dim=-1)
    consensus = member_votes.eq(member_votes[:1]).all(dim=0)
    predicted_id = int(predicted_ids[0].item())
    confidence_value = float(confidence[0].item())
    proposal_action = ACTION_IDS[predicted_id]
    accepted = (
        consensus.shape == torch.Size([state_features.shape[0]])
        and bool(consensus[0].item())
        and confidence_value >= confidence_floor
        and proposal_action == deterministic_action
    )
    return {
        "proposal_action": proposal_action,
        "proposal_confidence": confidence_value,
        "ensemble_consensus": bool(consensus[0].item()),
        "proposal_accepted_by_deterministic_gate": accepted,
        "effective_action": deterministic_action,
        "effective_action_authority": "deterministic_mission_controller_certificate",
        "neural_compute_device": str(device),
    }
