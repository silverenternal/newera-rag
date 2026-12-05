"""Ordinary Transformer comparator with the RAG7 controller's input/output contract."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ....runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from ..controller import UtilityPrediction


class RAG7OrdinaryTransformerBaseline(nn.Module):
    """Transformer-only state/event baseline without relation or explicit-time features."""

    def __init__(self, *, state_features: int, candidate_features: int,
                 event_features: int = 8, hidden_size: int = 64, attention_heads: int = 4,
                 max_state_length: int = 32, max_event_length: int = 128):
        super().__init__()
        if hidden_size % attention_heads:
            raise ValueError("hidden_size must be divisible by attention_heads")
        if min(state_features, candidate_features, event_features, max_state_length, max_event_length) <= 0:
            raise ValueError("feature dimensions and sequence limits must be positive")
        self.state_features = state_features
        self.candidate_features = candidate_features
        self.event_features = event_features
        self.max_state_length = max_state_length
        self.max_event_length = max_event_length
        self.state_projection = nn.Linear(state_features, hidden_size)
        self.event_projection = nn.Linear(event_features, hidden_size)
        self.state_positions = nn.Parameter(torch.empty(1, max_state_length, hidden_size))
        self.event_positions = nn.Parameter(torch.empty(1, max_event_length, hidden_size))
        nn.init.normal_(self.state_positions, std=0.02)
        nn.init.normal_(self.event_positions, std=0.02)
        self.state_encoder = self._transformer(hidden_size, attention_heads)
        self.event_encoder = self._transformer(hidden_size, attention_heads)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_features, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
        )
        self.set_encoder = self._transformer(hidden_size, attention_heads)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
        )
        self.utility_mean = nn.Linear(hidden_size, 1)
        self.utility_raw_variance = nn.Linear(hidden_size, 1)
        self.pair_query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.pair_key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.pair_scale = hidden_size ** -0.5

    @staticmethod
    def _transformer(hidden_size: int, attention_heads: int) -> nn.TransformerEncoder:
        block = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=attention_heads, dim_feedforward=hidden_size * 2,
            batch_first=True, norm_first=True, dropout=0.0, activation="gelu",
        )
        return nn.TransformerEncoder(block, num_layers=2, enable_nested_tensor=False)

    def forward(self, state_history: torch.Tensor, event_features: torch.Tensor,
                event_relation_ids: torch.Tensor, event_time_features: torch.Tensor,
                event_mask: torch.Tensor, candidate_features: torch.Tensor,
                eligible_mask: torch.Tensor) -> UtilityPrediction:
        device = require_rocm_cuda0(torch, "cuda:0")
        require_model_on_rocm_cuda0(torch, self, name="RAG7 ordinary Transformer baseline")
        tensors = (state_history, event_features, event_relation_ids, event_time_features,
                   event_mask, candidate_features, eligible_mask)
        if any(tensor.device != device for tensor in tensors):
            raise RuntimeError("RAG7 baseline tensors must all be on ROCm cuda:0")
        if state_history.ndim != 3 or event_features.ndim != 3 or candidate_features.ndim != 3:
            raise ValueError("state, event, and candidate inputs must be rank-three tensors")
        batch, state_length, state_width = state_history.shape
        event_batch, event_length, event_width = event_features.shape
        candidate_batch, candidate_count, candidate_width = candidate_features.shape
        if (batch != event_batch or batch != candidate_batch or state_width != self.state_features
                or event_width != self.event_features or candidate_width != self.candidate_features):
            raise ValueError("RAG7 baseline input dimensions do not match its registered contract")
        if state_length > self.max_state_length or event_length > self.max_event_length:
            raise ValueError("RAG7 baseline sequence exceeds its registered maximum length")
        if (event_relation_ids.shape != (batch, event_length)
                or event_time_features.shape != (batch, event_length, 1)
                or event_mask.shape != (batch, event_length) or event_mask.dtype != torch.bool):
            raise ValueError("RAG7 baseline event metadata shapes are malformed")
        if eligible_mask.shape != (batch, candidate_count) or eligible_mask.dtype != torch.bool:
            raise ValueError("eligible_mask must be a boolean [batch,items] gate result")
        if not bool(eligible_mask.all().item()):
            raise PermissionError("ineligible rows must be removed before neural feature construction")
        if not bool(event_mask.any(dim=1).all().item()):
            raise ValueError("each RAG7 baseline example must contain a valid event")
        if any(not bool(torch.isfinite(tensor).all().item())
               for tensor in (state_history, event_features, event_time_features, candidate_features)):
            raise ValueError("RAG7 baseline features must be finite")

        state_tokens = (
            self.state_projection(state_history)
            + self.state_positions[:, :state_length, :]
        )
        encoded_state = self.state_encoder(state_tokens)
        state_summary = encoded_state.mean(dim=1).unsqueeze(1).expand(-1, candidate_count, -1)
        # This comparator intentionally uses ordinary event content plus sequence position only.
        event_tokens = self.event_projection(event_features) + self.event_positions[:, :event_length, :]
        encoded_events = self.event_encoder(event_tokens, src_key_padding_mask=~event_mask)
        event_weights = event_mask.unsqueeze(-1).to(encoded_events.dtype)
        event_summary = (encoded_events * event_weights).sum(dim=1) / event_weights.sum(dim=1)
        event_summary = event_summary.unsqueeze(1).expand(-1, candidate_count, -1)
        candidates = self.candidate_encoder(candidate_features)
        contextual_set = self.set_encoder(candidates)
        contextual = self.fusion(torch.cat((contextual_set, state_summary, event_summary), dim=-1))
        mean = self.utility_mean(contextual).squeeze(-1)
        variance = F.softplus(self.utility_raw_variance(contextual).squeeze(-1)) + 1e-5
        query = self.pair_query(contextual)
        key = self.pair_key(contextual)
        pairwise = torch.matmul(query, key.transpose(-1, -2)) * self.pair_scale
        pairwise = 0.5 * (pairwise + pairwise.transpose(-1, -2))
        diagonal = torch.eye(candidate_count, dtype=torch.bool, device=device).unsqueeze(0)
        pairwise = pairwise.masked_fill(diagonal, 0.0)
        return UtilityPrediction(mean=mean, variance=variance, pairwise_utility=pairwise)


def build_gpu_ordinary_transformer_baseline(*, state_features: int, candidate_features: int,
                                            event_features: int = 8, hidden_size: int = 64,
                                            max_state_length: int = 32,
                                            max_event_length: int = 128) -> RAG7OrdinaryTransformerBaseline:
    """Construct the comparator only after the mandatory ROCm device check."""
    device = require_rocm_cuda0(torch, "cuda:0")
    model = RAG7OrdinaryTransformerBaseline(
        state_features=state_features, candidate_features=candidate_features,
        event_features=event_features, hidden_size=hidden_size,
        max_state_length=max_state_length, max_event_length=max_event_length,
    ).to(device)
    require_model_on_rocm_cuda0(torch, model, name="RAG7 ordinary Transformer baseline")
    return model
