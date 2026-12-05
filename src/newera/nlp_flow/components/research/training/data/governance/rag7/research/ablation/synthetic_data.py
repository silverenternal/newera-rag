"""Synthetic controller task where outcomes depend on typed relations and event time."""
from __future__ import annotations

import math

import torch


def relation_time_conditioned_outcomes(
    count: int, *, device: torch.device, seed: int,
) -> tuple[torch.Tensor, ...]:
    """Generate paired policy-development rows with explicit temporal/relation effects."""
    if count < 2:
        raise ValueError("synthetic controller task requires at least two examples")
    if device.type != "cuda" or device.index != 0 or torch.version.hip is None:
        raise RuntimeError("synthetic controller outcomes must be generated on ROCm cuda:0")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    batch_size, time_steps, state_dim, candidate_count = count, 6, 8, 8
    state = torch.rand((batch_size, time_steps, state_dim), device=device)
    event_features = torch.rand((batch_size, time_steps, 8), device=device)
    relation_ids = torch.randint(0, 16, (batch_size, time_steps), device=device)
    event_gaps = torch.rand((batch_size, time_steps), device=device) + 0.1
    event_time_features = event_gaps.cumsum(dim=1)
    event_time_features = (event_time_features / event_time_features[:, -1:]).unsqueeze(-1)
    event_mask = torch.ones((batch_size, time_steps), dtype=torch.bool, device=device)

    domain_ids = torch.randint(0, 4, (batch_size, candidate_count), device=device)
    domain = torch.nn.functional.one_hot(domain_ids, num_classes=4).float()
    source_ids = torch.randint(0, 8, (batch_size, candidate_count), device=device)
    source = torch.nn.functional.one_hot(source_ids, num_classes=8).float()
    scalar = torch.rand((batch_size, candidate_count, 4), device=device)
    candidates = torch.cat((domain, source, scalar), dim=-1)

    domain_need = (domain * state[:, -1:, :4]).sum(dim=-1)
    relation_bucket = relation_ids.remainder(4)
    relation_polarity = torch.where(relation_ids.remainder(2) == 0, 1.0, -1.0)
    domain_match = (domain_ids.unsqueeze(-1) == relation_bucket.unsqueeze(1)).float()
    recency = torch.exp(-2.0 * (1.0 - event_time_features[:, :, 0]))
    relation_signal = (
        domain_match * relation_polarity.unsqueeze(1)
        * event_features[:, None, :, 0] * recency.unsqueeze(1)
    ).sum(dim=-1) / math.sqrt(time_steps)

    prior_match = domain_ids.unsqueeze(-1) == relation_bucket[:, None, :-1]
    current_match = domain_ids.unsqueeze(-1) == relation_bucket[:, None, 1:]
    entering = (current_match & ~prior_match).float()
    leaving = (prior_match & ~current_match).float()
    event_delta = event_features[:, 1:, 1] - event_features[:, :-1, 1]
    interval = event_time_features[:, 1:, 0] - event_time_features[:, :-1, 0]
    transition_signal = (
        (entering - leaving) * event_delta[:, None, :] * interval[:, None, :]
    ).sum(dim=-1) / math.sqrt(time_steps - 1)

    outcomes = (
        0.9 * domain_need + 0.4 * scalar[..., 0] + 0.5 * scalar[..., 1]
        + 0.2 * scalar[..., 2] - 0.35 * scalar[..., 3]
        + 1.1 * relation_signal + 0.8 * transition_signal
    )
    outcomes = outcomes + 0.12 * event_features[:, -1, 2:3]
    outcomes = outcomes + 0.035 * torch.randn(outcomes.shape, device=device)

    distinct_domain = 1.0 - torch.matmul(domain, domain.transpose(1, 2))
    source_overlap = torch.matmul(source, source.transpose(1, 2))
    profile = domain_match * relation_polarity.unsqueeze(1) * recency.unsqueeze(1)
    profile = torch.nn.functional.normalize(profile, dim=-1, eps=1e-6)
    temporal_overlap = torch.matmul(profile, profile.transpose(1, 2))
    pair_targets = 0.2 * distinct_domain - 0.4 * source_overlap - 0.25 * temporal_overlap
    diagonal = torch.eye(candidate_count, dtype=torch.bool, device=device).unsqueeze(0)
    pair_targets = pair_targets.masked_fill(diagonal, 0.0)
    token_costs = 100 + (scalar[..., 3] * 200).long()
    return (state, event_features, relation_ids, event_time_features, event_mask,
            candidates, outcomes, pair_targets, token_costs)
