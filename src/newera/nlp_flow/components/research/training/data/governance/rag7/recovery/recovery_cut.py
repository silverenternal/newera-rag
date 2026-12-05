"""Exact minimum artifact quarantine cut for a typed training-governance graph.

The objective is intentionally narrow and explicit: minimize the number of
affected, supported repair targets whose temporary quarantine disconnects each
changed input from every protected user-facing or lifecycle-stage sink. Future
pool exclusion and checkpoint restore are mandatory adjunct actions and are not
counted as cut vertices. This is a graph cut certificate, not proof that a
repair action is operationally complete; the authoritative store must still
revalidate and publish the rebuilt generation.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Mapping

from .impact import ALLOWED_ACTIONS, BOUNDARIES, DependencyGraph, RecoveryPlan


_SOURCE_KINDS = frozenset({
    "source_revision", "authorization_grant", "quality_measurement", "record",
})
_OUTPUT_KINDS = frozenset({
    "claim", "answer", "evidence_bundle", "derived_artifact", "chunk", "embedding",
    "index", "cache", "summary", "evaluation",
})
_BOUNDARY_SINKS = {
    "candidate": frozenset(),
    "planned": frozenset({"plan", "snapshot"}),
    "delivered": frozenset({"batch"}),
    "read": frozenset({"read_receipt"}),
    "update_started": frozenset({"optimizer_update"}),
    "update_committed": frozenset({"optimizer_update"}),
    "checkpoint_saved": frozenset({"checkpoint"}),
    "evaluation_completed": frozenset({"evaluation"}),
}
_COST_COMPONENTS = (
    "gpu_rebuild_milliseconds",
    "replay_tokens",
    "discarded_unaffected_work_units",
    "quality_loss_micropoints",
    "overremoved_records",
)


@dataclass(frozen=True)
class RecoveryCostVector:
    """Observed or explicitly estimated costs for quarantining one repair target.

    Integer units keep the optimization exact. The caller owns the provenance
    and calibration of these costs; this object does not imply that an estimate
    is a measured outcome.
    """

    gpu_rebuild_milliseconds: int = 0
    replay_tokens: int = 0
    discarded_unaffected_work_units: int = 0
    quality_loss_micropoints: int = 0
    overremoved_records: int = 0

    def __post_init__(self) -> None:
        if any(type(getattr(self, name)) is not int or getattr(self, name) < 0
               for name in _COST_COMPONENTS):
            raise ValueError("recovery cost components must be nonnegative integers")

    def to_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in _COST_COMPONENTS}


@dataclass(frozen=True)
class RecoveryCostPolicy:
    """Versioned positive integer weights for the declared recovery cost units."""

    weights: tuple[int, int, int, int, int]
    policy_id: str = "newera-rag7-recovery-cost-policy-v1"
    allowed_actions: tuple[str, ...] = tuple(sorted(ALLOWED_ACTIONS))

    def __post_init__(self) -> None:
        if (not isinstance(self.weights, tuple) or not isinstance(self.policy_id, str) or not self.policy_id.strip()
                or len(self.weights) != len(_COST_COMPONENTS)
                or any(type(weight) is not int or weight <= 0 for weight in self.weights)
                or not isinstance(self.allowed_actions, tuple)
                or any(not isinstance(action, str) for action in self.allowed_actions)
                or len(self.allowed_actions) != len(set(self.allowed_actions))
                or not set(self.allowed_actions) <= ALLOWED_ACTIONS):
            raise ValueError("cost policy requires positive weights and known unique allowed actions")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "newera-rag7-recovery-cost-policy-v1",
            "policy_id": self.policy_id,
            "units": list(_COST_COMPONENTS),
            "weights": dict(zip(_COST_COMPONENTS, self.weights, strict=True)),
            "allowed_actions": sorted(self.allowed_actions),
        }

    @property
    def sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def score(self, cost: RecoveryCostVector) -> int:
        return sum(getattr(cost, name) * weight
                   for name, weight in zip(_COST_COMPONENTS, self.weights, strict=True))


@dataclass(frozen=True)
class MinimumRecoveryCut:
    """Minimum cut plus deterministic actions and a max-flow/min-cut certificate."""

    plan: RecoveryPlan
    repair_cut: tuple[str, ...]
    protected_sinks: tuple[str, ...]
    cut_cardinality: int
    max_flow_value: int
    separator_verified: bool
    objective_cost: int
    cost_components: tuple[tuple[str, int], ...] = ()
    cost_policy_sha256: str | None = None
    cost_input_sha256: str | None = None
    objective: str = "minimum number of quarantined repair targets separating changed inputs from protected sinks"

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "newera-rag7-minimum-recovery-cut-v1",
            "plan": self.plan.to_dict(),
            "repair_cut": list(self.repair_cut),
            "protected_sinks": list(self.protected_sinks),
            "cut_cardinality": self.cut_cardinality,
            "max_flow_value": self.max_flow_value,
            "separator_verified": self.separator_verified,
            "objective_cost": self.objective_cost,
            "cost_components": dict(self.cost_components),
            "cost_policy_sha256": self.cost_policy_sha256,
            "cost_input_sha256": self.cost_input_sha256,
            "objective": self.objective,
        }


@dataclass
class _ResidualEdge:
    target: int
    reverse_index: int
    capacity: int


def _repair_action(kind: str, boundary: str, *, affected_checkpoint: bool) -> str | None:
    if kind in {"answer", "claim"}:
        return "withdraw_or_refresh_answer"
    if kind == "evaluation":
        return "invalidate_evaluation_result"
    if kind in _OUTPUT_KINDS - {"answer", "claim"}:
        return "rebuild_derived_artifact"
    if kind in {"plan", "snapshot"}:
        return "invalidate_and_recompile_plan"
    if kind == "batch" and boundary in {"candidate", "planned", "delivered"}:
        return "cancel_pending_batch"
    if kind == "read_receipt" and boundary == "read":
        return "release_or_reconcile_read"
    if kind == "optimizer_update":
        if boundary == "update_started":
            return "reconcile_uncertain_update"
        if boundary == "update_committed" and not affected_checkpoint:
            return "replay_update_from_last_valid_checkpoint"
    if kind == "checkpoint":
        return "invalidate_checkpoint"
    return None


def _protected_sink_ids(kinds: dict[str, str], affected: set[str], boundary: str) -> tuple[str, ...]:
    boundary_sinks = set(_BOUNDARY_SINKS[boundary])
    if boundary == "update_committed" and any(kinds[node] == "checkpoint" for node in affected):
        boundary_sinks = {"checkpoint"}
    return tuple(sorted(
        node_id for node_id in affected
        if kinds[node_id] in _OUTPUT_KINDS or kinds[node_id] in boundary_sinks
    ))


def _add_edge(network: list[list[_ResidualEdge]], source: int, target: int, capacity: int) -> int:
    forward_index = len(network[source])
    reverse_index = len(network[target])
    network[source].append(_ResidualEdge(target, reverse_index, capacity))
    network[target].append(_ResidualEdge(source, forward_index, 0))
    return forward_index


def _maximum_flow(network: list[list[_ResidualEdge]], source: int, sink: int,
                  infinite_capacity: int) -> tuple[int, set[int]]:
    """Dinic max flow with iterative blocking-path search (no recursion-depth risk)."""
    total = 0
    node_count = len(network)
    while True:
        level = [-1] * node_count
        level[source] = 0
        queue = deque([source])
        while queue:
            current = queue.popleft()
            for edge in network[current]:
                if edge.capacity > 0 and level[edge.target] < 0:
                    level[edge.target] = level[current] + 1
                    queue.append(edge.target)
        if level[sink] < 0:
            break

        current_edge = [0] * node_count

        def send_one() -> int:
            nodes = [source]
            path: list[tuple[int, int]] = []
            bottleneck = [infinite_capacity]
            while nodes:
                current = nodes[-1]
                if current == sink:
                    flow = bottleneck[-1]
                    for parent, edge_index in path:
                        edge = network[parent][edge_index]
                        edge.capacity -= flow
                        network[edge.target][edge.reverse_index].capacity += flow
                    return flow

                while current_edge[current] < len(network[current]):
                    edge_index = current_edge[current]
                    edge = network[current][edge_index]
                    if edge.capacity > 0 and level[edge.target] == level[current] + 1:
                        nodes.append(edge.target)
                        path.append((current, edge_index))
                        bottleneck.append(min(bottleneck[-1], edge.capacity))
                        break
                    current_edge[current] += 1
                else:
                    level[current] = -1
                    nodes.pop()
                    bottleneck.pop()
                    if path:
                        parent, _ = path.pop()
                        current_edge[parent] += 1
            return 0

        while (flow := send_one()) > 0:
            total += flow

    reachable = {source}
    queue = deque([source])
    while queue:
        current = queue.popleft()
        for edge in network[current]:
            if edge.capacity > 0 and edge.target not in reachable:
                reachable.add(edge.target)
                queue.append(edge.target)
    return total, reachable


def _restore_target(checkpoint: str, kinds: dict[str, str], affected: set[str],
                    predecessors: dict[str, str | None]) -> str:
    predecessor = predecessors.get(checkpoint)
    if predecessor is None:
        return "initialization"
    if predecessor not in affected and kinds.get(predecessor) == "checkpoint":
        return predecessor
    return "latest_unaffected_ancestor"


def minimum_recovery_cut(
    graph: DependencyGraph,
    changed_ids: Iterable[str],
    *,
    boundary: str,
    preceding_checkpoints: dict[str, str | None] | None = None,
    node_costs: Mapping[str, RecoveryCostVector] | None = None,
    cost_policy: RecoveryCostPolicy | None = None,
) -> MinimumRecoveryCut:
    """Find an exact minimum-cardinality repair-target separator by vertex cut.

    A repair target is a supported artifact that can be quarantined while its
    current generation is rebuilt or reconciled. Changed source roots cannot be
    chosen as cuts; their exclusion from future training is a mandatory action.
    When several equally small cuts exist, sorted node IDs and sorted graph
    edges make the returned cut deterministic for a fixed graph identity.
    """
    if boundary not in BOUNDARIES:
        raise ValueError("unknown training lifecycle boundary")
    if cost_policy is not None and not isinstance(cost_policy, RecoveryCostPolicy):
        raise ValueError("cost policy must be a RecoveryCostPolicy")
    changed = set(changed_ids)
    if not changed:
        raise ValueError("minimum recovery requires at least one changed node")
    kinds = graph.kinds
    if not changed <= kinds.keys():
        raise ValueError("changed nodes must be members of the dependency graph")
    affected = graph.descendants(changed)
    sinks = _protected_sink_ids(kinds, affected, boundary)
    affected_checkpoint = any(kinds[item] == "checkpoint" for item in affected)
    policy_actions = None if cost_policy is None else set(cost_policy.allowed_actions)
    candidates = tuple(sorted(
        node_id for node_id in affected
        if (action := _repair_action(kinds[node_id], boundary,
                                     affected_checkpoint=affected_checkpoint)) is not None
        and (policy_actions is None or action in policy_actions)
    ))
    if (node_costs is None) != (cost_policy is None):
        raise ValueError("cost-aware recovery requires both node costs and an explicit policy")
    if node_costs is not None:
        if set(node_costs) != set(candidates):
            raise ValueError("cost-aware recovery needs exactly one cost vector per actionable target")
        if any(not isinstance(cost, RecoveryCostVector) for cost in node_costs.values()):
            raise ValueError("every actionable target needs a validated RecoveryCostVector")

    node_ids = tuple(sorted(affected))
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    source = 2 * len(node_ids)
    sink = source + 1
    network: list[list[_ResidualEdge]] = [[] for _ in range(sink + 1)]
    cost_input_sha256: str | None = None
    if node_costs is None:
        candidate_capacities = {node_id: 1 for node_id in candidates}
        objective = "minimum number of quarantined repair targets separating changed inputs from protected sinks"
    else:
        assert cost_policy is not None
        # The radix makes cardinality a deterministic secondary objective while
        # preserving the caller's weighted cost as the primary exact objective.
        radix = len(candidates) + 1
        candidate_capacities = {
            node_id: cost_policy.score(node_costs[node_id]) * radix + 1
            for node_id in candidates
        }
        objective = "minimum weighted recovery cost, then minimum quarantine cardinality"
    infinite_capacity = sum(candidate_capacities.values()) + 1
    candidate_set = set(candidates)
    candidate_edges: dict[str, tuple[int, int]] = {}

    for node_id in node_ids:
        index = node_index[node_id]
        edge_index = _add_edge(
            network, 2 * index, 2 * index + 1,
            candidate_capacities[node_id] if node_id in candidate_set else infinite_capacity,
        )
        if node_id in candidate_set:
            candidate_edges[node_id] = (2 * index, edge_index)
    for left, right in graph.edges:
        if left in affected and right in affected:
            _add_edge(network, 2 * node_index[left] + 1, 2 * node_index[right], infinite_capacity)
    for changed_id in sorted(changed):
        index = node_index[changed_id]
        # Source facts are not cuts: disconnect only after the changed fact.
        source_vertex = 2 * index + (1 if kinds[changed_id] in _SOURCE_KINDS else 0)
        _add_edge(network, source, source_vertex, infinite_capacity)
    for sink_id in sinks:
        _add_edge(network, 2 * node_index[sink_id] + 1, sink, infinite_capacity)

    flow, reachable = _maximum_flow(network, source, sink, infinite_capacity)
    if flow >= infinite_capacity:
        raise RuntimeError("no finite cut exists in the declared repair action vocabulary")
    cut = tuple(sorted(
        node_id for node_id, (vertex, edge_index) in candidate_edges.items()
        if vertex in reachable and network[vertex][edge_index].target not in reachable
    ))
    if node_costs is None:
        objective_cost = len(cut)
        if objective_cost != flow:
            raise AssertionError("max-flow/min-cut certificate cardinality mismatch")
        cost_components: tuple[tuple[str, int], ...] = ()
        cost_policy_sha256 = None
    else:
        assert cost_policy is not None
        objective_cost = sum(cost_policy.score(node_costs[node_id]) for node_id in cut)
        expected_encoded_cost = objective_cost * (len(candidates) + 1) + len(cut)
        if expected_encoded_cost != flow:
            raise AssertionError("weighted max-flow/min-cut certificate cost mismatch")
        totals = {
            name: sum(getattr(node_costs[node_id], name) for node_id in cut)
            for name in _COST_COMPONENTS
        }
        cost_components = tuple((name, totals[name]) for name in _COST_COMPONENTS)
        cost_policy_sha256 = cost_policy.sha256
        input_payload = {
            "schema_version": "newera-rag7-recovery-cost-input-v1",
            "edges": [list(edge) for edge in sorted(graph.edges)],
            "node_kinds": [list(item) for item in sorted(graph.node_kinds)],
            "changed_ids": sorted(changed),
            "boundary": boundary,
            "policy_sha256": cost_policy_sha256,
            "node_costs": {node_id: node_costs[node_id].to_dict() for node_id in candidates},
        }
        cost_input_sha256 = hashlib.sha256(json.dumps(
            input_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()

    # Independently verify the returned separator against graph reachability.
    adjacency: dict[str, list[str]] = defaultdict(list)
    for left, right in graph.edges:
        adjacency[left].append(right)
    blocked = set(cut)
    visited = set(changed) - blocked
    queue = deque(sorted(visited))
    while queue:
        current = queue.popleft()
        for target in adjacency.get(current, ()):
            if target not in blocked and target not in visited:
                visited.add(target)
                queue.append(target)
    separator_verified = not (visited & set(sinks))
    if not separator_verified:
        raise AssertionError("minimum cut does not disconnect changed inputs from protected sinks")

    actions: dict[str, set[str]] = defaultdict(set)
    for changed_id in changed:
        if kinds[changed_id] in _SOURCE_KINDS:
            actions["exclude_from_future_pool"].add(changed_id)
    for node_id in cut:
        action = _repair_action(
            kinds[node_id], boundary,
            affected_checkpoint=any(kinds[item] == "checkpoint" for item in affected),
        )
        if action is None or action not in ALLOWED_ACTIONS:
            raise AssertionError("minimum cut selected a node without a safe repair action")
        actions[action].add(node_id)
        if action == "invalidate_checkpoint":
            actions["restore_preceding_checkpoint"].add(
                _restore_target(node_id, kinds, affected, preceding_checkpoints or {})
            )
    plan = RecoveryPlan(
        boundary, tuple(sorted(affected)),
        tuple((action, tuple(sorted(targets))) for action, targets in sorted(actions.items()) if targets),
    )
    return MinimumRecoveryCut(
        plan=plan,
        repair_cut=cut,
        protected_sinks=sinks,
        cut_cardinality=len(cut),
        max_flow_value=flow,
        separator_verified=separator_verified,
        objective_cost=objective_cost,
        cost_components=cost_components,
        cost_policy_sha256=cost_policy_sha256,
        cost_input_sha256=cost_input_sha256 if node_costs is not None else None,
        objective=objective,
    )
