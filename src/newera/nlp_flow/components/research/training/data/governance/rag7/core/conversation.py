"""Multi-turn structured answers with claim-level evidence and live rechecks."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable

from .query import GovernanceQueryService
from ..recovery.impact import DependencyGraph


_VIEWS = frozenset({"historical", "current", "training_lineage", "counterfactual"})


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def verify_grounded_answer(answer: dict[str, Any]) -> bool:
    """Independently check claim/citation membership and claim-span digests."""
    if not isinstance(answer, dict) or answer.get("schema_version") != "newera-rag7-grounded-answer-v2":
        return False
    claims = answer.get("claims")
    citations = answer.get("citations")
    if not isinstance(claims, list) or not isinstance(citations, list):
        return False
    if not answer.get("turn_id") or not answer.get("snapshot_id") or not answer.get("purpose"):
        return False
    if answer.get("raw_query_or_source_text_stored") is not False:
        return False
    if (not isinstance(answer.get("authorization_rechecks"), int)
            or answer["authorization_rechecks"] < 2
            or answer.get("snapshot_rechecks") != 2):
        return False
    citations_by_id: dict[str, dict[str, Any]] = {}
    for citation in citations:
        if not isinstance(citation, dict):
            return False
        citation_id = citation.get("citation_id")
        payload = {key: value for key, value in citation.items() if key != "citation_id"}
        if citation_id != "urn:newera:rag7:citation:" + _sha256(payload):
            return False
        if citation_id in citations_by_id:
            return False
        if citation.get("snapshot_id") != answer["snapshot_id"]:
            return False
        if citation.get("purpose") != answer["purpose"]:
            return False
        if citation.get("record_id") != answer.get("record_id"):
            return False
        if (not citation.get("record_revision_id")
                or not isinstance(citation.get("authorization_binding_id"), str)
                or not citation["authorization_binding_id"]
                or not isinstance(citation.get("authorization_basis"), str)
                or not citation["authorization_basis"]):
            return False
        grant_id = citation.get("grant_id")
        grant_ids = citation.get("grant_ids")
        if grant_id is not None and (not isinstance(grant_id, str) or not grant_id):
            return False
        if (not isinstance(grant_ids, list)
                or not all(isinstance(item, str) and item for item in grant_ids)
                or (grant_id is not None and grant_id not in grant_ids)):
            return False
        record_content_sha256 = citation.get("record_content_sha256")
        if record_content_sha256 is not None and (
            not isinstance(record_content_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", record_content_sha256) is None
        ):
            return False
        generation = citation.get("store_generation")
        if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
            return False
        event_id = citation.get("event_id")
        payload_hash = citation.get("payload_sha256")
        if event_id is None and payload_hash is not None:
            return False
        if event_id is not None and (
            not isinstance(event_id, str) or not isinstance(payload_hash, str)
            or len(payload_hash) != 64
        ):
            return False
        if event_id is not None:
            try:
                bytes.fromhex(payload_hash)
            except ValueError:
                return False
        span = citation.get("evidence_span")
        if not isinstance(span, dict) or not isinstance(span.get("json_pointer"), str):
            return False
        pointer_kind = span.get("pointer_kind")
        if event_id is None:
            if pointer_kind != "result" or citation.get("event_revision_relation") != "not_applicable":
                return False
        elif pointer_kind not in {"event_field", "source_revision_binding"}:
            return False
        elif citation.get("event_revision_relation") not in {
            "record_identity_only", "same_source_revision", "revision_matches_content_unknown",
            "different_source_revision",
        }:
            return False
        bindings = citation.get("authorized_source_bindings")
        if (not isinstance(bindings, list) or not bindings
                or not any(binding.get("source_id") == answer.get("record_id")
                           for binding in bindings if isinstance(binding, dict))):
            return False
        if any(
            not isinstance(binding, dict)
            or not isinstance(binding.get("source_id"), str)
            or not isinstance(binding.get("record_revision_id"), str)
            or not isinstance(binding.get("authorization_binding_id"), str)
            or not binding.get("authorization_binding_id")
            or (binding.get("content_sha256") is not None
                and (not isinstance(binding.get("content_sha256"), str)
                     or re.fullmatch(r"[0-9a-f]{64}", binding.get("content_sha256", "")) is None))
            or (binding.get("grant_id") is not None
                and (not isinstance(binding.get("grant_id"), str) or not binding.get("grant_id")))
            for binding in bindings
        ):
            return False
        primary_binding = next(
            binding for binding in bindings if binding["source_id"] == answer.get("record_id")
        )
        if (primary_binding["record_revision_id"] != citation.get("record_revision_id")
                or primary_binding["authorization_binding_id"] != citation.get("authorization_binding_id")
                or primary_binding.get("content_sha256") != citation.get("record_content_sha256")
                or primary_binding["grant_id"] != citation.get("grant_id")):
            return False
        citations_by_id[citation_id] = citation
    if bool(claims) != bool(answer.get("answerable")):
        return False
    referenced_citations: set[str] = set()
    for claim in claims:
        if not isinstance(claim, dict) or claim.get("citation_id") not in citations_by_id:
            return False
        citation_id = claim["citation_id"]
        referenced_citations.add(citation_id)
        expected_claim_id = "urn:newera:rag7:claim:" + _sha256({
            "turn_id": answer["turn_id"], "field": claim.get("field"),
            "value": claim.get("value"), "citation_id": citation_id,
        })
        if claim.get("claim_id") != expected_claim_id:
            return False
        citation = citations_by_id[citation_id]
        span = citation["evidence_span"]
        if span.get("value_sha256") != _sha256(claim.get("value")):
            return False
        event_id = citation.get("event_id")
        if event_id is None:
            if span["json_pointer"] != f"#/result/{claim.get('field')}":
                return False
        elif span["pointer_kind"] == "event_field":
            if span["json_pointer"] != f"#/events/{event_id}/{claim.get('field')}":
                return False
        else:
            match = re.fullmatch(
                re.escape(f"#/events/{event_id}/payload/source_revision_bindings/") + r"(?:0|[1-9][0-9]*)",
                span["json_pointer"],
            )
            value = claim.get("value")
            if (claim.get("field") != "source_revision_binding" or match is None
                    or not isinstance(value, dict) or value.get("record_id") != answer.get("record_id")
                    or not isinstance(value.get("upstream_revision"), str)):
                return False
            revision_identity = {
                key: value.get(key) for key in (
                    "record_id", "dataset_id", "upstream_revision", "split", "content_sha256",
                )
            }
            if (value.get("source_revision_id")
                    != "urn:newera:rag7:source-revision:" + _sha256(revision_identity)):
                return False
            expected_relation = (
                "same_source_revision"
                if (value["upstream_revision"] == citation.get("record_revision_id")
                    and value["content_sha256"] == citation.get("record_content_sha256"))
                else "revision_matches_content_unknown"
                if (value["upstream_revision"] == citation.get("record_revision_id")
                    and citation.get("record_content_sha256") is None)
                else "different_source_revision"
            )
            if citation.get("event_revision_relation") != expected_relation:
                return False
        if (event_id is not None and claim.get("field") != "source_revision_binding"
                and citation.get("event_revision_relation") != "record_identity_only"):
            return False
    return referenced_citations == set(citations_by_id)


def _authorized_source_scope_sha256(answer: dict[str, Any]) -> str | None:
    """Digest the exact source identities live-authorized for one structured view."""
    citations = answer.get("citations")
    if not isinstance(citations, list) or not citations:
        return None
    scopes = []
    for citation in citations:
        bindings = citation.get("authorized_source_bindings") if isinstance(citation, dict) else None
        if not isinstance(bindings, list) or not bindings:
            return None
        normalized = sorted(
            ({key: binding.get(key) for key in (
                "source_id", "record_revision_id", "content_sha256",
                "authorization_binding_id", "grant_id",
            )} for binding in bindings if isinstance(binding, dict)),
            key=lambda item: item["source_id"],
        )
        if len(normalized) != len(bindings):
            return None
        scopes.append(normalized)
    if any(scope != scopes[0] for scope in scopes[1:]):
        return None
    return _sha256(scopes[0])


class GroundedConversation:
    """A structured query session that cannot publish without current authority.

    Authorization and snapshot state are callbacks to the caller's authoritative
    catalog. Each successful turn rechecks both before evidence access and again
    before returning. The service copies whitelisted event fields; it does not
    generate free-form prose or expose the event payload.
    """

    def __init__(
        self,
        service: GovernanceQueryService,
        *,
        snapshot_id: str,
        purpose: str,
        authorization_recheck: Callable[[str, str], dict[str, Any]],
        snapshot_is_current: Callable[[str], bool],
    ) -> None:
        if not snapshot_id or not purpose:
            raise ValueError("conversation requires a snapshot identity and purpose")
        self.service = service
        self.snapshot_id = snapshot_id
        self.purpose = purpose
        self._authorization_recheck = authorization_recheck
        self._snapshot_is_current = snapshot_is_current
        self._record_context: str | None = None
        self._turns: list[dict[str, str]] = []

    @property
    def turns(self) -> tuple[dict[str, str], ...]:
        """Return the minimal non-content conversational context."""
        return tuple(dict(turn) for turn in self._turns)

    def _authorized_binding(self, record_id: str) -> dict[str, Any]:
        binding = self._authorization_recheck(record_id, self.purpose)
        if not isinstance(binding, dict) or binding.get("allowed") is not True:
            raise PermissionError("live authorization denied the requested governance answer")
        if binding.get("purpose") != self.purpose:
            raise PermissionError("live authorization purpose differs from the conversation scope")
        if not isinstance(binding.get("record_revision_id"), str) or not binding["record_revision_id"]:
            raise PermissionError("live authorization lacks a record revision binding")
        authorization_binding_id = binding.get("authorization_binding_id")
        if not authorization_binding_id:
            # Compatibility for the development fixture callback contract.
            authorization_binding_id = binding.get("grant_id")
        if not isinstance(authorization_binding_id, str) or not authorization_binding_id:
            raise PermissionError("live authorization lacks a current authorization binding ID")
        basis = binding.get("authorization_basis", "legacy_grant_binding")
        if not isinstance(basis, str) or not basis:
            raise PermissionError("live authorization lacks an authorization basis")
        grant_id = binding.get("grant_id")
        if grant_id is not None and (not isinstance(grant_id, str) or not grant_id):
            raise PermissionError("live authorization grant ID is malformed")
        grant_ids = binding.get("grant_ids", [] if grant_id is None else [grant_id])
        if (not isinstance(grant_ids, list)
                or not all(isinstance(item, str) and item for item in grant_ids)
                or (grant_id is not None and grant_id not in grant_ids)):
            raise PermissionError("live authorization grant ID list is malformed")
        content_sha256 = binding.get("content_sha256")
        if content_sha256 is not None and (
            not isinstance(content_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", content_sha256) is None
        ):
            raise PermissionError("live authorization content binding is malformed")
        generation = binding.get("store_generation")
        if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
            raise PermissionError("live authorization lacks a valid store generation")
        if binding.get("record_id", record_id) != record_id:
            raise PermissionError("live authorization binding is for a different record")
        return {
            **binding,
            "authorization_binding_id": authorization_binding_id,
            "authorization_basis": basis,
            "grant_id": grant_id,
            "grant_ids": list(grant_ids),
            "content_sha256": content_sha256,
        }

    @staticmethod
    def _event_facts(
        result: dict[str, Any], record_id: str,
    ) -> list[tuple[str, Any, dict[str, Any], str]]:
        facts: list[tuple[str, Any, dict[str, Any], str]] = []
        for event in result.get("events", []):
            for field in (
                "event_id", "event_type", "subject_id", "trace_id", "recorded_at_utc",
                "valid_from_utc", "valid_until_utc", "temporal_status", "payload_sha256",
            ):
                if field in event and event[field] is not None:
                    facts.append((
                        field, event[field], event, f"#/events/{event['event_id']}/{field}",
                    ))
            bindings = event.get("payload", {}).get("source_revision_bindings", [])
            if isinstance(bindings, list):
                for index, binding in enumerate(bindings):
                    if isinstance(binding, dict) and binding.get("record_id") == record_id:
                        facts.append((
                            "source_revision_binding", binding, event,
                            f"#/events/{event['event_id']}/payload/source_revision_bindings/{index}",
                        ))
        if result.get("view") == "training_lineage" and isinstance(result.get("evidence_contract"), dict):
            facts.append((
                "evidence_contract", result["evidence_contract"], None,
                "#/result/evidence_contract",
            ))
        return facts

    @staticmethod
    def _view_facts(
        result: dict[str, Any],
    ) -> list[tuple[str, Any, dict[str, Any] | None, str | None]]:
        facts: list[tuple[str, Any, dict[str, Any] | None, str | None]] = []
        for field in ("boundary", "changed_ids", "affected_ids", "minimum_recovery"):
            if field in result:
                facts.append((field, result[field], None, None))
        return facts

    @staticmethod
    def _authorization_facts(
        binding: dict[str, Any],
    ) -> list[tuple[str, Any, None, None]]:
        """Expose the checked current-purpose result as explicit structured claims."""
        facts: list[tuple[str, Any, None, None]] = [
            ("requested_purpose_currently_allowed", True, None, None),
            ("authorization_basis", binding["authorization_basis"], None, None),
            ("authorization_binding_id", binding["authorization_binding_id"], None, None),
            ("active_route_grant_ids", binding["grant_ids"], None, None),
            ("authorization_store_generation", binding["store_generation"], None, None),
        ]
        valid_until = binding.get("valid_until")
        if valid_until is not None:
            facts.append(("authorization_valid_until", valid_until, None, None))
        return facts

    def answer(
        self,
        *,
        view: str,
        knowledge_time_utc: str,
        valid_time_utc: str,
        identifier: str | None = None,
        graph: DependencyGraph | None = None,
        changed_ids: set[str] | None = None,
        boundary: str | None = None,
    ) -> dict[str, Any]:
        """Answer one structured turn; omitted identifiers resolve from the prior turn."""
        if view not in _VIEWS:
            raise ValueError("unsupported governed conversation view")
        if identifier is not None and (not isinstance(identifier, str) or not identifier):
            raise ValueError("identifier must be a nonempty stable string")
        record_id = self._record_context if identifier is None else identifier
        if record_id is None:
            raise ValueError("first conversation turn requires a stable record identifier")
        changed_set = set(changed_ids) if changed_ids is not None else None
        if view == "counterfactual" and (graph is None or not changed_set or boundary is None):
            raise ValueError("counterfactual turn requires graph, changed IDs, and boundary")
        authorization_scope = (
            sorted({record_id, *(changed_set or set())})
            if view == "counterfactual" else [record_id]
        )
        if self._snapshot_is_current(self.snapshot_id) is not True:
            raise PermissionError("governance snapshot is stale before query execution")
        first_bindings = {
            scoped_id: self._authorized_binding(scoped_id)
            for scoped_id in authorization_scope
        }
        first_binding = first_bindings[record_id]

        if view == "historical":
            result = self.service.historical_view(
                record_id, knowledge_time_utc=knowledge_time_utc,
                valid_time_utc=valid_time_utc,
            )
            facts = self._event_facts(result, record_id)
        elif view == "current":
            result = self.service.current_view(
                record_id, knowledge_time_utc=knowledge_time_utc,
                valid_time_utc=valid_time_utc,
            )
            facts = self._event_facts(result, record_id)
        elif view == "training_lineage":
            result = self.service.training_lineage(
                record_id, knowledge_time_utc=knowledge_time_utc,
                valid_time_utc=valid_time_utc,
            )
            facts = self._event_facts(result, record_id)
        else:
            assert graph is not None and changed_set is not None and boundary is not None
            result = self.service.counterfactual_view(
                graph, changed_set, boundary=boundary,
            )
            facts = self._view_facts(result)

        final_bindings = {
            scoped_id: self._authorized_binding(scoped_id)
            for scoped_id in authorization_scope
        }
        if any(
            final_bindings[scoped_id][field] != first_bindings[scoped_id][field]
            for scoped_id in authorization_scope
            for field in ("grant_id", "grant_ids", "authorization_binding_id", "authorization_basis",
                          "record_revision_id", "content_sha256", "purpose", "store_generation")
        ):
            raise PermissionError("authorization binding changed during answer construction")
        if self._snapshot_is_current(self.snapshot_id) is not True:
            raise PermissionError("governance snapshot became stale during answer construction")
        if view == "current":
            facts.extend(self._authorization_facts(final_bindings[record_id]))

        turn_number = len(self._turns) + 1
        turn_id = "urn:newera:rag7:turn:" + _sha256({
            "snapshot_id": self.snapshot_id,
            "turn_number": turn_number,
            "record_id": record_id,
            "view": view,
        })
        claims: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        for field, value, event, evidence_pointer in facts:
            pointer = evidence_pointer or (
                f"#/events/{event['event_id']}/{field}" if event else f"#/result/{field}"
            )
            if event is None:
                pointer_kind = "result"
                event_revision_relation = "not_applicable"
            elif field == "source_revision_binding":
                pointer_kind = "source_revision_binding"
                event_revision_relation = (
                    "same_source_revision"
                    if (value.get("upstream_revision") == first_binding["record_revision_id"]
                        and value.get("content_sha256") == first_binding.get("content_sha256"))
                    else "revision_matches_content_unknown"
                    if (value.get("upstream_revision") == first_binding["record_revision_id"]
                        and first_binding.get("content_sha256") is None)
                    else "different_source_revision"
                )
            else:
                pointer_kind = "event_field"
                event_revision_relation = "record_identity_only"
            citation_payload = {
                "record_id": record_id,
                "record_revision_id": first_binding["record_revision_id"],
                "record_content_sha256": first_binding.get("content_sha256"),
                "authorization_binding_id": first_binding["authorization_binding_id"],
                "authorization_basis": first_binding["authorization_basis"],
                "purpose": self.purpose,
                "grant_id": first_binding["grant_id"],
                "grant_ids": first_binding["grant_ids"],
                "store_generation": first_binding["store_generation"],
                "authorized_source_bindings": [
                    {
                        "source_id": scoped_id,
                        "record_revision_id": first_bindings[scoped_id]["record_revision_id"],
                        "content_sha256": first_bindings[scoped_id].get("content_sha256"),
                        "authorization_binding_id": first_bindings[scoped_id]["authorization_binding_id"],
                        "grant_id": first_bindings[scoped_id]["grant_id"],
                    }
                    for scoped_id in authorization_scope
                ],
                "snapshot_id": self.snapshot_id,
                "event_id": None if event is None else event["event_id"],
                "payload_sha256": None if event is None else event["payload_sha256"],
                "event_revision_relation": event_revision_relation,
                "evidence_span": {
                    "json_pointer": pointer,
                    "pointer_kind": pointer_kind,
                    "value_sha256": _sha256(value),
                },
            }
            citation_id = "urn:newera:rag7:citation:" + _sha256(citation_payload)
            citations.append({"citation_id": citation_id, **citation_payload})
            claims.append({
                "claim_id": "urn:newera:rag7:claim:" + _sha256({
                    "turn_id": turn_id, "field": field, "value": value,
                    "citation_id": citation_id,
                }),
                "field": field,
                "value": value,
                "citation_id": citation_id,
            })

        answer = {
            "schema_version": "newera-rag7-grounded-answer-v2",
            "turn_id": turn_id,
            "turn_number": turn_number,
            "view": view,
            "record_id": record_id,
            "purpose": self.purpose,
            "snapshot_id": self.snapshot_id,
            "answerable": bool(claims),
            "claims": claims,
            "citations": citations,
            "authorization_rechecks": 2 * len(authorization_scope),
            "snapshot_rechecks": 2,
            "semantic_entailment": "structured field binding only; free-form semantic answer quality is not evaluated",
            "raw_query_or_source_text_stored": False,
        }
        if not verify_grounded_answer(answer):
            raise RuntimeError("constructed answer failed independent claim/citation validation")
        self._turns.append({"turn_id": turn_id, "record_id": record_id, "view": view})
        self._record_context = record_id
        return answer

    def answer_dossier(self, requests: list[dict[str, Any]]) -> dict[str, Any]:
        """Answer a bounded multi-view request as one authorization-consistent unit.

        Each view uses the ordinary claim/citation verifier and live checks. The
        outer checks ensure that a caller receives the whole dossier only when
        its shared snapshot and primary-record authorization remained stable
        across every turn. Raw question text and graph payloads are never copied
        into the returned artifact; graph inputs are represented by a digest.
        """
        if not isinstance(requests, list) or not 2 <= len(requests) <= 20:
            raise ValueError("a dossier requires between two and twenty typed view requests")

        normalized_requests: list[dict[str, Any]] = []
        identifiers: set[str] = set()
        counterfactual_scopes: set[tuple[str, ...]] = set()
        for request in requests:
            if not isinstance(request, dict):
                raise ValueError("each dossier view request must be an object")
            view = request.get("view")
            if view not in _VIEWS:
                raise ValueError("dossier contains an unsupported governance view")
            common_fields = {"view", "knowledge_time_utc", "valid_time_utc", "identifier"}
            expected_fields = common_fields | (
                {"graph", "changed_ids", "boundary"} if view == "counterfactual" else set()
            )
            if set(request) - expected_fields or not common_fields - {"identifier"} <= set(request):
                raise ValueError("dossier view request fields do not match its view")
            for field in ("knowledge_time_utc", "valid_time_utc"):
                value = request.get(field)
                if not isinstance(value, str) or not value.strip() or len(value) > 128:
                    raise ValueError(f"dossier {field} must be a bounded nonempty timestamp")
            identifier = request.get("identifier")
            if identifier is not None:
                if not isinstance(identifier, str) or not identifier:
                    raise ValueError("dossier identifiers must be nonempty stable strings")
                identifiers.add(identifier)

            normalized: dict[str, Any] = {
                "view": view,
                "knowledge_time_utc": request["knowledge_time_utc"],
                "valid_time_utc": request["valid_time_utc"],
            }
            if view == "counterfactual":
                graph = request.get("graph")
                changed_ids = request.get("changed_ids")
                boundary = request.get("boundary")
                if not isinstance(graph, DependencyGraph):
                    raise ValueError("counterfactual dossier views require a typed dependency graph")
                if (not isinstance(changed_ids, (list, tuple, set)) or not changed_ids
                        or not all(isinstance(item, str) and item for item in changed_ids)
                        or len(set(changed_ids)) != len(changed_ids)):
                    raise ValueError("counterfactual dossier views require unique stable changed IDs")
                if not isinstance(boundary, str) or not boundary:
                    raise ValueError("counterfactual dossier views require a typed lifecycle boundary")
                graph_digest = _sha256({
                    "edges": sorted([list(edge) for edge in graph.edges]),
                    "node_kinds": sorted([list(item) for item in graph.node_kinds]),
                })
                normalized["changed_ids"] = sorted(changed_ids)
                counterfactual_scopes.add(tuple(normalized["changed_ids"]))
                normalized["boundary"] = boundary
                normalized["graph_sha256"] = graph_digest
                normalized["_graph"] = graph
            normalized_requests.append(normalized)

        if len(identifiers) > 1:
            raise ValueError("one dossier must resolve every view to the same primary record")
        if len(counterfactual_scopes) > 1:
            raise ValueError("counterfactual views in one dossier must use the same changed-source scope")
        primary_record_id = next(iter(identifiers), self._record_context)
        if primary_record_id is None:
            raise ValueError("the first dossier requires a stable primary record identifier")
        if self._record_context is not None and self._record_context != primary_record_id:
            raise ValueError("dossier primary record differs from the existing conversation context")

        plan: list[dict[str, Any]] = []
        for item in normalized_requests:
            plan_item = {key: value for key, value in item.items() if key != "_graph"}
            plan.append(plan_item)
        plan_sha256 = _sha256(plan)
        prior_turns = list(self._turns)
        prior_context = self._record_context
        authorization_checks = 0
        snapshot_checks = 0

        def check_snapshot() -> None:
            nonlocal snapshot_checks
            snapshot_checks += 1
            if self._snapshot_is_current(self.snapshot_id) is not True:
                raise PermissionError("governance snapshot changed during dossier construction")

        def check_authorization() -> str:
            nonlocal authorization_checks
            authorization_checks += 1
            binding = self._authorized_binding(primary_record_id)
            return authorization_binding_digest(binding)

        def authorization_binding_digest(binding: dict[str, Any]) -> str:
            return _sha256({
                key: binding[key] for key in (
                    "record_id", "purpose", "authorization_binding_id", "authorization_basis",
                    "grant_id", "grant_ids", "record_revision_id", "content_sha256", "store_generation",
                )
            })

        try:
            check_snapshot()
            initial_binding_sha256 = check_authorization()
            first_binding = self._authorized_binding(primary_record_id)
            authorization_checks += 1
            if authorization_binding_digest(first_binding) != initial_binding_sha256:
                raise PermissionError("primary-record authorization changed before dossier construction")
            binding_generation = first_binding["store_generation"]
            binding_receipt = {
                key: first_binding[key] for key in (
                    "record_id", "purpose", "authorization_binding_id", "authorization_basis",
                    "grant_id", "grant_ids", "record_revision_id", "content_sha256", "store_generation",
                )
            }
            steps: list[dict[str, Any]] = []
            for request, plan_item in zip(normalized_requests, plan, strict=True):
                check_snapshot()
                before_sha256 = check_authorization()
                if before_sha256 != initial_binding_sha256:
                    raise PermissionError("primary-record authorization changed between dossier views")
                answer = self.answer(
                    view=request["view"],
                    identifier=primary_record_id,
                    knowledge_time_utc=request["knowledge_time_utc"],
                    valid_time_utc=request["valid_time_utc"],
                    graph=request.get("_graph"),
                    changed_ids=set(request["changed_ids"]) if request["view"] == "counterfactual" else None,
                    boundary=request.get("boundary"),
                )
                # `answer` performs a pre/post snapshot check around its own
                # evidence read; account for both in the dossier receipt.
                snapshot_checks += 2
                after_sha256 = check_authorization()
                if after_sha256 != initial_binding_sha256:
                    raise PermissionError("primary-record authorization changed during dossier construction")
                check_snapshot()
                if (answer.get("record_id") != primary_record_id
                        or answer.get("purpose") != self.purpose
                        or answer.get("snapshot_id") != self.snapshot_id
                        or not verify_grounded_answer(answer)):
                    raise PermissionError("a dossier view is not grounded in the shared record and snapshot")
                steps.append({
                    "view": plan_item["view"],
                    "answer": answer,
                    "authorization_binding_sha256": after_sha256,
                    "authorization_scope_sha256": _authorized_source_scope_sha256(answer),
                })
            final_binding_sha256 = check_authorization()
            if final_binding_sha256 != initial_binding_sha256:
                raise PermissionError("primary-record authorization changed before dossier publication")
            check_snapshot()
            answer_digests = [_sha256(step["answer"]) for step in steps]
            dossier_identity = {
                "plan_sha256": plan_sha256,
                "answer_sha256": answer_digests,
                "authorization_binding_sha256": initial_binding_sha256,
                "store_generation": binding_generation,
            }
            dossier = {
                "schema_version": "newera-rag7-grounded-dossier-v1",
                "dossier_id": "urn:newera:rag7:dossier:" + _sha256(dossier_identity),
                "record_id": primary_record_id,
                "purpose": self.purpose,
                "snapshot_id": self.snapshot_id,
                "plan": plan,
                "plan_sha256": plan_sha256,
                "steps": steps,
                "answer_sha256": answer_digests,
                "authorization_binding": binding_receipt,
                "authorization_binding_sha256": initial_binding_sha256,
                "store_generation": binding_generation,
                "authorization_rechecks": authorization_checks + 2 * len(steps),
                "snapshot_rechecks": snapshot_checks,
                "raw_query_or_source_text_stored": False,
                "publication": "all_views_or_withhold_all",
            }
            if not verify_grounded_dossier(dossier):
                raise RuntimeError("assembled dossier failed its independent structural verifier")
            return dossier
        except BaseException:
            self._turns = prior_turns
            self._record_context = prior_context
            raise


def verify_grounded_dossier(dossier: dict[str, Any]) -> bool:
    """Verify every answer, plan binding, and cross-view identity in a dossier."""
    if not isinstance(dossier, dict) or dossier.get("schema_version") != "newera-rag7-grounded-dossier-v1":
        return False
    if set(dossier) != {
        "schema_version", "dossier_id", "record_id", "purpose", "snapshot_id", "plan", "plan_sha256",
        "steps", "answer_sha256", "authorization_binding", "authorization_binding_sha256", "store_generation",
        "authorization_rechecks", "snapshot_rechecks", "raw_query_or_source_text_stored", "publication",
    }:
        return False
    plan, steps = dossier.get("plan"), dossier.get("steps")
    if (not isinstance(plan, list) or not 2 <= len(plan) <= 20
            or not isinstance(steps, list) or len(steps) != len(plan)
            or dossier.get("publication") != "all_views_or_withhold_all"
            or dossier.get("raw_query_or_source_text_stored") is not False):
        return False
    if dossier.get("plan_sha256") != _sha256(plan):
        return False
    if (not isinstance(dossier.get("record_id"), str) or not dossier["record_id"]
            or not isinstance(dossier.get("purpose"), str) or not dossier["purpose"]
            or not isinstance(dossier.get("snapshot_id"), str) or not dossier["snapshot_id"]):
        return False
    if (not isinstance(dossier.get("authorization_binding_sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", dossier["authorization_binding_sha256"]) is None
            or isinstance(dossier.get("store_generation"), bool)
            or not isinstance(dossier.get("store_generation"), int)
            or dossier["store_generation"] < 0):
        return False
    binding = dossier.get("authorization_binding")
    if (not isinstance(binding, dict)
            or set(binding) != {
                "record_id", "purpose", "authorization_binding_id", "authorization_basis",
                "grant_id", "grant_ids", "record_revision_id", "content_sha256", "store_generation",
            }
            or binding.get("record_id") != dossier["record_id"]
            or binding.get("purpose") != dossier["purpose"]
            or binding.get("store_generation") != dossier["store_generation"]
            or not isinstance(binding.get("authorization_binding_id"), str)
            or not binding["authorization_binding_id"]
            or not isinstance(binding.get("authorization_basis"), str)
            or not binding["authorization_basis"]
            or not isinstance(binding.get("record_revision_id"), str)
            or not binding["record_revision_id"]
            or not isinstance(binding.get("grant_ids"), list)
            or not all(isinstance(item, str) and item for item in binding["grant_ids"])
            or (binding.get("grant_id") is not None and binding["grant_id"] not in binding["grant_ids"])
            or (binding.get("content_sha256") is not None
                and (not isinstance(binding["content_sha256"], str)
                     or re.fullmatch(r"[0-9a-f]{64}", binding["content_sha256"]) is None))
            or _sha256(binding) != dossier["authorization_binding_sha256"]):
        return False
    if (isinstance(dossier.get("authorization_rechecks"), bool)
            or not isinstance(dossier.get("authorization_rechecks"), int)
            or dossier["authorization_rechecks"] < 2 + 4 * len(steps)
            or isinstance(dossier.get("snapshot_rechecks"), bool)
            or not isinstance(dossier.get("snapshot_rechecks"), int)
            or dossier["snapshot_rechecks"] < 2 + 4 * len(steps)):
        return False
    answer_digests: list[str] = []
    for plan_item, step in zip(plan, steps, strict=True):
        if not isinstance(plan_item, dict):
            return False
        view = plan_item.get("view")
        expected_plan_fields = (
            {"view", "knowledge_time_utc", "valid_time_utc", "changed_ids", "boundary", "graph_sha256"}
            if view == "counterfactual" else {"view", "knowledge_time_utc", "valid_time_utc"}
        )
        if (view not in _VIEWS or set(plan_item) != expected_plan_fields
                or any(not isinstance(plan_item.get(field), str) or not plan_item[field]
                       for field in ("knowledge_time_utc", "valid_time_utc"))
                or (view == "counterfactual" and (
                    not isinstance(plan_item.get("boundary"), str) or not plan_item["boundary"]
                    or not isinstance(plan_item.get("changed_ids"), list)
                    or not plan_item["changed_ids"]
                    or not all(isinstance(item, str) and item for item in plan_item["changed_ids"])
                    or plan_item["changed_ids"] != sorted(set(plan_item["changed_ids"]))
                    or not isinstance(plan_item.get("graph_sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", plan_item["graph_sha256"]) is None
                ))):
            return False
        if (not isinstance(step, dict)
                or set(step) != {"view", "answer", "authorization_binding_sha256", "authorization_scope_sha256"}
                or step.get("view") != plan_item.get("view")):
            return False
        answer = step["answer"]
        if (not isinstance(answer, dict) or not verify_grounded_answer(answer)
                or answer.get("record_id") != dossier["record_id"]
                or answer.get("purpose") != dossier["purpose"]
                or answer.get("snapshot_id") != dossier["snapshot_id"]
                or answer.get("view") != plan_item.get("view")
                or step.get("authorization_binding_sha256") != dossier["authorization_binding_sha256"]
                or step.get("authorization_scope_sha256") != _authorized_source_scope_sha256(answer)):
            return False
        for citation in answer["citations"]:
            if any(citation.get(citation_key) != binding[binding_key] for citation_key, binding_key in (
                ("authorization_binding_id", "authorization_binding_id"),
                ("authorization_basis", "authorization_basis"),
                ("record_revision_id", "record_revision_id"),
                ("record_content_sha256", "content_sha256"),
                ("grant_id", "grant_id"),
                ("grant_ids", "grant_ids"),
                ("store_generation", "store_generation"),
            )):
                return False
        answer_digests.append(_sha256(answer))
    counterfactual_scope_digests = {
        step["authorization_scope_sha256"]
        for plan_item, step in zip(plan, steps, strict=True)
        if plan_item["view"] == "counterfactual"
    }
    if counterfactual_scope_digests and (
        None in counterfactual_scope_digests or len(counterfactual_scope_digests) != 1
    ):
        return False
    if answer_digests != dossier.get("answer_sha256"):
        return False
    expected_id = "urn:newera:rag7:dossier:" + _sha256({
        "plan_sha256": dossier["plan_sha256"],
        "answer_sha256": answer_digests,
        "authorization_binding_sha256": dossier["authorization_binding_sha256"],
        "store_generation": dossier["store_generation"],
    })
    return dossier.get("dossier_id") == expected_id
