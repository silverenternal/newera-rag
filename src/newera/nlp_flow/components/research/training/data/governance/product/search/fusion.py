"""Record-level reciprocal rank fusion for already authorized retrieval hits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any


@dataclass(frozen=True)
class RetrievalPolicy:
    """Versioned effective contract for one record-level product search."""

    profile_id: str
    candidate_budget: int = 50
    result_limit: int = 10
    rrf_k: int = 60
    branch_weights: tuple[tuple[str, float], ...] = (
        ("dense", 1.0), ("lexical", 1.0), ("symbol_definition", 1.0), ("symbol_exact", 1.0),
    )
    score_direction: str = "higher_is_better"
    deduplication: str = "record_id_keep_best_rank_per_branch"
    tie_break: str = "record_stable_id_ascending"
    symbol_search: bool = True
    symbol_priority: str = "definition_then_exact"
    ranking_granularity: str = "record"
    lexical_per_record_budget: int = 8
    schema_version: str = "newera-retrieval-policy-v1"

    def __post_init__(self) -> None:
        if self.schema_version != "newera-retrieval-policy-v1":
            raise ValueError("unsupported retrieval policy schema")
        if self.profile_id not in {"code_specialized", "general_text", "scoped_code"}:
            raise ValueError("retrieval profile must be code_specialized, scoped_code, or general_text")
        for name, value, minimum, maximum in (
            ("candidate_budget", self.candidate_budget, 1, 100),
            ("result_limit", self.result_limit, 1, 100),
            ("rrf_k", self.rrf_k, 1, 10000),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [{minimum},{maximum}]")
        if self.score_direction != "higher_is_better":
            raise ValueError("RRF and product candidate scores use higher_is_better ordering")
        if self.ranking_granularity not in {"record", "chunk"}:
            raise ValueError("ranking_granularity must be record or chunk")
        expected_dedup = ("record_id_keep_best_rank_per_branch" if self.ranking_granularity == "record"
                          else "chunk_id_keep_best_rank_per_branch")
        expected_tie_break = "record_stable_id_ascending" if self.ranking_granularity == "record" else "chunk_id_ascending"
        if self.deduplication != expected_dedup or self.tie_break != expected_tie_break:
            raise ValueError("unsupported retrieval policy deduplication or tie-break rule")
        if (isinstance(self.lexical_per_record_budget, bool) or not isinstance(self.lexical_per_record_budget, int)
                or not 1 <= self.lexical_per_record_budget <= 100):
            raise ValueError("lexical_per_record_budget must be an integer in [1,100]")
        if not isinstance(self.symbol_search, bool):
            raise ValueError("symbol_search must be boolean")
        if self.symbol_priority not in {"definition_then_exact", "none"}:
            raise ValueError("unsupported symbol priority rule")
        if self.profile_id == "general_text" and self.symbol_search:
            raise ValueError("general_text profile cannot silently enable code-symbol preference")
        if self.profile_id == "general_text" and self.symbol_priority != "none":
            raise ValueError("general_text profile cannot enable symbol priority")
        if self.profile_id in {"code_specialized", "scoped_code"} and self.symbol_priority != "definition_then_exact":
            raise ValueError("code_specialized profile requires definition_then_exact symbol priority")
        if (self.profile_id == "scoped_code") != (self.ranking_granularity == "chunk"):
            raise ValueError("scoped_code is the chunk-granularity profile; other profiles rank records")
        if (not isinstance(self.branch_weights, tuple) or not self.branch_weights
                or any(not isinstance(name, str) or not name
                       or isinstance(weight, bool) or not isinstance(weight, (int, float))
                       or not math.isfinite(float(weight)) or weight <= 0
                       for name, weight in self.branch_weights)
                or len({name for name, _weight in self.branch_weights}) != len(self.branch_weights)):
            raise ValueError("branch_weights must be unique named positive finite weights")

    @classmethod
    def named_profile(
        cls, profile_id: str, *, candidate_budget: int = 50, result_limit: int = 10, rrf_k: int = 60,
        lexical_per_record_budget: int = 8,
    ) -> "RetrievalPolicy":
        if profile_id == "code_specialized":
            return cls(profile_id=profile_id, candidate_budget=candidate_budget, result_limit=result_limit,
                       rrf_k=rrf_k)
        if profile_id == "general_text":
            return cls(profile_id=profile_id, candidate_budget=candidate_budget, result_limit=result_limit,
                       rrf_k=rrf_k, branch_weights=(("dense", 1.0), ("lexical", 1.0)),
                       symbol_search=False, symbol_priority="none")
        if profile_id == "scoped_code":
            return cls(
                profile_id=profile_id, candidate_budget=candidate_budget, result_limit=result_limit, rrf_k=rrf_k,
                branch_weights=(
                    ("dense_global", 1.0), ("lexical_local", 0.01), ("dense_alias", 0.3),
                    ("symbol_exact_local", 1.0), ("symbol_definition", 1.0), ("alias_unique_lexical", 1.0),
                    ("alias_path_lexical", 1.0), ("han_path_lexical", 1.0), ("path_acronym", 1.0),
                ),
                deduplication="chunk_id_keep_best_rank_per_branch", tie_break="chunk_id_ascending",
                symbol_search=True, symbol_priority="definition_then_exact", ranking_granularity="chunk",
                lexical_per_record_budget=lexical_per_record_budget,
            )
        raise ValueError("retrieval profile must be code_specialized, scoped_code, or general_text")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RetrievalPolicy":
        """Rebuild only a complete, explicitly versioned retrieval policy."""
        if not isinstance(value, dict):
            raise ValueError("retrieval policy must be an object")
        fields = set(cls.__dataclass_fields__)
        if set(value) != fields:
            raise ValueError("retrieval policy must contain the complete versioned contract")
        weights = value["branch_weights"]
        if not isinstance(weights, dict) or not weights:
            raise ValueError("retrieval policy branch_weights must be a nonempty object")
        if any(not isinstance(name, str) or not name for name in weights):
            raise ValueError("retrieval policy branch names must be nonempty strings")
        return cls(**{
            **value,
            "branch_weights": tuple(sorted(weights.items())),
        })

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["branch_weights"] = {key: weight for key, weight in self.branch_weights}
        return value

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def interpret_retrieval_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Classify a stored result without assigning current defaults to old output.

    Historical result files predate policy-bearing receipts. They remain readable
    as historical output, but an absent policy is reported as unversioned rather
    than reconstructed from today's profile defaults.
    """
    if not isinstance(receipt, dict):
        raise ValueError("retrieval receipt must be an object")
    configs = []
    effective = receipt.get("effective_config")
    if isinstance(effective, dict):
        configs.append(effective)
    if "retrieval_policy" in receipt or "retrieval_policy_sha256" in receipt:
        configs.append(receipt)
    hits = receipt.get("hits")
    if isinstance(hits, list):
        configs.extend(hit for hit in hits if isinstance(hit, dict)
                       and ("retrieval_policy" in hit or "retrieval_policy_sha256" in hit))
    policy_values = [config.get("retrieval_policy") for config in configs
                     if config.get("retrieval_policy") is not None]
    digests = [config.get("retrieval_policy_sha256") for config in configs
               if config.get("retrieval_policy_sha256") is not None]
    if not policy_values:
        return {
            "state": "legacy_unversioned" if receipt.get("schema") == "newera-published-hybrid-query-v1"
                     else "policy_missing",
            "schema": receipt.get("schema"),
            "current_defaults_applied": False,
            "historical_policy_reconstructible": False,
        }
    canonical = json.dumps(policy_values[0], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if any(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) != canonical
           for value in policy_values[1:]):
        return {"state": "conflicting_policy_bindings", "current_defaults_applied": False}
    try:
        policy = RetrievalPolicy.from_dict(policy_values[0])
    except (TypeError, ValueError):
        return {"state": "unsupported_or_malformed_policy", "current_defaults_applied": False}
    if digests and (any(not isinstance(digest, str) or digest != policy.sha256 for digest in digests)):
        return {"state": "policy_digest_mismatch", "current_defaults_applied": False}
    return {
        "state": "versioned_policy_verified" if digests else "versioned_policy_without_digest",
        "schema_version": policy.schema_version,
        "policy_sha256": policy.sha256,
        "current_defaults_applied": False,
        "historical_policy_reconstructible": True,
    }


def fuse_record_candidates(
    branches: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    limit: int = 10,
    rrf_k: int = 60,
    preferred_branch: str | None = None,
    policy: RetrievalPolicy | None = None,
    candidate_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Fuse each record's best chunk rank per branch, retaining its evidence hits.

    Inputs must already be authorized under the same snapshot and purpose. This
    ranking function does not authorize access or verify semantic support.
    Original ranks are preserved when a branch has duplicate records, avoiding
    any change to the rank positions of later distinct records. Within each
    record, evidence is ordered by its own per-branch reciprocal ranks; a
    preferred branch takes precedence when it contains evidence for that record.
    """
    if policy is not None:
        if not isinstance(policy, RetrievalPolicy):
            raise TypeError("policy must be a versioned RetrievalPolicy")
        if policy.ranking_granularity != "record":
            raise ValueError("record fusion requires a record-granularity retrieval policy")
        limit = policy.result_limit
        rrf_k = policy.rrf_k
        weights = dict(policy.branch_weights)
        unknown = {branch for branch, hits in branches.items() if hits} - set(weights)
        if unknown:
            raise ValueError(f"retrieval branches missing explicit weights: {sorted(unknown)}")
    else:
        weights = {}
    if candidate_limit is not None:
        if (isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int)
                or not 1 <= candidate_limit <= 100):
            raise ValueError("candidate_limit must be an integer in [1,100]")
        if policy is not None and candidate_limit > policy.candidate_budget:
            raise ValueError("candidate_limit cannot exceed the registered policy candidate budget")
        limit = candidate_limit
    if (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100
            or isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1):
        raise ValueError("limit must be 1..100 and rrf_k must be a positive integer")
    if not isinstance(branches, Mapping):
        raise ValueError("branches must map names to ranked hits")
    if any(not isinstance(branch, str) or not branch for branch in branches):
        raise ValueError("branch names must be nonempty strings")
    if preferred_branch is not None and preferred_branch not in branches:
        raise ValueError("preferred branch must be present")

    records: dict[str, dict[str, Any]] = {}
    chunks: dict[str, tuple[str, str, int, int]] = {}
    citation_bindings: dict[str, tuple[Any, ...]] = {}
    record_citation_fields = ("dataset_id", "record_id", "record_stable_id", "source_id", "source_family",
                              "source_url", "upstream_revision", "license", "license_url", "split",
                              "record_sha256", "allowed_uses", "purpose_valid_until", "route_use_grant_ids",
                              "content_access", "access_valid_until")
    for branch in sorted(branches):
        hits = branches[branch]
        if not isinstance(hits, Sequence) or isinstance(hits, (str, bytes)):
            raise ValueError("branch hits must be a sequence")
        seen_records: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            if not isinstance(hit, Mapping):
                raise ValueError("retrieval hits must be mappings")
            record_id, chunk_id = hit.get("record_stable_id"), hit.get("id")
            digest = hit.get("content_sha256")
            if any(not isinstance(value, str) or not value for value in (record_id, chunk_id, digest)):
                raise ValueError("hit requires record_stable_id, id and content_sha256")
            content, start, end = hit.get("content"), hit.get("start_char"), hit.get("end_char")
            if (not isinstance(content, str) or not content
                    or isinstance(start, bool) or not isinstance(start, int) or start < 0
                    or isinstance(end, bool) or not isinstance(end, int) or end <= start
                    or end - start != len(content)
                    or hashlib.sha256(content.encode("utf-8")).hexdigest() != digest):
                raise ValueError("hit content, character offsets or SHA-256 are inconsistent")
            citation = hit.get("citation")
            if not isinstance(citation, Mapping) or citation.get("record_stable_id") != record_id:
                raise ValueError("hit citation must bind the same record")
            if citation.get("chunk_sha256") != digest or citation.get("source_char_range") != [start, end]:
                raise ValueError("hit citation must bind the same chunk hash and character range")
            chunk_identity = (record_id, digest, start, end)
            if chunk_id in chunks and chunks[chunk_id] != chunk_identity:
                raise ValueError("chunk ID has inconsistent record, content or offsets")
            chunks[chunk_id] = chunk_identity
            binding = (citation.get("dataset_id"), citation.get("upstream_revision"), citation.get("split"))
            if any(not isinstance(value, str) or not value for value in binding):
                raise ValueError("hit citation must bind dataset, revision and split")
            if any(field in hit and hit[field] != citation[field]
                   for field in ("dataset_id", "upstream_revision", "split")):
                raise ValueError("hit and citation source bindings disagree")
            record_citation = tuple(citation.get(field) for field in record_citation_fields)
            if record_id in citation_bindings and citation_bindings[record_id] != record_citation:
                raise ValueError("record ID has inconsistent source citation bindings")
            citation_bindings[record_id] = record_citation
            item = records.setdefault(record_id, {
                "record_stable_id": record_id,
                "dataset_id": binding[0],
                "upstream_revision": binding[1],
                "split": binding[2],
                "branch_ranks": {},
                "evidence_hits": {},
                "evidence_branch_ranks": {},
            })
            if binding != (item["dataset_id"], item["upstream_revision"], item["split"]):
                raise ValueError("record ID has inconsistent source binding")
            item["evidence_hits"].setdefault(chunk_id, dict(hit))
            item["evidence_branch_ranks"].setdefault(chunk_id, {}).setdefault(branch, rank)
            if record_id not in seen_records:
                item["branch_ranks"][branch] = rank
                seen_records.add(record_id)

    result = []
    for item in records.values():
        ranks = item["branch_ranks"]
        branch_contributions = {
            name: weights.get(name, 1.0) / (rrf_k + ranks[name])
            for name in sorted(ranks)
        }
        score = math.fsum(branch_contributions.values())
        evidence = item.pop("evidence_hits")
        evidence_ranks = item.pop("evidence_branch_ranks")
        def evidence_key(chunk_id: str) -> tuple[bool, float, str]:
            ranks_by_branch = evidence_ranks[chunk_id]
            evidence_score = math.fsum(weights.get(name, 1.0) / (rrf_k + ranks_by_branch[name])
                                       for name in sorted(ranks_by_branch))
            return (preferred_branch is not None and preferred_branch in ranks
                    and preferred_branch not in ranks_by_branch, -evidence_score, chunk_id)
        ordered = sorted(evidence, key=evidence_key)
        trace = {"schema": "newera-record-evidence-ranks-v2", "rrf_k": rrf_k,
                 "preferred_branch": preferred_branch,
                 "items": [{"chunk_id": key, "branch_ranks": dict(sorted(evidence_ranks[key].items())),
                            "branch_contributions": {
                                name: weights.get(name, 1.0) / (rrf_k + evidence_ranks[key][name])
                                for name in sorted(evidence_ranks[key])
                            },
                            "rrf_score": -evidence_key(key)[1]} for key in ordered]}
        result.append({**item, "rrf_score": score, "branch_contributions": branch_contributions,
                       "evidence_hits": [evidence[key] for key in ordered],
                       "retrieval_policy": None if policy is None else policy.to_dict(),
                       "retrieval_policy_sha256": None if policy is None else policy.sha256,
                       "evidence_rank_trace": trace})
    return sorted(result, key=lambda item: (
        preferred_branch is not None and preferred_branch not in item["branch_ranks"],
        -item["rrf_score"], item["record_stable_id"],
    ))[:limit]


def group_returned_evidence(hits: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group already ranked chunks by source record, preserving their returned ranks.

    This summarizes only the supplied chunks; it neither reranks the corpus nor
    verifies claims, authorization, or evidence outside the returned result.
    """
    if not isinstance(hits, Sequence) or isinstance(hits, (str, bytes)) or len(hits) > 100:
        raise ValueError("returned evidence must be a sequence of at most 100 chunks")
    # Reuse the existing chunk/hash/citation validation without changing the
    # order or duplicating source payload in the returned record view.
    fuse_record_candidates({"returned": hits}, limit=100)
    records: dict[str, dict[str, Any]] = {}
    seen_chunks: set[str] = set()
    source_fields = ("dataset_id", "record_id", "record_stable_id", "source_url", "upstream_revision",
                     "license", "license_url", "split", "record_sha256")
    for rank, hit in enumerate(hits, 1):
        chunk_id, record_id = hit["id"], hit["record_stable_id"]
        if chunk_id in seen_chunks:
            raise ValueError("returned chunk identities must be unique")
        seen_chunks.add(chunk_id)
        citation = hit["citation"]
        if hit.get("dataset_id") != citation.get("dataset_id") or hit.get("split") != citation.get("split"):
            raise ValueError("hit and citation source bindings disagree")
        source = {field: citation.get(field) for field in source_fields}
        entry = records.setdefault(record_id, {"source": source, "best_chunk_rank": rank, "evidence": []})
        if entry["source"] != source:
            raise ValueError("chunks from one record have inconsistent citation bindings")
        entry["evidence"].append({"chunk_id": chunk_id, "chunk_rank": rank,
                                  "source_char_range": citation["source_char_range"],
                                  "chunk_sha256": citation["chunk_sha256"]})
    return list(records.values())
