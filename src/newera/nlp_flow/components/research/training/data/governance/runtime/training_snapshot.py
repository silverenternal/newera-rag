"""Deterministic compiler for retrieval proposals into route-bound train sets."""
from __future__ import annotations

import math
import hashlib
import re
import random
import json
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..policy.contract import ROUTE_BY_PURPOSE, Purpose, _policy_version, decide_access
from ..provenance.identity import stable_id


def artifact_sha256(path: Path) -> str:
    """Hash an actual local tokenizer/preprocessing artifact, including directory contents."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"artifact cannot be a symlink: {path}")
    path = path.resolve(strict=True)
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if not path.is_dir():
        raise ValueError(f"artifact is not a regular file or directory: {path}")
    digest = hashlib.sha256()
    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise ValueError(f"artifact directory is empty: {path}")
    for item in files:
        if item.is_symlink() or not item.resolve().is_relative_to(path):
            raise ValueError("artifact contains a symlink or a path escaping its root")
        digest.update(item.relative_to(path).as_posix().encode() + b"\0")
        with item.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def load_pinned_tokenizer(tokenizer_path: Path):
    """Load the exact local tokenizer artifact used by the training contract.

    Tokenizer fitting in this project emits a standalone ``tokenizer.json``.
    ``AutoTokenizer.from_pretrained`` expects a model directory or Hub identifier,
    so the standalone path is loaded directly while a pinned HF tokenizer
    directory uses its local tokenizer configuration without adding vocabulary.
    """
    try:
        from transformers import AutoTokenizer, PreTrainedTokenizerFast
    except ImportError as error:
        raise RuntimeError("transformers is required to load the pinned tokenizer") from error
    tokenizer_path = Path(tokenizer_path)
    if tokenizer_path.is_symlink():
        raise ValueError("pinned tokenizer artifact cannot be a symlink")
    if tokenizer_path.is_dir():
        if (tokenizer_path / "config.json").is_file():
            tokenizer = AutoTokenizer.from_pretrained(
                str(tokenizer_path), local_files_only=True, trust_remote_code=False, use_fast=True,
            )
        else:
            tokenizer = PreTrainedTokenizerFast.from_pretrained(
                str(tokenizer_path), local_files_only=True, trust_remote_code=False,
            )
        if not tokenizer.is_fast:
            raise ValueError("governed HF training requires the exact fast tokenizer implementation")
        return tokenizer
    return PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_path), pad_token="<pad>", bos_token="<bos>",
        eos_token="<eos>", unk_token="<unk>", mask_token="<mask>",
    )


def verify_pinned_tokenizer_backend(tokenizer, tokenizer_json_path: Path) -> None:
    """Compare executable Tokenizers state after normalizing its on-disk format."""
    from tokenizers import Tokenizer

    try:
        expected = Tokenizer.from_file(str(tokenizer_json_path))
        expected_json = json.loads(expected.to_str())
        active_json = json.loads(tokenizer.backend_tokenizer.to_str())
    except (OSError, ValueError, TypeError, AttributeError) as error:
        raise ValueError("could not load the exact governed tokenizer backend") from error
    if active_json != expected_json:
        raise PermissionError("active tokenizer backend differs from the governed tokenizer artifact")


def compile_training_snapshot(
    proposal: dict[str, Any], *, routes: dict[str, dict[str, Any]],
    governance_snapshot_id: str, tokenizer_path: Path,
    preprocessing_path: Path, available_records: dict[str, dict[str, Any]],
    store_generation: int | None = None,
    available_chunks: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Revalidate proposals against nonrevoked records in the governed content store."""
    if not governance_snapshot_id:
        raise PermissionError("current governance snapshot identity is required")
    tokenizer_sha256 = artifact_sha256(tokenizer_path)
    preprocessing_sha256 = artifact_sha256(preprocessing_path)
    route_id = proposal.get("route")
    purpose_name = proposal.get("purpose")
    try:
        purpose = Purpose(purpose_name)
    except (TypeError, ValueError) as exc:
        raise PermissionError("proposal purpose is missing or unsupported") from exc
    route = routes.get(route_id)
    if not route or route.get("status") not in {"ready", "ready_local_only"}:
        raise PermissionError("proposal route is missing or not ready")
    if route.get("status") == "ready_local_only":
        local_authorization = proposal.get("local_authorization")
        constraints = route.get("constraints", {})
        if (not isinstance(local_authorization, dict)
                or local_authorization.get("kind") != "user_session_instruction_not_external_signature"
                or local_authorization.get("profile_sha256")
                != constraints.get("local_authorization_profile_sha256")
                or local_authorization.get("valid_until_utc")
                != constraints.get("local_authorization_valid_until_utc")
                or local_authorization.get("external_checkpoint_or_model_release") is not False):
            raise PermissionError("local route proposal is missing its exact, current profile binding")
    if ROUTE_BY_PURPOSE.get(purpose) != route_id:
        raise PermissionError("proposal purpose does not match its registered route")
    eligible = set(route.get("eligible_dataset_ids", []))
    records = proposal.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("proposal must contain records")
    candidate_ids = proposal.get("candidate_ids", [item.get("id") for item in records if isinstance(item, dict)])
    if (not isinstance(candidate_ids, list) or not candidate_ids
            or not all(isinstance(item, str) and item for item in candidate_ids)
            or len(candidate_ids) != len(set(candidate_ids))):
        raise ValueError("candidate_ids must list the complete, nonempty replayable candidate pool")
    selected_ids = {item.get("id") for item in records if isinstance(item, dict)}
    candidate_audit = []
    for candidate_id in sorted(set(candidate_ids)):
        candidate = available_records.get(candidate_id)
        if candidate is None:
            candidate_audit.append({"id": candidate_id, "selected": False,
                                    "reason": "record absent from current governed store"})
            continue
        selection_decision = decide_access(
            candidate, routes, Purpose.TRAINING_SELECTION, split=candidate.get("split"),
            row_allowed_uses=candidate.get("allowed_uses"), task_route=route_id,
        )
        if not selection_decision.allowed:
            candidate_audit.append({"id": candidate_id, "selected": False,
                                    "reason": selection_decision.reason})
        elif candidate_id not in selected_ids:
            candidate_audit.append({"id": candidate_id, "selected": False,
                                    "reason": "eligible candidate excluded by proposal selection"})
        else:
            candidate_audit.append({"id": candidate_id, "selected": True,
                                    "reason": "eligible and selected", "route": route_id,
                                    "split": candidate.get("split")})
    if not selected_ids <= set(candidate_ids):
        raise ValueError("selected record IDs must be a subset of the replayable candidate pool")
    rag_ranking = None
    retrieval = proposal.get("retrieval")
    retrieval_rank_by_record: dict[str, dict[str, Any]] = {}
    if retrieval is not None:
        if not isinstance(retrieval, dict):
            raise ValueError("retrieval explanation must be an object")
        query_sha256 = retrieval.get("query_sha256")
        method = retrieval.get("method")
        hits = retrieval.get("candidate_hits")
        limit = retrieval.get("limit")
        if (not isinstance(query_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", query_sha256) is None
                or method not in {"fts", "hybrid"}
                or not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100
                or not isinstance(hits, list) or len(hits) > limit):
            raise ValueError("RAG selection trace requires a query, method, bounded limit, and hit list")
        if proposal.get("governance_snapshot_id") != governance_snapshot_id:
            raise PermissionError("RAG selection was produced under a different governance snapshot")
        recorded_generation = proposal.get("store_generation")
        if (store_generation is None or not isinstance(recorded_generation, int)
                or isinstance(recorded_generation, bool) or recorded_generation != store_generation):
            raise PermissionError("RAG selection store generation is absent or stale")
        if method == "hybrid" and not isinstance(retrieval.get("model_revision"), str):
            raise ValueError("hybrid RAG trace must bind its embedding model revision")
        if method == "fts" and retrieval.get("model_revision") is not None:
            raise ValueError("FTS-only RAG trace cannot declare an embedding model revision")
        if available_chunks is None:
            raise PermissionError("RAG selection cannot be compiled without live chunk lineage")
        seen_chunks: set[str] = set()
        for chunk_rank, hit in enumerate(hits, start=1):
            if not isinstance(hit, dict):
                raise ValueError("RAG candidate hits must be objects")
            record_id = hit.get("record_stable_id")
            chunk_id = hit.get("id")
            chunk_sha256 = hit.get("content_sha256")
            if (not isinstance(record_id, str) or record_id not in candidate_ids
                    or not isinstance(chunk_id, str) or not chunk_id or chunk_id in seen_chunks
                    or not isinstance(chunk_sha256, str)
                    or re.fullmatch(r"[0-9a-f]{64}", chunk_sha256) is None):
                raise ValueError("RAG hit has invalid or out-of-pool record/chunk lineage")
            lineage = available_chunks.get(chunk_id)
            if (not isinstance(lineage, dict) or lineage.get("record_id") != record_id
                    or lineage.get("content_sha256") != chunk_sha256
                    or lineage.get("split") != "train" or lineage.get("revoked")):
                raise PermissionError("RAG hit chunk lineage is absent, stale, revoked, or out of split")
            source_range = hit.get("source_char_range")
            if (not isinstance(source_range, list) or len(source_range) != 2
                    or any(isinstance(value, bool) or not isinstance(value, int) for value in source_range)
                    or source_range[0] < 0 or source_range[1] <= source_range[0]):
                raise ValueError("RAG hit must carry a valid half-open source character range")
            lineage_range = lineage.get("source_char_range")
            if lineage_range is None and isinstance(lineage.get("start_char"), int) and isinstance(
                    lineage.get("end_char"), int):
                lineage_range = [lineage["start_char"], lineage["end_char"]]
            if lineage_range != source_range:
                raise PermissionError("RAG evidence offsets differ from the current chunk lineage")
            seen_chunks.add(chunk_id)
            row = retrieval_rank_by_record.setdefault(record_id, {
                "record_id": record_id, "rank": len(retrieval_rank_by_record) + 1,
                "evidence_chunk_id": chunk_id, "evidence_chunk_sha256": chunk_sha256,
                "evidence_spans": [],
            })
            evidence_span_id = hashlib.sha256(json.dumps(
                [record_id, chunk_id, chunk_sha256, source_range], separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            span_entry = {
                "span_id": evidence_span_id,
                "chunk_id": chunk_id,
                "chunk_sha256": chunk_sha256,
                "source_char_start": source_range[0],
                "source_char_end": source_range[1],
                "retrieval_rank": chunk_rank,
            }
            if span_entry not in row["evidence_spans"]:
                row["evidence_spans"].append(span_entry)
            if row["evidence_chunk_id"] != chunk_id and chunk_rank <= limit:
                row.setdefault("additional_evidence_chunks", []).append({
                    "chunk_id": chunk_id, "chunk_sha256": chunk_sha256,
                })
        if set(retrieval_rank_by_record) != selected_ids:
            raise ValueError("selected records must exactly match unique RAG-retrieved records")
        rank_by_id = {item["id"]: item for item in candidate_audit}
        for record_id, rank in retrieval_rank_by_record.items():
            audit = rank_by_id.get(record_id)
            if audit is None or not audit["selected"]:
                raise PermissionError("RAG ranked a record the deterministic route compiler withheld")
        rag_ranking = {
            "schema_version": "newera-rag-selection-trace-v1",
            "governance_snapshot_id": governance_snapshot_id,
            "store_generation": recorded_generation,
            "query_sha256": query_sha256,
            "retrieval_method": method,
            "embedding_model_revision": retrieval.get("model_revision"),
            "retrieval_limit": limit,
            "ranked_record_count": len(retrieval_rank_by_record),
            "ranked_records": list(retrieval_rank_by_record.values()),
            "authorization_authority": "deterministic route/split/row-use compiler; ranking is advisory",
        }
        for audit in candidate_audit:
            audit["retrieval_rank"] = retrieval_rank_by_record.get(audit["id"], {}).get("rank")
    static_rank = proposal.get("static_rag_ranking")
    if static_rank is not None:
        if retrieval is not None or not isinstance(static_rank, dict):
            raise ValueError("static pool ranking must be a separate, nonselective ranking record")
        query_sha256 = static_rank.get("query_sha256")
        method = static_rank.get("method")
        model_revision = static_rank.get("model_revision")
        rank_rows = static_rank.get("ranked_records")
        if (not isinstance(query_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", query_sha256) is None
                or method != "hybrid" or not isinstance(model_revision, str) or not model_revision
                or not isinstance(rank_rows, list) or len(rank_rows) > 100
                or static_rank.get("governance_snapshot_id") != governance_snapshot_id
                or static_rank.get("store_generation") != store_generation
                or static_rank.get("candidate_ids_sha256") != hashlib.sha256(
                    json.dumps(sorted(candidate_ids), separators=(",", ":")).encode("utf-8")
                ).hexdigest()):
            raise PermissionError("static pool ranking is stale or not bound to the exact route pool")
        seen_ranked_records: set[str] = set()
        seen_chunks: set[str] = set()
        demand_conditioned = static_rank.get("demand_conditioned") is True
        demand_conditioning_state = static_rank.get(
            "demand_conditioning_state",
            "retrieval_evidence_available" if demand_conditioned else "unknown",
        )
        if (not isinstance(demand_conditioning_state, str) or not demand_conditioning_state
                or (demand_conditioned and demand_conditioning_state != "retrieval_evidence_available")):
            raise PermissionError("static RAG demand-conditioning state is malformed or inconsistent")
        has_demand_attribution = demand_conditioned or demand_conditioning_state == "partial_query_evidence"
        ranked = []
        for expected_rank, item in enumerate(rank_rows, start=1):
            if not isinstance(item, dict):
                raise ValueError("static RAG ranked records must be objects")
            record_id = item.get("record_id")
            chunk_id = item.get("evidence_chunk_id")
            chunk_sha256 = item.get("evidence_chunk_sha256")
            if (not isinstance(record_id, str) or record_id not in selected_ids
                    or record_id in seen_ranked_records
                    or item.get("rank") != expected_rank
                    or not isinstance(chunk_id, str) or chunk_id in seen_chunks
                    or not isinstance(chunk_sha256, str)
                    or re.fullmatch(r"[0-9a-f]{64}", chunk_sha256) is None):
                raise ValueError("static RAG ranking contains an invalid record/rank/evidence reference")
            lineage = (available_chunks or {}).get(chunk_id)
            if (not isinstance(lineage, dict) or lineage.get("record_id") != record_id
                    or lineage.get("content_sha256") != chunk_sha256
                    or lineage.get("split") != "train" or lineage.get("revoked")):
                raise PermissionError("static RAG ranking evidence is stale, revoked, or out of split")
            source_range = lineage.get("source_char_range")
            if source_range is None:
                source_range = [lineage.get("start_char"), lineage.get("end_char")]
            if (not isinstance(source_range, (list, tuple)) or len(source_range) != 2
                    or any(isinstance(value, bool) or not isinstance(value, int) for value in source_range)
                    or source_range[0] < 0 or source_range[1] <= source_range[0]):
                raise PermissionError("static RAG evidence has no valid source offsets")
            source_range = list(source_range)
            supported_demands = item.get("supported_demands", [])
            if has_demand_attribution:
                if not isinstance(supported_demands, list):
                    raise PermissionError("demand-conditioned rank capability support must be a list")
                support_keys = []
                for demand in supported_demands:
                    if (not isinstance(demand, dict)
                            or set(demand) != {"capability_id", "metric_id", "query_sha256", "priority_weight",
                                               "evidence_chunk_id"}
                            or not isinstance(demand.get("capability_id"), str) or not demand["capability_id"]
                            or not isinstance(demand.get("metric_id"), str) or not demand["metric_id"]
                            or not isinstance(demand.get("query_sha256"), str)
                            or re.fullmatch(r"[0-9a-f]{64}", demand["query_sha256"]) is None
                            or isinstance(demand.get("priority_weight"), bool)
                            or not isinstance(demand.get("priority_weight"), (int, float))
                            or not math.isfinite(float(demand["priority_weight"]))
                            or demand["priority_weight"] <= 0
                            or demand.get("evidence_chunk_id") != chunk_id):
                        raise PermissionError("demand-conditioned rank has malformed capability support")
                    support_keys.append((demand["capability_id"], demand["metric_id"], demand["query_sha256"]))
                if support_keys != sorted(set(support_keys)):
                    raise PermissionError("demand-conditioned rank support must be unique and canonically ordered")
            seen_ranked_records.add(record_id)
            seen_chunks.add(chunk_id)
            ranked_row = {"record_id": record_id, "rank": expected_rank,
                          "evidence_chunk_id": chunk_id,
                          "evidence_chunk_sha256": chunk_sha256,
                          "evidence_spans": [{
                               "span_id": hashlib.sha256(json.dumps(
                                   [record_id, chunk_id, chunk_sha256, source_range],
                                   separators=(",", ":"),
                               ).encode("utf-8")).hexdigest(),
                               "chunk_id": chunk_id,
                               "chunk_sha256": chunk_sha256,
                               "source_char_start": source_range[0],
                               "source_char_end": source_range[1],
                               "retrieval_rank": expected_rank,
                           }]}
            if has_demand_attribution:
                ranked_row["supported_demands"] = supported_demands
            ranked.append(ranked_row)
        rag_ranking = {
            "schema_version": "newera-static-rag-rank-v1",
            "demand_conditioned": demand_conditioned,
            "demand_conditioning_state": demand_conditioning_state,
            "governance_snapshot_id": governance_snapshot_id,
            "store_generation": store_generation,
            "query_sha256": query_sha256,
            "retrieval_method": method,
            "embedding_model_revision": model_revision,
            "ranked_record_count": len(ranked),
            "ranked_records": ranked,
            "unranked_fallback": "deterministic pool order with the same eligibility and exposure cap",
            "ranking_is_advisory_not_an_admission_decision": True,
        }
    seen: set[str] = set()
    frozen = []
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("proposal record must be an object")
        record_id = item.get("id")
        if not isinstance(record_id, str) or not record_id or record_id in seen:
            raise ValueError("record IDs must be unique nonempty strings")
        seen.add(record_id)
        source = available_records.get(record_id)
        if not isinstance(source, dict) or source.get("id") != record_id:
            raise PermissionError(f"record is absent from the current governed store: {record_id}")
        decision = decide_access(source, routes, purpose, split=source.get("split"),
                                 row_allowed_uses=source.get("allowed_uses"))
        decision.require()
        if source.get("dataset_id") not in eligible:
            raise PermissionError(f"dataset not in approved route: {source.get('dataset_id')}")
        if source.get("split") != "train":
            raise PermissionError(f"training snapshots accept only train records: {record_id}")
        for required in ("content_sha256", "license", "license_url", "source_url", "upstream_revision"):
            value = source.get(required)
            if not isinstance(value, str) or not value:
                raise PermissionError(f"record {record_id} lacks required lineage field {required}")
            if required == "content_sha256" and re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise PermissionError(f"record {record_id} has an invalid content digest")
            if required == "license" and value.casefold() in {"unknown", "noassertion", "none"}:
                raise PermissionError(f"record {record_id} has no affirmative license declaration")
            if required in item and item[required] != value:
                raise PermissionError(f"proposal lineage does not match governed record {record_id}: {required}")
        weight = item.get("sampling_weight", 1.0)
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"record {record_id} has invalid sampling weight")
        frozen.append({"id": record_id, "dataset_id": source["dataset_id"],
                       "content_sha256": source["content_sha256"],
                       "license": source["license"], "license_url": source["license_url"],
                       "source_url": source["source_url"], "upstream_revision": source["upstream_revision"],
                       "quality_measurement_sha256": source.get("quality_measurement_sha256"),
                       "quality_measurement_evidence": source.get("quality_measurement_evidence"),
                       "split": source["split"], "sampling_weight": float(weight),
                       "purpose_valid_until": source.get("purpose_valid_until", {}).get(purpose.value),
                       "route_use_grant_ids": source.get("route_use_grant_ids", {}).get(purpose.value, [])})
    frozen.sort(key=lambda row: row["id"])
    plan = proposal.get("plan")
    if not isinstance(plan, dict):
        raise ValueError("proposal must contain a complete execution plan")
    seed = plan.get("seed")
    max_tokens = plan.get("max_tokens")
    max_examples = plan.get("max_examples")
    max_exposures = plan.get("max_exposures")
    packing = plan.get("packing")
    sampler_version = plan.get("sampler_version")
    if (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
            or not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1
            or not isinstance(max_examples, int) or isinstance(max_examples, bool) or max_examples < 1
            or not isinstance(max_exposures, int) or isinstance(max_exposures, bool) or max_exposures < 1
            or not isinstance(packing, dict) or not isinstance(packing.get("sequence_length"), int)
            or packing["sequence_length"] < 2
            or packing.get("strategy") != "record_boundary"
            or sampler_version != "weighted-cyclic-v1"):
        raise ValueError("plan requires seed, positive token/example/exposure limits, packing, and sampler version")
    if "minimum_context_tokens" in packing:
        minimum_context = packing["minimum_context_tokens"]
        if type(minimum_context) is not int or not 1 <= minimum_context < packing["sequence_length"]:
            raise ValueError("packing minimum_context_tokens must be in [1, sequence_length)")
    plan = {"seed": seed, "max_tokens": max_tokens, "max_examples": max_examples,
            "max_exposures": max_exposures, "packing": dict(packing),
            "sampler_version": sampler_version}
    candidate_pool_ids_sha256 = hashlib.sha256(
        json.dumps(sorted(candidate_ids), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    core = {"schema_version": "newera-training-data-snapshot-v2", "route": route_id,
            "purpose": purpose.value, "governance_snapshot_id": governance_snapshot_id,
            "candidate_pool_ids_sha256": candidate_pool_ids_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "preprocessing_sha256": preprocessing_sha256, "records": frozen,
            "record_count": len(frozen), "total_sampling_weight": sum(r["sampling_weight"] for r in frozen),
            "plan": plan, "policy_version": _policy_version(),
            "candidate_audit": candidate_audit,
            "selection_trace": {"candidate_count": len(candidate_audit),
                                "selected_count": len(frozen),
                                "excluded_count": len(candidate_audit) - len(frozen),
                                "selection_policy": "training_selection→route/split/allowed_uses-v1",
                                "rag_ranking": rag_ranking},
            "test_split_used": False, "validation_split_used": False,
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    identity = {key: value for key, value in core.items() if key != "created_at_utc"}
    return {**core, "snapshot_id": stable_id("training_snapshot", identity)}


def deterministic_sample_order(snapshot: dict[str, Any], *, epoch: int = 0) -> list[str]:
    """Return the plan's repeat-capped, weighted deterministic exposure sequence."""
    plan = snapshot["plan"]
    rng = random.Random(plan["seed"] + epoch)
    rows = list(snapshot["records"])
    seen: dict[str, int] = {row["id"]: 0 for row in rows}
    output: list[str] = []
    while len(output) < plan["max_examples"]:
        candidates = [row for row in rows if seen[row["id"]] < plan["max_exposures"]]
        if not candidates:
            break
        total = sum(row["sampling_weight"] for row in candidates)
        point = rng.random() * total
        selected = candidates[-1]
        for row in candidates:
            point -= row["sampling_weight"]
            if point <= 0:
                selected = row
                break
        output.append(selected["id"])
        seen[selected["id"]] += 1
    return output


class GovernedTrainingLoader:
    """Materialize train-only batches from one live, content-addressed snapshot."""

    def __init__(self, store, snapshot_id: str, *, current_snapshot_id: str,
                 tokenizer_path: Path, preprocessing_path: Path, tokenizer=None):
        self.store = store
        self.snapshot_id = snapshot_id
        self.current_snapshot_id = current_snapshot_id
        self.tokenizer_path = Path(tokenizer_path)
        self.preprocessing_path = Path(preprocessing_path)
        self.snapshot = store.load_training_snapshot(snapshot_id,
                                                     current_snapshot_id=current_snapshot_id)
        if artifact_sha256(self.tokenizer_path) != self.snapshot["tokenizer_sha256"]:
            raise PermissionError("tokenizer artifact changed from the compiled training snapshot")
        if artifact_sha256(self.preprocessing_path) != self.snapshot["preprocessing_sha256"]:
            raise PermissionError("preprocessing artifact changed from the compiled training snapshot")
        self.preprocessing = json.loads(self.preprocessing_path.read_text(encoding="utf-8"))
        if self.preprocessing.get("schema_version") != "newera-preprocessing-v1":
            raise ValueError("unsupported preprocessing artifact schema")
        if self.preprocessing.get("unicode_normalization") not in {"identity", "NFC"}:
            raise ValueError("unsupported preprocessing normalization")
        if tokenizer is None:
            tokenizer = load_pinned_tokenizer(tokenizer_path)
        self.tokenizer = tokenizer

    def _evidence_minimum_context(self, requested: int | None) -> int | None:
        packing = self.snapshot["plan"]["packing"]
        if "minimum_context_tokens" not in packing:
            return requested
        registered = packing["minimum_context_tokens"]
        if requested is not None and (type(requested) is not int or requested != registered):
            raise PermissionError("requested evidence context differs from the frozen training snapshot")
        return registered

    def load_examples(self, *, epoch: int = 0, record_ids: list[str] | tuple[str, ...] | None = None,
                      token_limits: dict[str, int] | None = None,
                      exposure_offset: int = 0,
                      token_cache: dict[str, tuple[str, tuple[int, ...]]] | None = None
                      ) -> list[dict[str, Any]]:
        """Recheck revocation immediately before each example leaves the governed loader."""
        import torch

        plan = self.snapshot["plan"]
        selection_trace = self.snapshot.get("selection_trace", {})
        rag_ranking = selection_trace.get("rag_ranking") if isinstance(selection_trace, dict) else None
        if isinstance(rag_ranking, dict) and rag_ranking.get("ranked_records"):
            raise PermissionError(
                "RAG-ranked snapshots require compile_evidence_window_refs() and load_evidence_windows(); "
                "prefix-only loading would not guarantee retrieved evidence becomes a supervised target"
            )
        sequence_length = plan["packing"]["sequence_length"]
        remaining_tokens = plan["max_tokens"]
        examples = []
        declared = {row["id"] for row in self.snapshot["records"]}
        if record_ids is None:
            selected_ids = deterministic_sample_order(self.snapshot, epoch=epoch)
        else:
            selected_ids = list(record_ids)
            if (len(selected_ids) != len(set(selected_ids)) or not set(selected_ids) <= declared
                    or len(selected_ids) > plan["max_examples"]):
                raise PermissionError("adaptive IDs must be unique members of the frozen train snapshot")
        if token_limits is not None and set(token_limits) != set(selected_ids):
            raise ValueError("adaptive token limits must exactly cover selected records")
        for offset, record_id in enumerate(selected_ids):
            if len(examples) >= plan["max_examples"] or (token_limits is None and remaining_tokens <= 0):
                break
            metadata, text = self.store.training_text(
                self.snapshot_id, record_id, current_snapshot_id=self.current_snapshot_id,
            )
            if self.preprocessing["unicode_normalization"] == "NFC":
                text = unicodedata.normalize("NFC", text)
            if token_cache is None:
                encoded = self.tokenizer.encode(text, add_special_tokens=False)
            else:
                cached = token_cache.get(record_id)
                if cached is None or cached[0] != metadata["content_sha256"]:
                    raise PermissionError("pretokenized row is absent or does not match revalidated source content")
                encoded = list(cached[1])
            if not isinstance(encoded, list) or not all(isinstance(token, int) for token in encoded):
                raise ValueError("tokenizer must return a flat integer token list")
            planned_targets = token_limits.get(record_id) if token_limits is not None else None
            if planned_targets is not None and (isinstance(planned_targets, bool)
                                                or not isinstance(planned_targets, int)
                                                or planned_targets < 1
                                                or planned_targets + 1 > sequence_length):
                raise ValueError("adaptive target-token count must fit the frozen sequence length")
            max_input_tokens = (planned_targets + 1 if planned_targets is not None
                                else min(sequence_length, remaining_tokens + 1))
            active = encoded[:min(sequence_length, max_input_tokens)]
            if len(active) < 2:
                continue
            effective_targets = len(active) - 1
            if planned_targets is not None and effective_targets != planned_targets:
                raise PermissionError("tokenized record no longer matches its adaptive pool token count")
            count = len(active)
            padding = sequence_length - count
            pad_id = self.tokenizer.pad_token_id
            if pad_id is None:
                pad_id = self.tokenizer.eos_token_id
            if pad_id is None:
                raise ValueError("tokenizer requires a pad or EOS token for fixed-length batches")
            input_ids = active + [int(pad_id)] * padding
            labels = active + [-100] * padding
            examples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor([1] * count + [0] * padding, dtype=torch.bool),
                "surface_valid": torch.tensor([True] * count + [False] * padding, dtype=torch.bool),
                "execution_valid": torch.tensor([-1] * sequence_length, dtype=torch.long),
                "family_ids": torch.zeros(sequence_length, dtype=torch.long),
                "language_ids": torch.zeros(sequence_length, dtype=torch.long),
                "segment_ids": torch.tensor([0] * count + [-1] * padding, dtype=torch.long),
                "governance_record_ids": record_id,
                "governance_dataset_id": metadata["dataset_id"],
                "governance_content_sha256": metadata["content_sha256"],
                "governance_domain": str(metadata.get("domain") or "unknown"),
                "governance_source_family": str(metadata.get("source_family") or metadata["dataset_id"]),
                "governance_skills": list(metadata.get("skills", []))
                    if isinstance(metadata.get("skills", []), (list, tuple)) else [],
                "governance_exposure": exposure_offset + offset,
                "effective_tokens": effective_targets,
            })
            remaining_tokens -= effective_targets
        if not examples:
            raise ValueError("governance snapshot produced no sequence with at least two tokens")
        return examples

    def compile_evidence_window_refs(
        self,
        *,
        record_ids: list[str] | tuple[str, ...] | None = None,
        minimum_context_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        """Turn the snapshot's ranked, hash-bound retrieval spans into exact windows."""
        from .training_windows import build_training_windows

        ranking = self.snapshot.get("selection_trace", {}).get("rag_ranking") or {}
        ranked_rows = ranking.get("ranked_records", [])
        if not isinstance(ranked_rows, list):
            raise ValueError("snapshot RAG ranking must contain ranked_records")
        requested = None if record_ids is None else set(record_ids)
        declared = {row["id"]: row for row in self.snapshot["records"]}
        if requested is not None and (not requested or not requested <= set(declared)):
            raise PermissionError("window compilation records must belong to the frozen train snapshot")
        plan_length = self.snapshot["plan"]["packing"]["sequence_length"]
        minimum_context_tokens = self._evidence_minimum_context(minimum_context_tokens)
        windows: list[dict[str, Any]] = []
        for ranked in ranked_rows:
            record_id = ranked.get("record_id") if isinstance(ranked, dict) else None
            if requested is not None and record_id not in requested:
                continue
            if record_id not in declared:
                if requested is not None and record_id in requested:
                    raise PermissionError("RAG window rank references a record outside the frozen train snapshot")
                continue
            evidence = ranked.get("evidence_spans")
            if not isinstance(evidence, list) or not evidence:
                raise PermissionError("ranked record has no source-offset evidence; cannot compile train windows")
            metadata, text = self.store.training_text(
                self.snapshot_id, record_id, current_snapshot_id=self.current_snapshot_id,
            )
            if metadata["content_sha256"] != declared[record_id]["content_sha256"]:
                raise PermissionError("source content changed after ranked evidence was frozen")
            source_spans = []
            for item in evidence:
                if not isinstance(item, dict):
                    raise ValueError("ranked evidence span must be an object")
                source_spans.append({
                    "span_id": item.get("span_id"),
                    "source_char_start": item.get("source_char_start"),
                    "source_char_end": item.get("source_char_end"),
                })
            rebuilt = build_training_windows(
                text,
                source_spans,
                tokenizer=self.tokenizer,
                record_id=record_id,
                revision=str(metadata.get("upstream_revision") or "unknown"),
                content_sha256=metadata["content_sha256"],
                tokenizer_sha256=self.snapshot["tokenizer_sha256"],
                sequence_length=plan_length,
                normalization=self.preprocessing["unicode_normalization"],
                minimum_context_tokens=minimum_context_tokens,
            )
            windows.extend(window.public_dict() for window in rebuilt)
        if requested is not None and {row["record_id"] for row in windows} != requested:
            missing = sorted(requested - {row["record_id"] for row in windows})
            raise PermissionError(f"requested records lack usable ranked evidence spans: {missing}")
        if not windows:
            raise PermissionError("snapshot contains no rank-bound evidence windows")
        return windows

    def load_evidence_windows(
        self,
        window_refs: list[dict[str, Any]],
        *,
        sequence_length: int | None = None,
        minimum_context_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        """Rebuild and deliver only the pinned evidence-centered windows.

        Window descriptions are advisory references. Source text is fetched again
        through the governed store; content, tokenizer, revision and deterministic
        window identities must all match before tensors are returned.
        """
        import torch

        from .training_windows import build_training_windows

        if not isinstance(window_refs, list) or not window_refs or len(window_refs) > 4096:
            raise ValueError("evidence delivery requires 1..4096 window references")
        declared = {row["id"]: row for row in self.snapshot["records"]}
        expected_length = self.snapshot["plan"]["packing"]["sequence_length"]
        if sequence_length is None:
            sequence_length = expected_length
        if sequence_length != expected_length:
            raise PermissionError("window sequence length differs from the frozen training snapshot")
        minimum_context_tokens = self._evidence_minimum_context(minimum_context_tokens)
        tokenizer_sha256 = self.snapshot["tokenizer_sha256"]
        rag_ranking = self.snapshot.get("selection_trace", {}).get("rag_ranking") or {}
        ranked_support = {
            row.get("record_id"): row.get("supported_demands", [])
            for row in rag_ranking.get("ranked_records", []) if isinstance(row, dict)
        }
        ranked_span_chunks = {
            row.get("record_id"): {
                span.get("span_id"): span.get("chunk_id")
                for span in row.get("evidence_spans", []) if isinstance(span, dict)
            }
            for row in rag_ranking.get("ranked_records", []) if isinstance(row, dict)
        }
        ranked_spans = {
            row.get("record_id"): row.get("evidence_spans", [])
            for row in rag_ranking.get("ranked_records", []) if isinstance(row, dict)
        }
        by_record: dict[str, list[dict[str, Any]]] = {}
        seen_window_ids: set[str] = set()
        for ref in window_refs:
            if not isinstance(ref, dict):
                raise ValueError("window reference must be an object")
            record_id = ref.get("record_id")
            window_id = ref.get("window_id")
            content_sha256 = ref.get("content_sha256")
            if (not isinstance(record_id, str) or record_id not in declared
                    or not isinstance(window_id, str) or not window_id
                    or window_id in seen_window_ids
                    or content_sha256 != declared[record_id]["content_sha256"]
                    or ref.get("tokenizer_sha256") != tokenizer_sha256):
                raise PermissionError("window reference is stale, duplicated, or outside the frozen snapshot")
            spans = ref.get("evidence_spans")
            exposure = ref.get("exposure_ordinal", 0)
            if not isinstance(spans, list) or not spans or isinstance(exposure, bool) or not isinstance(exposure, int):
                raise ValueError("window reference must bind source evidence spans and an exposure ordinal")
            by_record.setdefault(record_id, []).append({"ref": ref, "spans": spans, "exposure": exposure})
            seen_window_ids.add(window_id)

        examples: list[dict[str, Any]] = []
        for record_id, rows in by_record.items():
            metadata, text = self.store.training_text(
                self.snapshot_id, record_id, current_snapshot_id=self.current_snapshot_id,
            )
            record_supported_demands = ranked_support.get(record_id, [])
            if metadata["content_sha256"] != declared[record_id]["content_sha256"]:
                raise PermissionError("source content changed after evidence-window planning")
            normalization = self.preprocessing["unicode_normalization"]
            exposure_ordinals = {row["exposure"] for row in rows}
            if len(exposure_ordinals) != 1:
                raise ValueError("windows for one record must share one exposure ordinal")
            source_evidence = ranked_spans.get(record_id)
            if not isinstance(source_evidence, list) or not source_evidence:
                raise PermissionError("ranked snapshot no longer contains source evidence for this record")
            authoritative_spans = []
            for span in source_evidence:
                if not isinstance(span, dict):
                    raise PermissionError("ranked snapshot contains malformed source evidence")
                authoritative_spans.append({
                    "span_id": span.get("span_id"),
                    "source_char_start": span.get("source_char_start"),
                    "source_char_end": span.get("source_char_end"),
                })
            rebuilt = build_training_windows(
                text,
                authoritative_spans,
                tokenizer=self.tokenizer,
                record_id=record_id,
                revision=str(metadata.get("upstream_revision") or "unknown"),
                content_sha256=metadata["content_sha256"],
                tokenizer_sha256=tokenizer_sha256,
                sequence_length=sequence_length,
                normalization=normalization,
                minimum_context_tokens=minimum_context_tokens,
                exposure_ordinal=next(iter(exposure_ordinals)),
            )
            rebuilt_by_id = {window.window_id: window for window in rebuilt}
            for row in rows:
                ref = row["ref"]
                window = rebuilt_by_id.get(ref["window_id"])
                if window is None or window.public_dict() != ref:
                    raise PermissionError("window identity or span mapping differs from its frozen reference")
                span_chunk_ids = {
                    ranked_span_chunks.get(record_id, {}).get(span_id)
                    for span_id in window.evidence_span_ids
                }
                if None in span_chunk_ids:
                    raise PermissionError("training window evidence IDs are detached from ranked chunk lineage")
                supported_demands = [
                    item for item in record_supported_demands
                    if item.get("evidence_chunk_id") in span_chunk_ids
                ]
                capability_ids = sorted({item["capability_id"] for item in supported_demands})
                pad_id = self.tokenizer.pad_token_id
                if pad_id is None:
                    pad_id = self.tokenizer.eos_token_id
                if pad_id is None:
                    raise ValueError("tokenizer requires pad or EOS token for fixed-size windows")
                padding = sequence_length - len(window.input_ids)
                ids = list(window.input_ids) + [int(pad_id)] * padding
                labels = [token if active else -100 for token, active in zip(
                    window.input_ids, window.target_mask, strict=True,
                )] + [-100] * padding
                attention = [1] * len(window.input_ids) + [0] * padding
                examples.append({
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "attention_mask": torch.tensor(attention, dtype=torch.bool),
                    "segment_ids": torch.tensor([0] * len(window.input_ids) + [-1] * padding,
                                                 dtype=torch.long),
                    "governance_record_ids": record_id,
                    "governance_dataset_id": metadata["dataset_id"],
                    "governance_content_sha256": metadata["content_sha256"],
                    "governance_revision": str(metadata.get("upstream_revision") or "unknown"),
                    "governance_window_id": window.window_id,
                    "governance_evidence_span_ids": list(window.evidence_span_ids),
                    "governance_capability_ids": capability_ids,
                    "governance_demand_ids": [
                        f"{item['capability_id']}:{item['metric_id']}:{item['query_sha256']}"
                        for item in supported_demands
                    ],
                    "governance_source_family": str(metadata.get("source_family") or metadata["dataset_id"]),
                    "governance_split": "train",
                    "governance_target_count": window.target_count,
                    "governance_source_char_span": [window.source_char_start, window.source_char_end],
                    "effective_tokens": window.target_count,
                })
        if {item["governance_window_id"] for item in examples} != seen_window_ids:
            raise PermissionError("governed loader did not deliver the exact requested evidence-window set")
        return examples

    def compile_train_delivery(
        self,
        *,
        target_budget: int,
        seed: int,
        record_ids: list[str] | tuple[str, ...] | None = None,
        window_ids: list[str] | tuple[str, ...] | None = None,
        adaptive_decision_id: str | None = None,
        max_windows: int = 4096,
        teaching_selection: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compile a replayable, bounded manifest for RAG-aligned train windows."""
        from .training_windows import compile_train_delivery

        return compile_train_delivery(
            self,
            target_budget=target_budget,
            seed=seed,
            record_ids=record_ids,
            window_ids=window_ids,
            adaptive_decision_id=adaptive_decision_id,
            max_windows=max_windows,
            teaching_selection=teaching_selection,
        )

    def compile_budgeted_teaching_delivery(
        self,
        *,
        candidate_evidence: list[dict[str, Any]],
        bundles: list[dict[str, Any]],
        demand_weights: dict[str, float],
        demand_alias_to_cluster: dict[str, str],
        target_budget: int,
        seed: int,
        max_records: int,
        source_family_cap: float = 0.5,
        max_windows_per_record: int = 4,
        exact_oracle_limit: int = 18,
        max_windows: int = 4096,
    ) -> dict[str, Any]:
        """Compile an oracle-supported teaching-bundle choice into RAG5-ready delivery."""
        from .training_windows import compile_budgeted_teaching_delivery

        return compile_budgeted_teaching_delivery(
            self,
            candidate_evidence=candidate_evidence,
            bundles=bundles,
            demand_weights=demand_weights,
            demand_alias_to_cluster=demand_alias_to_cluster,
            target_budget=target_budget,
            seed=seed,
            max_records=max_records,
            source_family_cap=source_family_cap,
            max_windows_per_record=max_windows_per_record,
            exact_oracle_limit=exact_oracle_limit,
            max_windows=max_windows,
        )

    def preview_budgeted_teaching_delivery(
        self,
        *,
        candidate_evidence: list[dict[str, Any]],
        bundles: list[dict[str, Any]],
        demand_weights: dict[str, float],
        demand_alias_to_cluster: dict[str, str],
        target_budget: int,
        seed: int,
        max_records: int,
        source_family_cap: float = 0.5,
        max_windows_per_record: int = 4,
        exact_oracle_limit: int = 18,
        max_windows: int = 4096,
    ) -> dict[str, Any]:
        """Return a ready delivery or explicit supply/constraint gaps, without discarding the selection trace."""
        from .training_windows import preview_budgeted_teaching_delivery

        return preview_budgeted_teaching_delivery(
            self,
            candidate_evidence=candidate_evidence,
            bundles=bundles,
            demand_weights=demand_weights,
            demand_alias_to_cluster=demand_alias_to_cluster,
            target_budget=target_budget,
            seed=seed,
            max_records=max_records,
            source_family_cap=source_family_cap,
            max_windows_per_record=max_windows_per_record,
            exact_oracle_limit=exact_oracle_limit,
            max_windows=max_windows,
        )

    def preview_graph_guided_teaching_delivery(
        self,
        *,
        evidence_bundle: dict[str, Any],
        demand_contracts: dict[str, dict[str, str]],
        demand_weights: dict[str, float],
        demand_alias_to_cluster: dict[str, str] | None = None,
        target_budget: int,
        seed: int,
        max_records: int,
        source_family_cap: float = 0.5,
        max_windows_per_record: int = 4,
        exact_oracle_limit: int = 18,
        max_windows: int = 4096,
    ) -> dict[str, Any]:
        """Compile graph-derived definition/usage bundles into a train-only delivery preview."""
        from .training_windows.delivery import preview_graph_guided_teaching_delivery

        return preview_graph_guided_teaching_delivery(
            self,
            evidence_bundle=evidence_bundle,
            demand_contracts=demand_contracts,
            demand_weights=demand_weights,
            demand_alias_to_cluster=demand_alias_to_cluster,
            target_budget=target_budget,
            seed=seed,
            max_records=max_records,
            source_family_cap=source_family_cap,
            max_windows_per_record=max_windows_per_record,
            exact_oracle_limit=exact_oracle_limit,
            max_windows=max_windows,
        )

    def load_train_delivery(self, delivery: dict[str, Any]) -> list[dict[str, Any]]:
        """Revalidate and materialize exactly the windows in a train delivery."""
        from .training_windows import verify_train_delivery

        verify_train_delivery(self.snapshot, delivery)
        if artifact_sha256(self.tokenizer_path) != delivery.get("tokenizer_sha256"):
            raise PermissionError("tokenizer artifact changed before train delivery consumption")
        if artifact_sha256(self.preprocessing_path) != delivery.get("preprocessing_sha256"):
            raise PermissionError("preprocessing artifact changed before train delivery consumption")
        examples = self.load_evidence_windows(delivery["window_refs"])
        observed = sum(example.get("effective_tokens", 0) for example in examples)
        if (len(examples) != delivery["window_count"]
                or observed != delivery["target_count"]
                or {example.get("governance_window_id") for example in examples}
                != {ref["window_id"] for ref in delivery["window_refs"]}):
            raise PermissionError("materialized train delivery does not close its declared target/window counts")
        return examples

    def load_state_conditioned_hf_batches(
        self,
        delivery: dict[str, Any],
        *,
        batch_size: int = 8,
    ) -> list[dict[str, Any]]:
        """Revalidate a state-conditioned delivery and collate capability-attributed HF batches."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 64:
            raise ValueError("state-conditioned HF batch size must be in [1,64]")
        ranking = self.snapshot.get("selection_trace", {}).get("rag_ranking") or {}
        if ranking.get("demand_conditioned") is not True:
            state = ranking.get("demand_conditioning_state", "unknown")
            raise PermissionError(
                "HF adaptive batches require a demand-conditioned RAG snapshot with retrieval evidence "
                "for at least one registered demand; "
                f"snapshot conditioning state is {state!r}. Use a supported-demand snapshot or the general train route."
            )
        examples = self.load_train_delivery(delivery)
        from ..rag7.core.training_demand.hf_batch import collate_governed_hf_batch

        batches = [
            collate_governed_hf_batch(examples[start:start + batch_size])
            for start in range(0, len(examples), batch_size)
        ]
        if sum(batch["input_ids"].shape[0] for batch in batches) != len(examples):
            raise RuntimeError("HF collation did not preserve the exact governed window count")
        return batches
