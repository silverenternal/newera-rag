"""PROV-O/DQV-aligned read-only projection of RAG5 ledger facts."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from ...provenance.identity import stable_id

PROV = "http://www.w3.org/ns/prov#"
DQV = "http://www.w3.org/ns/dqv#"
NEWERA = "https://newera.local/ns/training-data-governance#"


def project_rag5_ledger(connection: sqlite3.Connection) -> dict[str, Any]:
    """Rebuild graph nodes/edges from SQL authority without persisting derived state.

    The projection includes only lineage and governance metadata. It never copies source
    text, and the resulting graph is not an authorization decision surface.
    """
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    generation_row = connection.execute(
        "SELECT value FROM store_meta WHERE key='generation'",
    ).fetchone()
    store_generation = 0 if generation_row is None else int(generation_row[0])

    def add_node(kind: str, identity: Any, **fields: Any) -> str:
        node_id = stable_id("rag5_" + kind, identity)
        value = {"id": node_id, "type": kind, **fields}
        previous = nodes.get(node_id)
        if previous is not None and previous != value:
            raise ValueError("projection identity collision has inconsistent SQL facts")
        nodes[node_id] = value
        return node_id

    def add_edge(subject: str, predicate: str, obj: str, table: str, row_id: str,
                 digest: str | None = None, **fields: Any) -> None:
        citation = {"store_table": table, "row_id": row_id,
                    "store_generation": store_generation}
        if digest:
            citation["sha256"] = digest
        edges.append({"subject": subject, "predicate": predicate, "object": obj,
                      "citation": citation, **fields})

    source_nodes: dict[str, str] = {}

    def source_record(record_id: str) -> str:
        if record_id in source_nodes:
            return source_nodes[record_id]
        row = connection.execute(
            "SELECT id,dataset_id,record_id,upstream_revision,split,content_sha256,"
            "metadata_json,revoked FROM records WHERE id=?", (record_id,),
        ).fetchone()
        if row is None:
            return add_node("source_record", record_id, record_id=record_id,
                            dataset_id="unknown", split="unknown", content_sha256="unknown",
                            upstream_revision="unknown", revoked=True,
                            prov_class="prov:Entity")
        metadata = json.loads(row["metadata_json"])
        node_id = add_node(
            "source_record", record_id, record_id=record_id,
            dataset_id=row["dataset_id"], split=row["split"],
            content_sha256=row["content_sha256"], upstream_revision=row["upstream_revision"],
            source_family=metadata.get("source_family"), source_url=metadata.get("source_url"),
            license=metadata.get("license"), language=metadata.get("language"),
            revoked=bool(row["revoked"]), prov_class="prov:Entity",
        )
        source_nodes[record_id] = node_id
        return node_id

    # Preserve every append-only measurement as a temporal graph entity. The
    # compact quality_state below summarizes the latest row for dependencies.
    quality_rows = connection.execute(
        "SELECT id,record_stable_id,dataset_id,record_content_sha256,measurement_sha256,"
        "rule_version,rule_sha256,evidence_path,evidence_sha256,generation,created_at_utc "
        "FROM quality_measurements ORDER BY record_stable_id,generation,id",
    ).fetchall()
    latest_quality: dict[str, str] = {}
    for row in quality_rows:
        latest_quality[row["record_stable_id"]] = row["id"]
    quality_history: dict[str, list[str]] = {}
    for row in quality_rows:
        record_id = row["record_stable_id"]
        measurement_node = add_node(
            "quality_measurement_version", row["id"], measurement_id=row["id"],
            record_stable_id=record_id, record_id=record_id,
            dataset_id=row["dataset_id"],
            record_content_sha256=row["record_content_sha256"],
            measurement_sha256=row["measurement_sha256"],
            rule_version=row["rule_version"], rule_sha256=row["rule_sha256"],
            evidence_path=row["evidence_path"], evidence_sha256=row["evidence_sha256"],
            generation=row["generation"], created_at_utc=row["created_at_utc"],
            is_latest=row["id"] == latest_quality[record_id],
            temporal_semantics="append-only; latest is max(generation,id)",
            prov_class="prov:Entity", dqv_class="dqv:QualityMeasurement",
        )
        quality_history.setdefault(record_id, []).append(measurement_node)
        add_edge(source_record(record_id), "has_quality_measurement_version", measurement_node,
                 "quality_measurements", row["id"], row["measurement_sha256"],
                 record_content_sha256=row["record_content_sha256"],
                 evidence_sha256=row["evidence_sha256"], generation=row["generation"])

    # The graph records grant history, not a live authorization decision. Current
    # policy still comes from the SQL checks at proposal/compile/optimizer time.
    grant_rows = connection.execute(
        "SELECT g.id,g.dataset_id,g.route,g.purpose,g.manifest_sha256,"
        "g.source_contract_sha256,g.review_package_sha256,g.approval_sha256,"
        "g.reviewer_id,g.valid_until,g.created_at_utc,a.authorization_kind,"
        "a.authorization_sha256 FROM route_use_grants g "
        "LEFT JOIN route_use_grant_authorizations a ON a.grant_id=g.id ORDER BY g.id",
    ).fetchall()
    grant_nodes: dict[str, str] = {}
    for row in grant_rows:
        grant_node = add_node(
            "route_use_grant", row["id"], grant_id=row["id"],
            dataset_id=row["dataset_id"], route=row["route"], purpose=row["purpose"],
            manifest_sha256=row["manifest_sha256"],
            source_contract_sha256=row["source_contract_sha256"],
            review_package_sha256=row["review_package_sha256"],
            approval_sha256=row["approval_sha256"], reviewer_id=row["reviewer_id"],
            created_at_utc=row["created_at_utc"], valid_until_utc=row["valid_until"],
            temporal_semantics=("created_at_utc is audit time; valid_until_utc is exclusive; "
                                "valid_from is not recorded"),
            authorization_currentness="not_evaluated_by_projection",
            prov_class="prov:Entity",
        )
        grant_nodes[row["id"]] = grant_node
        if row["authorization_kind"] is not None:
            authorization_node = add_node(
                "route_use_authorization", row["id"], grant_id=row["id"],
                authorization_kind=row["authorization_kind"],
                authorization_sha256=row["authorization_sha256"],
                prov_class="prov:Entity",
            )
            add_edge(grant_node, "has_authorization", authorization_node,
                     "route_use_grant_authorizations", row["id"],
                     row["authorization_sha256"])

    for row in connection.execute(
        "SELECT grant_id,record_id,dataset_id,upstream_revision,content_sha256 "
        "FROM route_use_grant_records ORDER BY grant_id,record_id",
    ).fetchall():
        add_edge(grant_nodes[row["grant_id"]], "authorizes_record", source_record(row["record_id"]),
                 "route_use_grant_records", f"{row['grant_id']}:{row['record_id']}",
                 row["content_sha256"], dataset_id=row["dataset_id"],
                 upstream_revision=row["upstream_revision"],
                 content_sha256=row["content_sha256"])

    for row in connection.execute(
        "SELECT id,grant_id,reason,event_id,created_at_utc "
        "FROM route_use_grant_revocations ORDER BY created_at_utc,id",
    ).fetchall():
        revocation_node = add_node(
            "route_use_grant_revocation", row["id"], revocation_id=row["id"],
            grant_id=row["grant_id"], reason=row["reason"], event_id=row["event_id"],
            created_at_utc=row["created_at_utc"], prov_class="prov:Activity",
        )
        add_edge(grant_nodes[row["grant_id"]], "revoked_by_grant_revocation",
                 revocation_node, "route_use_grant_revocations", row["id"])

    dependency_nodes: dict[str, str] = {}

    def dependency_node(key: str, version: str | None = None) -> str:
        if key in dependency_nodes:
            return dependency_nodes[key]
        prefix, _, subject = key.partition(":")
        if prefix == "record_content":
            record_node = source_record(subject)
            row = connection.execute(
                "SELECT content_sha256,upstream_revision FROM records WHERE id=?", (subject,),
            ).fetchone()
            node_id = add_node(
                "source_revision", key, record_id=subject,
                revision="unknown" if row is None else row["upstream_revision"],
                content_sha256="unknown" if row is None else row["content_sha256"],
                dependency_version=version or "unknown", prov_class="prov:Entity",
            )
            add_edge(record_node, "has_source_revision", node_id,
                     "records", subject, version)
        elif prefix == "record_use":
            purpose, separator, record_id = subject.partition(":")
            if not separator:
                purpose, record_id = "unknown", subject
            grant_rows = connection.execute(
                "SELECT g.id,g.valid_until,g.route,g.purpose,a.authorization_kind "
                "FROM route_use_grant_records gr JOIN route_use_grants g ON g.id=gr.grant_id "
                "JOIN route_use_grant_authorizations a ON a.grant_id=g.id "
                "WHERE gr.record_id=? AND g.purpose=? ORDER BY g.id",
                (record_id, purpose),
            ).fetchall()
            revoked_grants = {row[0] for row in connection.execute(
                "SELECT grant_id FROM route_use_grant_revocations "
                "WHERE grant_id IN (SELECT grant_id FROM route_use_grant_records WHERE record_id=?)",
                (record_id,),
            )}
            node_id = add_node(
                "use_grant", key, record_id=record_id, purpose=purpose,
                dependency_version=version or "unknown", grant_ids=[row["id"] for row in grant_rows],
                valid_until=[row["valid_until"] for row in grant_rows],
                route=[row["route"] for row in grant_rows],
                authorization_kind=[row["authorization_kind"] for row in grant_rows],
                revoked_grant_ids=sorted(revoked_grants), prov_class="prov:Entity",
            )
            for grant_row in grant_rows:
                grant_node = grant_nodes.get(grant_row["id"])
                if grant_node is not None:
                    add_edge(node_id, "summarizes_grant", grant_node,
                             "route_use_grants", grant_row["id"], version,
                             summary_scope="historical facts; live authorization is SQL-only")
            add_edge(source_record(record_id), "authorized_by", node_id,
                     "route_use_grants", key, version)
        elif prefix == "record_quality":
            measurement = connection.execute(
                "SELECT id,measurement_sha256,rule_version,rule_sha256,generation,created_at_utc "
                "FROM quality_measurements WHERE record_stable_id=? "
                "ORDER BY generation DESC,id DESC LIMIT 1", (subject,),
            ).fetchone()
            node_id = add_node(
                "quality_state", key, record_id=subject,
                dependency_version=version or "unknown",
                measurement_id=None if measurement is None else measurement["id"],
                measurement_sha256=None if measurement is None else measurement["measurement_sha256"],
                rule_version=None if measurement is None else measurement["rule_version"],
                rule_sha256=None if measurement is None else measurement["rule_sha256"],
                observed_generation=None if measurement is None else measurement["generation"],
                measured_at_utc=None if measurement is None else measurement["created_at_utc"],
                measurement_history_count=len(quality_history.get(subject, [])),
                latest_measurement_id=None if measurement is None else measurement["id"],
                prov_class="prov:Entity", dqv_class="dqv:QualityMeasurement",
            )
            add_edge(source_record(subject), "quality_assessed_by", node_id,
                     "quality_measurements", key, version)
            for measurement_node in quality_history.get(subject, []):
                add_edge(node_id, "includes_quality_measurement_version", measurement_node,
                         "quality_measurements", nodes[measurement_node]["measurement_id"],
                         nodes[measurement_node]["measurement_sha256"],
                         latest=nodes[measurement_node]["is_latest"])
        else:
            node_id = add_node(
                "dependency_version", key, dependency_key=key,
                dependency_version=version or "unknown", dependency_kind=prefix,
                prov_class="prov:Entity",
            )
        dependency_nodes[key] = node_id
        return node_id

    object_rows = connection.execute(
        "SELECT object_id,object_kind,payload_json,payload_sha256,status,created_at_utc "
        "FROM rag5_objects ORDER BY object_id",
    ).fetchall()
    object_ids: dict[str, str] = {}
    payload_by_object: dict[str, dict[str, Any]] = {}
    for row in object_rows:
        payload = json.loads(row["payload_json"])
        payload_by_object[row["object_id"]] = payload
        if row["object_kind"] == "evidence_bundle":
            fields = {
                "query_sha256": payload.get("query_sha256"), "purpose": payload.get("purpose"),
                "split": payload.get("split"), "selected_record_ids": payload.get("selected_record_ids", []),
                "selected_record_count": len(payload.get("selected_record_ids", [])),
                "token_budget": payload.get("token_budget"),
                "observed_store_generation": payload.get("observed_store_generation"),
                "prov_class": "prov:Entity",
            }
        elif row["object_kind"] == "training_plan":
            fields = {
                "route": payload.get("route"), "snapshot_id": payload.get("snapshot_id"),
                "record_ids": payload.get("record_ids", []), "seed": payload.get("seed"),
                "max_tokens": payload.get("max_tokens"), "valid_until_utc": payload.get("valid_until_utc"),
                "tokenizer_sha256": payload.get("tokenizer_sha256"),
                "preprocessing_sha256": payload.get("preprocessing_sha256"),
                "policy_sha256": payload.get("policy_sha256"), "prov_class": "prov:Plan",
            }
        elif row["object_kind"] == "checkpoint":
            fields = {
                "plan_id": payload.get("plan_id"), "batch_id": payload.get("batch_id"),
                "checkpoint_sha256": payload.get("checkpoint_sha256"),
                "sidecar_sha256": payload.get("sidecar_sha256"),
                "step": payload.get("step"), "actual_device": payload.get("actual_device"),
                "checkpoint_path_sha256": payload.get("checkpoint_path_sha256"),
                "prov_class": "prov:Entity",
            }
        else:
            fields = {"prov_class": "prov:Entity"}
        projection_kind = "rag5_checkpoint" if row["object_kind"] == "checkpoint" else row["object_kind"]
        object_node = add_node(
            projection_kind, row["object_id"], object_id=row["object_id"],
            payload_sha256=row["payload_sha256"], object_status=row["status"],
            created_at_utc=row["created_at_utc"], **fields,
        )
        object_ids[row["object_id"]] = object_node

    for row in object_rows:
        object_id = row["object_id"]
        payload = payload_by_object[object_id]
        object_node = object_ids[object_id]
        dep_rows = connection.execute(
            "SELECT dependency_key,dependency_version FROM rag5_object_dependencies "
            "WHERE object_id=? ORDER BY dependency_key", (object_id,),
        ).fetchall()
        for dep in dep_rows:
            dep_node = object_ids.get(dep["dependency_key"].removeprefix("object:"))
            if dep_node is None:
                dep_node = dependency_node(dep["dependency_key"], dep["dependency_version"])
            add_edge(object_node, "depends_on", dep_node,
                     "rag5_object_dependencies", object_id, row["payload_sha256"],
                     dependency_version=dep["dependency_version"],
                     prov_relation="prov:wasDerivedFrom")
        if row["object_kind"] == "evidence_bundle":
            activity_node = add_node(
                "retrieval_activity", object_id,
                activity_id=stable_id("rag5_retrieval_activity", object_id),
                query_sha256=payload.get("query_sha256"), purpose=payload.get("purpose"),
                started_at_utc=row["created_at_utc"], prov_class="prov:Activity",
            )
            add_edge(activity_node, "generated_bundle", object_node,
                     "rag5_objects", object_id, row["payload_sha256"],
                     prov_relation="prov:generated")
            for record_id in payload.get("selected_record_ids", []):
                record_node = source_record(record_id)
                add_edge(record_node, "included_in", object_node,
                         "rag5_objects", object_id, row["payload_sha256"])
            for citation in payload.get("evidence", []):
                citation_id = add_node(
                    "chunk_evidence", [object_id, citation["chunk_id"]],
                    chunk_id=citation["chunk_id"], record_id=citation["record_id"],
                    content_sha256=citation["content_sha256"],
                    source_family=citation.get("source_family"),
                    selection_reason=citation.get("selection_reason"),
                    start_char=citation.get("start_char"), end_char=citation.get("end_char"),
                    prov_class="prov:Entity",
                )
                add_edge(object_node, "cites_chunk", citation_id,
                         "rag5_objects", object_id, row["payload_sha256"])
                add_edge(citation_id, "evidence_for_record", source_record(citation["record_id"]),
                         "rag5_objects", object_id, row["payload_sha256"],
                         prov_relation="prov:wasDerivedFrom")
        elif row["object_kind"] == "training_plan":
            bundle_node = object_ids.get(payload.get("bundle_id"))
            if bundle_node:
                add_edge(bundle_node, "compiled_as", object_node,
                         "rag5_objects", object_id, row["payload_sha256"],
                         prov_inverse_relation="prov:wasDerivedFrom")

    receipt_rows = connection.execute(
        "SELECT receipt_id,plan_id,batch_id,sequence,state,payload_json,payload_sha256,created_at_utc "
        "FROM rag5_receipts ORDER BY plan_id,batch_id,sequence",
    ).fetchall()
    prior_receipts: dict[tuple[str, str], str] = {}
    receipt_nodes: dict[str, str] = {}
    for row in receipt_rows:
        payload = json.loads(row["payload_json"])
        receipt_node = add_node(
            "update_receipt", row["receipt_id"], receipt_id=row["receipt_id"],
            plan_id=row["plan_id"], batch_id=row["batch_id"], sequence=row["sequence"],
            state=row["state"], record_ids=payload.get("record_ids", []),
            effective_targets=payload.get("effective_targets", 0),
            actual_device=payload.get("actual_device"), step=payload.get("step"),
            model_sha256=payload.get("model_sha256"),
            optimizer_sha256=payload.get("optimizer_sha256"), rng_sha256=payload.get("rng_sha256"),
            checkpoint_sha256=payload.get("checkpoint_sha256"),
            created_at_utc=row["created_at_utc"], prov_class="prov:Activity",
        )
        receipt_nodes[row["receipt_id"]] = receipt_node
        plan_node = object_ids.get(row["plan_id"])
        if plan_node:
            add_edge(plan_node, "consumed_by", receipt_node,
                     "rag5_receipts", row["receipt_id"], row["payload_sha256"],
                     prov_relation="prov:wasUsedBy")
        for record_id in payload.get("record_ids", []):
            add_edge(receipt_node, "receipt_consumes_record", source_record(record_id),
                     "rag5_receipts", row["receipt_id"], row["payload_sha256"],
                     prov_relation="prov:used")
        chain_key = (row["plan_id"], row["batch_id"])
        previous = prior_receipts.get(chain_key)
        if previous:
            add_edge(previous, "followed_by", receipt_node,
                     "rag5_receipts", row["receipt_id"], row["payload_sha256"])
        prior_receipts[chain_key] = receipt_node
        checkpoint_hash = payload.get("checkpoint_sha256")
        if checkpoint_hash and row["state"] == "checkpoint_saved":
            checkpoint_node = next((node_id for object_id, node_id in object_ids.items()
                                    if payload_by_object[object_id].get("plan_id") == row["plan_id"]
                                    and payload_by_object[object_id].get("batch_id") == row["batch_id"]
                                    and payload_by_object[object_id].get("checkpoint_sha256") == checkpoint_hash),
                                   None)
            if checkpoint_node:
                add_edge(receipt_node, "saved_as", checkpoint_node,
                         "rag5_receipts", row["receipt_id"], row["payload_sha256"],
                         prov_relation="prov:generated")

    change_rows = connection.execute(
        "SELECT event_id,dependency_key,prior_version,new_version,change_kind,payload_json,created_at_utc,generation "
        "FROM rag5_changes ORDER BY generation,event_id",
    ).fetchall()
    for row in change_rows:
        payload_digest = hashlib.sha256(row["payload_json"].encode("utf-8")).hexdigest()
        change_node = add_node(
            "change_event", row["event_id"], event_id=row["event_id"],
            dependency_key=row["dependency_key"], prior_version=row["prior_version"],
            new_version=row["new_version"], change_kind=row["change_kind"],
            payload_sha256=payload_digest, created_at_utc=row["created_at_utc"],
            generation=row["generation"], prov_class="prov:Activity",
        )
        dep_node = dependency_node(row["dependency_key"], row["new_version"])
        add_edge(change_node, "changes_dependency", dep_node,
                 "rag5_changes", row["event_id"], payload_digest)
        if row["dependency_key"].startswith(("record_content:", "record_use:", "record_quality:")):
            _prefix, _separator, record_id = row["dependency_key"].partition(":")
            if _prefix == "record_use":
                _purpose, _separator, record_id = record_id.partition(":")
            add_edge(source_record(record_id), "record_changed_by", change_node,
                     "rag5_changes", row["event_id"], payload_digest)
        # This is the authoritative closure used for projection; the graph is disposable.
        frontier = [row["dependency_key"]]
        impacted: set[str] = set()
        while frontier:
            marks = ",".join("?" for _ in frontier)
            affected = {item[0] for item in connection.execute(
                f"SELECT object_id FROM rag5_object_dependencies WHERE dependency_key IN ({marks})",
                frontier,
            )}
            affected -= impacted
            impacted.update(affected)
            frontier = ["object:" + item for item in sorted(affected)]
        for object_id in sorted(impacted):
            object_node = object_ids.get(object_id)
            if object_node:
                add_edge(change_node, "invalidates", object_node,
                         "rag5_changes", row["event_id"], payload_digest,
                         current_object_status=nodes[object_node]["object_status"])

    graph = {
        "schema": "newera-rag5-provenance-projection-v2",
        "store_generation": store_generation,
        "authoritative_store": "sqlite; this graph is a rebuildable projection",
        "authority_boundary": "graph paths never grant access or training eligibility",
        "context": {"prov": PROV, "dqv": DQV, "newera": NEWERA},
        "nodes": list(nodes.values()), "edges": edges,
    }
    return graph
