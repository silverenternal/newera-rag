"""JSON-LD export using an explicitly documented PROV-O/DQV/ODRL subset."""
from __future__ import annotations

from typing import Any

from .identity import stable_id

CONTEXT = {
    "prov": "http://www.w3.org/ns/prov#",
    "dcat": "http://www.w3.org/ns/dcat#",
    "dqv": "http://www.w3.org/ns/dqv#",
    "odrl": "http://www.w3.org/ns/odrl/2/",
    "dcterms": "http://purl.org/dc/terms/",
    "newera": "https://newera.local/ns/governance#",
    "type": "@type",
    "label": "http://www.w3.org/2000/01/rdf-schema#label",
}

TYPE_MAP = {
    "dataset": "dcat:Dataset", "manifest": "prov:Entity", "source_contract": "prov:Entity",
    "artifact": "prov:Entity", "record": "prov:Entity", "chunk": "prov:Entity",
    "evidence": "prov:Entity", "gate": "dqv:QualityMeasurement", "split": "prov:Entity",
    "route": "prov:Plan", "route_decision": "prov:Activity", "training_run": "prov:Activity",
    "checkpoint": "prov:Entity", "reviewer": "prov:Agent", "agent": "prov:SoftwareAgent",
    "training_snapshot": "prov:Entity",
    "license": "dcterms:LicenseDocument", "license_obligation": "odrl:Duty",
    "quality_measurement": "dqv:QualityMeasurement", "review_activity": "prov:Activity",
    "quality_measurement_version": "dqv:QualityMeasurement",
    "route_use_grant": "prov:Entity", "route_use_authorization": "prov:Entity",
    "route_use_grant_revocation": "prov:Activity",
    "technical_claim": "prov:Entity",
}


def export_jsonld(graph: dict[str, Any], access_policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reify graph edges with provenance pointers and preserve selected policy terms."""
    nodes: list[dict[str, Any]] = []
    known: set[str] = set()
    for item in graph.get("nodes", []):
        identity = item["id"]
        known.add(identity)
        node = {"@id": identity, "@type": TYPE_MAP.get(item.get("type"), "prov:Entity"),
                "newera:nodeKind": item.get("type"), "newera:properties": item}
        if item.get("name"):
            node["label"] = item["name"]
        nodes.append(node)
    for edge in graph.get("edges", []):
        if edge["subject"] not in known or edge["object"] not in known:
            raise ValueError("cannot export graph containing dangling relations")
        eid = stable_id("statement", {"subject": edge["subject"],
                                      "predicate": edge["predicate"], "object": edge["object"],
                                      "citation": edge.get("citation"),
                                      "properties": {k: v for k, v in edge.items()
                                                     if k not in {"subject", "predicate", "object"}}})
        nodes.append({"@id": eid, "@type": "prov:Entity",
                      "prov:wasDerivedFrom": [{"@id": edge["subject"]}, {"@id": edge["object"]}],
                      "newera:predicate": edge["predicate"],
                      "newera:sourceCitation": edge.get("citation"),
                      "newera:assertionProperties": {k: v for k, v in edge.items()
                                                     if k not in {"subject", "predicate", "object"}}})
    policy_nodes = []
    if access_policy is not None:
        for purpose, rule in access_policy.get("purposes", {}).items():
            allowed = rule.get("content_access") is True or rule.get("route")
            policy_nodes.append({"@id": "https://newera.local/policy/" + purpose,
                                 "@type": "odrl:Policy",
                                 "odrl:profile": "https://newera.local/ns/governance#localPolicySubset",
                                 "odrl:permission" if allowed else "odrl:prohibition": [
                                     {"@type": "odrl:Rule", "odrl:action": purpose,
                                      "newera:constraints": rule}]})
    return {"@context": CONTEXT, "newera:schema": graph.get("schema"),
            "newera:registrySha256": graph.get("registry_sha256"),
            "newera:standardsConformance": "selected terms only; not a conformance claim",
            "@graph": nodes + policy_nodes}
