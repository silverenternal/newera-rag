"""Row-level source, revision, use, and license checks for governed corpus fitting."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _matches_source_prefix(source_url: str, prefix: str) -> bool:
    normalized_prefix = prefix.rstrip("/")
    return source_url == normalized_prefix or source_url.startswith(f"{normalized_prefix}/")


def build_source_allowlist(
    source_registry: Mapping[str, Any],
    stack_contract: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build an explicit training-use allowlist from tracked source contracts."""
    allowlist: dict[str, dict[str, Any]] = {}
    for source in source_registry.get("sources", []):
        if not isinstance(source, Mapping) or source.get("usage") != "training":
            continue
        required = ("id", "source_url", "revision", "license", "license_url")
        if any(not isinstance(source.get(key), str) or not source[key].strip() for key in required):
            continue
        allowlist[source["id"]] = {
            "revision": source["revision"],
            "licenses": {source["license"]},
            "license_urls": {source["license_url"]},
            "source_url_prefix": source["source_url"].rstrip("/"),
            "license_mode": "exact",
        }

    dataset = stack_contract.get("dataset")
    revision = stack_contract.get("revision")
    source_url = stack_contract.get("source_url")
    license_policy = stack_contract.get("license_policy", {})
    allowed_licenses = set(license_policy.get("allowed_row_licenses", []))
    if not all(isinstance(value, str) and value.strip() for value in (dataset, revision, source_url)):
        raise ValueError("The Stack source contract needs dataset, revision, and source_url")
    if not allowed_licenses or any(not isinstance(value, str) for value in allowed_licenses):
        raise ValueError("The Stack source contract needs an explicit row-license allowlist")
    stack_source_id = "the_stack_smol"
    allowlist[stack_source_id] = {
        "revision": revision,
        "licenses": allowed_licenses,
        "license_urls": {f"https://spdx.org/licenses/{license_name}.html" for license_name in allowed_licenses},
        "source_url_prefix": source_url.rstrip("/"),
        "license_mode": "spdx_subset",
    }
    return allowlist


def row_eligibility_reason(
    row: Mapping[str, Any],
    *,
    allowed_usage: set[str],
    allowed_sources: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Return a stable denial reason unless the row matches a pinned source contract."""
    usage = str(row.get("usage", "unspecified")).strip()
    if usage not in allowed_usage:
        return f"usage_not_allowlisted:{usage}"

    required_fields = ("source_id", "source_url", "upstream_revision", "license", "license_url")
    for field in required_fields:
        value = row.get(field)
        if not isinstance(value, str) or not value.strip() or value.strip().lower() in {
            "unknown",
            "unspecified",
            "noassertion",
            "other",
        }:
            return f"missing_explicit_{field}"

    source_id = str(row["source_id"])
    policy = allowed_sources.get(source_id)
    if policy is None:
        return "source_id_not_allowlisted"
    if row["upstream_revision"] != policy.get("revision"):
        return "upstream_revision_mismatch"
    source_prefix = str(policy.get("source_url_prefix", ""))
    if not source_prefix or not _matches_source_prefix(row["source_url"], source_prefix):
        return "source_url_outside_contract"

    license_mode = policy.get("license_mode")
    if license_mode == "exact":
        if row["license"] not in policy.get("licenses", set()):
            return "license_not_allowlisted"
        if row["license_url"] not in policy.get("license_urls", set()):
            return "license_url_not_allowlisted"
        return None

    if license_mode != "spdx_subset":
        return "unknown_license_policy"
    raw_licenses = row.get("licenses")
    row_licenses = (
        {str(item).strip() for item in raw_licenses if str(item).strip()}
        if isinstance(raw_licenses, list)
        else {item.strip() for item in str(row["license"]).split(" AND ") if item.strip()}
    )
    if not row_licenses or not row_licenses.issubset(policy.get("licenses", set())):
        return "license_not_allowlisted"
    expected_urls = {f"https://spdx.org/licenses/{name}.html" for name in row_licenses}
    raw_urls = row.get("license_spdx_urls")
    row_license_urls = (
        {str(item).strip() for item in raw_urls if str(item).strip()}
        if isinstance(raw_urls, list)
        else {str(row["license_url"]).strip()}
    )
    if row_license_urls != expected_urls or not row_license_urls.issubset(policy.get("license_urls", set())):
        return "license_url_not_allowlisted"
    return None
