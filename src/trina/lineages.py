"""Validate the taxonomy and label mappings required by full-view inference."""

from pathlib import Path

from sixteen_s_bert._hierarchy_contract import ROUTABLE_LABELS
from sixteen_s_bert._hierarchy_core import _read_taxonomy_tree
from sixteen_s_bert.contracts import OperationError

from .assets import read_json, sha256


def _fields(value, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError("Registry entries must be JSON objects")
    if set(required) - value.keys() or value.keys() - {*required, *optional}:
        raise ValueError("Invalid registry fields: " + repr(sorted(value)))


def _unresolved_labels(path, tree_path):
    if path is None:
        return {}
    declared = read_json(path)
    _fields(declared, ("schema_version", "taxonomy_tree_sha256", "entries"))
    if (type(declared["schema_version"]) is not int or declared["schema_version"] != 1
            or declared["taxonomy_tree_sha256"] != sha256(tree_path)
            or not isinstance(declared["entries"], list)):
        raise ValueError("Invalid unresolved lineage declaration or taxonomy tree SHA")
    entries = {}
    for entry in declared["entries"]:
        _fields(entry, ("branch", "label", "reason", "source_evidence"))
        if (entry["branch"] not in ROUTABLE_LABELS
                or not isinstance(entry["label"], str) or not entry["label"].strip()
                or not isinstance(entry["reason"], str) or not entry["reason"].strip()
                or not isinstance(entry["source_evidence"], dict) or not entry["source_evidence"]):
            raise ValueError("Unresolved lineages require an exact branch, label, reason, and evidence")
        key = (entry["branch"], entry["label"])
        if key in entries:
            raise ValueError("Duplicate unresolved lineage declaration")
        entries[key] = entry
    return entries


def read_lineages(registry):
    """Resolve ordered genus labels in a registry with already bound asset paths."""
    _fields(registry, ("schema_version", "model_id", "taxonomy_tree", "branches"),
            ("provenance", "unresolved_lineages"))
    if type(registry["schema_version"]) is not int or registry["schema_version"] != 1:
        raise ValueError("Registry schema_version must be 1")
    if not isinstance(registry["model_id"], str) or not registry["model_id"].strip():
        raise ValueError("Registry model_id is required")
    if "provenance" in registry and not isinstance(registry["provenance"], dict):
        raise ValueError("Registry provenance must be an object")

    branches = registry["branches"]
    if not isinstance(branches, dict) or set(branches) != set(ROUTABLE_LABELS):
        raise ValueError("Registry requires exactly the twelve routable branches")
    tree_path = Path(registry["taxonomy_tree"])
    tree = _read_taxonomy_tree(tree_path)
    unresolved = _unresolved_labels(registry.get("unresolved_lineages"), tree_path)

    contracts = {}
    for branch in ROUTABLE_LABELS:
        entry = branches[branch]
        _fields(entry, ("bundle", "labels"), ("bundle_sha256",))
        labels = entry["labels"]
        if (not isinstance(labels, list) or not labels
                or any(not isinstance(label, str) or not label.strip() for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("Invalid ordered labels for " + branch)
        bundle = Path(entry["bundle"])
        bundle_digest = sha256(bundle)
        if entry.get("bundle_sha256", bundle_digest) != bundle_digest:
            raise ValueError("Bundle SHA mismatch for " + branch)
        if read_json(bundle).get("labels") != labels:
            raise ValueError("Registry/bundle label order mismatch for " + branch)

        lineages = {}
        missing = {}
        for label in labels:
            try:
                lineages[label] = tree.lineage_for_label(branch, "genus", label)
            except OperationError as error:
                key = (branch, label)
                context = error.result["error"].get("context", {})
                if context.get("matching_paths") != 0 or key not in unresolved:
                    raise
                missing[label] = unresolved.pop(key)
                lineages[label] = None
        contracts[branch] = {
            "bundle": bundle,
            "labels": tuple(labels),
            "lineages": lineages,
            "bundle_sha256": bundle_digest,
            "unresolved": missing,
        }
    if unresolved:
        raise ValueError("Unresolved declarations include a resolved or non-model label")
    return contracts
