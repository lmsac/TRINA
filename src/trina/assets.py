"""Resolve and validate full-view model assets without mutating their manifests."""

import hashlib
import json
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
MODEL_RUNTIME = PACKAGE / "vendor" / "mosaicbert"
ARCHIVE_ROOTS = ("16S-BERT-finetune-v2.1", "16S-BERT-finetune-v2.2")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def _asset_path(root, base, value, *, directory=False):
    if not isinstance(value, str) or not value:
        raise ValueError("Asset paths must be nonempty strings")
    raw = Path(value)
    candidates = [base / raw]
    if raw.is_absolute():
        for part in ARCHIVE_ROOTS:
            if part in raw.parts:
                candidates.append(root.joinpath(*raw.parts[raw.parts.index(part):]))
    for candidate in candidates:
        path = candidate.resolve()
        if path.is_relative_to(root) and (path.is_dir() if directory else path.is_file()):
            return path
    kind = "directory" if directory else "file"
    raise ValueError(f"Missing asset {kind} under {root}: {value}")


def _resources(root, base, raw):
    from sixteen_s_bert.model_checkpoint import THIN_MODEL_CHECKPOINT_FILES, TOKENIZER_BUNDLE_FILES

    paths = {}
    for field, files in (("checkpoint", THIN_MODEL_CHECKPOINT_FILES),
                         ("tokenizer_bundle", TOKENIZER_BUNDLE_FILES)):
        directory = _asset_path(root, base, raw[field], directory=True)
        for filename in sorted(files):
            _asset_path(root, directory, filename)
        paths[field] = str(directory)
    paths["model_runtime"] = str(MODEL_RUNTIME)
    return paths


def _prepare_task(root, registry_path, task, item, destination, hashes):
    base = registry_path.parent
    if re.fullmatch(r"[a-z0-9][a-z0-9-]*", task) is None:
        raise ValueError(f"Invalid genus task name: {task!r}")

    bundle_path = _asset_path(root, base, item["original_bundle"])
    selected_path = _asset_path(root, base, item["selected_model"])
    for field, path in (("original_bundle", bundle_path), ("selected_model", selected_path)):
        hashes[str(path)] = verify_sha256(path, item[field + "_sha256"])

    bundle = read_json(bundle_path)
    selected = read_json(selected_path)
    if bundle["labels"] != item["labels"]:
        raise ValueError(f"Registry/bundle label order mismatch for {task}")
    if _asset_path(root, selected_path.parent, selected["original_bundle"]) != bundle_path:
        raise ValueError(f"Selected model points to another bundle for {task}")
    directory = bundle_path.parent
    checkpoint = _asset_path(root, selected_path.parent, selected["bert_checkpoint"], directory=True)
    bert = _resources(root, directory, {
        "checkpoint": str(checkpoint), "tokenizer_bundle": bundle["bert"]["tokenizer_bundle"],
    })
    config = bundle["selected"]["bert_kmer_retrieval"]["config"]
    representations = {}
    for k in sorted({"8", str(config["k"])}):
        bank = _asset_path(root, directory, bundle["representations"][k], directory=True)
        for filename in ("representation.json", "vectorizer.joblib", "idf.npy", "support.npy",
                         "train_y.npy", "train_vectors.npz"):
            _asset_path(root, bank, filename)
        representations[k] = str(bank)
    classifier = _asset_path(root, directory, bundle["classifier_paths"][str(config["alpha"])])

    model_path = destination / f"{task}.json"
    write_json(model_path, {
        "task_name": task, "labels": bundle["labels"], "support": bundle["support"],
        "bert": bert, "config": config, "representations": representations, "classifier": str(classifier),
    })
    return {
        "routing_label": item["routing_label"], "labels": item["labels"],
        "model_manifest": str(model_path), "model_sha256": sha256(model_path),
    }


def prepare_assets(descriptor, destination):
    """Check the registries and stage only the metadata required by the workers."""
    descriptor = descriptor.resolve()
    destination = destination.resolve()
    config = read_json(descriptor)
    fields = {"schema_version", "asset_root", "router_registry", "genus_registry", "lineage_registry"}
    if (not isinstance(config, dict) or set(config) != fields
            or type(config["schema_version"]) is not int or config["schema_version"] != 1
            or not isinstance(config["asset_root"], str) or not config["asset_root"].strip()):
        raise ValueError("Expected a schema-version-1 TRINA bundle descriptor")
    root = (descriptor.parent / config["asset_root"]).resolve()
    if not root.is_dir():
        raise ValueError(f"Asset root does not exist: {root}")
    if destination.is_relative_to(root):
        raise ValueError("The output directory must be outside the model asset root")
    if destination.exists():
        raise FileExistsError(destination)

    router_path = _asset_path(root, root, config["router_registry"])
    genus_path = _asset_path(root, root, config["genus_registry"])
    lineage_path = _asset_path(root, root, config["lineage_registry"])
    router, genus, lineage = map(read_json, (router_path, genus_path, lineage_path))
    hashes = {str(path): sha256(path) for path in (descriptor, router_path, genus_path, lineage_path)}

    from sixteen_s_bert._hierarchy_contract import ROUTABLE_LABELS, ROUTING_LABELS
    if set(router["labels"]) != set(ROUTING_LABELS) or len(router["labels"]) != len(ROUTING_LABELS):
        raise ValueError("The router must contain the fixed thirteen routing labels")
    route_tasks = {item["routing_label"]: task for task, item in genus["tasks"].items()}
    if set(route_tasks) != set(ROUTABLE_LABELS) or len(route_tasks) != len(genus["tasks"]):
        raise ValueError("The genus registry must contain exactly one task per routable label")

    for group in ("native_assets", "bert_assets"):
        for path, expected in router[group].items():
            asset = _asset_path(root, router_path.parent, path)
            hashes[str(asset)] = verify_sha256(asset, expected)
    router["native_root"] = str(_asset_path(root, router_path.parent, router["native_root"], directory=True))
    router["bert"] = _resources(root, router_path.parent, {
        "checkpoint": router["bert_checkpoint"], "tokenizer_bundle": router["tokenizer_bundle"],
    })

    for key in ("taxonomy_tree", "unresolved_lineages"):
        if key in lineage:
            path = _asset_path(root, lineage_path.parent, lineage[key])
            lineage[key] = str(path)
            hashes[str(path)] = sha256(path)
    for branch, entry in lineage["branches"].items():
        bundle = _asset_path(root, lineage_path.parent, entry["bundle"])
        if bundle != _asset_path(root, genus_path.parent, genus["tasks"][route_tasks[branch]]["original_bundle"]):
            raise ValueError(f"Lineage registry points to another bundle for {branch}")
        entry["bundle"] = str(bundle)
    # Reader compatibility for registries produced by previous releases.
    for field in ("router", "backend"):
        lineage.pop(field, None)
    from .lineages import read_lineages
    contracts = read_lineages(lineage)

    destination.mkdir(parents=True, exist_ok=False)
    task_dir = destination / "_assets" / "tasks"
    task_dir.mkdir(parents=True)
    genus["tasks"] = {
        task: _prepare_task(root, genus_path, task, entry, task_dir, hashes)
        for task, entry in genus["tasks"].items()
    }
    bound_lineage = destination / "_assets" / "lineage.json"
    write_json(bound_lineage, lineage)
    write_json(destination / "asset_hashes.json", hashes)
    return router, genus, contracts
