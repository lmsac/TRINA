"""Command-line interface for TRINA prediction and reference matrices."""

import argparse
import json
import os
import re
from pathlib import Path

from .assets import MODEL_RUNTIME, prepare_assets, write_json


def read_queries(path):
    rows, ids = [], set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if (not isinstance(row, dict) or set(row) != {"id", "sequence"}
                    or not isinstance(row["id"], str) or not row["id"].strip()
                    or not isinstance(row["sequence"], str)):
                raise ValueError(f"Expected string id and sequence on input line {number}")
            if row["id"] in ids:
                raise ValueError(f"Duplicate sequence id on input line {number}: {row['id']}")
            sequence = row["sequence"].strip().upper()
            if re.fullmatch(r"[ACGTURYSWKMBDHVNX]{4,}", sequence) is None:
                raise ValueError(f"Expected an ungapped nucleotide sequence on input line {number}")
            ids.add(row["id"])
            rows.append({"id": row["id"], "sequence": sequence})
    if not rows:
        raise ValueError("The query file is empty")
    return rows


def _predict(args):
    from .inference import predict

    path = args.input.resolve(strict=True)
    output = args.output.resolve()
    rows = read_queries(path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    router, genus, contracts = prepare_assets(args.bundle, output)
    try:
        predict(router, genus, contracts, rows, path, output)
    except Exception as error:
        write_json(output / "failure.json", {"status": "failed", "error": str(error)})
        raise


def _reference(args):
    from .reference import build_reference, restore_reference

    if args.command == "build-reference":
        digest = build_reference(args.training, args.output, k=args.k, labels=args.labels,
                                 fit_classifier=args.fit_classifier)
        location = args.output / "train_vectors.npz"
    else:
        digest = restore_reference(args.training, args.frozen, args.output, expected_sha256=args.sha256)
        location = args.output
    print(f"{digest}  {location}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="trina", description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    prediction = commands.add_parser("predict", help="run full-view hierarchical fusion prediction")
    prediction.add_argument("--bundle", type=Path, required=True)
    prediction.add_argument("--input", type=Path, required=True, help="JSONL with id and sequence")
    prediction.add_argument("--output", type=Path, required=True, help="new run directory")
    inspect = commands.add_parser("check-assets", help="check the model manifests and registered SHA-256 digests")
    inspect.add_argument("--bundle", type=Path, required=True)
    inspect.add_argument("--output", type=Path, required=True, help="new directory for asset checks and receipts")
    build = commands.add_parser("build-reference", help="fit a training-only k-mer representation")
    build.add_argument("--training", type=Path, required=True, help="ordered JSONL with sequence and label_id")
    build.add_argument("--output", type=Path, required=True, help="new representation directory")
    build.add_argument("--k", type=int, choices=(8, 10), required=True)
    build.add_argument("--labels", type=int, required=True, help="size of the fixed label table")
    build.add_argument("--fit-classifier", action="store_true", help="also fit the CUDA k=8 classifier")
    restore = commands.add_parser("restore-reference", help="recreate a matrix using the original fitted vocabulary and IDF")
    restore.add_argument("--training", type=Path, required=True, help="JSONL in the original training row order")
    restore.add_argument("--frozen", type=Path, required=True, help="directory with the original fitted representation metadata")
    restore.add_argument("--output", type=Path, required=True, help="new .npz file")
    restore.add_argument("--sha256", help="publish the restored matrix only if this SHA-256 matches")
    commands.add_parser("model-runtime", help="print the path of the installed MosaicBERT runtime")

    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            _predict(args)
        elif args.command == "check-assets":
            prepare_assets(args.bundle, args.output)
            print(args.output / "asset_hashes.json")
        elif args.command == "model-runtime":
            print(MODEL_RUNTIME)
        else:
            _reference(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"trina: {error}\n")
    return 0
