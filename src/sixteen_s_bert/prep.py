import csv
import hashlib
import re
import time
from pathlib import Path
from typing import Dict, Union

from ._publication import (
    create_private_sibling_staging,
    discard_private_staging,
    publish_operation_output,
    require_unowned_output_root,
)
from .config import ConfigurationSource, load_operation_config
from .contracts import (
    PREPARE_CORPUS_OPERATION,
    OperationError,
    operation_error,
    operation_result,
    run_python_operation,
    write_json,
)


WHITESPACE_OR_GAP = re.compile(r"[\s\-.]+")


def normalize_sequence(sequence: str) -> str:
    cleaned = WHITESPACE_OR_GAP.sub("", sequence.upper())
    RNA = "U"
    cDNA = "T"
    translation_table = str.maketrans(RNA, cDNA)
    cleaned = cleaned.translate(translation_table)
    invalid_table = str.maketrans({c: "X" for c in set(cleaned) if c not in "ATCG"})
    cleaned = cleaned.translate(invalid_table)
    return cleaned


def _digest_bytes(text: str) -> bytes:
    return hashlib.sha1(text.encode("utf-8")).digest()


def should_go_to_validation(split_key: str, validation_ratio: float) -> bool:
    hashed = hashlib.md5(split_key.encode("utf-8")).hexdigest()
    bucket = int(hashed[:8], 16) / 0xFFFFFFFF
    return bucket < validation_ratio


Numeric = Union[int, float]


def _update_length_stats(
    stats: Dict[str, Numeric], sequence: str, split_name: str
) -> None:
    key_total = f"{split_name}_total_bases"
    key_min = f"{split_name}_min_length"
    key_max = f"{split_name}_max_length"
    stats[key_total] += len(sequence)
    stats[key_min] = min(stats[key_min], len(sequence))
    stats[key_max] = max(stats[key_max], len(sequence))


def _finalize_length_stats(stats: Dict[str, Numeric], split_name: str) -> None:
    rows = stats[f"{split_name}_rows"]
    total = stats[f"{split_name}_total_bases"]
    stats[f"{split_name}_mean_length"] = round(total / rows, 2) if rows else 0.0
    if stats[f"{split_name}_min_length"] == float("inf"):
        stats[f"{split_name}_min_length"] = 0


def _staging_publication_failure(
    output_root: Path, error: BaseException
) -> OperationError:
    return operation_error(
        PREPARE_CORPUS_OPERATION,
        "publication_failed",
        "Unable to write the private publication staging directory.",
        context={"output_root": str(output_root), "reason": str(error)},
    )


def _prepare_corpus(configuration: ConfigurationSource) -> Dict[str, object]:
    started = time.monotonic()
    config = load_operation_config(
        configuration, expected_operation=PREPARE_CORPUS_OPERATION
    )
    output_root = config.output_root
    require_unowned_output_root(PREPARE_CORPUS_OPERATION, output_root)
    if not config.input_path.is_file():
        raise operation_error(
            PREPARE_CORPUS_OPERATION,
            "invalid_input",
            "The corpus input must be an existing regular CSV file.",
            context={"path": str(config.input_path)},
        )

    metrics: Dict[str, Numeric] = {
        "rows_read": 0,
        "rows_kept": 0,
        "train_rows": 0,
        "validation_rows": 0,
        "dropped_empty": 0,
        "dropped_too_short": 0,
        "dropped_ambiguous": 0,
        "deduplicated_rows": 0,
        "train_total_bases": 0,
        "validation_total_bases": 0,
        "train_min_length": float("inf"),
        "validation_min_length": float("inf"),
        "train_max_length": 0,
        "validation_max_length": 0,
    }
    ambiguous_counts: Dict[str, int] = {}
    seen_hashes = set()
    staging = create_private_sibling_staging(output_root)
    try:
        corpus_dir = staging / "corpus"
        corpus_dir.mkdir()
        train_txt = corpus_dir / "train.txt"
        validation_txt = corpus_dir / "val.txt"
        try:
            with train_txt.open(
                "w", encoding="utf-8", newline="\n"
            ) as train_handle, validation_txt.open(
                "w", encoding="utf-8", newline="\n"
            ) as validation_handle:
                try:
                    with config.input_path.open(
                        "r", encoding="utf-8", newline=""
                    ) as source:
                        reader = csv.DictReader(source)
                        missing_columns = [
                            column
                            for column in (
                                config.split_key_column,
                                config.sequence_column,
                            )
                            if reader.fieldnames is None
                            or column not in reader.fieldnames
                        ]
                        if missing_columns:
                            raise operation_error(
                                PREPARE_CORPUS_OPERATION,
                                "invalid_input",
                                "The input CSV is missing configured columns.",
                                context={
                                    "path": str(config.input_path),
                                    "missing": missing_columns,
                                },
                            )
                        for index, row in enumerate(reader):
                            metrics["rows_read"] += 1
                            sequence = normalize_sequence(
                                row.get(config.sequence_column, "") or ""
                            )
                            if not sequence:
                                metrics["dropped_empty"] += 1
                                continue
                            if config.reject_ambiguous and "X" in sequence:
                                metrics["dropped_ambiguous"] += 1
                                ambiguous_counts["X"] = (
                                    ambiguous_counts.get("X", 0)
                                    + sequence.count("X")
                                )
                                continue
                            if len(sequence) < config.min_length:
                                metrics["dropped_too_short"] += 1
                                continue
                            digest = _digest_bytes(sequence)
                            if config.deduplicate and digest in seen_hashes:
                                metrics["deduplicated_rows"] += 1
                                continue
                            seen_hashes.add(digest)

                            split_name = (
                                "validation"
                                if should_go_to_validation(
                                    row.get(config.split_key_column)
                                    or f"row-{index}",
                                    config.validation_ratio,
                                )
                                else "train"
                            )
                            handle = (
                                validation_handle
                                if split_name == "validation"
                                else train_handle
                            )
                            try:
                                handle.write(sequence + "\n")
                            except (OSError, UnicodeError) as error:
                                raise _staging_publication_failure(
                                    output_root, error
                                ) from error
                            metrics["rows_kept"] += 1
                            metrics[f"{split_name}_rows"] += 1
                            _update_length_stats(metrics, sequence, split_name)
                except OperationError:
                    raise
                except (OSError, UnicodeError, csv.Error) as error:
                    raise operation_error(
                        PREPARE_CORPUS_OPERATION,
                        "invalid_input",
                        "Unable to read the corpus input as UTF-8 CSV.",
                        context={
                            "path": str(config.input_path),
                            "reason": str(error),
                        },
                    ) from error
        except OperationError:
            raise
        except (OSError, UnicodeError) as error:
            raise _staging_publication_failure(output_root, error) from error

        _finalize_length_stats(metrics, "train")
        _finalize_length_stats(metrics, "validation")
        details = {
            "sequence_column": config.sequence_column,
            "split_key_column": config.split_key_column,
            "normalization": (
                "uppercase_remove_whitespace_gaps_u_to_t_other_to_x"
            ),
            "split_strategy": "md5_configured_split_key",
            "min_length": config.min_length,
            "reject_ambiguous": config.reject_ambiguous,
            "deduplicate": config.deduplicate,
            "validation_ratio": config.validation_ratio,
            "ambiguous_base_counts": ambiguous_counts,
        }
        write_json(
            corpus_dir / "stats.json",
            {
                "schema_version": 2,
                "operation": PREPARE_CORPUS_OPERATION,
                "metrics": metrics,
                "details": details,
            },
        )
        elapsed_seconds = max(0.0, time.monotonic() - started)
        result = operation_result(
            PREPARE_CORPUS_OPERATION,
            output_root,
            artifacts=[
                {
                    "kind": "prepared_corpus",
                    "path": "corpus",
                    "media_type": (
                        "application/vnd.sixteen-s-bert.prepared-corpus"
                    ),
                }
            ],
            metrics=metrics,
            details=details,
            execution={"elapsed_seconds": elapsed_seconds},
        )
        publish_operation_output(
            PREPARE_CORPUS_OPERATION, staging, output_root, result
        )
        return result
    finally:
        discard_private_staging(staging)


def prepare_corpus(configuration: ConfigurationSource) -> Dict[str, object]:
    return run_python_operation(
        PREPARE_CORPUS_OPERATION, _prepare_corpus, configuration
    )
