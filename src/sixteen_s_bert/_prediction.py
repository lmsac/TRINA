"""Shared input rules for v2 prediction operations."""

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple


@dataclass(frozen=True)
class PredictionRecord:
    original: Dict[str, str]
    normalized_sequence: Optional[str]
    error_code: str
    error_detail: str


@dataclass(frozen=True)
class PredictionInputFile:
    relative_path: Path
    fieldnames: Tuple[str, ...]
    records: Tuple[PredictionRecord, ...]


class PredictionInputContractError(ValueError):
    """An input violates the shared Prediction CSV Base Contract."""

    def __init__(
        self,
        message: str,
        *,
        path: Optional[Path] = None,
        source_line: Optional[int] = None,
        context: Optional[Mapping[str, object]] = None,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.source_line = source_line
        self.context = dict(context or {})


class PredictionPathIsolationError(ValueError):
    """Two declared Prediction paths overlap after canonicalization."""

    def __init__(
        self,
        fields: Tuple[str, str],
        paths: Tuple[Path, Path],
    ) -> None:
        super().__init__("Prediction paths must be mutually isolated.")
        self.fields = fields
        self.paths = paths


def validate_prediction_path_isolation(
    declared_paths: Tuple[Tuple[str, Path], ...],
) -> None:
    """Require all declared Prediction paths to be pairwise disjoint."""

    canonical = tuple(
        (field, path.resolve(strict=False))
        for field, path in declared_paths
    )
    for index, (left_field, left_path) in enumerate(canonical):
        for right_field, right_path in canonical[index + 1 :]:
            if (
                left_path == right_path
                or left_path in right_path.parents
                or right_path in left_path.parents
            ):
                raise PredictionPathIsolationError(
                    (left_field, right_field),
                    (left_path, right_path),
                )


_IUPAC_AMBIGUOUS = frozenset("RYSWKMBDHVN")


def normalize_prediction_sequence(
    raw: str, *, min_length: int, reject_ambiguous: bool
) -> Tuple[Optional[str], str, str]:
    """Normalize one sequence and return a stable row-level error, if any."""

    normalized: List[str] = []
    illegal = set()
    for raw_character in raw:
        character = raw_character.upper()
        if character.isspace() or character in {".", "-"}:
            continue
        if character == "U":
            character = "T"
        if character in {"A", "C", "G", "T"}:
            normalized.append(character)
        elif character in _IUPAC_AMBIGUOUS or character == "X":
            normalized.append("X")
        else:
            illegal.add(character)
    value = "".join(normalized)
    if not value and not illegal:
        return None, "empty_sequence", "Sequence is empty after normalization."
    if illegal:
        characters = "".join(sorted(illegal))
        return (
            None,
            "illegal_sequence_character",
            f"Illegal sequence characters: {characters}",
        )
    if reject_ambiguous and "X" in value:
        return (
            None,
            "ambiguous_sequence_rejected",
            "Ambiguous sequence characters are rejected.",
        )
    if len(value) < min_length:
        return (
            None,
            "sequence_too_short",
            f"Normalized sequence length {len(value)} is below minimum {min_length}.",
        )
    return value, "", ""


def discover_prediction_input_files(
    path: Path,
) -> Tuple[Tuple[Path, Path], ...]:
    """Select visible, regular lowercase CSV inputs in code-point order."""

    if path.is_symlink():
        raise PredictionInputContractError(
            "Prediction input cannot be a symbolic link.", path=path
        )
    if path.is_file():
        if path.suffix != ".csv" or path.name.startswith("."):
            raise PredictionInputContractError(
                "Single prediction input must be a visible lowercase .csv file.",
                path=path,
            )
        return ((path, Path(path.name)),)
    if not path.is_dir():
        raise PredictionInputContractError(
            "Prediction input must be an existing regular CSV or directory.",
            path=path,
        )

    selected: List[Tuple[Path, Path]] = []
    for directory, directory_names, filenames in os.walk(
        path, topdown=True, followlinks=False
    ):
        directory_path = Path(directory)
        directory_names[:] = sorted(
            name
            for name in directory_names
            if not name.startswith(".")
            and not (directory_path / name).is_symlink()
        )
        for name in filenames:
            candidate = directory_path / name
            if (
                name.startswith(".")
                or candidate.suffix != ".csv"
                or candidate.is_symlink()
                or not candidate.is_file()
            ):
                continue
            selected.append((candidate, candidate.relative_to(path)))
    selected.sort(key=lambda item: item[1].as_posix())
    if not selected:
        raise PredictionInputContractError(
            "Prediction input directory contains no selected lowercase CSV files.",
            path=path,
        )
    return tuple(selected)


def validate_rfc4180_file(path: Path) -> None:
    """Reject quote/record structures that ``csv.reader(strict=True)`` accepts."""

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            chunks = iter(lambda: handle.read(64 * 1024), "")
            _validate_rfc4180_chunks(path, chunks)
    except (OSError, UnicodeError) as error:
        raise PredictionInputContractError(
            "Unable to read prediction input as UTF-8 RFC 4180 CSV.",
            path=path,
        ) from error


def _validate_rfc4180_chunks(path: Path, chunks: Iterable[str]) -> None:
    """Validate CSV syntax without retaining the complete input file."""

    field_start = "field_start"
    unquoted = "unquoted"
    quoted = "quoted"
    after_quote = "after_quote"
    state = field_start
    source_line = 1
    pending_carriage_return = False
    for chunk in chunks:
        for character in chunk:
            if pending_carriage_return:
                if character != "\n":
                    raise PredictionInputContractError(
                        "Prediction input CSV contains a bare carriage return.",
                        path=path,
                        source_line=source_line,
                    )
                pending_carriage_return = False
                state = field_start
                source_line += 1
                continue

            if state == quoted:
                if character == '"':
                    state = after_quote
                elif character == "\n":
                    source_line += 1
                continue

            if character == "\r":
                pending_carriage_return = True
                continue
            if character == "\n":
                state = field_start
                source_line += 1
                continue

            if state == field_start:
                if character == '"':
                    state = quoted
                elif character != ",":
                    state = unquoted
            elif state == unquoted:
                if character == '"':
                    raise PredictionInputContractError(
                        "Prediction input CSV contains an unescaped quote.",
                        path=path,
                        source_line=source_line,
                    )
                if character == ",":
                    state = field_start
            else:
                if character == '"':
                    state = quoted
                elif character == ",":
                    state = field_start
                else:
                    raise PredictionInputContractError(
                        "Prediction input CSV contains text after a closing quote.",
                        path=path,
                        source_line=source_line,
                    )

    if pending_carriage_return:
        raise PredictionInputContractError(
            "Prediction input CSV contains a bare carriage return.",
            path=path,
            source_line=source_line,
        )
    if state == quoted:
        raise PredictionInputContractError(
            "Prediction input CSV contains an unterminated quoted field.",
            path=path,
            source_line=source_line,
        )


PredictionInputFileSink = Callable[[int, Path, Tuple[str, ...]], None]
PredictionInputRecordSink = Callable[[int, int, PredictionRecord], bool]


def stream_prediction_input_set(
    input_path: Path,
    *,
    sequence_column: str,
    min_length: int,
    reject_ambiguous: bool,
    reserved_columns: frozenset,
    store_file: PredictionInputFileSink,
    store_record_and_report_first_seen_sequence: PredictionInputRecordSink,
) -> Dict[str, int]:
    """Visit a Prediction Input Set without retaining its rows in memory.

    ``store_record_and_report_first_seen_sequence`` persists one row and
    returns true only when that valid row introduced a normalized sequence
    not previously seen in this input set.
    """

    sources = discover_prediction_input_files(input_path)
    input_rows = 0
    scored_rows = 0
    unique_scored_sequences = 0
    for file_id, (source_path, relative_path) in enumerate(sources):
        validate_rfc4180_file(source_path)
        try:
            handle = source_path.open("r", encoding="utf-8-sig", newline="")
        except (OSError, UnicodeError) as error:
            raise PredictionInputContractError(
                "Unable to read prediction input as UTF-8 RFC 4180 CSV.",
                path=source_path,
            ) from error
        with handle:
            reader = csv.reader(handle, strict=True)
            try:
                header = next(reader)
            except StopIteration as error:
                raise PredictionInputContractError(
                    "Prediction input CSV is empty.", path=source_path
                ) from error
            except (OSError, csv.Error, UnicodeError) as error:
                raise PredictionInputContractError(
                    "Unable to read prediction input as UTF-8 RFC 4180 CSV.",
                    path=source_path,
                    source_line=1,
                ) from error
            duplicate_headers = sorted(
                {name for name in header if header.count(name) > 1}
            )
            if duplicate_headers:
                raise PredictionInputContractError(
                    "Prediction input CSV contains duplicate headers.",
                    path=source_path,
                    context={"duplicate_headers": duplicate_headers},
                )
            if sequence_column not in header:
                raise PredictionInputContractError(
                    "Prediction input CSV is missing the sequence column.",
                    path=source_path,
                    context={"missing": [sequence_column]},
                )
            collisions = sorted(set(header) & reserved_columns)
            if collisions:
                raise PredictionInputContractError(
                    "Prediction input CSV collides with output columns.",
                    path=source_path,
                    context={"collisions": collisions},
                )
            sequence_index = header.index(sequence_column)
            fieldnames = tuple(header)
            store_file(file_id, relative_path, fieldnames)
            previous_line = reader.line_num
            row_ordinal = 0
            try:
                for values in reader:
                    source_line = previous_line + 1
                    previous_line = reader.line_num
                    if len(values) != len(header):
                        raise PredictionInputContractError(
                            "Prediction input CSV row has the wrong field count.",
                            path=source_path,
                            source_line=source_line,
                            context={
                                "expected_fields": len(header),
                                "observed_fields": len(values),
                            },
                        )
                    normalized, error_code, error_detail = (
                        normalize_prediction_sequence(
                            values[sequence_index],
                            min_length=min_length,
                            reject_ambiguous=reject_ambiguous,
                        )
                    )
                    record = PredictionRecord(
                        original=dict(zip(header, values)),
                        normalized_sequence=normalized,
                        error_code=error_code,
                        error_detail=error_detail,
                    )
                    is_new = store_record_and_report_first_seen_sequence(
                        file_id, row_ordinal, record
                    )
                    input_rows += 1
                    if normalized is not None:
                        scored_rows += 1
                        unique_scored_sequences += int(is_new)
                    row_ordinal += 1
            except (OSError, csv.Error, UnicodeError) as error:
                raise PredictionInputContractError(
                    "Unable to read prediction input as UTF-8 RFC 4180 CSV.",
                    path=source_path,
                ) from error
    return {
        "input_files": len(sources),
        "input_rows": input_rows,
        "scored_rows": scored_rows,
        "invalid_rows": input_rows - scored_rows,
        "unique_scored_sequences": unique_scored_sequences,
        "reused_duplicate_rows": scored_rows - unique_scored_sequences,
    }


def read_prediction_input_set(
    input_path: Path,
    *,
    sequence_column: str,
    min_length: int,
    reject_ambiguous: bool,
    reserved_columns: frozenset,
) -> Tuple[
    Tuple[PredictionInputFile, ...],
    Tuple[str, ...],
    Dict[str, int],
]:
    """Read one Prediction Input Set through the shared CSV base contract."""

    unique_sequences: Dict[str, None] = {}
    builders: List[Tuple[Path, Tuple[str, ...], List[PredictionRecord]]] = []

    def collect_file(
        file_id: int,
        relative_path: Path,
        fieldnames: Tuple[str, ...],
    ) -> None:
        if file_id != len(builders):
            raise RuntimeError("Prediction input file order changed while reading.")
        builders.append((relative_path, fieldnames, []))

    def collect_record(
        file_id: int, row_ordinal: int, record: PredictionRecord
    ) -> bool:
        del row_ordinal
        builders[file_id][2].append(record)
        sequence = record.normalized_sequence
        if sequence is None or sequence in unique_sequences:
            return False
        unique_sequences[sequence] = None
        return True

    metrics = stream_prediction_input_set(
        input_path,
        sequence_column=sequence_column,
        min_length=min_length,
        reject_ambiguous=reject_ambiguous,
        reserved_columns=reserved_columns,
        store_file=collect_file,
        store_record_and_report_first_seen_sequence=collect_record,
    )
    input_files = tuple(
        PredictionInputFile(
            relative_path=relative_path,
            fieldnames=fieldnames,
            records=tuple(records),
        )
        for relative_path, fieldnames, records in builders
    )
    unique = tuple(unique_sequences)
    return input_files, unique, metrics
