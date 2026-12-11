"""Domain, workspace, and model runtime for hierarchy prediction."""

import csv
import json
import sqlite3
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from ._hierarchy_contract import (
    DOWNSTREAM_RANKS,
    HIERARCHY_OUTPUT_COLUMNS,
    NAMED_BACTERIAL_PHYLA,
    ROUTABLE_LABELS,
    ROUTING_LABELS,
    TAXONOMY_RANKS,
)
from ._prediction import (
    PredictionInputContractError,
    PredictionPathIsolationError,
    PredictionRecord as _PredictionRecord,
    stream_prediction_input_set,
    validate_prediction_path_isolation,
    validate_rfc4180_file,
)
from ._publication import (
    create_private_sibling_staging,
    discard_private_staging,
    publish_operation_output,
    require_unowned_output_root,
)
from .classifier import (
    _predict_classifier_sequences,
    _select_prediction_device,
    _tokenize_classifier_sequence,
)
from .config import PredictHierarchyConfiguration
from .contracts import (
    PREDICT_HIERARCHY_OPERATION,
    OperationError,
    operation_error,
    operation_result,
)
from .model_checkpoint import (
    LoadedModelCheckpoint,
    ModelCheckpointError,
    ValidatedThinModelCheckpoint,
    hierarchy_classifier_sequence_length,
    load_thin_model_checkpoint,
    validate_hierarchy_classifier_checkpoint_compatibility,
)
from .offline import enforce_offline_environment


_WORKSPACE_CHUNK_SIZE = 256


@dataclass(frozen=True)
class HierarchyCheckpoint:
    branch: str
    rank: str
    path: Path
    validated: ValidatedThinModelCheckpoint


@dataclass(frozen=True)
class _HierarchySelection:
    label: str
    confidence: float
    unconstrained_label: str
    unconstrained_confidence: float
    tree_override: bool


@dataclass(frozen=True)
class _WorkspaceInputFile:
    file_id: int
    relative_path: Path
    fieldnames: Tuple[str, ...]


class _PredictionWorkspace:
    """Run-owned disk spool for bounded hierarchy prediction state."""

    def __init__(self, root: Path, *, chunk_size: int) -> None:
        self.chunk_size = chunk_size
        database_path = root / "prediction-workspace.sqlite3"
        self._connection = sqlite3.connect(str(database_path))
        self._connection.executescript(
            """
            CREATE TABLE sequences (
                sequence_id INTEGER PRIMARY KEY,
                normalized_sequence TEXT NOT NULL UNIQUE
            );
            CREATE TABLE input_rows (
                file_id INTEGER NOT NULL,
                row_ordinal INTEGER NOT NULL,
                original_json TEXT NOT NULL,
                sequence_id INTEGER,
                error_code TEXT NOT NULL,
                error_detail TEXT NOT NULL,
                PRIMARY KEY (file_id, row_ordinal)
            );
            CREATE TABLE tokens (
                sequence_id INTEGER PRIMARY KEY,
                token_ids_json TEXT NOT NULL
            );
            CREATE TABLE routes (
                sequence_id INTEGER PRIMARY KEY,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                unconstrained_label TEXT NOT NULL,
                unconstrained_confidence REAL NOT NULL,
                tree_override INTEGER NOT NULL
            );
            CREATE TABLE rank_predictions (
                sequence_id INTEGER NOT NULL,
                rank TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                unconstrained_label TEXT NOT NULL,
                unconstrained_confidence REAL NOT NULL,
                tree_override INTEGER NOT NULL,
                PRIMARY KEY (sequence_id, rank)
            );
            CREATE TABLE standard_anchors (
                sequence_id INTEGER PRIMARY KEY,
                rank TEXT NOT NULL
            );
            CREATE TABLE final_fields (
                sequence_id INTEGER PRIMARY KEY,
                payload TEXT NOT NULL
            );
            CREATE INDEX routes_label ON routes(label);
            CREATE INDEX rank_predictions_rank
                ON rank_predictions(rank);
            """
        )
        self._connection.commit()
        self.files: List[_WorkspaceInputFile] = []
        self.metrics: Dict[str, int] = {}
        self.token_chunk_count = 0
        self.prediction_chunk_count = 0
        self.max_rows_buffered = 0
        self.max_tokens_buffered = 0
        self.max_predictions_buffered = 0

    def ingest(
        self, config: PredictHierarchyConfiguration
    ) -> Tuple[_WorkspaceInputFile, ...]:
        rows_since_commit = 0

        def record_file(
            file_id: int,
            relative_path: Path,
            fieldnames: Tuple[str, ...],
        ) -> None:
            self.files.append(
                _WorkspaceInputFile(file_id, relative_path, fieldnames)
            )

        def record_row(
            file_id: int, row_ordinal: int, record: _PredictionRecord
        ) -> bool:
            nonlocal rows_since_commit
            sequence_id = None
            is_new = False
            if record.normalized_sequence is not None:
                inserted = self._connection.execute(
                    "INSERT OR IGNORE INTO sequences(normalized_sequence) "
                    "VALUES (?)",
                    (record.normalized_sequence,),
                )
                is_new = inserted.rowcount == 1
                sequence_row = self._connection.execute(
                    "SELECT sequence_id FROM sequences "
                    "WHERE normalized_sequence = ?",
                    (record.normalized_sequence,),
                ).fetchone()
                if sequence_row is None:
                    raise sqlite3.IntegrityError(
                        "Normalized sequence was not persisted."
                    )
                sequence_id = int(sequence_row[0])
            self._connection.execute(
                "INSERT INTO input_rows("
                "file_id, row_ordinal, original_json, sequence_id, "
                "error_code, error_detail) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    file_id,
                    row_ordinal,
                    json.dumps(
                        record.original,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    sequence_id,
                    record.error_code,
                    record.error_detail,
                ),
            )
            rows_since_commit += 1
            self.max_rows_buffered = max(self.max_rows_buffered, 1)
            if rows_since_commit >= self.chunk_size:
                self._connection.commit()
                rows_since_commit = 0
            return is_new

        self.metrics = stream_prediction_input_set(
            config.input_path,
            sequence_column=config.sequence_column,
            min_length=config.min_length,
            reject_ambiguous=config.reject_ambiguous,
            reserved_columns=frozenset(HIERARCHY_OUTPUT_COLUMNS),
            store_file=record_file,
            store_record_and_report_first_seen_sequence=record_row,
        )
        self._connection.commit()
        return tuple(self.files)

    def iter_sequence_chunks(
        self,
    ) -> Iterator[Tuple[Tuple[int, ...], Tuple[str, ...]]]:
        last_sequence_id = 0
        while True:
            rows = self._connection.execute(
                "SELECT sequence_id, normalized_sequence FROM sequences "
                "WHERE sequence_id > ? ORDER BY sequence_id LIMIT ?",
                (last_sequence_id, self.chunk_size),
            ).fetchall()
            if not rows:
                return
            sequence_ids = tuple(int(row[0]) for row in rows)
            sequences = tuple(str(row[1]) for row in rows)
            last_sequence_id = sequence_ids[-1]
            yield sequence_ids, sequences

    def tokenize_once(self, tokenizer: Any, max_length: int) -> None:
        for sequence_ids, sequences in self.iter_sequence_chunks():
            token_rows = []
            for sequence_id, sequence in zip(sequence_ids, sequences):
                token_ids = _tokenize_classifier_sequence(
                    tokenizer,
                    sequence,
                    max_length,
                    random_crop=False,
                    seed=0,
                    source_row=sequence_id - 1,
                )
                token_rows.append(
                    (
                        sequence_id,
                        json.dumps(token_ids, separators=(",", ":")),
                    )
                )
            self._connection.executemany(
                "INSERT INTO tokens(sequence_id, token_ids_json) VALUES (?, ?)",
                token_rows,
            )
            self._connection.commit()
            self.token_chunk_count += 1
            self.max_tokens_buffered = max(
                self.max_tokens_buffered, len(token_rows)
            )

    def token_ids_by_sequence(
        self,
        sequence_ids: Sequence[int],
        sequences: Sequence[str],
    ) -> Dict[str, Tuple[int, ...]]:
        if len(sequence_ids) != len(sequences):
            raise sqlite3.IntegrityError(
                "Token lookup received mismatched sequence identities."
            )
        tokenized: Dict[str, Tuple[int, ...]] = {}
        for sequence_id, sequence in zip(sequence_ids, sequences):
            row = self._connection.execute(
                "SELECT token_ids_json FROM tokens WHERE sequence_id = ?",
                (sequence_id,),
            ).fetchone()
            if row is None:
                raise sqlite3.IntegrityError(
                    "A scored sequence is missing its token record."
                )
            tokenized[sequence] = tuple(
                int(token_id) for token_id in json.loads(str(row[0]))
            )
        return tokenized

    def observe_prediction_chunk(self, size: int) -> None:
        self.prediction_chunk_count += 1
        self.max_predictions_buffered = max(
            self.max_predictions_buffered, size
        )

    @staticmethod
    def _selection_values(
        selection: _HierarchySelection,
    ) -> Tuple[Any, ...]:
        return (
            selection.label,
            selection.confidence,
            selection.unconstrained_label,
            selection.unconstrained_confidence,
            int(selection.tree_override),
        )

    @staticmethod
    def _selection_from_row(row: Sequence[Any]) -> _HierarchySelection:
        return _HierarchySelection(
            label=str(row[0]),
            confidence=float(row[1]),
            unconstrained_label=str(row[2]),
            unconstrained_confidence=float(row[3]),
            tree_override=bool(row[4]),
        )

    def record_routes(
        self,
        sequence_ids: Sequence[int],
        predictions: Sequence[_HierarchySelection],
    ) -> None:
        if len(sequence_ids) != len(predictions):
            raise sqlite3.IntegrityError(
                "Routing prediction count does not match its sequence chunk."
            )
        self._connection.executemany(
            "INSERT INTO routes("
            "sequence_id, label, confidence, unconstrained_label, "
            "unconstrained_confidence, tree_override) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (sequence_id, *self._selection_values(prediction))
                for sequence_id, prediction in zip(
                    sequence_ids, predictions
                )
            ],
        )
        self._connection.commit()

    def iter_branch_chunks(
        self,
        branch: str,
        *,
        active_standard: bool = False,
        parent_rank: Optional[str] = None,
    ) -> Iterator[
        Tuple[
            Tuple[int, ...],
            Tuple[str, ...],
            Tuple[_HierarchySelection, ...],
            Tuple[Optional[str], ...],
        ]
    ]:
        last_sequence_id = 0
        while True:
            parameters: List[Any] = []
            parent_select = "NULL"
            parent_join = ""
            if parent_rank is not None:
                parent_select = "parent.label"
                parent_join = (
                    " JOIN rank_predictions parent"
                    " ON parent.sequence_id = sequences.sequence_id"
                    " AND parent.rank = ?"
                )
                parameters.append(parent_rank)
            query = (
                "SELECT sequences.sequence_id, "
                "sequences.normalized_sequence, routes.label, "
                "routes.confidence, routes.unconstrained_label, "
                "routes.unconstrained_confidence, routes.tree_override, "
                + parent_select
                + " FROM sequences JOIN routes"
                " ON routes.sequence_id = sequences.sequence_id"
                + parent_join
                + " WHERE sequences.sequence_id > ? AND routes.label = ?"
            )
            parameters.extend((last_sequence_id, branch))
            if active_standard:
                query += (
                    " AND NOT EXISTS (SELECT 1 FROM standard_anchors"
                    " WHERE standard_anchors.sequence_id = "
                    "sequences.sequence_id)"
                )
            query += " ORDER BY sequences.sequence_id LIMIT ?"
            parameters.append(self.chunk_size)
            rows = self._connection.execute(query, parameters).fetchall()
            if not rows:
                return
            sequence_ids = tuple(int(row[0]) for row in rows)
            last_sequence_id = sequence_ids[-1]
            yield (
                sequence_ids,
                tuple(str(row[1]) for row in rows),
                tuple(self._selection_from_row(row[2:7]) for row in rows),
                tuple(
                    None if row[7] is None else str(row[7])
                    for row in rows
                ),
            )

    def has_branch_work(
        self, branch: str, *, active_standard: bool = False
    ) -> bool:
        query = "SELECT 1 FROM routes WHERE label = ?"
        if active_standard:
            query += (
                " AND NOT EXISTS (SELECT 1 FROM standard_anchors"
                " WHERE standard_anchors.sequence_id = routes.sequence_id)"
            )
        query += " LIMIT 1"
        return self._connection.execute(query, (branch,)).fetchone() is not None

    def record_rank_predictions(
        self,
        sequence_ids: Sequence[int],
        rank: str,
        predictions: Sequence[_HierarchySelection],
        *,
        threshold: Optional[float] = None,
    ) -> None:
        if len(sequence_ids) != len(predictions):
            raise sqlite3.IntegrityError(
                "Rank prediction count does not match its sequence chunk."
            )
        self._connection.executemany(
            "INSERT INTO rank_predictions("
            "sequence_id, rank, label, confidence, unconstrained_label, "
            "unconstrained_confidence, tree_override) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (sequence_id, rank, *self._selection_values(prediction))
                for sequence_id, prediction in zip(
                    sequence_ids, predictions
                )
            ],
        )
        anchors = [
            (sequence_id, rank)
            for sequence_id, prediction in zip(sequence_ids, predictions)
            if threshold is not None
            and prediction.confidence >= threshold
        ]
        if anchors:
            self._connection.executemany(
                "INSERT OR IGNORE INTO standard_anchors(sequence_id, rank) "
                "VALUES (?, ?)",
                anchors,
            )
        self._connection.commit()

    def finish_standard_anchors(self) -> None:
        self._connection.execute(
            "INSERT INTO standard_anchors(sequence_id, rank) "
            "SELECT routes.sequence_id, 'class' FROM routes "
            "WHERE routes.label != 'Other' AND NOT EXISTS ("
            "SELECT 1 FROM standard_anchors WHERE "
            "standard_anchors.sequence_id = routes.sequence_id)"
        )
        self._connection.commit()

    def standard_anchor(self, sequence_id: int) -> str:
        row = self._connection.execute(
            "SELECT rank FROM standard_anchors WHERE sequence_id = ?",
            (sequence_id,),
        ).fetchone()
        if row is None:
            raise sqlite3.IntegrityError("Standard Fill Anchor is missing.")
        return str(row[0])

    def rank_selections(
        self, sequence_id: int
    ) -> Dict[str, _HierarchySelection]:
        rows = self._connection.execute(
            "SELECT rank, label, confidence, unconstrained_label, "
            "unconstrained_confidence, tree_override "
            "FROM rank_predictions WHERE sequence_id = ?",
            (sequence_id,),
        ).fetchall()
        return {
            str(row[0]): self._selection_from_row(row[1:])
            for row in rows
        }

    def record_final_fields(
        self, rows: Sequence[Tuple[int, Mapping[str, Any]]]
    ) -> None:
        self._connection.executemany(
            "INSERT INTO final_fields(sequence_id, payload) VALUES (?, ?)",
            [
                (
                    sequence_id,
                    json.dumps(
                        fields,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                )
                for sequence_id, fields in rows
            ],
        )
        self._connection.commit()
        self.max_predictions_buffered = max(
            self.max_predictions_buffered, len(rows)
        )

    def iter_input_records(
        self, input_file: _WorkspaceInputFile
    ) -> Iterator[Tuple[_PredictionRecord, Optional[Mapping[str, Any]]]]:
        cursor = self._connection.execute(
            "SELECT input_rows.original_json, input_rows.sequence_id, "
            "input_rows.error_code, input_rows.error_detail, "
            "final_fields.payload FROM input_rows LEFT JOIN final_fields "
            "ON final_fields.sequence_id = input_rows.sequence_id "
            "WHERE input_rows.file_id = ? ORDER BY input_rows.row_ordinal",
            (input_file.file_id,),
        )
        for original_json, sequence_id, error_code, error_detail, payload in cursor:
            original = json.loads(str(original_json))
            record = _PredictionRecord(
                original={
                    str(name): str(value)
                    for name, value in original.items()
                },
                normalized_sequence=(
                    None if sequence_id is None else "spooled"
                ),
                error_code=str(error_code),
                error_detail=str(error_detail),
            )
            generated = None if payload is None else json.loads(str(payload))
            if sequence_id is not None and not isinstance(generated, dict):
                raise sqlite3.IntegrityError(
                    "A scored sequence is missing final prediction fields."
                )
            yield record, generated

    def terminal_other_rows(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM input_rows JOIN routes "
            "ON routes.sequence_id = input_rows.sequence_id "
            "WHERE routes.label = 'Other'"
        ).fetchone()
        return 0 if row is None else int(row[0])

    def runtime_observations(self) -> Dict[str, Any]:
        input_rows = self.metrics["input_rows"]
        return {
            "chunk_size": self.chunk_size,
            "row_chunk_count": (
                (input_rows + self.chunk_size - 1) // self.chunk_size
                if input_rows
                else 0
            ),
            "token_chunk_count": self.token_chunk_count,
            "prediction_chunk_count": self.prediction_chunk_count,
            "max_rows_buffered": self.max_rows_buffered,
            "max_tokens_buffered": self.max_tokens_buffered,
            "max_predictions_buffered": self.max_predictions_buffered,
            "disk_backed": {
                "row_spool": True,
                "token_store": True,
                "prediction_store": True,
            },
        }

    def close(self) -> None:
        connection = getattr(self, "_connection", None)
        if connection is not None:
            connection.close()
            self._connection = None


class _TaxonomyTree:
    def __init__(
        self,
        paths: Tuple[Tuple[str, ...], ...],
        source_lines: Mapping[Tuple[str, ...], Tuple[int, ...]],
    ) -> None:
        self.paths = paths
        self.source_lines = source_lines
        self._legal_child_ids: Dict[
            Tuple[str, str, str, str], Tuple[int, ...]
        ] = {}

    def branch_paths(self, branch: str) -> Tuple[Tuple[str, ...], ...]:
        if branch in NAMED_BACTERIAL_PHYLA:
            selected = [
                path
                for path in self.paths
                if len(path) > 1
                and path[0] == "Bacteria"
                and path[1] == branch
            ]
        elif branch == "Other Bacteria":
            selected = [
                path
                for path in self.paths
                if len(path) > 1
                and path[0] == "Bacteria"
                and path[1] not in NAMED_BACTERIAL_PHYLA
            ]
        elif branch == "Archaea":
            selected = [
                path for path in self.paths if path and path[0] == "Archaea"
            ]
        else:
            selected = []
        return tuple(selected)

    def lineage_for_label(
        self, branch: str, rank: str, label: str
    ) -> Tuple[str, ...]:
        rank_index = TAXONOMY_RANKS.index(rank)
        matching_paths = tuple(
            path
            for path in self.branch_paths(branch)
            if len(path) > rank_index and path[rank_index] == label
        )
        prefixes = {
            path[: rank_index + 1]
            for path in matching_paths
        }
        if len(prefixes) != 1:
            source_lines = sorted(
                {
                    source_line
                    for path in matching_paths
                    for source_line in self.source_lines[path]
                }
            )
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "incompatible_model",
                "A downstream checkpoint label must identify one Taxonomy Tree path.",
                context={
                    "branch": branch,
                    "rank": rank,
                    "label": label,
                    "matching_paths": len(prefixes),
                    "source_lines": source_lines,
                },
            )
        prefix = next(iter(prefixes))
        return prefix

    def validate_model_topology(
        self,
        labels_by_checkpoint: Mapping[
            Tuple[str, str], Tuple[str, ...]
        ],
    ) -> None:
        label_paths = {
            (branch, rank, label): self.lineage_for_label(
                branch, rank, label
            )
            for (branch, rank), labels in labels_by_checkpoint.items()
            for label in labels
        }
        legal_child_ids: Dict[
            Tuple[str, str, str, str], Tuple[int, ...]
        ] = {}
        for branch in ROUTABLE_LABELS:
            reachable_parent_labels = set(
                labels_by_checkpoint[(branch, DOWNSTREAM_RANKS[0])]
            )
            for parent_rank, child_rank in zip(
                DOWNSTREAM_RANKS, DOWNSTREAM_RANKS[1:]
            ):
                parent_index = TAXONOMY_RANKS.index(parent_rank)
                reachable_parent_paths = {
                    label: label_paths[(branch, parent_rank, label)]
                    for label in reachable_parent_labels
                }
                child_labels = labels_by_checkpoint[(branch, child_rank)]
                child_paths = {
                    label: label_paths[(branch, child_rank, label)]
                    for label in child_labels
                }
                reachable_children: Set[str] = set()
                for parent_label, parent_path in sorted(
                    reachable_parent_paths.items()
                ):
                    compatible_ids = tuple(
                        child_id
                        for child_id, child_label in enumerate(child_labels)
                        if child_paths[child_label][: parent_index + 1]
                        == parent_path[: parent_index + 1]
                    )
                    compatible_children = {
                        child_labels[child_id]
                        for child_id in compatible_ids
                    }
                    if not compatible_children:
                        raise operation_error(
                            PREDICT_HIERARCHY_OPERATION,
                            "incompatible_model",
                            "A Full-reachable parent must have a compatible "
                            "next-rank model child.",
                            context={
                                "branch": branch,
                                "parent_rank": parent_rank,
                                "parent_label": parent_label,
                                "child_rank": child_rank,
                            },
                        )
                    legal_child_ids[
                        (branch, parent_rank, parent_label, child_rank)
                    ] = compatible_ids
                    reachable_children.update(compatible_children)
                reachable_parent_labels = reachable_children
        self._legal_child_ids = legal_child_ids

    def legal_child_label_ids(
        self,
        branch: str,
        parent_rank: str,
        parent_label: str,
        child_rank: str,
    ) -> Tuple[int, ...]:
        try:
            return self._legal_child_ids[
                (branch, parent_rank, parent_label, child_rank)
            ]
        except KeyError as error:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "Full traversal found no legal next-rank model label.",
                context={
                    "branch": branch,
                    "parent_rank": parent_rank,
                    "parent_label": parent_label,
                    "child_rank": child_rank,
                },
            ) from error

    def is_consistent(
        self, branch: str, final_values: Mapping[str, str]
    ) -> bool:
        return any(
            all(
                not final_values.get(rank)
                or (len(path) > index and path[index] == final_values[rank])
                for index, rank in enumerate(TAXONOMY_RANKS)
            )
            for path in self.branch_paths(branch)
        )

    def conflict_ranks(
        self,
        branch: str,
        selections: Mapping[str, _HierarchySelection],
        final_values: Mapping[str, str],
    ) -> Tuple[str, ...]:
        conflicts = []
        for rank in DOWNSTREAM_RANKS:
            selection = selections.get(rank)
            if selection is None:
                continue
            selected_path = self.lineage_for_label(
                branch, rank, selection.label
            )
            rank_index = TAXONOMY_RANKS.index(rank)
            if any(
                final_values.get(ancestor_rank)
                and selected_path[ancestor_index]
                != final_values[ancestor_rank]
                for ancestor_index, ancestor_rank in enumerate(
                    TAXONOMY_RANKS[:rank_index]
                )
            ):
                conflicts.append(rank)
        return tuple(conflicts)


def _require_regular_directory(
    path: Path, *, field: str, description: str
) -> None:
    if not path.is_dir():
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "invalid_resource",
            f"{description} must be an existing directory.",
            context={"field": field, "path": str(path)},
        )


def _preflight_topology(config: PredictHierarchyConfiguration) -> None:
    _require_regular_directory(
        config.router_checkpoint,
        field="resources.router_checkpoint",
        description="Routing Classifier",
    )
    _require_regular_directory(
        config.model_root,
        field="resources.model_root",
        description="Routing Branch model root",
    )
    if not config.taxonomy_tree.is_file():
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "invalid_resource",
            "Validated Taxonomy Tree Asset must be an existing CSV file.",
            context={
                "field": "resources.taxonomy_tree",
                "path": str(config.taxonomy_tree),
            },
        )
    _require_regular_directory(
        config.tokenizer_bundle,
        field="resources.tokenizer_bundle",
        description="Tokenizer Bundle",
    )
    _require_regular_directory(
        config.model_runtime,
        field="resources.model_runtime",
        description="Vendored Model Runtime",
    )

    observed_branches = {child.name for child in config.model_root.iterdir()}
    expected_branches = set(ROUTABLE_LABELS)
    if observed_branches != expected_branches:
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "incompatible_model",
            "Routing Branch topology must contain exactly twelve branches.",
            context={
                "missing_branches": sorted(
                    expected_branches - observed_branches
                ),
                "extra_branches": sorted(
                    observed_branches - expected_branches
                ),
            },
        )
    expected_ranks = set(DOWNSTREAM_RANKS)
    for branch in ROUTABLE_LABELS:
        branch_path = config.model_root / branch
        observed_ranks = (
            {child.name for child in branch_path.iterdir()}
            if branch_path.is_dir()
            else set()
        )
        if observed_ranks != expected_ranks:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "incompatible_model",
                "Each Routing Branch must contain exactly four checkpoints.",
                context={
                    "branch": branch,
                    "missing_ranks": sorted(expected_ranks - observed_ranks),
                    "extra_ranks": sorted(observed_ranks - expected_ranks),
                },
            )


def _validate_path_isolation(config: PredictHierarchyConfiguration) -> None:
    try:
        validate_prediction_path_isolation(
            (
                ("input.path", config.input_path),
                ("output.root", config.output_root),
                ("resources.router_checkpoint", config.router_checkpoint),
                ("resources.model_root", config.model_root),
                ("resources.taxonomy_tree", config.taxonomy_tree),
                ("resources.tokenizer_bundle", config.tokenizer_bundle),
                ("resources.model_runtime", config.model_runtime),
            )
        )
    except PredictionPathIsolationError as error:
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "invalid_configuration",
            "Hierarchy prediction paths must be mutually isolated.",
            context={
                "fields": list(error.fields),
                "paths": [str(path) for path in error.paths],
            },
        ) from error


def _read_taxonomy_tree(path: Path) -> _TaxonomyTree:
    source_line = 1
    try:
        validate_rfc4180_file(path)
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            try:
                header = next(reader)
            except StopIteration:
                raise operation_error(
                    PREDICT_HIERARCHY_OPERATION,
                    "incompatible_model",
                    "Validated Taxonomy Tree Asset is empty.",
                    context={"path": str(path), "source_line": 1},
                )
            duplicate_headers = sorted(
                {name for name in header if header.count(name) > 1}
            )
            missing = sorted(set(TAXONOMY_RANKS) - set(header))
            if duplicate_headers or missing:
                raise operation_error(
                    PREDICT_HIERARCHY_OPERATION,
                    "incompatible_model",
                    "Validated Taxonomy Tree Asset has invalid rank columns.",
                    context={
                        "path": str(path),
                        "source_line": 1,
                        "duplicate_headers": duplicate_headers,
                        "missing_ranks": missing,
                    },
                )
            indexes = tuple(header.index(rank) for rank in TAXONOMY_RANKS)
            paths: List[Tuple[str, ...]] = []
            source_lines: Dict[Tuple[str, ...], List[int]] = {}
            while True:
                source_line = reader.line_num + 1
                try:
                    values = next(reader)
                except StopIteration:
                    break
                if len(values) != len(header):
                    raise operation_error(
                        PREDICT_HIERARCHY_OPERATION,
                        "incompatible_model",
                        "Validated Taxonomy Tree Asset row has the wrong field count.",
                        context={
                            "path": str(path),
                            "source_line": source_line,
                            "expected_fields": len(header),
                            "observed_fields": len(values),
                        },
                    )
                lineage = tuple(values[index].strip() for index in indexes)
                first_empty = next(
                    (
                        index
                        for index, value in enumerate(lineage)
                        if not value
                    ),
                    len(lineage),
                )
                if first_empty < len(lineage) and any(
                    lineage[index]
                    for index in range(first_empty + 1, len(lineage))
                ):
                    raise operation_error(
                        PREDICT_HIERARCHY_OPERATION,
                        "incompatible_model",
                        "Validated Taxonomy Tree Asset contains a "
                        "discontinuous lineage.",
                        context={
                            "path": str(path),
                            "source_line": source_line,
                        },
                    )
                path_prefix = lineage[:first_empty]
                if not path_prefix:
                    raise operation_error(
                        PREDICT_HIERARCHY_OPERATION,
                        "incompatible_model",
                        "Validated Taxonomy Tree Asset contains an empty lineage.",
                        context={
                            "path": str(path),
                            "source_line": source_line,
                        },
                    )
                if path_prefix not in source_lines:
                    paths.append(path_prefix)
                    source_lines[path_prefix] = []
                source_lines[path_prefix].append(source_line)
    except OperationError:
        raise
    except PredictionInputContractError as error:
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "incompatible_model",
            "Validated Taxonomy Tree Asset is not strict UTF-8 RFC 4180 CSV.",
            context={
                "path": str(error.path or path),
                "source_line": error.source_line,
                "reason": str(error),
            },
        ) from error
    except csv.Error as error:
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "incompatible_model",
            "Unable to parse the Validated Taxonomy Tree Asset.",
            context={
                "path": str(path),
                "source_line": source_line,
                "reason": str(error),
            },
        ) from error
    except (OSError, UnicodeError) as error:
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "incompatible_model",
            "Unable to read the Validated Taxonomy Tree Asset.",
            context={"path": str(path), "reason": str(error)},
        ) from error
    return _TaxonomyTree(
        tuple(paths),
        {
            tree_path: tuple(lines)
            for tree_path, lines in source_lines.items()
        },
    )


def _ordered_labels(metadata: Mapping[str, Any]) -> Tuple[str, ...]:
    return tuple(
        label
        for label, _ in sorted(
            metadata["label2id"].items(),
            key=lambda item: item[1],
        )
    )


def _checkpoint_labels(
    validated: ValidatedThinModelCheckpoint,
) -> Tuple[str, ...]:
    return _ordered_labels(validated.metadata)


def _preflight_checkpoints(
    config: PredictHierarchyConfiguration,
    tree: _TaxonomyTree,
) -> Tuple[LoadedModelCheckpoint, Tuple[HierarchyCheckpoint, ...]]:
    try:
        router = load_thin_model_checkpoint(
            config.router_checkpoint,
            config.tokenizer_bundle,
            config.model_runtime,
        )
        if router.metadata["checkpoint_type"] != "sequence_classifier":
            raise ModelCheckpointError(
                "Routing Classifier must be a sequence classifier."
            )
        router_labels = set(router.metadata["label2id"])
        if router_labels != set(ROUTING_LABELS):
            raise ModelCheckpointError(
                "Routing Classifier labels must be the fixed Routing Vocabulary."
            )
        contracts: List[HierarchyCheckpoint] = []
        labels_by_checkpoint: Dict[
            Tuple[str, str], Tuple[str, ...]
        ] = {}
        for branch in ROUTABLE_LABELS:
            for rank in DOWNSTREAM_RANKS:
                checkpoint = config.model_root / branch / rank
                validated = (
                    validate_hierarchy_classifier_checkpoint_compatibility(
                        checkpoint, router
                    )
                )
                labels_by_checkpoint[(branch, rank)] = _checkpoint_labels(
                    validated
                )
                contracts.append(
                    HierarchyCheckpoint(
                        branch=branch,
                        rank=rank,
                        path=checkpoint,
                        validated=validated,
                    )
                )
        tree.validate_model_topology(labels_by_checkpoint)
    except OperationError:
        raise
    except ModelCheckpointError as error:
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "incompatible_model",
            "The hierarchy model topology is incompatible.",
            context={"reason": str(error)},
        ) from error
    return router, tuple(contracts)


def _ingest_prediction_input(
    workspace: _PredictionWorkspace,
    config: PredictHierarchyConfiguration,
) -> Tuple[_WorkspaceInputFile, ...]:
    try:
        return workspace.ingest(config)
    except PredictionInputContractError as error:
        context = dict(error.context)
        context["path"] = str(error.path or config.input_path)
        if error.source_line is not None:
            context["source_line"] = error.source_line
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "invalid_input",
            str(error),
            context=context,
        ) from error


def _selected_device(config: PredictHierarchyConfiguration) -> str:
    return _select_prediction_device(
        PREDICT_HIERARCHY_OPERATION,
        device=config.device,
        precision=config.precision,
        subject="hierarchy prediction",
    )


def _predict_sequences(
    config: PredictHierarchyConfiguration,
    loaded: LoadedModelCheckpoint,
    sequences: Tuple[str, ...],
    token_ids_by_sequence: Mapping[str, Tuple[int, ...]],
    selected_device: str,
    legal_label_ids_by_sequence: Optional[
        Mapping[str, Tuple[int, ...]]
    ] = None,
) -> Tuple[_HierarchySelection, ...]:
    predictions = _predict_classifier_sequences(
        PREDICT_HIERARCHY_OPERATION,
        loaded,
        sequences,
        selected_device=selected_device,
        precision=config.precision,
        per_device_batch_size=config.per_device_batch_size,
        dataloader_workers=config.dataloader_workers,
        subject="Hierarchy classifier",
        retain_logits=False,
        token_ids_by_sequence=token_ids_by_sequence,
        legal_label_ids_by_sequence=legal_label_ids_by_sequence,
    )
    return tuple(
        _HierarchySelection(
            label=prediction.label,
            confidence=prediction.confidence,
            unconstrained_label=prediction.unconstrained_label,
            unconstrained_confidence=(
                prediction.unconstrained_confidence
            ),
            tree_override=(
                prediction.unconstrained_label_id != prediction.label_id
            ),
        )
        for prediction in predictions
    )


def _load_checkpoint_state(path: Path) -> Dict[str, Any]:
    from safetensors import torch as safetensors_torch

    return dict(safetensors_torch.load_file(str(path), device="cpu"))


class HierarchyRuntime:
    """One complete-state model container with mandatory single-slot prefetch."""

    def __init__(
        self,
        config: PredictHierarchyConfiguration,
        router: LoadedModelCheckpoint,
        workspace: Optional[_PredictionWorkspace],
        selected_device: str,
    ) -> None:
        self.config = config
        self.router = router
        self.workspace = workspace
        self.selected_device = selected_device
        self.model = router.model
        self.tokenizer = router.tokenizer
        self._loaded_paths = {router.checkpoint}
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="hierarchy-prefetch"
        )
        self._prefetch_future: Optional[Future] = None
        self._prefetch_contract: Optional[HierarchyCheckpoint] = None
        self.prefetch_attempts = 0
        self.max_prefetched = 0
        self.used_checkpoints: Set[Tuple[str, str]] = set()
        self.downstream_inferences = 0
        self.schedule: List[Dict[str, Any]] = []
        self._distributed_prefetch: Optional[Dict[str, int]] = None

    def predict_chunk(
        self,
        loaded: LoadedModelCheckpoint,
        sequence_ids: Sequence[int],
        sequences: Tuple[str, ...],
        legal_label_ids_by_sequence: Optional[
            Mapping[str, Tuple[int, ...]]
        ] = None,
        *,
        token_ids_by_sequence: Optional[
            Mapping[str, Tuple[int, ...]]
        ] = None,
        observe: bool = True,
    ) -> Tuple[_HierarchySelection, ...]:
        if token_ids_by_sequence is None:
            if self.workspace is None:
                raise operation_error(
                    PREDICT_HIERARCHY_OPERATION,
                    "execution_failed",
                    "A distributed hierarchy task omitted its token IDs.",
                )
            token_ids_by_sequence = self.workspace.token_ids_by_sequence(
                sequence_ids, sequences
            )
        predictions = _predict_sequences(
            self.config,
            loaded,
            sequences,
            token_ids_by_sequence,
            self.selected_device,
            legal_label_ids_by_sequence,
        )
        if observe:
            if self.workspace is None:
                raise operation_error(
                    PREDICT_HIERARCHY_OPERATION,
                    "execution_failed",
                    "A worker runtime cannot own Prediction Workspace observations.",
                )
            self.workspace.observe_prediction_chunk(len(predictions))
        return predictions

    def record_router(
        self,
        *,
        samples: int,
        chunks: int,
        assignments: Optional[Sequence[Mapping[str, int]]] = None,
    ) -> None:
        if not samples:
            return
        self.used_checkpoints.add(("router", "router"))
        record: Dict[str, Any] = {
            "position": len(self.schedule),
            "branch": "router",
            "rank": "router",
            "samples": samples,
            "chunks": chunks,
            "load_count": 1 if assignments is None else len(assignments),
            "prefetched": False,
        }
        if assignments is not None:
            record["assignments"] = [dict(item) for item in assignments]
        self.schedule.append(record)

    def _start_prefetch(self, contract: HierarchyCheckpoint) -> None:
        if self._prefetch_future is not None:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "The hierarchy runtime attempted more than one checkpoint prefetch.",
                context={"stage": "prefetch"},
            )
        if contract.path in self._loaded_paths:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "The model-major schedule attempted to reload a checkpoint.",
                context={
                    "branch": contract.branch,
                    "rank": contract.rank,
                },
            )
        self._prefetch_contract = contract
        self._prefetch_future = self._executor.submit(
            _load_checkpoint_state, contract.path / "model.safetensors"
        )
        self.prefetch_attempts += 1
        self.max_prefetched = 1

    def _consume_prefetch(
        self, contract: HierarchyCheckpoint
    ) -> Dict[str, Any]:
        if self._prefetch_future is None:
            self._start_prefetch(contract)
        future = self._prefetch_future
        prefetched_contract = self._prefetch_contract
        if future is None or prefetched_contract != contract:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "The prefetched checkpoint diverged from the deterministic schedule.",
                context={"stage": "prefetch"},
            )
        self._prefetch_future = None
        self._prefetch_contract = None
        try:
            return future.result()
        except Exception as error:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "Checkpoint prefetch failed; hierarchy prediction stopped.",
                context={
                    "stage": "prefetch",
                    "branch": contract.branch,
                    "rank": contract.rank,
                    "reason": str(error),
                },
            ) from error

    def _switch_complete_state(
        self,
        contract: HierarchyCheckpoint,
        state: Mapping[str, Any],
    ) -> LoadedModelCheckpoint:
        import torch

        if contract.path in self._loaded_paths:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "The model-major schedule attempted to load a checkpoint twice.",
                context={
                    "branch": contract.branch,
                    "rank": contract.rank,
                },
            )
        target_labels = int(contract.validated.metadata["num_labels"])
        classifier = getattr(self.model, "classifier", None)
        if (
            classifier is None
            or getattr(classifier, "out_features", None) != target_labels
        ):
            self.model.classifier = torch.nn.Linear(
                int(contract.validated.config["hidden_size"]), target_labels
            )
        self.model.num_labels = target_labels
        self.model.config.num_labels = target_labels
        self.model.config.label2id = dict(
            contract.validated.metadata["label2id"]
        )
        self.model.config.id2label = {
            int(identifier): str(label)
            for identifier, label in contract.validated.metadata[
                "id2label"
            ].items()
        }
        try:
            self.model.load_state_dict(dict(state), strict=True)
            self.model.to(self.selected_device)
            self.model.eval()
        except Exception as error:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "Complete checkpoint-state replacement failed; hierarchy "
                "prediction stopped.",
                context={
                    "stage": "checkpoint_switch",
                    "branch": contract.branch,
                    "rank": contract.rank,
                    "reason": str(error),
                },
            ) from error
        self._loaded_paths.add(contract.path)
        return LoadedModelCheckpoint(
            checkpoint=contract.path,
            tokenizer_bundle=self.router.tokenizer_bundle,
            model_runtime=self.router.model_runtime,
            model=self.model,
            tokenizer=self.tokenizer,
            config=dict(contract.validated.config),
            metadata=dict(contract.validated.metadata),
        )

    def prepare_tasks(
        self, tasks: Sequence[HierarchyCheckpoint]
    ) -> None:
        if tasks:
            self._start_prefetch(tasks[0])

    def raise_if_prefetch_failed(self) -> None:
        future = self._prefetch_future
        if future is None or not future.done():
            return
        try:
            failure = future.exception()
        except Exception:
            failure = True
        if failure is None:
            return
        contract = self._prefetch_contract
        if contract is None:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "A failed checkpoint prefetch lost its task identity.",
                context={"stage": "prefetch"},
            )
        self._consume_prefetch(contract)

    def activate_task(
        self,
        contract: HierarchyCheckpoint,
        next_contract: Optional[HierarchyCheckpoint],
    ) -> LoadedModelCheckpoint:
        state = self._consume_prefetch(contract)
        loaded = self._switch_complete_state(contract, state)
        del state
        if next_contract is not None:
            self._start_prefetch(next_contract)
        return loaded

    def finish_task(
        self,
        contract: HierarchyCheckpoint,
        *,
        samples: int,
        chunks: int,
        process_rank: Optional[int] = None,
    ) -> None:
        self.used_checkpoints.add((contract.branch, contract.rank))
        self.downstream_inferences += samples
        record: Dict[str, Any] = {
            "position": len(self.schedule),
            "branch": contract.branch,
            "rank": contract.rank,
            "samples": samples,
            "chunks": chunks,
            "load_count": 1,
            "prefetched": True,
        }
        if process_rank is not None:
            record["process_rank"] = process_rank
        self.schedule.append(record)

    def record_external_task(
        self,
        contract: HierarchyCheckpoint,
        *,
        samples: int,
        chunks: int,
        process_rank: int,
    ) -> None:
        self.finish_task(
            contract,
            samples=samples,
            chunks=chunks,
            process_rank=process_rank,
        )

    def set_distributed_prefetch(
        self, *, attempts: int, max_in_flight: int
    ) -> None:
        self._distributed_prefetch = {
            "attempts": attempts,
            "max_in_flight": max_in_flight,
        }

    def distributed_runtime_metrics(self) -> Dict[str, int]:
        return {
            "prefetch_attempts": self.prefetch_attempts,
            "max_prefetched": self.max_prefetched,
        }

    def run_tasks(
        self,
        tasks: Sequence[HierarchyCheckpoint],
        execute: Callable[
            [HierarchyCheckpoint, LoadedModelCheckpoint], Tuple[int, int]
        ],
    ) -> None:
        if not tasks:
            return
        self.prepare_tasks(tasks)
        for index, contract in enumerate(tasks):
            next_contract = (
                tasks[index + 1] if index + 1 < len(tasks) else None
            )
            loaded = self.activate_task(contract, next_contract)
            samples, chunks = execute(contract, loaded)
            self.finish_task(
                contract, samples=samples, chunks=chunks
            )

    def observations(self) -> Dict[str, Any]:
        if self.workspace is None:
            raise RuntimeError(
                "Only the owner runtime can report hierarchy observations."
            )
        observations = self.workspace.runtime_observations()
        prefetch = self._distributed_prefetch or {
            "attempts": self.prefetch_attempts,
            "max_in_flight": self.max_prefetched,
        }
        observations.update(
            schedule=list(self.schedule),
            prefetch={
                "enabled": True,
                **prefetch,
            },
        )
        return observations

    def close(self) -> None:
        future = self._prefetch_future
        if future is not None:
            future.cancel()
        self._prefetch_future = None
        self._prefetch_contract = None
        self._executor.shutdown(wait=True)


def _blank_fields(mode: str) -> Dict[str, Any]:
    fields = {column: "" for column in HIERARCHY_OUTPUT_COLUMNS}
    fields["prediction_mode"] = mode
    for rank in TAXONOMY_RANKS:
        fields[f"predicted_{rank}_source"] = "blank"
    return fields


def _set_routed_ancestor_fields(
    fields: Dict[str, Any], branch: str, lineage: Tuple[str, ...]
) -> None:
    fields["predicted_domain"] = lineage[0]
    fields["predicted_phylum"] = lineage[1]
    fields["predicted_domain_source"] = "router"
    fields["predicted_phylum_source"] = (
        "tree" if branch in {"Other Bacteria", "Archaea"} else "router"
    )


def _set_model_rank_fields(
    fields: Dict[str, Any],
    rank: str,
    selection: _HierarchySelection,
    confidence_threshold: float,
) -> None:
    fields[f"predicted_{rank}"] = selection.label
    fields[f"predicted_{rank}_source"] = "model"
    fields[f"{rank}_raw_label"] = selection.unconstrained_label
    fields[f"{rank}_raw_confidence"] = (
        selection.unconstrained_confidence
    )
    fields[f"{rank}_confidence"] = selection.confidence
    fields[f"{rank}_confidence_status"] = (
        "at_or_above_threshold"
        if selection.confidence >= confidence_threshold
        else "below_threshold"
    )
    fields[f"{rank}_tree_override"] = (
        "true" if selection.tree_override else "false"
    )


def _invalid_fields(
    config: PredictHierarchyConfiguration, record: _PredictionRecord
) -> Dict[str, Any]:
    fields = _blank_fields(config.mode)
    fields.update(
        prediction_status="invalid_input",
        prediction_error_code=record.error_code,
        prediction_error_detail=record.error_detail,
    )
    return fields


def _terminal_fields(
    config: PredictHierarchyConfiguration, routing: _HierarchySelection
) -> Dict[str, Any]:
    fields = _blank_fields(config.mode)
    fields.update(
        prediction_status="terminal_other",
        routing_label="Other",
        routing_confidence=routing.confidence,
    )
    return fields


def _fast_fields(
    config: PredictHierarchyConfiguration,
    branch: str,
    routing: _HierarchySelection,
    genus: _HierarchySelection,
    lineage: Tuple[str, ...],
) -> Dict[str, Any]:
    fields = _blank_fields(config.mode)
    fields.update(
        prediction_status="success",
        routing_label=branch,
        routing_confidence=routing.confidence,
        taxonomy_consistent="true",
        conflict_ranks="[]",
        genus_raw_label=genus.label,
        genus_raw_confidence=genus.confidence,
        genus_confidence=genus.confidence,
        genus_confidence_status=(
            "at_or_above_threshold"
            if genus.confidence >= config.confidence_threshold
            else "below_threshold"
        ),
        genus_tree_override="false",
    )
    for rank, value in zip(TAXONOMY_RANKS, lineage):
        fields[f"predicted_{rank}"] = value
    fields["predicted_domain_source"] = "router"
    fields["predicted_phylum_source"] = (
        "tree" if branch in {"Other Bacteria", "Archaea"} else "router"
    )
    for rank in ("class", "order", "family"):
        fields[f"predicted_{rank}_source"] = "tree"
    fields["predicted_genus_source"] = "model"
    return fields


def _standard_fields(
    config: PredictHierarchyConfiguration,
    branch: str,
    routing: _HierarchySelection,
    selections: Mapping[str, _HierarchySelection],
    fill_anchor_rank: str,
    lineage: Tuple[str, ...],
    tree: _TaxonomyTree,
) -> Dict[str, Any]:
    fields = _blank_fields(config.mode)
    fields.update(
        prediction_status="success",
        routing_label=branch,
        routing_confidence=routing.confidence,
        threshold_reached=(
            "true"
            if selections[fill_anchor_rank].confidence
            >= config.confidence_threshold
            else "false"
        ),
        fill_anchor_rank=fill_anchor_rank,
    )
    _set_routed_ancestor_fields(fields, branch, lineage)
    anchor_index = DOWNSTREAM_RANKS.index(fill_anchor_rank)
    for rank_index, rank in enumerate(DOWNSTREAM_RANKS):
        selection = selections.get(rank)
        if selection is not None:
            _set_model_rank_fields(
                fields,
                rank,
                selection,
                config.confidence_threshold,
            )
        elif rank_index < anchor_index:
            fields[f"predicted_{rank}"] = lineage[
                TAXONOMY_RANKS.index(rank)
            ]
            fields[f"predicted_{rank}_source"] = "tree"
    final_values = {
        rank: str(fields[f"predicted_{rank}"]) for rank in TAXONOMY_RANKS
    }
    fields["taxonomy_consistent"] = (
        "true" if tree.is_consistent(branch, final_values) else "false"
    )
    fields["conflict_ranks"] = json.dumps(
        tree.conflict_ranks(branch, selections, final_values),
        separators=(",", ":"),
    )
    return fields


def _full_fields(
    config: PredictHierarchyConfiguration,
    branch: str,
    routing: _HierarchySelection,
    selections: Mapping[str, _HierarchySelection],
    lineage: Tuple[str, ...],
) -> Dict[str, Any]:
    fields = _blank_fields(config.mode)
    fields.update(
        prediction_status="success",
        routing_label=branch,
        routing_confidence=routing.confidence,
        taxonomy_consistent="true",
        conflict_ranks="[]",
    )
    _set_routed_ancestor_fields(fields, branch, lineage)
    for rank in DOWNSTREAM_RANKS:
        _set_model_rank_fields(
            fields,
            rank,
            selections[rank],
            config.confidence_threshold,
        )
    return fields


def _write_prediction_csv(
    path: Path,
    input_file: _WorkspaceInputFile,
    workspace: _PredictionWorkspace,
    config: PredictHierarchyConfiguration,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(input_file.fieldnames)
            + list(HIERARCHY_OUTPUT_COLUMNS),
            lineterminator="\n",
        )
        writer.writeheader()
        for record, generated_fields in workspace.iter_input_records(
            input_file
        ):
            generated = (
                _invalid_fields(config, record)
                if record.normalized_sequence is None
                else generated_fields
            )
            row: Dict[str, Any] = dict(record.original)
            row.update(generated)
            writer.writerow(row)


def _checkpoint_details(
    router: LoadedModelCheckpoint,
    contracts: Tuple[HierarchyCheckpoint, ...],
    used: Set[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    records = [
        {
            "branch": "router",
            "rank": "router",
            "state": (
                "used" if ("router", "router") in used else "unused"
            ),
            "labels": list(_ordered_labels(router.metadata)),
            "calibration": {
                "calibrated": "temperature" in router.metadata,
                "temperature": float(router.metadata.get("temperature", 1.0)),
                "source": (
                    "checkpoint_metadata"
                    if "temperature" in router.metadata
                    else "default"
                ),
            },
        }
    ]
    for contract in contracts:
        metadata = contract.validated.metadata
        records.append(
            {
                "branch": contract.branch,
                "rank": contract.rank,
                "state": (
                    "used"
                    if (contract.branch, contract.rank) in used
                    else "unused"
                ),
                "labels": list(_checkpoint_labels(contract.validated)),
                "calibration": {
                    "calibrated": "temperature" in metadata,
                    "temperature": float(metadata.get("temperature", 1.0)),
                    "source": (
                        "checkpoint_metadata"
                        if "temperature" in metadata
                        else "default"
                    ),
                },
            }
        )
    return records


def _record_router_predictions(
    config: PredictHierarchyConfiguration,
    workspace: _PredictionWorkspace,
    sequence_ids: Sequence[int],
    predictions: Sequence[_HierarchySelection],
) -> None:
    terminal_fields = []
    for sequence_id, routing in zip(sequence_ids, predictions):
        if routing.label == "Other":
            terminal_fields.append(
                (sequence_id, _terminal_fields(config, routing))
            )
        elif routing.label not in ROUTABLE_LABELS:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "Routing Classifier returned a label outside its contract.",
                context={"label": routing.label},
            )
    workspace.record_routes(sequence_ids, predictions)
    if terminal_fields:
        workspace.record_final_fields(terminal_fields)


def _contracts_by_key(
    contracts: Tuple[HierarchyCheckpoint, ...],
) -> Dict[Tuple[str, str], HierarchyCheckpoint]:
    return {
        (contract.branch, contract.rank): contract
        for contract in contracts
    }


def _ready_tasks(
    contracts: Tuple[HierarchyCheckpoint, ...],
    workspace: _PredictionWorkspace,
    rank: str,
    *,
    active_standard: bool = False,
) -> Tuple[HierarchyCheckpoint, ...]:
    contract_by_key = _contracts_by_key(contracts)
    return tuple(
        contract_by_key[(branch, rank)]
        for branch in ROUTABLE_LABELS
        if workspace.has_branch_work(
            branch, active_standard=active_standard
        )
    )


def _record_fast_predictions(
    config: PredictHierarchyConfiguration,
    tree: _TaxonomyTree,
    workspace: _PredictionWorkspace,
    contract: HierarchyCheckpoint,
    sequence_ids: Sequence[int],
    routes: Sequence[_HierarchySelection],
    predictions: Sequence[_HierarchySelection],
) -> None:
    final_rows = []
    for sequence_id, routing, genus in zip(
        sequence_ids, routes, predictions
    ):
        lineage = tree.lineage_for_label(
            contract.branch, "genus", genus.label
        )
        final_rows.append(
            (
                sequence_id,
                _fast_fields(
                    config,
                    contract.branch,
                    routing,
                    genus,
                    lineage,
                ),
            )
        )
    workspace.record_final_fields(final_rows)


def _finish_standard_predictions(
    config: PredictHierarchyConfiguration,
    tree: _TaxonomyTree,
    workspace: _PredictionWorkspace,
) -> None:
    workspace.finish_standard_anchors()
    for branch in ROUTABLE_LABELS:
        for sequence_ids, _, routes, _ in workspace.iter_branch_chunks(
            branch
        ):
            final_rows = []
            for sequence_id, routing in zip(sequence_ids, routes):
                selections = workspace.rank_selections(sequence_id)
                fill_anchor_rank = workspace.standard_anchor(sequence_id)
                anchor = selections[fill_anchor_rank]
                lineage = tree.lineage_for_label(
                    branch, fill_anchor_rank, anchor.label
                )
                final_rows.append(
                    (
                        sequence_id,
                        _standard_fields(
                            config,
                            branch,
                            routing,
                            selections,
                            fill_anchor_rank,
                            lineage,
                            tree,
                        ),
                    )
                )
            workspace.record_final_fields(final_rows)


def _finish_full_predictions(
    config: PredictHierarchyConfiguration,
    tree: _TaxonomyTree,
    workspace: _PredictionWorkspace,
) -> None:
    for branch in ROUTABLE_LABELS:
        for sequence_ids, _, routes, _ in workspace.iter_branch_chunks(
            branch
        ):
            final_rows = []
            for sequence_id, routing in zip(sequence_ids, routes):
                selections = workspace.rank_selections(sequence_id)
                lineage = tree.lineage_for_label(
                    branch, "genus", selections["genus"].label
                )
                final_rows.append(
                    (
                        sequence_id,
                        _full_fields(
                            config,
                            branch,
                            routing,
                            selections,
                            lineage,
                        ),
                    )
                )
            workspace.record_final_fields(final_rows)


def _hierarchy_metrics(
    workspace: _PredictionWorkspace,
    runtime: HierarchyRuntime,
) -> Dict[str, int]:
    metrics = dict(workspace.metrics)
    metrics.update(
        terminal_other_rows=workspace.terminal_other_rows(),
        routing_inferences=workspace.metrics["unique_scored_sequences"],
        downstream_inferences=runtime.downstream_inferences,
    )
    return metrics


def _build_result(
    config: PredictHierarchyConfiguration,
    *,
    started: float,
    input_files: Tuple[_WorkspaceInputFile, ...],
    metrics: Mapping[str, int],
    router: LoadedModelCheckpoint,
    contracts: Tuple[HierarchyCheckpoint, ...],
    runtime: HierarchyRuntime,
    selected_device: str,
    world_size: int = 1,
    distributed: Optional[Mapping[str, Any]] = None,
) -> Dict[str, object]:
    elapsed = max(0.0, time.monotonic() - started)
    execution: Dict[str, Any] = {
        "device": selected_device,
        "precision": config.precision,
        "dataloader_workers": config.dataloader_workers,
        "world_size": world_size,
        "hierarchy_runtime": runtime.observations(),
        "elapsed_seconds": elapsed,
        "throughput": {
            "rows_per_second": (
                metrics["input_rows"] / elapsed if elapsed else 0.0
            ),
            "unique_sequences_per_second": (
                metrics["unique_scored_sequences"] / elapsed
                if elapsed
                else 0.0
            ),
        },
    }
    if distributed is not None:
        execution["distributed"] = dict(distributed)
    return operation_result(
        PREDICT_HIERARCHY_OPERATION,
        config.output_root,
        artifacts=[
            {
                "kind": "prediction_csv",
                "path": input_file.relative_path.as_posix(),
                "media_type": "text/csv",
            }
            for input_file in input_files
        ],
        metrics=metrics,
        details={
            "mode": config.mode,
            "confidence_threshold": config.confidence_threshold,
            "sequence_column": config.sequence_column,
            "min_length": config.min_length,
            "reject_ambiguous": config.reject_ambiguous,
            "workspace": "transient",
            "checkpoints": _checkpoint_details(
                router, contracts, runtime.used_checkpoints
            ),
        },
        execution=execution,
    )


def _stage_predictions(
    config: PredictHierarchyConfiguration,
    input_files: Tuple[_WorkspaceInputFile, ...],
    workspace: _PredictionWorkspace,
) -> Path:
    staging = create_private_sibling_staging(config.output_root)
    try:
        try:
            for input_file in input_files:
                _write_prediction_csv(
                    staging / input_file.relative_path,
                    input_file,
                    workspace,
                    config,
                )
        except (OSError, UnicodeError, csv.Error) as error:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "publication_failed",
                "Unable to write hierarchy prediction CSV output.",
                context={
                    "output_root": str(config.output_root),
                    "reason": str(error),
                },
            ) from error
        return staging
    except Exception:
        discard_private_staging(staging)
        raise


@dataclass(frozen=True)
class HierarchyWorkChunk:
    sequence_ids: Tuple[int, ...]
    sequences: Tuple[str, ...]
    routes: Tuple[_HierarchySelection, ...]
    token_ids: Tuple[Tuple[int, ...], ...]
    legal_label_ids: Optional[Tuple[Tuple[int, ...], ...]]


class HierarchyPredictionCore:
    """Owner-facing domain interface shared by local and distributed runs."""

    def __init__(
        self,
        config: PredictHierarchyConfiguration,
        selected_device: str,
    ) -> None:
        self.config = config
        self.selected_device = selected_device
        self.temporary: Optional[tempfile.TemporaryDirectory] = None
        self._workspace: Optional[_PredictionWorkspace] = None
        self._tree: Optional[_TaxonomyTree] = None
        self._router: Optional[LoadedModelCheckpoint] = None
        self._contracts: Tuple[HierarchyCheckpoint, ...] = ()
        self._runtime: Optional[HierarchyRuntime] = None
        self._input_files: Tuple[_WorkspaceInputFile, ...] = ()
        self._staging: Optional[Path] = None
        self._result: Optional[Dict[str, object]] = None

    @staticmethod
    def select_device(config: PredictHierarchyConfiguration) -> str:
        return _selected_device(config)

    @property
    def runtime(self) -> HierarchyRuntime:
        if self._runtime is None:
            raise RuntimeError("The hierarchy runtime is not prepared.")
        return self._runtime

    @property
    def workspace(self) -> _PredictionWorkspace:
        if self._workspace is None:
            raise RuntimeError("The Prediction Workspace is not prepared.")
        return self._workspace

    @property
    def tree(self) -> _TaxonomyTree:
        if self._tree is None:
            raise RuntimeError("The Taxonomy Tree is not prepared.")
        return self._tree

    def prepare_owner(self) -> Dict[str, int]:
        require_unowned_output_root(
            PREDICT_HIERARCHY_OPERATION, self.config.output_root
        )
        _validate_path_isolation(self.config)
        _preflight_topology(self.config)
        tree = _read_taxonomy_tree(self.config.taxonomy_tree)
        router, contracts = _preflight_checkpoints(self.config, tree)
        self.config.output_root.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(
            prefix=f".{self.config.output_root.name}.",
            suffix=".workspace",
            dir=str(self.config.output_root.parent),
        )
        self._workspace = _PredictionWorkspace(
            Path(self.temporary.name),
            chunk_size=_WORKSPACE_CHUNK_SIZE,
        )
        self._input_files = _ingest_prediction_input(
            self.workspace, self.config
        )
        self.workspace.tokenize_once(
            router.tokenizer,
            hierarchy_classifier_sequence_length(router),
        )
        self._tree = tree
        self._router = router
        self._contracts = contracts
        self._runtime = HierarchyRuntime(
            self.config, router, self.workspace, self.selected_device
        )
        return {
            "unique_sequences": int(
                self.workspace.metrics["unique_scored_sequences"]
            )
        }

    def prepare_rank_runtime(self, *, owner: bool) -> HierarchyRuntime:
        if owner:
            return self.runtime
        router = load_thin_model_checkpoint(
            self.config.router_checkpoint,
            self.config.tokenizer_bundle,
            self.config.model_runtime,
        )
        if (
            router.metadata.get("checkpoint_type")
            != "sequence_classifier"
            or set(router.metadata.get("label2id", {}))
            != set(ROUTING_LABELS)
        ):
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "incompatible_model",
                "A worker loaded an incompatible Routing Classifier.",
            )
        self._router = router
        self._runtime = HierarchyRuntime(
            self.config, router, None, self.selected_device
        )
        return self.runtime

    def _tokens(
        self,
        sequence_ids: Sequence[int],
        sequences: Sequence[str],
    ) -> Tuple[Tuple[int, ...], ...]:
        by_sequence = self.workspace.token_ids_by_sequence(
            sequence_ids, sequences
        )
        return tuple(by_sequence[sequence] for sequence in sequences)

    def router_chunks(self) -> Iterator[HierarchyWorkChunk]:
        for sequence_ids, sequences in self.workspace.iter_sequence_chunks():
            yield HierarchyWorkChunk(
                sequence_ids=sequence_ids,
                sequences=sequences,
                routes=(),
                token_ids=self._tokens(sequence_ids, sequences),
                legal_label_ids=None,
            )

    def record_router_chunk(
        self,
        sequence_ids: Sequence[int],
        predictions: Sequence[_HierarchySelection],
    ) -> None:
        self.workspace.observe_prediction_chunk(len(predictions))
        _record_router_predictions(
            self.config, self.workspace, sequence_ids, predictions
        )

    def finish_router(
        self,
        *,
        assignments: Sequence[Mapping[str, int]],
        chunks: int,
    ) -> None:
        self.runtime.record_router(
            samples=sum(item["samples"] for item in assignments),
            chunks=chunks,
            assignments=assignments,
        )

    def checkpoint_plan(
        self, rank: Optional[str]
    ) -> Tuple[HierarchyCheckpoint, ...]:
        if self.config.mode == "fast":
            return _ready_tasks(
                self._contracts, self.workspace, "genus"
            )
        if self.config.mode == "full":
            return tuple(
                contract
                for current_rank in DOWNSTREAM_RANKS
                for contract in _ready_tasks(
                    self._contracts, self.workspace, current_rank
                )
            )
        if rank is None:
            raise RuntimeError("Standard hierarchy plan omitted its rank.")
        return _ready_tasks(
            self._contracts,
            self.workspace,
            rank,
            active_standard=True,
        )

    def checkpoint_chunks(
        self, contract: HierarchyCheckpoint
    ) -> Iterator[HierarchyWorkChunk]:
        active_standard = self.config.mode == "standard"
        parent_rank = None
        if self.config.mode == "full":
            rank_index = DOWNSTREAM_RANKS.index(contract.rank)
            if rank_index:
                parent_rank = DOWNSTREAM_RANKS[rank_index - 1]
        for sequence_ids, sequences, routes, parent_labels in (
            self.workspace.iter_branch_chunks(
                contract.branch,
                active_standard=active_standard,
                parent_rank=parent_rank,
            )
        ):
            legal_label_ids = None
            if parent_rank is not None:
                if any(label is None for label in parent_labels):
                    raise RuntimeError("A Full parent selection is missing.")
                legal_label_ids = tuple(
                    self.tree.legal_child_label_ids(
                        contract.branch,
                        parent_rank,
                        str(parent_label),
                        contract.rank,
                    )
                    for parent_label in parent_labels
                )
            yield HierarchyWorkChunk(
                sequence_ids=sequence_ids,
                sequences=sequences,
                routes=routes,
                token_ids=self._tokens(sequence_ids, sequences),
                legal_label_ids=legal_label_ids,
            )

    def record_checkpoint_chunk(
        self,
        contract: HierarchyCheckpoint,
        chunk: HierarchyWorkChunk,
        predictions: Sequence[_HierarchySelection],
    ) -> None:
        self.workspace.observe_prediction_chunk(len(predictions))
        if self.config.mode == "fast":
            _record_fast_predictions(
                self.config,
                self.tree,
                self.workspace,
                contract,
                chunk.sequence_ids,
                chunk.routes,
                predictions,
            )
            return
        self.workspace.record_rank_predictions(
            chunk.sequence_ids,
            contract.rank,
            predictions,
            threshold=(
                self.config.confidence_threshold
                if self.config.mode == "standard"
                else None
            ),
        )

    def finish_predictions(self) -> None:
        if self.config.mode == "standard":
            _finish_standard_predictions(
                self.config, self.tree, self.workspace
            )
        elif self.config.mode == "full":
            _finish_full_predictions(
                self.config, self.tree, self.workspace
            )

    @staticmethod
    def _chunk_tokens(
        chunk: HierarchyWorkChunk,
    ) -> Dict[str, Tuple[int, ...]]:
        return dict(zip(chunk.sequences, chunk.token_ids))

    def run_local_predictions(self) -> None:
        if self._router is None:
            raise RuntimeError("The Routing Classifier is not prepared.")
        router_samples = 0
        router_chunks = 0
        for chunk in self.router_chunks():
            predictions = self.runtime.predict_chunk(
                self._router,
                chunk.sequence_ids,
                chunk.sequences,
                token_ids_by_sequence=self._chunk_tokens(chunk),
                observe=False,
            )
            self.record_router_chunk(chunk.sequence_ids, predictions)
            router_samples += len(chunk.sequences)
            router_chunks += 1
        self.runtime.record_router(
            samples=router_samples,
            chunks=router_chunks,
        )

        def execute(
            contract: HierarchyCheckpoint,
            loaded: LoadedModelCheckpoint,
        ) -> Tuple[int, int]:
            samples = 0
            chunks = 0
            for chunk in self.checkpoint_chunks(contract):
                legal_label_ids = (
                    None
                    if chunk.legal_label_ids is None
                    else dict(
                        zip(chunk.sequences, chunk.legal_label_ids)
                    )
                )
                predictions = self.runtime.predict_chunk(
                    loaded,
                    chunk.sequence_ids,
                    chunk.sequences,
                    legal_label_ids,
                    token_ids_by_sequence=self._chunk_tokens(chunk),
                    observe=False,
                )
                self.record_checkpoint_chunk(
                    contract, chunk, predictions
                )
                samples += len(chunk.sequences)
                chunks += 1
            return samples, chunks

        ranks: Tuple[Optional[str], ...]
        if self.config.mode == "standard":
            ranks = tuple(reversed(DOWNSTREAM_RANKS))
        else:
            ranks = (None,)
        for rank in ranks:
            self.runtime.run_tasks(
                self.checkpoint_plan(rank), execute
            )
        self.finish_predictions()

    def record_external_task(
        self,
        contract: HierarchyCheckpoint,
        *,
        samples: int,
        chunks: int,
        process_rank: int,
    ) -> None:
        self.runtime.record_external_task(
            contract,
            samples=samples,
            chunks=chunks,
            process_rank=process_rank,
        )

    def set_distributed_prefetch(
        self, *, attempts: int, max_in_flight: int
    ) -> None:
        self.runtime.set_distributed_prefetch(
            attempts=attempts, max_in_flight=max_in_flight
        )

    def stage_result(
        self,
        *,
        started: float,
        world_size: int = 1,
        distributed: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, object]:
        if self._router is None:
            raise RuntimeError("The Routing Classifier is not prepared.")
        metrics = _hierarchy_metrics(self.workspace, self.runtime)
        self._result = _build_result(
            self.config,
            started=started,
            input_files=self._input_files,
            metrics=metrics,
            router=self._router,
            contracts=self._contracts,
            runtime=self.runtime,
            selected_device=self.selected_device,
            world_size=world_size,
            distributed=distributed,
        )
        self._staging = _stage_predictions(
            self.config, self._input_files, self.workspace
        )
        return self._result

    def close_runtime(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None

    def cleanup_workspace(self) -> None:
        if self._workspace is not None:
            self._workspace.close()
            self._workspace = None
        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None

    def discard_staging(self) -> None:
        if self._staging is not None:
            discard_private_staging(self._staging)
            self._staging = None

    def cleanup_after_failure(self) -> None:
        try:
            self.discard_staging()
        except Exception:
            pass
        try:
            self.cleanup_workspace()
        except Exception:
            pass

    def publish_result(self) -> Dict[str, object]:
        if self._staging is None or self._result is None:
            raise RuntimeError("Hierarchy prediction result was not staged.")
        publish_operation_output(
            PREDICT_HIERARCHY_OPERATION,
            self._staging,
            self.config.output_root,
            self._result,
        )
        self._staging = None
        return self._result


def run_local_hierarchy_prediction(
    config: PredictHierarchyConfiguration,
    *,
    started: float,
) -> Dict[str, object]:
    enforce_offline_environment()
    core = HierarchyPredictionCore(
        config, HierarchyPredictionCore.select_device(config)
    )
    runtime_closed = False
    try:
        try:
            core.prepare_owner()
            core.run_local_predictions()
            core.stage_result(started=started)
        except OperationError:
            raise
        except sqlite3.Error as error:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "The transient Prediction Workspace failed.",
                context={
                    "stage": "workspace",
                    "reason": str(error),
                },
            ) from error
        except Exception as error:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "Hierarchy prediction execution failed.",
                context={"reason": str(error)},
            ) from error
        core.close_runtime()
        runtime_closed = True
        core.cleanup_workspace()
        return core.publish_result()
    finally:
        if not runtime_closed:
            try:
                core.close_runtime()
            except Exception:
                pass
        core.cleanup_after_failure()
