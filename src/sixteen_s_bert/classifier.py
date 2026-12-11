import csv
import json
import tempfile
import time
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ._publication import (
    create_private_sibling_staging,
    discard_private_staging,
    publish_operation_output,
    require_unowned_output_root,
)
from ._prediction import (
    PredictionInputFile as _PredictionInputFile,
    PredictionInputContractError,
    PredictionPathIsolationError,
    read_prediction_input_set,
    validate_prediction_path_isolation,
)
from .config import (
    ConfigurationSource,
    EvaluateClassifierConfiguration,
    PredictClassifierConfiguration,
    load_operation_config,
)
from .contracts import (
    EVALUATE_CLASSIFIER_OPERATION,
    PREDICT_CLASSIFIER_OPERATION,
    OperationError,
    operation_error,
    operation_result,
    run_python_operation,
)
from .model_checkpoint import (
    LoadedModelCheckpoint,
    ModelCheckpointError,
    load_thin_model_checkpoint,
)
from .offline import enforce_offline_environment
from .prep import normalize_sequence


@dataclass(frozen=True)
class _ClassifierDatasetRequest:
    input_path: Path
    sequence_column: str
    label_column: str
    min_length: int
    reject_ambiguous: bool
    deduplicate: bool


@dataclass(frozen=True)
class _ClassifierSourceRow:
    source_row: int
    sequence: str
    label: str


@dataclass(frozen=True)
class _ClassifierRow:
    source_row: int
    sequence: str
    label: str
    label_id: int


@dataclass(frozen=True)
class _ClassifierPrediction:
    label: str
    label_id: int
    confidence: float
    unconstrained_label: str
    unconstrained_label_id: int
    unconstrained_confidence: float
    logits: Tuple[float, ...]


def _tokenize_classifier_sequence(
    tokenizer: Any,
    sequence: str,
    max_length: int,
    *,
    random_crop: bool,
    seed: int,
    source_row: int,
) -> Tuple[int, ...]:
    token_ids = tokenizer(sequence, add_special_tokens=False)["input_ids"]
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    available = max(1, max_length - special_tokens)
    if len(token_ids) > available:
        if random_crop:
            import random

            start = random.Random(seed + source_row).randint(
                0, len(token_ids) - available
            )
        else:
            start = (len(token_ids) - available) // 2
        token_ids = token_ids[start : start + available]
    return tuple(int(token_id) for token_id in token_ids)


def _encode_classifier_sequence(
    tokenizer: Any,
    sequence: str,
    max_length: int,
    *,
    random_crop: bool,
    seed: int,
    source_row: int,
) -> Dict[str, Any]:
    token_ids = _tokenize_classifier_sequence(
        tokenizer,
        sequence,
        max_length,
        random_crop=random_crop,
        seed=seed,
        source_row=source_row,
    )
    return tokenizer.prepare_for_model(
        list(token_ids),
        add_special_tokens=True,
        padding=False,
        truncation=False,
        return_attention_mask=True,
        return_token_type_ids=True,
    )


class _SequenceClassificationDataset:
    def __init__(
        self,
        rows: Tuple[_ClassifierRow, ...],
        tokenizer: Any,
        max_length: int,
        *,
        random_crop: bool,
        seed: int,
    ):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.random_crop = random_crop
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.rows[index]
        encoded = _encode_classifier_sequence(
            self.tokenizer,
            row.sequence,
            self.max_length,
            random_crop=self.random_crop,
            seed=self.seed,
            source_row=row.source_row,
        )
        encoded["labels"] = row.label_id
        return encoded


class _SequencePredictionDataset:
    def __init__(
        self,
        sequences: Tuple[str, ...],
        tokenizer: Any,
        token_ids_by_sequence: Optional[Mapping[str, Tuple[int, ...]]],
    ) -> None:
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.token_ids_by_sequence = token_ids_by_sequence

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sequence = self.sequences[index]
        if self.token_ids_by_sequence is None:
            return _encode_classifier_sequence(
                self.tokenizer,
                sequence,
                self.tokenizer.model_max_length,
                random_crop=False,
                seed=0,
                source_row=index,
            )
        return self.tokenizer.prepare_for_model(
            list(self.token_ids_by_sequence[sequence]),
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_attention_mask=True,
            return_token_type_ids=True,
        )


def _select_prediction_device(
    operation: str,
    *,
    device: str,
    precision: str,
    subject: str,
) -> str:
    import torch

    cuda_available = torch.cuda.is_available()
    if device == "cuda" and not cuda_available:
        raise operation_error(
            operation,
            "invalid_resource",
            f"{subject} requests CUDA, but CUDA is unavailable.",
            context={"field": "prediction.device", "device": "cuda"},
        )
    selected = "cuda" if device == "auto" and cuda_available else device
    if selected == "auto":
        selected = "cpu"
    if selected == "cpu" and precision == "fp16":
        raise operation_error(
            operation,
            "invalid_resource",
            f"fp16 {subject} requires CUDA.",
            context={
                "field": "prediction.precision",
                "device": selected,
                "precision": precision,
            },
        )
    return selected


def _predict_classifier_sequences(
    operation: str,
    loaded: LoadedModelCheckpoint,
    sequences: Tuple[str, ...],
    *,
    selected_device: str,
    precision: str,
    per_device_batch_size: int,
    dataloader_workers: int,
    subject: str,
    retain_logits: bool = True,
    token_ids_by_sequence: Optional[
        Mapping[str, Tuple[int, ...]]
    ] = None,
    legal_label_ids_by_sequence: Optional[
        Mapping[str, Tuple[int, ...]]
    ] = None,
) -> Tuple[_ClassifierPrediction, ...]:
    if not sequences:
        return ()
    import torch
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding

    id2label = {
        int(identifier): str(label)
        for identifier, label in loaded.metadata["id2label"].items()
    }
    if (
        legal_label_ids_by_sequence is not None
        and set(legal_label_ids_by_sequence) != set(sequences)
    ):
        raise operation_error(
            operation,
            "execution_failed",
            f"{subject} received legal label sets for the wrong sequences.",
        )
    temperature = float(loaded.metadata.get("temperature", 1.0))
    loader = DataLoader(
        _SequencePredictionDataset(
            sequences, loaded.tokenizer, token_ids_by_sequence
        ),
        batch_size=per_device_batch_size,
        shuffle=False,
        num_workers=dataloader_workers,
        collate_fn=DataCollatorWithPadding(tokenizer=loaded.tokenizer),
    )
    loaded.model.to(selected_device)
    loaded.model.eval()
    predictions: List[_ClassifierPrediction] = []
    for batch in loader:
        encoded = {
            name: value.to(selected_device) for name, value in batch.items()
        }
        if precision == "fp32":
            precision_context = nullcontext()
        else:
            dtype = torch.float16 if precision == "fp16" else torch.bfloat16
            precision_context = torch.autocast(
                device_type=selected_device, dtype=dtype
            )
        with torch.no_grad(), precision_context:
            logits = loaded.model(**encoded).logits
        batch_size = len(next(iter(encoded.values())))
        if (
            not isinstance(logits, torch.Tensor)
            or logits.ndim != 2
            or logits.shape[0] != batch_size
            or logits.shape[1] != len(id2label)
        ):
            raise operation_error(
                operation,
                "execution_failed",
                f"{subject} returned an output-count or label-count mismatch.",
                context={
                    "expected_rows": batch_size,
                    "observed_shape": getattr(logits, "shape", None),
                    "expected_labels": len(id2label),
                },
            )
        if not bool(torch.isfinite(logits).all().item()):
            raise operation_error(
                operation,
                "execution_failed",
                f"{subject} returned non-finite logits.",
            )
        float_logits = logits.double()
        centered = float_logits - float_logits.max(
            dim=-1, keepdim=True
        ).values
        probabilities = torch.softmax(centered / temperature, dim=-1)
        if not bool(torch.isfinite(probabilities).all().item()):
            raise operation_error(
                operation,
                "execution_failed",
                f"{subject} returned non-finite probabilities.",
            )
        batch_offset = len(predictions)
        for row_index, unconstrained_label_id_tensor in enumerate(
            probabilities.argmax(dim=-1)
        ):
            unconstrained_label_id = int(
                unconstrained_label_id_tensor.item()
            )
            label_id = unconstrained_label_id
            if legal_label_ids_by_sequence is not None:
                sequence = sequences[batch_offset + row_index]
                legal_label_ids = legal_label_ids_by_sequence[sequence]
                if not legal_label_ids or any(
                    label_id not in id2label for label_id in legal_label_ids
                ):
                    raise operation_error(
                        operation,
                        "execution_failed",
                        f"{subject} received invalid legal label identifiers.",
                    )
                label_id = min(
                    legal_label_ids,
                    key=lambda candidate: (
                        -float(probabilities[row_index, candidate].item()),
                        candidate,
                    ),
                )
            retained_logits = (
                tuple(
                    float(value)
                    for value in logits[row_index].float().cpu().tolist()
                )
                if retain_logits
                else ()
            )
            predictions.append(
                _ClassifierPrediction(
                    label=id2label[label_id],
                    label_id=label_id,
                    confidence=float(
                        probabilities[row_index, label_id].item()
                    ),
                    unconstrained_label=id2label[unconstrained_label_id],
                    unconstrained_label_id=unconstrained_label_id,
                    unconstrained_confidence=float(
                        probabilities[
                            row_index, unconstrained_label_id
                        ].item()
                    ),
                    logits=retained_logits,
                )
            )
    if len(predictions) != len(sequences):
        raise operation_error(
            operation,
            "execution_failed",
            f"{subject} returned an output-count mismatch.",
            context={
                "expected_rows": len(sequences),
                "observed_rows": len(predictions),
            },
        )
    return tuple(predictions)


_PREDICTION_BASE_COLUMNS = (
    "prediction_status",
    "prediction_error_code",
    "prediction_error_detail",
)
_CLASSIFIER_PREDICTION_COLUMNS = (
    "selected_label",
    "selected_label_id",
    "confidence",
)


def _validate_prediction_path_isolation(
    config: PredictClassifierConfiguration,
) -> None:
    try:
        validate_prediction_path_isolation(
            (
                ("input.path", config.input_path),
                ("output.root", config.output_root),
                ("resources.checkpoint", config.checkpoint),
                ("resources.tokenizer_bundle", config.tokenizer_bundle),
                ("resources.model_runtime", config.model_runtime),
            )
        )
    except PredictionPathIsolationError as error:
        raise operation_error(
            PREDICT_CLASSIFIER_OPERATION,
            "invalid_configuration",
            "Classifier prediction paths must be mutually isolated.",
            context={
                "fields": list(error.fields),
                "paths": [str(path) for path in error.paths],
            },
        ) from error


def _read_prediction_input(
    config: PredictClassifierConfiguration,
) -> Tuple[Tuple[_PredictionInputFile, ...], Tuple[str, ...], Dict[str, int]]:
    reserved = set(_PREDICTION_BASE_COLUMNS) | set(
        _CLASSIFIER_PREDICTION_COLUMNS
    )
    if config.include_logits:
        reserved.add("logits")
    try:
        return read_prediction_input_set(
            config.input_path,
            sequence_column=config.sequence_column,
            min_length=config.min_length,
            reject_ambiguous=config.reject_ambiguous,
            reserved_columns=frozenset(reserved),
        )
    except PredictionInputContractError as error:
        context = dict(error.context)
        context["path"] = str(error.path or config.input_path)
        if error.source_line is not None:
            context["source_line"] = error.source_line
        raise operation_error(
            PREDICT_CLASSIFIER_OPERATION,
            "invalid_input",
            str(error),
            context=context,
        ) from error


def _selected_prediction_device(
    config: PredictClassifierConfiguration,
) -> str:
    return _select_prediction_device(
        PREDICT_CLASSIFIER_OPERATION,
        device=config.device,
        precision=config.precision,
        subject="classifier prediction",
    )


def _predict_unique_sequences(
    config: PredictClassifierConfiguration,
    loaded: Any,
    sequences: Tuple[str, ...],
    selected_device: str,
) -> Tuple[_ClassifierPrediction, ...]:
    return _predict_classifier_sequences(
        PREDICT_CLASSIFIER_OPERATION,
        loaded,
        sequences,
        selected_device=selected_device,
        precision=config.precision,
        per_device_batch_size=config.per_device_batch_size,
        dataloader_workers=config.dataloader_workers,
        subject="Classifier prediction",
    )


def _write_classifier_prediction_csv(
    path: Path,
    input_file: _PredictionInputFile,
    predictions: Mapping[str, _ClassifierPrediction],
    *,
    include_logits: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output_columns = list(_PREDICTION_BASE_COLUMNS) + list(
        _CLASSIFIER_PREDICTION_COLUMNS
    )
    if include_logits:
        output_columns.append("logits")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(input_file.fieldnames) + output_columns,
            lineterminator="\n",
        )
        writer.writeheader()
        for record in input_file.records:
            generated: Dict[str, object]
            if record.normalized_sequence is None:
                generated = {
                    "prediction_status": "invalid_input",
                    "prediction_error_code": record.error_code,
                    "prediction_error_detail": record.error_detail,
                    "selected_label": "",
                    "selected_label_id": "",
                    "confidence": "",
                }
                if include_logits:
                    generated["logits"] = ""
            else:
                prediction = predictions[record.normalized_sequence]
                generated = {
                    "prediction_status": "success",
                    "prediction_error_code": "",
                    "prediction_error_detail": "",
                    "selected_label": prediction.label,
                    "selected_label_id": prediction.label_id,
                    "confidence": prediction.confidence,
                }
                if include_logits:
                    generated["logits"] = json.dumps(
                        prediction.logits, separators=(",", ":")
                    )
            row: Dict[str, object] = dict(record.original)
            row.update(generated)
            writer.writerow(row)


def _predict_classifier(
    configuration: ConfigurationSource,
) -> Dict[str, object]:
    started = time.monotonic()
    config = load_operation_config(
        configuration, expected_operation=PREDICT_CLASSIFIER_OPERATION
    )
    if not isinstance(config, PredictClassifierConfiguration):
        raise RuntimeError(
            "predict_classifier received the wrong configuration type"
        )
    require_unowned_output_root(
        PREDICT_CLASSIFIER_OPERATION, config.output_root
    )
    _validate_prediction_path_isolation(config)
    input_files, unique_sequences, metrics = _read_prediction_input(config)
    for field, path in (
        ("resources.checkpoint", config.checkpoint),
        ("resources.tokenizer_bundle", config.tokenizer_bundle),
        ("resources.model_runtime", config.model_runtime),
    ):
        if not path.is_dir():
            raise operation_error(
                PREDICT_CLASSIFIER_OPERATION,
                "invalid_resource",
                "A declared classifier prediction resource must be an existing directory.",
                context={"field": field, "path": str(path)},
            )
    enforce_offline_environment()
    try:
        loaded = load_thin_model_checkpoint(
            config.checkpoint, config.tokenizer_bundle, config.model_runtime
        )
    except ModelCheckpointError as error:
        raise operation_error(
            PREDICT_CLASSIFIER_OPERATION,
            "incompatible_model",
            "The declared classifier prediction resources are incompatible.",
            context={"reason": str(error)},
        ) from error
    if loaded.metadata["checkpoint_type"] != "sequence_classifier":
        raise operation_error(
            PREDICT_CLASSIFIER_OPERATION,
            "incompatible_model",
            "The declared checkpoint is not a sequence classifier.",
            context={
                "checkpoint_type": loaded.metadata["checkpoint_type"],
            },
        )
    selected_device = _selected_prediction_device(config)
    try:
        predicted = _predict_unique_sequences(
            config, loaded, unique_sequences, selected_device
        )
    except OperationError:
        raise
    except Exception as error:
        raise operation_error(
            PREDICT_CLASSIFIER_OPERATION,
            "execution_failed",
            "Classifier prediction failed.",
            context={"reason": str(error)},
        ) from error
    predictions = dict(zip(unique_sequences, predicted))
    elapsed = max(0.0, time.monotonic() - started)
    artifacts = [
        {
            "kind": "prediction_csv",
            "path": input_file.relative_path.as_posix(),
            "media_type": "text/csv",
        }
        for input_file in input_files
    ]
    temperature = float(loaded.metadata.get("temperature", 1.0))
    calibrated = "temperature" in loaded.metadata
    result = operation_result(
        PREDICT_CLASSIFIER_OPERATION,
        config.output_root,
        artifacts=artifacts,
        metrics=metrics,
        details={
            "output_mode": (
                "complete_logits" if config.include_logits else "compact"
            ),
            "sequence_column": config.sequence_column,
            "min_length": config.min_length,
            "reject_ambiguous": config.reject_ambiguous,
            "labels": [
                label
                for _, label in sorted(
                    (
                        (int(identifier), str(label))
                        for identifier, label in loaded.metadata[
                            "id2label"
                        ].items()
                    )
                )
            ],
            "calibration": {
                "calibrated": calibrated,
                "temperature": temperature,
                "source": (
                    "checkpoint_metadata" if calibrated else "default"
                ),
            },
        },
        execution={
            "device": selected_device,
            "precision": config.precision,
            "dataloader_workers": config.dataloader_workers,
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
        },
    )
    staging = create_private_sibling_staging(config.output_root)
    try:
        try:
            for input_file in input_files:
                _write_classifier_prediction_csv(
                    staging / input_file.relative_path,
                    input_file,
                    predictions,
                    include_logits=config.include_logits,
                )
        except (OSError, UnicodeError, csv.Error) as error:
            raise operation_error(
                PREDICT_CLASSIFIER_OPERATION,
                "publication_failed",
                "Unable to write classifier prediction CSV output.",
                context={
                    "output_root": str(config.output_root),
                    "reason": str(error),
                },
            ) from error
        publish_operation_output(
            PREDICT_CLASSIFIER_OPERATION,
            staging,
            config.output_root,
            result,
        )
        return result
    finally:
        discard_private_staging(staging)


def _classification_metrics(evaluation: Any) -> Dict[str, float]:
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = evaluation
    if isinstance(logits, tuple):
        logits = logits[0]
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
    }


def _read_classifier_dataset(
    request: _ClassifierDatasetRequest,
    *,
    operation: str,
    context: Optional[Mapping[str, Any]] = None,
) -> Tuple[Tuple[_ClassifierSourceRow, ...], Dict[str, int]]:
    error_context = dict(context or {})
    metrics = {
        "rows_read": 0,
        "rows_kept": 0,
        "dropped_empty": 0,
        "dropped_too_short": 0,
        "dropped_ambiguous": 0,
        "dropped_missing_label": 0,
        "deduplicated_rows": 0,
    }
    rows: List[_ClassifierSourceRow] = []
    seen_labels: Dict[str, str] = {}
    try:
        with request.input_path.open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader)
            except StopIteration:
                raise operation_error(
                    operation,
                    "invalid_input",
                    "The classifier dataset CSV is empty.",
                    context={
                        "path": str(request.input_path),
                        **error_context,
                    },
                )
            duplicate_headers = sorted(
                {name for name in header if header.count(name) > 1}
            )
            if duplicate_headers:
                raise operation_error(
                    operation,
                    "invalid_input",
                    "The classifier dataset CSV contains duplicate headers.",
                    context={
                        "path": str(request.input_path),
                        "duplicate_headers": duplicate_headers,
                        **error_context,
                    },
                )
            missing = [
                name
                for name in (request.sequence_column, request.label_column)
                if name not in header
            ]
            if missing:
                raise operation_error(
                    operation,
                    "invalid_input",
                    "The classifier dataset CSV is missing configured columns.",
                    context={
                        "path": str(request.input_path),
                        "missing": missing,
                        **error_context,
                    },
                )
            sequence_index = header.index(request.sequence_column)
            label_index = header.index(request.label_column)
            for source_row, values in enumerate(reader):
                if not values or not any(value.strip() for value in values):
                    continue
                metrics["rows_read"] += 1
                if len(values) != len(header):
                    raise operation_error(
                        operation,
                        "invalid_input",
                        "A classifier dataset CSV row has the wrong field count.",
                        context={
                            "path": str(request.input_path),
                            "source_row": source_row,
                            "expected_fields": len(header),
                            "observed_fields": len(values),
                            **error_context,
                        },
                    )
                sequence = normalize_sequence(values[sequence_index])
                if not sequence:
                    metrics["dropped_empty"] += 1
                    continue
                if request.reject_ambiguous and "X" in sequence:
                    metrics["dropped_ambiguous"] += 1
                    continue
                if len(sequence) < request.min_length:
                    metrics["dropped_too_short"] += 1
                    continue
                label = values[label_index].strip()
                if not label:
                    metrics["dropped_missing_label"] += 1
                    continue
                if request.deduplicate and sequence in seen_labels:
                    existing_label = seen_labels[sequence]
                    if existing_label != label:
                        raise operation_error(
                            operation,
                            "invalid_input",
                            "Deduplication found conflicting labels for one normalized sequence.",
                            context={
                                "path": str(request.input_path),
                                "sequence": sequence,
                                "labels": sorted([existing_label, label]),
                                **error_context,
                            },
                        )
                    metrics["deduplicated_rows"] += 1
                    continue
                if request.deduplicate:
                    seen_labels[sequence] = label
                rows.append(_ClassifierSourceRow(source_row, sequence, label))
                metrics["rows_kept"] += 1
    except OperationError:
        raise
    except (OSError, UnicodeError, csv.Error) as error:
        raise operation_error(
            operation,
            "invalid_input",
            "Unable to read the classifier dataset as UTF-8 CSV.",
            context={
                "path": str(request.input_path),
                "reason": str(error),
                **error_context,
            },
        ) from error
    if not rows:
        raise operation_error(
            operation,
            "invalid_input",
            "The classifier dataset has no usable rows after preprocessing.",
            context={
                "path": str(request.input_path),
                **error_context,
            },
        )
    return tuple(rows), metrics


def _selected_device(config: EvaluateClassifierConfiguration) -> str:
    import torch

    cuda_available = torch.cuda.is_available()
    if config.device == "cuda" and not cuda_available:
        raise operation_error(
            EVALUATE_CLASSIFIER_OPERATION,
            "invalid_resource",
            "evaluation.device requests CUDA, but CUDA is unavailable.",
            context={"field": "evaluation.device", "device": "cuda"},
        )
    selected = "cuda" if config.device == "auto" and cuda_available else config.device
    if selected == "auto":
        selected = "cpu"
    if selected == "cpu" and config.precision == "fp16":
        raise operation_error(
            EVALUATE_CLASSIFIER_OPERATION,
            "invalid_resource",
            "fp16 classifier evaluation requires CUDA.",
            context={
                "field": "evaluation.precision",
                "device": selected,
                "precision": config.precision,
            },
        )
    return selected


def _evaluate(
    config: EvaluateClassifierConfiguration,
    loaded: Any,
    rows: Tuple[_ClassifierRow, ...],
    work_directory: Path,
    selected_device: str,
) -> Dict[str, object]:
    from transformers import (
        DataCollatorWithPadding,
        PrinterCallback,
        ProgressCallback,
        Trainer,
        TrainingArguments,
    )
    from transformers.utils import logging as transformers_logging

    arguments = TrainingArguments(
        output_dir=str(work_directory),
        overwrite_output_dir=True,
        per_device_eval_batch_size=config.per_device_batch_size,
        eval_accumulation_steps=config.eval_accumulation_steps,
        dataloader_num_workers=config.dataloader_workers,
        report_to=[],
        remove_unused_columns=False,
        no_cuda=selected_device == "cpu",
        fp16=config.precision == "fp16",
        bf16=config.precision == "bf16",
        logging_strategy="no",
        save_strategy="no",
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=loaded.model,
        args=arguments,
        tokenizer=loaded.tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=loaded.tokenizer),
        compute_metrics=_classification_metrics,
    )
    trainer.remove_callback(PrinterCallback)
    trainer.remove_callback(ProgressCallback)
    previous_verbosity = transformers_logging.get_verbosity()
    transformers_logging.set_verbosity_error()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"This implementation of AdamW is deprecated.*",
                category=FutureWarning,
            )
            return dict(
                trainer.evaluate(
                    eval_dataset=_SequenceClassificationDataset(
                        rows,
                        loaded.tokenizer,
                        config.sequence_length,
                        random_crop=False,
                        seed=0,
                    )
                )
            )
    finally:
        transformers_logging.set_verbosity(previous_verbosity)


def _evaluate_classifier(
    configuration: ConfigurationSource,
) -> Dict[str, object]:
    started = time.monotonic()
    config = load_operation_config(
        configuration, expected_operation=EVALUATE_CLASSIFIER_OPERATION
    )
    if not isinstance(config, EvaluateClassifierConfiguration):
        raise RuntimeError(
            "evaluate_classifier received the wrong configuration type"
        )
    require_unowned_output_root(
        EVALUATE_CLASSIFIER_OPERATION, config.output_root
    )
    if not config.input_path.is_file():
        raise operation_error(
            EVALUATE_CLASSIFIER_OPERATION,
            "invalid_input",
            "The classifier evaluation input must be an existing regular CSV file.",
            context={"field": "input.path", "path": str(config.input_path)},
        )
    for field, path in (
        ("resources.checkpoint", config.checkpoint),
        ("resources.tokenizer_bundle", config.tokenizer_bundle),
        ("resources.model_runtime", config.model_runtime),
    ):
        if not path.is_dir():
            raise operation_error(
                EVALUATE_CLASSIFIER_OPERATION,
                "invalid_resource",
                "A declared classifier evaluation resource must be an existing directory.",
                context={"field": field, "path": str(path)},
            )
    enforce_offline_environment()
    try:
        loaded = load_thin_model_checkpoint(
            config.checkpoint, config.tokenizer_bundle, config.model_runtime
        )
    except ModelCheckpointError as error:
        raise operation_error(
            EVALUATE_CLASSIFIER_OPERATION,
            "incompatible_model",
            "The declared classifier evaluation resources are incompatible.",
            context={"reason": str(error)},
        ) from error
    if loaded.metadata["checkpoint_type"] != "sequence_classifier":
        raise operation_error(
            EVALUATE_CLASSIFIER_OPERATION,
            "incompatible_model",
            "The declared checkpoint is not a sequence classifier.",
            context={
                "checkpoint_type": loaded.metadata["checkpoint_type"],
            },
        )
    if (
        config.sequence_length > loaded.config["max_position_embeddings"]
        or config.sequence_length > loaded.tokenizer.model_max_length
    ):
        raise operation_error(
            EVALUATE_CLASSIFIER_OPERATION,
            "incompatible_model",
            "evaluation.sequence_length exceeds the declared model resources.",
            context={
                "sequence_length": config.sequence_length,
                "model_capacity": loaded.config["max_position_embeddings"],
                "tokenizer_capacity": loaded.tokenizer.model_max_length,
            },
        )
    label2id = {
        str(label): int(identifier)
        for label, identifier in loaded.metadata["label2id"].items()
    }
    source_rows, data_metrics = _read_classifier_dataset(
        _ClassifierDatasetRequest(
            input_path=config.input_path,
            sequence_column=config.sequence_column,
            label_column=config.label_column,
            min_length=config.min_length,
            reject_ambiguous=config.reject_ambiguous,
            deduplicate=False,
        ),
        operation=EVALUATE_CLASSIFIER_OPERATION,
    )
    unknown_labels = sorted(
        {row.label for row in source_rows if row.label not in label2id}
    )
    if unknown_labels:
        raise operation_error(
            EVALUATE_CLASSIFIER_OPERATION,
            "invalid_input",
            "The classifier evaluation CSV contains labels absent from the checkpoint.",
            context={
                "path": str(config.input_path),
                "unknown_labels": unknown_labels,
            },
        )
    rows = tuple(
        _ClassifierRow(
            row.source_row,
            row.sequence,
            row.label,
            label2id[row.label],
        )
        for row in source_rows
    )
    data_metrics["evaluated_rows"] = data_metrics.pop("rows_kept")
    data_metrics.pop("deduplicated_rows")
    selected_device = _selected_device(config)
    config.output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{config.output_root.name}.",
        suffix=".evaluation",
        dir=str(config.output_root.parent),
    ) as work_directory:
        try:
            evaluation = _evaluate(
                config,
                loaded,
                rows,
                Path(work_directory),
                selected_device,
            )
        except OperationError:
            raise
        except Exception as error:
            raise operation_error(
                EVALUATE_CLASSIFIER_OPERATION,
                "execution_failed",
                "Classifier evaluation failed.",
                context={"reason": str(error)},
            ) from error
    metrics: Dict[str, object] = dict(data_metrics)
    metrics.update(
        {
            "evaluation_loss": float(evaluation["eval_loss"]),
            "accuracy": float(evaluation["eval_accuracy"]),
            "macro_f1": float(evaluation["eval_f1_macro"]),
        }
    )
    result = operation_result(
        EVALUATE_CLASSIFIER_OPERATION,
        config.output_root,
        artifacts=[],
        metrics=metrics,
        details={
            "dataset": "complete_explicit_dataset",
            "sequence_column": config.sequence_column,
            "label_column": config.label_column,
            "min_length": config.min_length,
            "reject_ambiguous": config.reject_ambiguous,
            "labels": [
                label for label, _ in sorted(label2id.items(), key=lambda item: item[1])
            ],
        },
        execution={
            "device": selected_device,
            "precision": config.precision,
            "dataloader_workers": config.dataloader_workers,
            "elapsed_seconds": max(0.0, time.monotonic() - started),
            "throughput": {
                "samples_per_second": float(
                    evaluation["eval_samples_per_second"]
                )
            },
        },
    )
    staging = create_private_sibling_staging(config.output_root)
    try:
        publish_operation_output(
            EVALUATE_CLASSIFIER_OPERATION,
            staging,
            config.output_root,
            result,
        )
        return result
    finally:
        discard_private_staging(staging)


def evaluate_classifier(
    configuration: ConfigurationSource,
) -> Dict[str, object]:
    return run_python_operation(
        EVALUATE_CLASSIFIER_OPERATION, _evaluate_classifier, configuration
    )


def predict_classifier(
    configuration: ConfigurationSource,
) -> Dict[str, object]:
    return run_python_operation(
        PREDICT_CLASSIFIER_OPERATION, _predict_classifier, configuration
    )
