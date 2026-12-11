import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import AbstractSet, Any, Callable, Dict, Mapping, Optional, Tuple, Union

from .contracts import (
    EVALUATE_CLASSIFIER_OPERATION,
    PREDICT_CLASSIFIER_OPERATION,
    PREDICT_HIERARCHY_OPERATION,
    PREPARE_CORPUS_OPERATION,
    TRAIN_CLASSIFIERS_OPERATION,
    TRAIN_MLM_OPERATION,
    TRAIN_TOKENIZER_OPERATION,
    OperationError,
    operation_error,
)


ConfigurationSource = Union[str, os.PathLike, Mapping[str, Any]]
_INTERPOLATION = re.compile(r"\$\{")
_TASK_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_CANONICAL_TAXONOMY_LEVELS = (
    "domain",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
)
_TAXONOMY_LEVELS = frozenset(_CANONICAL_TAXONOMY_LEVELS)
_TAXONOMY_LEVEL_INDEX = {
    level: index for index, level in enumerate(_CANONICAL_TAXONOMY_LEVELS)
}


@dataclass(frozen=True)
class PrepareCorpusConfiguration:
    input_path: Path
    output_root: Path
    sequence_column: str
    split_key_column: str
    min_length: int
    reject_ambiguous: bool
    deduplicate: bool
    validation_ratio: float


@dataclass(frozen=True)
class TrainTokenizerConfiguration:
    input_path: Path
    output_root: Path
    vocab_size: int
    min_frequency: int
    model_max_length: int


@dataclass(frozen=True)
class TrainMlmConfiguration:
    train_path: Path
    validation_path: Path
    output_root: Path
    tokenizer_bundle: Path
    model_definition: Path
    model_runtime: Path
    sequence_length: int
    mlm_probability: float
    max_steps: int
    learning_rate: float
    weight_decay: float
    warmup_steps: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    evaluation_steps: int
    dataloader_workers: int
    seed: int
    gradient_checkpointing: bool
    device: str
    precision: str


@dataclass(frozen=True)
class ClassifierTaskConfiguration:
    declaration_index: int
    task_name: str
    taxonomy_level: str
    input_path: Path
    sequence_column: str
    label_column: str
    min_length: int
    reject_ambiguous: bool
    deduplicate: bool
    validation_ratio: float


@dataclass(frozen=True)
class TrainClassifiersConfiguration:
    tasks: Tuple[ClassifierTaskConfiguration, ...]
    output_root: Path
    base_checkpoint: Path
    tokenizer_bundle: Path
    model_runtime: Path
    sequence_length: int
    requested_max_steps: int
    learning_rate: float
    weight_decay: float
    warmup_steps: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    eval_accumulation_steps: int
    gradient_accumulation_steps: int
    evaluation_steps: int
    dataloader_workers: int
    seed: int
    gradient_checkpointing: bool
    early_stopping_patience: int
    early_stopping_minimum_improvement: float
    training_loss_threshold: float
    device: str
    precision: str


@dataclass(frozen=True)
class EvaluateClassifierConfiguration:
    input_path: Path
    output_root: Path
    checkpoint: Path
    tokenizer_bundle: Path
    model_runtime: Path
    sequence_column: str
    label_column: str
    min_length: int
    reject_ambiguous: bool
    sequence_length: int
    per_device_batch_size: int
    eval_accumulation_steps: int
    dataloader_workers: int
    device: str
    precision: str


@dataclass(frozen=True)
class PredictClassifierConfiguration:
    input_path: Path
    output_root: Path
    checkpoint: Path
    tokenizer_bundle: Path
    model_runtime: Path
    sequence_column: str
    min_length: int
    reject_ambiguous: bool
    include_logits: bool
    per_device_batch_size: int
    dataloader_workers: int
    device: str
    precision: str


@dataclass(frozen=True)
class PredictHierarchyConfiguration:
    input_path: Path
    output_root: Path
    router_checkpoint: Path
    model_root: Path
    taxonomy_tree: Path
    tokenizer_bundle: Path
    model_runtime: Path
    sequence_column: str
    min_length: int
    reject_ambiguous: bool
    mode: str
    confidence_threshold: float
    per_device_batch_size: int
    dataloader_workers: int
    device: str
    precision: str


OperationConfiguration = Union[
    EvaluateClassifierConfiguration,
    PredictClassifierConfiguration,
    PredictHierarchyConfiguration,
    TrainClassifiersConfiguration,
    PrepareCorpusConfiguration,
    TrainMlmConfiguration,
    TrainTokenizerConfiguration,
]


def _configuration_failure(
    operation: str, message: str, **context: Any
) -> OperationError:
    return operation_error(
        operation,
        "invalid_configuration",
        message,
        context=context,
    )


def _resolve_operation_path(
    operation: str, base_dir: Path, value: Any, field: str
) -> Path:
    return _operation_path(operation, base_dir, value, field).resolve()


def _operation_path(
    operation: str, base_dir: Path, value: Any, field: str
) -> Path:
    if not isinstance(value, (str, os.PathLike)) or (
        isinstance(value, str) and not value.strip()
    ):
        raise _configuration_failure(
            operation,
            f"{field} must be a non-empty path.", field=field
        )
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path


def _resolve_prediction_input_path(
    operation: str, base_dir: Path, value: Any, field: str
) -> Path:
    path = _operation_path(operation, base_dir, value, field)
    return Path(os.path.abspath(os.fspath(path)))


def _load_plain_yaml(path: Path, operation: str) -> Mapping[str, Any]:
    try:
        import yaml

        class UniqueKeyLoader(yaml.SafeLoader):
            pass

        def construct_unique_mapping(loader, node, deep=False):
            loader.flatten_mapping(node)
            mapping = {}
            for key_node, value_node in node.value:
                key = loader.construct_object(key_node, deep=deep)
                if key in mapping:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate key {key!r}",
                        key_node.start_mark,
                    )
                mapping[key] = loader.construct_object(value_node, deep=deep)
            return mapping

        UniqueKeyLoader.add_constructor(
            yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
            construct_unique_mapping,
        )
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.load(handle, Loader=UniqueKeyLoader)
    except (OSError, UnicodeError) as error:
        raise _configuration_failure(
            operation,
            "Unable to read the operation configuration.",
            path=str(path),
            reason=str(error),
        ) from error
    except Exception as error:
        if error.__class__.__module__.startswith("yaml"):
            raise _configuration_failure(
                operation,
                "The operation configuration is not valid plain YAML.",
                path=str(path),
                reason=str(error),
            ) from error
        raise
    if not isinstance(loaded, Mapping):
        raise _configuration_failure(
            operation,
            "The operation configuration root must be a mapping.", path=str(path)
        )
    return loaded


def _reject_interpolation(
    value: Any, operation: str, field: str = "configuration"
) -> None:
    if isinstance(value, str) and _INTERPOLATION.search(value):
        raise _configuration_failure(
            operation,
            "Interpolation is not permitted in an Operation Configuration.",
            field=field,
        )
    if isinstance(value, Mapping):
        for key, child in value.items():
            _reject_interpolation(child, operation, f"{field}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_interpolation(child, operation, f"{field}[{index}]")


def _require_mapping(
    value: Any, operation: str, field: str
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _configuration_failure(
            operation, f"{field} must be a mapping.", field=field
        )
    return value


def _require_exact_fields(
    mapping: Mapping[str, Any],
    expected: AbstractSet[str],
    operation: str,
    field: str,
) -> None:
    invalid_keys = sorted(
        repr(name) for name in mapping if not isinstance(name, str)
    )
    if invalid_keys:
        raise _configuration_failure(
            operation,
            f"{field} contains non-string field names: {invalid_keys}.",
            field=field,
            invalid_keys=invalid_keys,
        )
    names = set(mapping)
    missing = sorted(expected - names)
    unknown = sorted(names - expected)
    if missing:
        raise _configuration_failure(
            operation,
            f"{field} is missing required fields: {missing}.",
            field=field,
            missing=missing,
        )
    if unknown:
        raise _configuration_failure(
            operation,
            f"{field} contains unknown fields: {unknown}.",
            field=field,
            unknown=unknown,
        )


def _require_integer_fields(
    mapping: Mapping[str, Any],
    minimums: Mapping[str, int],
    operation: str,
    block: str,
    *,
    exclusive_maximums: Optional[Mapping[str, int]] = None,
) -> Dict[str, int]:
    maximums = exclusive_maximums or {}
    values: Dict[str, int] = {}
    for name, minimum in minimums.items():
        value = mapping[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
            or (name in maximums and value >= maximums[name])
        ):
            raise _configuration_failure(
                operation,
                f"{block}.{name} is outside its supported integer range.",
                field=f"{block}.{name}",
            )
        values[name] = value
    return values


def _require_device_and_precision(
    mapping: Mapping[str, Any], operation: str, block: str
) -> Tuple[str, str]:
    device = mapping["device"]
    if not isinstance(device, str) or device not in {"auto", "cpu", "cuda"}:
        raise _configuration_failure(
            operation,
            f"{block}.device must be auto, cpu, or cuda.",
            field=f"{block}.device",
        )
    precision = mapping["precision"]
    if not isinstance(precision, str) or precision not in {
        "fp32",
        "fp16",
        "bf16",
    }:
        raise _configuration_failure(
            operation,
            f"{block}.precision must be fp32, fp16, or bf16.",
            field=f"{block}.precision",
        )
    return device, precision


def _parse_train_tokenizer_configuration(
    raw: Mapping[str, Any],
    base_dir: Path,
    input_config: Mapping[str, Any],
    output_config: Mapping[str, Any],
) -> TrainTokenizerConfiguration:
    operation = TRAIN_TOKENIZER_OPERATION
    tokenizer_config = _require_mapping(
        raw["tokenizer"], operation, "tokenizer"
    )
    _require_exact_fields(input_config, {"path"}, operation, "input")
    _require_exact_fields(
        tokenizer_config,
        {"vocab_size", "min_frequency", "model_max_length"},
        operation,
        "tokenizer",
    )
    vocab_size = tokenizer_config["vocab_size"]
    min_frequency = tokenizer_config["min_frequency"]
    model_max_length = tokenizer_config["model_max_length"]
    for name, value, minimum in (
        ("vocab_size", vocab_size, 10),
        ("min_frequency", min_frequency, 0),
        ("model_max_length", model_max_length, 1),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
        ):
            raise _configuration_failure(
                operation,
                (
                    f"tokenizer.{name} must be an integer greater than or "
                    f"equal to {minimum}."
                ),
                field=f"tokenizer.{name}",
            )
    return TrainTokenizerConfiguration(
        input_path=_resolve_operation_path(
            operation, base_dir, input_config["path"], "input.path"
        ),
        output_root=_resolve_operation_path(
            operation, base_dir, output_config["root"], "output.root"
        ),
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        model_max_length=model_max_length,
    )


def _parse_prepare_corpus_configuration(
    raw: Mapping[str, Any],
    base_dir: Path,
    input_config: Mapping[str, Any],
    output_config: Mapping[str, Any],
) -> PrepareCorpusConfiguration:
    operation = PREPARE_CORPUS_OPERATION
    preparation = _require_mapping(raw["preparation"], operation, "preparation")
    _require_exact_fields(
        input_config,
        {"path", "sequence_column", "split_key_column"},
        operation,
        "input",
    )
    _require_exact_fields(
        preparation,
        {"min_length", "reject_ambiguous", "deduplicate", "validation_ratio"},
        operation,
        "preparation",
    )

    sequence_column = input_config["sequence_column"]
    if not isinstance(sequence_column, str) or not sequence_column.strip():
        raise _configuration_failure(
            operation,
            "input.sequence_column must be a non-empty string.",
            field="input.sequence_column",
        )
    split_key_column = input_config["split_key_column"]
    if not isinstance(split_key_column, str) or not split_key_column.strip():
        raise _configuration_failure(
            operation,
            "input.split_key_column must be a non-empty string.",
            field="input.split_key_column",
        )
    if split_key_column == sequence_column:
        raise _configuration_failure(
            operation,
            "input.split_key_column must differ from input.sequence_column.",
            field="input.split_key_column",
        )
    min_length = preparation["min_length"]
    if (
        isinstance(min_length, bool)
        or not isinstance(min_length, int)
        or min_length < 0
    ):
        raise _configuration_failure(
            operation,
            "preparation.min_length must be a non-negative integer.",
            field="preparation.min_length",
        )
    for name in ("reject_ambiguous", "deduplicate"):
        if not isinstance(preparation[name], bool):
            raise _configuration_failure(
                operation,
                f"preparation.{name} must be boolean.",
                field=f"preparation.{name}",
            )
    validation_ratio = preparation["validation_ratio"]
    if (
        isinstance(validation_ratio, bool)
        or not isinstance(validation_ratio, (int, float))
        or not 0.0 <= float(validation_ratio) <= 1.0
    ):
        raise _configuration_failure(
            operation,
            "preparation.validation_ratio must be a number in [0, 1].",
            field="preparation.validation_ratio",
        )

    return PrepareCorpusConfiguration(
        input_path=_resolve_operation_path(
            operation, base_dir, input_config["path"], "input.path"
        ),
        output_root=_resolve_operation_path(
            operation, base_dir, output_config["root"], "output.root"
        ),
        sequence_column=sequence_column,
        split_key_column=split_key_column,
        min_length=min_length,
        reject_ambiguous=preparation["reject_ambiguous"],
        deduplicate=preparation["deduplicate"],
        validation_ratio=float(validation_ratio),
    )


def _parse_train_mlm_configuration(
    raw: Mapping[str, Any],
    base_dir: Path,
    input_config: Mapping[str, Any],
    output_config: Mapping[str, Any],
) -> OperationConfiguration:
    operation = TRAIN_MLM_OPERATION
    resources = _require_mapping(raw["resources"], operation, "resources")
    training = _require_mapping(raw["training"], operation, "training")
    _require_exact_fields(
        input_config, {"train", "validation"}, operation, "input"
    )
    _require_exact_fields(
        resources,
        {"tokenizer_bundle", "model_definition", "model_runtime"},
        operation,
        "resources",
    )
    _require_exact_fields(
        training,
        {
            "sequence_length",
            "mlm_probability",
            "max_steps",
            "learning_rate",
            "weight_decay",
            "warmup_steps",
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "evaluation_steps",
            "dataloader_workers",
            "seed",
            "gradient_checkpointing",
            "device",
            "precision",
        },
        operation,
        "training",
    )

    integer_minimums = {
        "sequence_length": 3,
        "max_steps": 1,
        "warmup_steps": 0,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "evaluation_steps": 1,
        "dataloader_workers": 0,
        "seed": 0,
    }
    integers = _require_integer_fields(
        training, integer_minimums, operation, "training"
    )
    if integers["warmup_steps"] > integers["max_steps"]:
        raise _configuration_failure(
            operation,
            "training.warmup_steps cannot exceed training.max_steps.",
            field="training.warmup_steps",
        )
    if integers["evaluation_steps"] > integers["max_steps"]:
        raise _configuration_failure(
            operation,
            "training.evaluation_steps cannot exceed training.max_steps.",
            field="training.evaluation_steps",
        )

    numeric_ranges = {
        "mlm_probability": (0.0, 1.0, False),
        "learning_rate": (0.0, None, False),
        "weight_decay": (0.0, None, True),
    }
    numbers: Dict[str, float] = {}
    for name, (minimum, maximum, include_minimum) in numeric_ranges.items():
        value = training[name]
        valid_number = (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
        )
        numeric_value = float(value) if valid_number else float("nan")
        valid_minimum = (
            numeric_value >= minimum
            if include_minimum
            else numeric_value > minimum
        )
        if (
            not valid_number
            or not valid_minimum
            or (maximum is not None and numeric_value >= maximum)
        ):
            raise _configuration_failure(
                operation,
                f"training.{name} is outside its supported range.",
                field=f"training.{name}",
            )
        numbers[name] = numeric_value

    gradient_checkpointing = training["gradient_checkpointing"]
    if not isinstance(gradient_checkpointing, bool):
        raise _configuration_failure(
            operation,
            "training.gradient_checkpointing must be boolean.",
            field="training.gradient_checkpointing",
        )
    device, precision = _require_device_and_precision(
        training, operation, "training"
    )

    return TrainMlmConfiguration(
        train_path=_resolve_operation_path(
            operation, base_dir, input_config["train"], "input.train"
        ),
        validation_path=_resolve_operation_path(
            operation,
            base_dir,
            input_config["validation"],
            "input.validation",
        ),
        output_root=_resolve_operation_path(
            operation, base_dir, output_config["root"], "output.root"
        ),
        tokenizer_bundle=_resolve_operation_path(
            operation,
            base_dir,
            resources["tokenizer_bundle"],
            "resources.tokenizer_bundle",
        ),
        model_definition=_resolve_operation_path(
            operation,
            base_dir,
            resources["model_definition"],
            "resources.model_definition",
        ),
        model_runtime=_resolve_operation_path(
            operation,
            base_dir,
            resources["model_runtime"],
            "resources.model_runtime",
        ),
        sequence_length=integers["sequence_length"],
        mlm_probability=numbers["mlm_probability"],
        max_steps=integers["max_steps"],
        learning_rate=numbers["learning_rate"],
        weight_decay=numbers["weight_decay"],
        warmup_steps=integers["warmup_steps"],
        per_device_train_batch_size=integers[
            "per_device_train_batch_size"
        ],
        per_device_eval_batch_size=integers[
            "per_device_eval_batch_size"
        ],
        gradient_accumulation_steps=integers[
            "gradient_accumulation_steps"
        ],
        evaluation_steps=integers["evaluation_steps"],
        dataloader_workers=integers["dataloader_workers"],
        seed=integers["seed"],
        gradient_checkpointing=gradient_checkpointing,
        device=str(device),
        precision=str(precision),
    )


def _parse_train_classifiers_configuration(
    raw: Mapping[str, Any],
    base_dir: Path,
    input_config: Mapping[str, Any],
    output_config: Mapping[str, Any],
) -> OperationConfiguration:
    operation = TRAIN_CLASSIFIERS_OPERATION
    resources = _require_mapping(raw["resources"], operation, "resources")
    declared_training = _require_mapping(
        raw["training"], operation, "training"
    )
    _require_exact_fields(input_config, {"tasks"}, operation, "input")
    _require_exact_fields(
        resources,
        {"base_checkpoint", "tokenizer_bundle", "model_runtime"},
        operation,
        "resources",
    )
    training_fields = {
        "sequence_length",
        "requested_max_steps",
        "learning_rate",
        "weight_decay",
        "warmup_steps",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "eval_accumulation_steps",
        "gradient_accumulation_steps",
        "evaluation_steps",
        "dataloader_workers",
        "seed",
        "gradient_checkpointing",
        "early_stopping_patience",
        "early_stopping_minimum_improvement",
        "training_loss_threshold",
        "device",
        "precision",
    }
    training = dict(declared_training)
    training.setdefault("eval_accumulation_steps", 100)
    _require_exact_fields(training, training_fields, operation, "training")
    raw_tasks = input_config["tasks"]
    if not isinstance(raw_tasks, (list, tuple)) or not raw_tasks:
        raise _configuration_failure(
            operation,
            "input.tasks must contain one or more Classifier Tasks.",
            field="input.tasks",
        )
    task_fields = {
        "task_name",
        "taxonomy_level",
        "path",
        "sequence_column",
        "label_column",
        "min_length",
        "reject_ambiguous",
        "deduplicate",
        "validation_ratio",
    }
    tasks = []
    for index, raw_task in enumerate(raw_tasks):
        field = f"input.tasks[{index}]"
        task = _require_mapping(raw_task, operation, field)
        _require_exact_fields(task, task_fields, operation, field)
        task_name = task["task_name"]
        if (
            not isinstance(task_name, str)
            or len(task_name) > 255
            or _TASK_NAME.fullmatch(task_name) is None
        ):
            raise _configuration_failure(
                operation,
                "Classifier Task names must be lowercase filesystem-safe slugs.",
                field=f"{field}.task_name",
            )
        taxonomy_level = task["taxonomy_level"]
        if (
            not isinstance(taxonomy_level, str)
            or taxonomy_level not in _TAXONOMY_LEVELS
        ):
            raise _configuration_failure(
                operation,
                "Classifier Tasks require a supported Taxonomy Level.",
                field=f"{field}.taxonomy_level",
            )
        sequence_column = task["sequence_column"]
        if not isinstance(sequence_column, str) or not sequence_column.strip():
            raise _configuration_failure(
                operation,
                "Classifier Task sequence_column must be a non-empty string.",
                field=f"{field}.sequence_column",
            )
        label_column = task["label_column"]
        if not isinstance(label_column, str) or not label_column.strip():
            raise _configuration_failure(
                operation,
                "Classifier Task label_column must be a non-empty string.",
                field=f"{field}.label_column",
            )
        if label_column == sequence_column:
            raise _configuration_failure(
                operation,
                "Classifier Task label_column must differ from sequence_column.",
                field=f"{field}.label_column",
            )
        min_length = task["min_length"]
        if (
            isinstance(min_length, bool)
            or not isinstance(min_length, int)
            or min_length < 0
        ):
            raise _configuration_failure(
                operation,
                "Classifier Task min_length must be a non-negative integer.",
                field=f"{field}.min_length",
            )
        for name in ("reject_ambiguous", "deduplicate"):
            if not isinstance(task[name], bool):
                raise _configuration_failure(
                    operation,
                    f"Classifier Task {name} must be boolean.",
                    field=f"{field}.{name}",
                )
        validation_ratio = task["validation_ratio"]
        if (
            isinstance(validation_ratio, bool)
            or not isinstance(validation_ratio, (int, float))
            or not math.isfinite(float(validation_ratio))
            or not 0.0 < float(validation_ratio) < 1.0
        ):
            raise _configuration_failure(
                operation,
                "Classifier Task validation_ratio must be a finite number in (0, 1).",
                field=f"{field}.validation_ratio",
            )
        tasks.append(
            ClassifierTaskConfiguration(
                declaration_index=index,
                task_name=task_name,
                taxonomy_level=taxonomy_level,
                input_path=_resolve_operation_path(
                    operation, base_dir, task["path"], f"{field}.path"
                ),
                sequence_column=sequence_column,
                label_column=label_column,
                min_length=min_length,
                reject_ambiguous=task["reject_ambiguous"],
                deduplicate=task["deduplicate"],
                validation_ratio=float(validation_ratio),
            )
        )
    seen_task_identities = set()
    for task in tasks:
        identity = (task.taxonomy_level, task.task_name)
        if identity in seen_task_identities:
            raise _configuration_failure(
                operation,
                "Task Name must be unique within its Taxonomy Level.",
                field=f"input.tasks[{task.declaration_index}]",
                task_name=task.task_name,
                taxonomy_level=task.taxonomy_level,
            )
        seen_task_identities.add(identity)
    tasks.sort(
        key=lambda task: _TAXONOMY_LEVEL_INDEX[task.taxonomy_level]
    )
    integer_minimums = {
        "sequence_length": 3,
        "requested_max_steps": 1,
        "warmup_steps": 0,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "eval_accumulation_steps": 1,
        "gradient_accumulation_steps": 1,
        "evaluation_steps": 1,
        "dataloader_workers": 0,
        "seed": 0,
        "early_stopping_patience": 1,
    }
    integers = _require_integer_fields(
        training,
        integer_minimums,
        operation,
        "training",
        exclusive_maximums={"seed": 2**32},
    )
    numeric_ranges = {
        "learning_rate": (0.0, None, False),
        "weight_decay": (0.0, None, True),
        "early_stopping_minimum_improvement": (0.0, 1.0, True),
        "training_loss_threshold": (0.0, None, False),
    }
    numbers: Dict[str, float] = {}
    for name, (minimum, maximum, include_minimum) in numeric_ranges.items():
        value = training[name]
        valid_number = (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
        )
        number = float(value) if valid_number else float("nan")
        minimum_ok = number >= minimum if include_minimum else number > minimum
        if (
            not valid_number
            or not minimum_ok
            or (maximum is not None and number > maximum)
        ):
            raise _configuration_failure(
                operation,
                f"training.{name} is outside its supported range.",
                field=f"training.{name}",
            )
        numbers[name] = number
    gradient_checkpointing = training["gradient_checkpointing"]
    if not isinstance(gradient_checkpointing, bool):
        raise _configuration_failure(
            operation,
            "training.gradient_checkpointing must be boolean.",
            field="training.gradient_checkpointing",
        )
    device, precision = _require_device_and_precision(
        training, operation, "training"
    )
    return TrainClassifiersConfiguration(
        tasks=tuple(tasks),
        output_root=_resolve_operation_path(
            operation, base_dir, output_config["root"], "output.root"
        ),
        base_checkpoint=_resolve_operation_path(
            operation,
            base_dir,
            resources["base_checkpoint"],
            "resources.base_checkpoint",
        ),
        tokenizer_bundle=_resolve_operation_path(
            operation,
            base_dir,
            resources["tokenizer_bundle"],
            "resources.tokenizer_bundle",
        ),
        model_runtime=_resolve_operation_path(
            operation,
            base_dir,
            resources["model_runtime"],
            "resources.model_runtime",
        ),
        sequence_length=integers["sequence_length"],
        requested_max_steps=integers["requested_max_steps"],
        learning_rate=numbers["learning_rate"],
        weight_decay=numbers["weight_decay"],
        warmup_steps=integers["warmup_steps"],
        per_device_train_batch_size=integers[
            "per_device_train_batch_size"
        ],
        per_device_eval_batch_size=integers[
            "per_device_eval_batch_size"
        ],
        eval_accumulation_steps=integers["eval_accumulation_steps"],
        gradient_accumulation_steps=integers[
            "gradient_accumulation_steps"
        ],
        evaluation_steps=integers["evaluation_steps"],
        dataloader_workers=integers["dataloader_workers"],
        seed=integers["seed"],
        gradient_checkpointing=gradient_checkpointing,
        early_stopping_patience=integers["early_stopping_patience"],
        early_stopping_minimum_improvement=numbers[
            "early_stopping_minimum_improvement"
        ],
        training_loss_threshold=numbers["training_loss_threshold"],
        device=device,
        precision=precision,
    )


def _parse_evaluate_classifier_configuration(
    raw: Mapping[str, Any],
    base_dir: Path,
    input_config: Mapping[str, Any],
    output_config: Mapping[str, Any],
) -> OperationConfiguration:
    operation = EVALUATE_CLASSIFIER_OPERATION
    resources = _require_mapping(raw["resources"], operation, "resources")
    evaluation = _require_mapping(
        raw["evaluation"], operation, "evaluation"
    )
    _require_exact_fields(
        input_config,
        {
            "path",
            "sequence_column",
            "label_column",
            "min_length",
            "reject_ambiguous",
        },
        operation,
        "input",
    )
    _require_exact_fields(
        resources,
        {"checkpoint", "tokenizer_bundle", "model_runtime"},
        operation,
        "resources",
    )
    _require_exact_fields(
        evaluation,
        {
            "sequence_length",
            "per_device_batch_size",
            "eval_accumulation_steps",
            "dataloader_workers",
            "device",
            "precision",
        },
        operation,
        "evaluation",
    )
    sequence_column = input_config["sequence_column"]
    label_column = input_config["label_column"]
    for name, value in (
        ("sequence_column", sequence_column),
        ("label_column", label_column),
    ):
        if not isinstance(value, str) or not value.strip():
            raise _configuration_failure(
                operation,
                f"input.{name} must be a non-empty string.",
                field=f"input.{name}",
            )
    if sequence_column == label_column:
        raise _configuration_failure(
            operation,
            "input.label_column must differ from input.sequence_column.",
            field="input.label_column",
        )
    min_length = input_config["min_length"]
    if (
        isinstance(min_length, bool)
        or not isinstance(min_length, int)
        or min_length < 0
    ):
        raise _configuration_failure(
            operation,
            "input.min_length must be a non-negative integer.",
            field="input.min_length",
        )
    reject_ambiguous = input_config["reject_ambiguous"]
    if not isinstance(reject_ambiguous, bool):
        raise _configuration_failure(
            operation,
            "input.reject_ambiguous must be boolean.",
            field="input.reject_ambiguous",
        )
    integer_minimums = {
        "sequence_length": 3,
        "per_device_batch_size": 1,
        "eval_accumulation_steps": 1,
        "dataloader_workers": 0,
    }
    integers = _require_integer_fields(
        evaluation, integer_minimums, operation, "evaluation"
    )
    device, precision = _require_device_and_precision(
        evaluation, operation, "evaluation"
    )
    return EvaluateClassifierConfiguration(
        input_path=_resolve_operation_path(
            operation, base_dir, input_config["path"], "input.path"
        ),
        output_root=_resolve_operation_path(
            operation, base_dir, output_config["root"], "output.root"
        ),
        checkpoint=_resolve_operation_path(
            operation,
            base_dir,
            resources["checkpoint"],
            "resources.checkpoint",
        ),
        tokenizer_bundle=_resolve_operation_path(
            operation,
            base_dir,
            resources["tokenizer_bundle"],
            "resources.tokenizer_bundle",
        ),
        model_runtime=_resolve_operation_path(
            operation,
            base_dir,
            resources["model_runtime"],
            "resources.model_runtime",
        ),
        sequence_column=sequence_column,
        label_column=label_column,
        min_length=min_length,
        reject_ambiguous=reject_ambiguous,
        sequence_length=integers["sequence_length"],
        per_device_batch_size=integers["per_device_batch_size"],
        eval_accumulation_steps=integers["eval_accumulation_steps"],
        dataloader_workers=integers["dataloader_workers"],
        device=device,
        precision=precision,
    )


def _require_prediction_input_contract(
    input_config: Mapping[str, Any], operation: str
) -> Tuple[str, int, bool]:
    _require_exact_fields(
        input_config,
        {"path", "sequence_column", "min_length", "reject_ambiguous"},
        operation,
        "input",
    )
    sequence_column = input_config["sequence_column"]
    if not isinstance(sequence_column, str) or not sequence_column.strip():
        raise _configuration_failure(
            operation,
            "input.sequence_column must be a non-empty string.",
            field="input.sequence_column",
        )
    min_length = input_config["min_length"]
    if (
        isinstance(min_length, bool)
        or not isinstance(min_length, int)
        or min_length < 0
    ):
        raise _configuration_failure(
            operation,
            "input.min_length must be a non-negative integer.",
            field="input.min_length",
        )
    reject_ambiguous = input_config["reject_ambiguous"]
    if not isinstance(reject_ambiguous, bool):
        raise _configuration_failure(
            operation,
            "input.reject_ambiguous must be boolean.",
            field="input.reject_ambiguous",
        )
    return sequence_column, min_length, reject_ambiguous


def _require_prediction_execution_contract(
    prediction: Mapping[str, Any],
    operation: str,
    *,
    required_fields: AbstractSet[str] = frozenset(),
    optional_fields: AbstractSet[str] = frozenset(),
) -> Tuple[Dict[str, int], str, str]:
    common_fields = {
        "per_device_batch_size",
        "dataloader_workers",
        "device",
        "precision",
    }
    present_optional_fields = set(prediction) & set(optional_fields)
    _require_exact_fields(
        prediction,
        common_fields | set(required_fields) | present_optional_fields,
        operation,
        "prediction",
    )
    integers = _require_integer_fields(
        prediction,
        {"per_device_batch_size": 1, "dataloader_workers": 0},
        operation,
        "prediction",
    )
    device, precision = _require_device_and_precision(
        prediction, operation, "prediction"
    )
    return integers, device, precision


def _parse_predict_classifier_configuration(
    raw: Mapping[str, Any],
    base_dir: Path,
    input_config: Mapping[str, Any],
    output_config: Mapping[str, Any],
) -> OperationConfiguration:
    operation = PREDICT_CLASSIFIER_OPERATION
    resources = _require_mapping(raw["resources"], operation, "resources")
    prediction = _require_mapping(raw["prediction"], operation, "prediction")
    _require_exact_fields(
        resources,
        {"checkpoint", "tokenizer_bundle", "model_runtime"},
        operation,
        "resources",
    )
    sequence_column, min_length, reject_ambiguous = (
        _require_prediction_input_contract(input_config, operation)
    )
    include_logits = prediction.get("include_logits", False)
    if not isinstance(include_logits, bool):
        raise _configuration_failure(
            operation,
            "prediction.include_logits must be boolean.",
            field="prediction.include_logits",
        )
    integers, device, precision = _require_prediction_execution_contract(
        prediction,
        operation,
        optional_fields={"include_logits"},
    )
    return PredictClassifierConfiguration(
        input_path=_resolve_prediction_input_path(
            operation, base_dir, input_config["path"], "input.path"
        ),
        output_root=_resolve_operation_path(
            operation, base_dir, output_config["root"], "output.root"
        ),
        checkpoint=_resolve_operation_path(
            operation,
            base_dir,
            resources["checkpoint"],
            "resources.checkpoint",
        ),
        tokenizer_bundle=_resolve_operation_path(
            operation,
            base_dir,
            resources["tokenizer_bundle"],
            "resources.tokenizer_bundle",
        ),
        model_runtime=_resolve_operation_path(
            operation,
            base_dir,
            resources["model_runtime"],
            "resources.model_runtime",
        ),
        sequence_column=sequence_column,
        min_length=min_length,
        reject_ambiguous=reject_ambiguous,
        include_logits=include_logits,
        per_device_batch_size=integers["per_device_batch_size"],
        dataloader_workers=integers["dataloader_workers"],
        device=device,
        precision=precision,
    )


def _parse_predict_hierarchy_configuration(
    raw: Mapping[str, Any],
    base_dir: Path,
    input_config: Mapping[str, Any],
    output_config: Mapping[str, Any],
) -> OperationConfiguration:
    operation = PREDICT_HIERARCHY_OPERATION
    resources = _require_mapping(raw["resources"], operation, "resources")
    prediction = _require_mapping(raw["prediction"], operation, "prediction")
    _require_exact_fields(
        resources,
        {
            "router_checkpoint",
            "model_root",
            "taxonomy_tree",
            "tokenizer_bundle",
            "model_runtime",
        },
        operation,
        "resources",
    )
    sequence_column, min_length, reject_ambiguous = (
        _require_prediction_input_contract(input_config, operation)
    )
    integers, device, precision = _require_prediction_execution_contract(
        prediction,
        operation,
        required_fields={"confidence_threshold"},
        optional_fields={"mode"},
    )
    mode = prediction.get("mode", "standard")
    if not isinstance(mode, str) or mode not in {
        "fast",
        "standard",
        "full",
    }:
        raise _configuration_failure(
            operation,
            "prediction.mode must be fast, standard, or full for this "
            "operation version.",
            field="prediction.mode",
        )
    confidence_threshold = prediction["confidence_threshold"]
    if (
        isinstance(confidence_threshold, bool)
        or not isinstance(confidence_threshold, (int, float))
        or not math.isfinite(confidence_threshold)
        or not 0 <= confidence_threshold <= 1
    ):
        raise _configuration_failure(
            operation,
            "prediction.confidence_threshold must be finite and in [0, 1].",
            field="prediction.confidence_threshold",
        )
    return PredictHierarchyConfiguration(
        input_path=_resolve_prediction_input_path(
            operation, base_dir, input_config["path"], "input.path"
        ),
        output_root=_resolve_operation_path(
            operation, base_dir, output_config["root"], "output.root"
        ),
        router_checkpoint=_resolve_operation_path(
            operation,
            base_dir,
            resources["router_checkpoint"],
            "resources.router_checkpoint",
        ),
        model_root=_resolve_operation_path(
            operation,
            base_dir,
            resources["model_root"],
            "resources.model_root",
        ),
        taxonomy_tree=_resolve_operation_path(
            operation,
            base_dir,
            resources["taxonomy_tree"],
            "resources.taxonomy_tree",
        ),
        tokenizer_bundle=_resolve_operation_path(
            operation,
            base_dir,
            resources["tokenizer_bundle"],
            "resources.tokenizer_bundle",
        ),
        model_runtime=_resolve_operation_path(
            operation,
            base_dir,
            resources["model_runtime"],
            "resources.model_runtime",
        ),
        sequence_column=sequence_column,
        min_length=min_length,
        reject_ambiguous=reject_ambiguous,
        mode=mode,
        confidence_threshold=float(confidence_threshold),
        per_device_batch_size=integers["per_device_batch_size"],
        dataloader_workers=integers["dataloader_workers"],
        device=device,
        precision=precision,
    )


OperationConfigurationParser = Callable[
    [Mapping[str, Any], Path, Mapping[str, Any], Mapping[str, Any]],
    OperationConfiguration,
]


@dataclass(frozen=True)
class _OperationSchema:
    operation_block: str
    parse: OperationConfigurationParser
    additional_root_fields: AbstractSet[str] = frozenset()


_COMMON_ROOT_FIELDS = {"schema_version", "operation", "input", "output"}
_OPERATION_SCHEMAS = {
    PREPARE_CORPUS_OPERATION: _OperationSchema(
        "preparation", _parse_prepare_corpus_configuration
    ),
    TRAIN_TOKENIZER_OPERATION: _OperationSchema(
        "tokenizer", _parse_train_tokenizer_configuration
    ),
    TRAIN_MLM_OPERATION: _OperationSchema(
        "training",
        _parse_train_mlm_configuration,
        frozenset({"resources"}),
    ),
    TRAIN_CLASSIFIERS_OPERATION: _OperationSchema(
        "training",
        _parse_train_classifiers_configuration,
        frozenset({"resources"}),
    ),
    EVALUATE_CLASSIFIER_OPERATION: _OperationSchema(
        "evaluation",
        _parse_evaluate_classifier_configuration,
        frozenset({"resources"}),
    ),
    PREDICT_CLASSIFIER_OPERATION: _OperationSchema(
        "prediction",
        _parse_predict_classifier_configuration,
        frozenset({"resources"}),
    ),
    PREDICT_HIERARCHY_OPERATION: _OperationSchema(
        "prediction",
        _parse_predict_hierarchy_configuration,
        frozenset({"resources"}),
    ),
}


def load_operation_config(
    source: ConfigurationSource, *, expected_operation: str
) -> OperationConfiguration:
    if isinstance(source, Mapping):
        raw = source
        base_dir = Path.cwd()
    elif isinstance(source, (str, os.PathLike)):
        config_path = Path(source).expanduser().resolve()
        raw = _load_plain_yaml(config_path, expected_operation)
        base_dir = config_path.parent
    else:
        raise _configuration_failure(
            expected_operation,
            "Configuration must be a mapping or a YAML path.",
            received_type=type(source).__name__,
        )

    _reject_interpolation(raw, expected_operation)
    schema = _OPERATION_SCHEMAS.get(expected_operation)
    if schema is None:
        raise _configuration_failure(
            expected_operation,
            "This operation schema is not implemented yet.",
            operation=expected_operation,
        )
    _require_exact_fields(
        raw,
        _COMMON_ROOT_FIELDS
        | {schema.operation_block}
        | set(schema.additional_root_fields),
        expected_operation,
        "configuration",
    )
    if type(raw["schema_version"]) is not int or raw["schema_version"] != 2:
        raise _configuration_failure(
            expected_operation,
            "schema_version must be the integer 2.", field="schema_version"
        )
    if raw["operation"] != expected_operation:
        mismatch_context = {
            "field": "operation",
            "expected": expected_operation,
            "observed": raw["operation"],
        }
        if not isinstance(raw["operation"], str):
            mismatch_context["observed_type"] = type(raw["operation"]).__name__
        raise _configuration_failure(
            expected_operation,
            f"operation must be {expected_operation!r}.",
            **mismatch_context,
        )
    input_config = _require_mapping(raw["input"], expected_operation, "input")
    output_config = _require_mapping(raw["output"], expected_operation, "output")
    _require_exact_fields(
        output_config, {"root"}, expected_operation, "output"
    )
    return schema.parse(raw, base_dir, input_config, output_config)
