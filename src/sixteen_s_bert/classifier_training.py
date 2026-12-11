import errno
import json
import math
import os
import shutil
import sys
import tempfile
import time
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from ._distributed_operation import (
    DistributedOperationContext,
    close_distributed_context,
    coordinated_phase,
    create_distributed_context,
    gathered_values,
    rank_zero_phase,
    start_process_group,
)
from ._publication import (
    create_private_sibling_staging,
    discard_private_staging,
    publish_directory_no_replace,
)
from .classifier import (
    _ClassifierDatasetRequest,
    _ClassifierRow,
    _SequenceClassificationDataset,
    _classification_metrics,
    _read_classifier_dataset,
)
from .config import (
    ClassifierTaskConfiguration,
    ConfigurationSource,
    TrainClassifiersConfiguration,
    load_operation_config,
)
from .contracts import (
    TRAIN_CLASSIFIERS_OPERATION,
    OperationError,
    operation_error,
    operation_result,
    run_python_operation,
    write_json,
)
from .model_checkpoint import (
    ModelCheckpointError,
    initialize_sequence_classifier,
    save_thin_model_checkpoint,
    validate_sequence_classifier_checkpoint_structure,
)
from .offline import enforce_offline_environment


TRAIN_CLASSIFIERS_IMPLEMENTATION_VERSION = "2.0"


@dataclass(frozen=True)
class _TaskTrainingRequest:
    task: ClassifierTaskConfiguration
    train_rows: Tuple[_ClassifierRow, ...]
    validation_rows: Tuple[_ClassifierRow, ...]
    label2id: Mapping[str, int]
    id2label: Mapping[int, str]
    data_metrics: Mapping[str, int]
    split_strategy: str
    seed: int
    requested_max_steps: int
    effective_max_steps: int
    one_epoch_steps: int
    configuration: TrainClassifiersConfiguration


@dataclass(frozen=True)
class _TaskTrainingOutcome:
    model: Any
    train_loss: float
    validation_loss: float
    macro_f1: float
    accuracy: float
    best_macro_f1: float
    completed_steps: int
    evaluation_count: int
    stopped_early: bool
    train_samples_per_second: float
    validation_samples_per_second: float


@dataclass(frozen=True)
class _TaskOutcomeSnapshot:
    train_loss: float
    validation_loss: float
    macro_f1: float
    accuracy: float
    best_macro_f1: float
    completed_steps: int
    evaluation_count: int
    stopped_early: bool
    train_samples_per_second: float
    validation_samples_per_second: float


@dataclass(frozen=True)
class _TrainingRunIdentity:
    schema_version: int
    implementation_version: str
    world_size: int
    configuration: Mapping[str, object]
    inputs: Tuple[Mapping[str, object], ...]
    base_checkpoint: Mapping[str, object]
    tokenizer_bundle: Mapping[str, object]
    model_runtime: Mapping[str, object]
    task_plan: Tuple[Mapping[str, object], ...]

    @classmethod
    def from_dict(
        cls, value: Mapping[str, object]
    ) -> "_TrainingRunIdentity":
        expected_fields = {field.name for field in fields(cls)}
        if not isinstance(value, Mapping) or set(value) != expected_fields:
            raise RuntimeError("Training Run Identity payload is invalid")
        raw_inputs = value["inputs"]
        raw_task_plan = value["task_plan"]
        resource_names = (
            "base_checkpoint",
            "tokenizer_bundle",
            "model_runtime",
            "configuration",
        )
        if (
            not isinstance(raw_inputs, (list, tuple))
            or any(not isinstance(item, Mapping) for item in raw_inputs)
            or not isinstance(raw_task_plan, (list, tuple))
            or any(not isinstance(item, Mapping) for item in raw_task_plan)
        ):
            raise RuntimeError("Training Run Identity inputs are invalid")
        if any(
            not isinstance(value[name], Mapping) for name in resource_names
        ):
            raise RuntimeError("Training Run Identity resources are invalid")
        scalar_types = {
            "schema_version": int,
            "implementation_version": str,
            "world_size": int,
        }
        if any(
            isinstance(value[name], bool)
            or not isinstance(value[name], expected_type)
            for name, expected_type in scalar_types.items()
        ):
            raise RuntimeError("Training Run Identity fields are invalid")
        return cls(
            schema_version=int(value["schema_version"]),
            implementation_version=str(value["implementation_version"]),
            world_size=int(value["world_size"]),
            configuration=MappingProxyType(dict(value["configuration"])),
            inputs=tuple(MappingProxyType(dict(item)) for item in raw_inputs),
            base_checkpoint=MappingProxyType(dict(value["base_checkpoint"])),
            tokenizer_bundle=MappingProxyType(dict(value["tokenizer_bundle"])),
            model_runtime=MappingProxyType(dict(value["model_runtime"])),
            task_plan=tuple(
                MappingProxyType(dict(item)) for item in raw_task_plan
            ),
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "implementation_version": self.implementation_version,
            "world_size": self.world_size,
            "configuration": dict(self.configuration),
            "inputs": [dict(item) for item in self.inputs],
            "base_checkpoint": dict(self.base_checkpoint),
            "tokenizer_bundle": dict(self.tokenizer_bundle),
            "model_runtime": dict(self.model_runtime),
            "task_plan": [dict(item) for item in self.task_plan],
        }


@dataclass(frozen=True)
class _PublishedTask:
    request: _TaskTrainingRequest
    measurements: _TaskOutcomeSnapshot
    checkpoint_path: str
    disposition: str = "trained"


@dataclass(frozen=True)
class _TaskPublicationOutcome:
    published_task: _PublishedTask
    cleanup_error: Optional[OperationError]


@contextmanager
def _suppress_dependency_warnings() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"pkg_resources is deprecated as an API.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=(
                r"Unable to import Triton; defaulting MosaicBERT attention "
                r"implementation.*"
            ),
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r"This implementation of AdamW is deprecated.*",
            category=FutureWarning,
        )
        yield


class _TransformersTaskAdapter:
    def train(
        self,
        request: _TaskTrainingRequest,
        training_directory: Path,
        selected_device: str,
    ) -> _TaskTrainingOutcome:
        with _suppress_dependency_warnings():
            from transformers import (
                DataCollatorWithPadding,
                PrinterCallback,
                Trainer,
                TrainerCallback,
                TrainingArguments,
                set_seed,
            )
            from transformers.utils import logging as transformers_logging

        config = request.configuration
        set_seed(request.seed)
        try:
            with _suppress_dependency_warnings():
                initialized = initialize_sequence_classifier(
                    config.base_checkpoint,
                    config.tokenizer_bundle,
                    config.model_runtime,
                    request.label2id,
                )
        except ModelCheckpointError as error:
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "incompatible_model",
                "The declared classifier model resources are incompatible.",
                context={
                    "reason": str(error),
                    **_task_context(request.task),
                },
            ) from error
        if (
            config.sequence_length
            > initialized.config["max_position_embeddings"]
            or config.sequence_length > initialized.tokenizer.model_max_length
        ):
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "incompatible_model",
                "training.sequence_length exceeds the declared model resources.",
                context={
                    "sequence_length": config.sequence_length,
                    "model_capacity": initialized.config[
                        "max_position_embeddings"
                    ],
                    "tokenizer_capacity": initialized.tokenizer.model_max_length,
                    **_task_context(request.task),
                },
            )
        model = initialized.model
        if config.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        train_dataset = _SequenceClassificationDataset(
            request.train_rows,
            initialized.tokenizer,
            config.sequence_length,
            random_crop=True,
            seed=request.seed,
        )
        validation_dataset = _SequenceClassificationDataset(
            request.validation_rows,
            initialized.tokenizer,
            config.sequence_length,
            random_crop=False,
            seed=request.seed,
        )

        class FinalEvaluationAndSaveCallback(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step >= state.max_steps:
                    control.should_evaluate = True
                    control.should_save = True
                return control

        class LossAndMacroF1EarlyStoppingCallback(TrainerCallback):
            def __init__(self):
                self.training_loss = float("inf")
                self.previous_macro_f1 = None
                self.consecutive_non_improvements = 0

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    self.training_loss = float(logs["loss"])
                return control

            def on_evaluate(
                self,
                args,
                state,
                control,
                metrics=None,
                **kwargs,
            ):
                macro_f1 = float(metrics["eval_f1_macro"])
                if (
                    self.previous_macro_f1 is not None
                    and macro_f1
                    <= self.previous_macro_f1
                    + config.early_stopping_minimum_improvement
                ):
                    self.consecutive_non_improvements += 1
                else:
                    self.consecutive_non_improvements = 0
                self.previous_macro_f1 = macro_f1
                if (
                    self.training_loss < config.training_loss_threshold
                    and self.consecutive_non_improvements
                    >= config.early_stopping_patience
                ):
                    control.should_training_stop = True
                return control

        class StderrProgressCallback(TrainerCallback):
            def __init__(self):
                self.training_bar = None

            def on_train_begin(self, args, state, control, **kwargs):
                if state.is_world_process_zero:
                    from tqdm.auto import tqdm

                    self.training_bar = tqdm(
                        total=state.max_steps,
                        initial=state.global_step,
                        desc="Training",
                        dynamic_ncols=True,
                        file=sys.stderr,
                    )
                return control

            def on_step_end(self, args, state, control, **kwargs):
                if self.training_bar is not None:
                    self.training_bar.update(
                        state.global_step - self.training_bar.n
                    )
                return control

            def on_log(self, args, state, control, logs=None, **kwargs):
                if self.training_bar is not None and logs:
                    displayed = {
                        name: value
                        for name, value in logs.items()
                        if name in {"loss", "learning_rate", "epoch"}
                    }
                    if displayed:
                        self.training_bar.set_postfix(displayed)
                return control
            def on_evaluate(
                self,
                args,
                state,
                control,
                metrics=None,
                **kwargs,
            ):
                if not state.is_world_process_zero or not metrics:
                    return control

                message = (
                    "Evaluation metrics "
                    f"[{request.task.taxonomy_level}/{request.task.task_name}] "
                    f"step={state.global_step}: "
                    f"{json.dumps(dict(metrics), sort_keys=True)}"
                )

                if self.training_bar is not None:
                    self.training_bar.write(message, file=sys.stderr)
                else:
                    print(message, file=sys.stderr, flush=True)

                return control

            def on_train_end(self, args, state, control, **kwargs):
                if self.training_bar is not None:
                    self.training_bar.close()
                    self.training_bar = None
                return control

        arguments = TrainingArguments(
            output_dir=str(training_directory),
            overwrite_output_dir=True,
            max_steps=request.effective_max_steps,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            warmup_steps=config.warmup_steps,
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.per_device_eval_batch_size,
            eval_accumulation_steps=config.eval_accumulation_steps,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            evaluation_strategy="steps",
            eval_steps=config.evaluation_steps,
            save_strategy="steps",
            save_steps=config.evaluation_steps,
            save_total_limit=1,
            logging_strategy="steps",
            logging_steps=1,
            dataloader_num_workers=config.dataloader_workers,
            report_to=[],
            remove_unused_columns=False,
            no_cuda=selected_device == "cpu",
            fp16=config.precision == "fp16",
            bf16=config.precision == "bf16",
            seed=request.seed,
            data_seed=request.seed,
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            save_safetensors=True,
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model,
            args=arguments,
            tokenizer=initialized.tokenizer,
            data_collator=DataCollatorWithPadding(
                tokenizer=initialized.tokenizer
            ),
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            compute_metrics=_classification_metrics,
            callbacks=[
                StderrProgressCallback(),
                FinalEvaluationAndSaveCallback(),
                LossAndMacroF1EarlyStoppingCallback(),
            ],
        )
        trainer.remove_callback(PrinterCallback)
        previous_verbosity = transformers_logging.get_verbosity()
        transformers_logging.set_verbosity_error()
        try:
            with _suppress_dependency_warnings():
                checkpoint = _latest_training_checkpoint(training_directory)
                train_output = trainer.train(
                    resume_from_checkpoint=(
                        str(checkpoint) if checkpoint is not None else None
                    )
                )
                evaluation = trainer.evaluate()
        finally:
            transformers_logging.set_verbosity(previous_verbosity)
        if trainer.state.best_model_checkpoint is None:
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "execution_failed",
                "Classifier training did not select a best macro-F1 checkpoint.",
                context=_task_context(request.task),
            )
        evaluation_count = sum(
            1
            for entry in trainer.state.log_history
            if "eval_f1_macro" in entry
        )
        return _TaskTrainingOutcome(
            model=trainer.model,
            train_loss=float(train_output.metrics["train_loss"]),
            validation_loss=float(evaluation["eval_loss"]),
            macro_f1=float(evaluation["eval_f1_macro"]),
            accuracy=float(evaluation["eval_accuracy"]),
            best_macro_f1=float(trainer.state.best_metric),
            completed_steps=int(trainer.state.global_step),
            evaluation_count=evaluation_count,
            stopped_early=(
                int(trainer.state.global_step) < request.effective_max_steps
            ),
            train_samples_per_second=float(
                train_output.metrics["train_samples_per_second"]
            ),
            validation_samples_per_second=float(
                evaluation["eval_samples_per_second"]
            ),
        )


_TASK_ADAPTER_FACTORY = _TransformersTaskAdapter


def _task_context(task: ClassifierTaskConfiguration) -> Dict[str, str]:
    return {
        "task_name": task.task_name,
        "taxonomy_level": task.taxonomy_level,
    }


def _prepare_task(
    config: TrainClassifiersConfiguration,
    task: ClassifierTaskConfiguration,
    world_size: int,
) -> _TaskTrainingRequest:
    from sklearn.model_selection import train_test_split

    raw_rows, metrics = _read_classifier_dataset(
        _ClassifierDatasetRequest(
            input_path=task.input_path,
            sequence_column=task.sequence_column,
            label_column=task.label_column,
            min_length=task.min_length,
            reject_ambiguous=task.reject_ambiguous,
            deduplicate=task.deduplicate,
        ),
        operation=TRAIN_CLASSIFIERS_OPERATION,
        context=_task_context(task),
    )
    indices = list(range(len(raw_rows)))
    labels = [row.label for row in raw_rows]
    try:
        train_indices, validation_indices = train_test_split(
            indices,
            test_size=task.validation_ratio,
            random_state=config.seed,
            shuffle=True,
            stratify=labels,
        )
    except ValueError as error:
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "invalid_input",
            "The Classifier Task cannot satisfy the declared stratified split.",
            context={
                "path": str(task.input_path),
                "validation_ratio": task.validation_ratio,
                "seed": config.seed,
                "reason": str(error),
                **_task_context(task),
            },
        ) from error
    train_index_set = set(train_indices)
    validation_index_set = set(validation_indices)
    label_names = sorted(set(labels))
    label2id = {label: index for index, label in enumerate(label_names)}
    id2label = {index: label for label, index in label2id.items()}

    def prepared_rows(selected: set) -> Tuple[_ClassifierRow, ...]:
        return tuple(
            _ClassifierRow(
                row.source_row,
                row.sequence,
                row.label,
                label2id[row.label],
            )
            for index, row in enumerate(raw_rows)
            if index in selected
        )

    train_rows = prepared_rows(train_index_set)
    validation_rows = prepared_rows(validation_index_set)
    metrics["train_rows"] = len(train_rows)
    metrics["validation_rows"] = len(validation_rows)
    metrics["num_labels"] = len(label2id)
    effective_batch_size = (
        config.per_device_train_batch_size
        * config.gradient_accumulation_steps
        * world_size
    )
    one_epoch_steps = max(1, math.ceil(len(train_rows) / effective_batch_size))
    return _TaskTrainingRequest(
        task=task,
        train_rows=train_rows,
        validation_rows=validation_rows,
        label2id=MappingProxyType(label2id),
        id2label=MappingProxyType(id2label),
        data_metrics=MappingProxyType(metrics),
        split_strategy="seeded_label_stratified",
        seed=config.seed,
        requested_max_steps=config.requested_max_steps,
        effective_max_steps=max(config.requested_max_steps, one_epoch_steps),
        one_epoch_steps=one_epoch_steps,
        configuration=config,
    )


def _require_declared_resources(config: TrainClassifiersConfiguration) -> None:
    for field, path in (
        ("resources.base_checkpoint", config.base_checkpoint),
        ("resources.tokenizer_bundle", config.tokenizer_bundle),
        ("resources.model_runtime", config.model_runtime),
    ):
        if not path.is_dir():
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "invalid_resource",
                "A declared classifier resource must be an existing directory.",
                context={"field": field, "path": str(path)},
            )


def _private_training_directory(output_root: Path) -> Path:
    output_root.parent.mkdir(parents=True, exist_ok=True)
    prefix = f".{output_root.name}."
    existing = sorted(
        path
        for path in output_root.parent.iterdir()
        if path.name.startswith(prefix)
        and path.name.endswith(".training")
        and path.is_dir()
        and not path.is_symlink()
    )
    resumable = [
        path
        for path in existing
        if _latest_training_checkpoint(path) is not None
    ]
    if len(resumable) == 1:
        return resumable[0]
    if len(resumable) > 1 or len(existing) > 1:
        raise OSError(
            errno.EEXIST,
            "Multiple private Classifier Task training directories exist",
            str(output_root.parent),
        )
    if existing:
        return existing[0]
    return Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.",
            suffix=".training",
            dir=str(output_root.parent),
        )
    )


def _latest_training_checkpoint(
    training_directory: Path,
) -> Optional[Path]:
    required_files = {
        "config.json",
        "model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "training_args.bin",
    }
    latest: Optional[Tuple[int, Path]] = None
    if not training_directory.is_dir() or training_directory.is_symlink():
        return None
    for candidate in training_directory.iterdir():
        if (
            not candidate.name.startswith("checkpoint-")
            or not candidate.name.removeprefix("checkpoint-").isdigit()
            or not candidate.is_dir()
            or candidate.is_symlink()
        ):
            continue
        step = int(candidate.name.removeprefix("checkpoint-"))
        if step <= 0 or any(
            not (candidate / name).is_file() for name in required_files
        ):
            continue
        try:
            with (candidate / "trainer_state.json").open(
                "r", encoding="utf-8"
            ) as handle:
                trainer_state = json.load(handle)
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if (
            not isinstance(trainer_state, Mapping)
            or trainer_state.get("global_step") != step
        ):
            continue
        if latest is None or step > latest[0]:
            latest = (step, candidate)
    return latest[1] if latest is not None else None


def _selected_device(
    config: TrainClassifiersConfiguration,
    *,
    local_rank: int,
    world_size: int,
) -> str:
    import torch
    import torch.distributed as distributed

    cuda_available = torch.cuda.is_available()
    if config.device == "cuda" and not cuda_available:
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "invalid_resource",
            "training.device requests CUDA, but CUDA is unavailable.",
            context={"field": "training.device", "device": "cuda"},
        )
    selected = "cuda" if config.device == "auto" and cuda_available else config.device
    if selected == "auto":
        selected = "cpu"
    if selected == "cpu" and config.precision == "fp16":
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "invalid_resource",
            "fp16 classifier training requires CUDA.",
            context={
                "field": "training.precision",
                "device": selected,
                "precision": config.precision,
            },
        )
    if selected == "cuda":
        if world_size > 1 and not distributed.is_nccl_available():
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "invalid_resource",
                "CUDA torchrun classifier training requires NCCL support.",
            )
        device_count = torch.cuda.device_count()
        if local_rank >= device_count:
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "invalid_resource",
                "LOCAL_RANK does not name an available CUDA device.",
                context={
                    "LOCAL_RANK": local_rank,
                    "cuda_device_count": device_count,
                },
            )
        try:
            torch.cuda.set_device(local_rank)
        except Exception as error:
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "invalid_resource",
                "Unable to select the CUDA device for LOCAL_RANK.",
                context={
                    "LOCAL_RANK": local_rank,
                    "reason": str(error),
                },
            ) from error
    return selected


def _plain_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _plain_value(child)
            for key, child in sorted(
                value.items(), key=lambda item: str(item[0])
            )
        }
    if isinstance(value, (list, tuple)):
        return [_plain_value(child) for child in value]
    return value


def _agreed_task_plan(
    config: TrainClassifiersConfiguration,
    requests: Tuple[_TaskTrainingRequest, ...],
    selected_device: str,
    world_size: int,
) -> Dict[str, object]:
    return {
        "configuration": _effective_configuration_identity(
            config, selected_device
        ),
        "task_plan": _task_plan_identity(requests),
        "world_size": world_size,
    }


def _require_agreed_task_plan(
    context: DistributedOperationContext,
    config: TrainClassifiersConfiguration,
    requests: Tuple[_TaskTrainingRequest, ...],
    selected_device: str,
) -> None:
    local_plan = _agreed_task_plan(
        config, requests, selected_device, context.world_size
    )
    plans = gathered_values(
        context,
        local_plan,
        failure_message=(
            "Unable to compare the classifier task plan across torchrun "
            "ranks."
        ),
    )
    if any(plan != plans[0] for plan in plans):
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "invalid_configuration",
            "The torchrun ranks resolved different classifier task plans.",
            context={
                "differing_ranks": [
                    rank
                    for rank, plan in enumerate(plans)
                    if plan != plans[0]
                ]
            },
        )


def _file_descriptor(path: Path) -> Dict[str, object]:
    observed = path.stat()
    return {
        "path": str(path.resolve()),
        "size": observed.st_size,
        "modified_at_ns": observed.st_mtime_ns,
    }


def _resource_descriptor(root: Path) -> Dict[str, object]:
    entries: Dict[str, object] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            entries[relative] = {
                "kind": "symlink",
                "target": os.readlink(path),
            }
        elif path.is_file():
            observed = path.stat()
            entries[relative] = {
                "kind": "file",
                "size": observed.st_size,
                "modified_at_ns": observed.st_mtime_ns,
            }
        elif path.is_dir():
            entries[f"{relative}/"] = {"kind": "directory"}
        else:
            entries[relative] = {
                "kind": "special",
                "mode": f"{path.lstat().st_mode:o}",
            }
    return {"root": str(root.resolve()), "entries": entries}


def _effective_configuration_identity(
    config: TrainClassifiersConfiguration,
    selected_device: str,
) -> Dict[str, object]:
    value = asdict(config)
    tasks = value["tasks"]
    if not isinstance(tasks, (list, tuple)):
        raise RuntimeError("classifier configuration tasks are invalid")
    for task in tasks:
        if not isinstance(task, dict):
            raise RuntimeError("classifier configuration task is invalid")
        task.pop("declaration_index", None)
    value["selected_device"] = selected_device
    return _plain_value(value)


def _task_plan_identity(
    requests: Tuple[_TaskTrainingRequest, ...],
) -> List[Dict[str, object]]:
    return [
        {
            "task_name": request.task.task_name,
            "taxonomy_level": request.task.taxonomy_level,
            "checkpoint": _checkpoint_path(request),
            "train_rows": len(request.train_rows),
            "validation_rows": len(request.validation_rows),
            "label2id": dict(request.label2id),
            "data_metrics": dict(request.data_metrics),
            "split_strategy": request.split_strategy,
            "seed": request.seed,
            "requested_max_steps": request.requested_max_steps,
            "one_epoch_steps": request.one_epoch_steps,
            "effective_max_steps": request.effective_max_steps,
        }
        for request in requests
    ]


def _training_run_identity(
    config: TrainClassifiersConfiguration,
    requests: Tuple[_TaskTrainingRequest, ...],
    selected_device: str,
    world_size: int,
) -> _TrainingRunIdentity:
    identity: Dict[str, object] = {
        "schema_version": 2,
        "implementation_version": (
            TRAIN_CLASSIFIERS_IMPLEMENTATION_VERSION
        ),
        "world_size": world_size,
        "configuration": _effective_configuration_identity(
            config, selected_device
        ),
        "inputs": [
            {
                "task_name": request.task.task_name,
                "taxonomy_level": request.task.taxonomy_level,
                **_file_descriptor(request.task.input_path),
            }
            for request in requests
        ],
        "base_checkpoint": _resource_descriptor(config.base_checkpoint),
        "tokenizer_bundle": _resource_descriptor(config.tokenizer_bundle),
        "model_runtime": _resource_descriptor(config.model_runtime),
        "task_plan": _task_plan_identity(requests),
    }
    return _TrainingRunIdentity.from_dict(identity)


def _checkpoint_path(request: _TaskTrainingRequest) -> str:
    return (
        Path("classifiers")
        / request.task.taxonomy_level
        / request.task.task_name
    ).as_posix()


def _task_state(
    request: _TaskTrainingRequest,
    status: str,
    *,
    measurements: Optional[_TaskOutcomeSnapshot] = None,
) -> Dict[str, object]:
    state: Dict[str, object] = {
        "task_name": request.task.task_name,
        "taxonomy_level": request.task.taxonomy_level,
        "status": status,
        "checkpoint": _checkpoint_path(request),
    }
    if measurements is not None:
        state["measurements"] = asdict(measurements)
    return state


def _run_state(
    status: str,
    task_states: List[Dict[str, object]],
    training_run_identity: _TrainingRunIdentity,
) -> Dict[str, object]:
    return {
        "schema_version": 2,
        "operation": TRAIN_CLASSIFIERS_OPERATION,
        "status": status,
        "training_run_identity": training_run_identity.to_dict(),
        "tasks": [dict(task_state) for task_state in task_states],
    }


def _resume_conflict(
    output_root: Path,
    message: str,
    *,
    context: Optional[Mapping[str, object]] = None,
) -> OperationError:
    return operation_error(
        TRAIN_CLASSIFIERS_OPERATION,
        "output_conflict",
        message,
        context={
            "output_root": str(output_root),
            "requires_new_output_root": True,
            **dict(context or {}),
        },
    )


def _identity_mismatch_components(
    observed: object,
    expected: _TrainingRunIdentity,
) -> List[str]:
    if not isinstance(observed, Mapping):
        return ["training_run_identity"]
    expected_value = expected.to_dict()
    return sorted(
        str(name)
        for name in set(observed) | set(expected_value)
        if observed.get(name) != expected_value.get(name)
    )


def _state_measurements(value: object) -> _TaskOutcomeSnapshot:
    if not isinstance(value, Mapping):
        raise ValueError("measurements must be an object")
    expected = {field.name for field in fields(_TaskOutcomeSnapshot)}
    if set(value) != expected:
        raise ValueError("measurements have the wrong fields")
    floating_names = {
        "train_loss",
        "validation_loss",
        "macro_f1",
        "accuracy",
        "best_macro_f1",
        "train_samples_per_second",
        "validation_samples_per_second",
    }
    parsed: Dict[str, object] = {}
    for name in floating_names:
        observed = value[name]
        if (
            isinstance(observed, bool)
            or not isinstance(observed, (int, float))
            or not math.isfinite(float(observed))
        ):
            raise ValueError(f"measurement {name} must be finite")
        parsed[name] = float(observed)
    for name in ("completed_steps", "evaluation_count"):
        observed = value[name]
        if (
            isinstance(observed, bool)
            or not isinstance(observed, int)
            or observed < 0
        ):
            raise ValueError(
                f"measurement {name} must be a non-negative integer"
            )
        parsed[name] = observed
    stopped_early = value["stopped_early"]
    if not isinstance(stopped_early, bool):
        raise ValueError("measurement stopped_early must be boolean")
    parsed["stopped_early"] = stopped_early
    return _TaskOutcomeSnapshot(**parsed)


def _validate_resumed_checkpoint(
    output_root: Path,
    request: _TaskTrainingRequest,
    task_state: Mapping[str, object],
) -> _TaskOutcomeSnapshot:
    checkpoint_path = _checkpoint_path(request)
    checkpoint = output_root / checkpoint_path
    try:
        validate_sequence_classifier_checkpoint_structure(
            checkpoint,
            request.configuration.base_checkpoint,
            request.label2id,
        )
    except ModelCheckpointError as error:
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "incompatible_model",
            "The retained Classifier Task checkpoint is structurally invalid.",
            context={
                "output_root": str(output_root),
                "requires_new_output_root": True,
                "checkpoint": checkpoint_path,
                "reason": str(error),
                **_task_context(request.task),
            },
        ) from error
    try:
        return _state_measurements(task_state.get("measurements"))
    except ValueError as error:
        raise _resume_conflict(
            output_root,
            "The retained Classifier Task measurements are invalid.",
            context={
                **_task_context(request.task),
                "reason": str(error),
            },
        ) from error


def _read_completed_summary(output_root: Path) -> Dict[str, object]:
    summary_path = output_root / "summary.json"
    try:
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise _resume_conflict(
            output_root,
            "The completed classifier success summary cannot be read.",
            context={"reason": str(error)},
        ) from error
    expected_fields = {
        "schema_version",
        "operation",
        "status",
        "output_root",
        "artifacts",
        "metrics",
        "details",
        "execution",
    }
    if (
        not isinstance(summary, Mapping)
        or set(summary) != expected_fields
        or summary.get("schema_version") != 2
        or summary.get("operation") != TRAIN_CLASSIFIERS_OPERATION
        or summary.get("status") != "success"
        or summary.get("output_root") != str(output_root.resolve())
        or not isinstance(summary.get("artifacts"), list)
        or not isinstance(summary.get("metrics"), Mapping)
        or not isinstance(summary.get("details"), Mapping)
        or not isinstance(summary.get("execution"), Mapping)
    ):
        raise _resume_conflict(
            output_root,
            "The completed classifier success summary is invalid.",
        )
    return dict(summary)


def _resume_existing_run(
    output_root: Path,
    requests: Tuple[_TaskTrainingRequest, ...],
    training_run_identity: _TrainingRunIdentity,
) -> Optional[Dict[str, object]]:
    if not os.path.lexists(output_root):
        return None
    if not output_root.is_dir() or output_root.is_symlink():
        raise _resume_conflict(
            output_root,
            "The existing Operation Output Root is not a resumable directory.",
        )
    state_path = output_root / "state.json"
    try:
        with state_path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise _resume_conflict(
            output_root,
            "The existing classifier run state cannot be read.",
            context={"reason": str(error)},
        ) from error
    expected_state_fields = {
        "schema_version",
        "operation",
        "status",
        "training_run_identity",
        "tasks",
    }
    if (
        not isinstance(state, Mapping)
        or set(state) != expected_state_fields
        or state.get("schema_version") != 2
        or state.get("operation") != TRAIN_CLASSIFIERS_OPERATION
        or state.get("status") not in {"running", "incomplete", "complete"}
    ):
        raise _resume_conflict(
            output_root,
            "The existing classifier run state is structurally invalid.",
        )
    observed_identity = state.get("training_run_identity")
    if observed_identity != training_run_identity.to_dict():
        raise _resume_conflict(
            output_root,
            "The Training Run Identity does not match the existing run.",
            context={
                "mismatched_identity_components": (
                    _identity_mismatch_components(
                        observed_identity, training_run_identity
                    )
                ),
            },
        )
    raw_tasks = state.get("tasks")
    if not isinstance(raw_tasks, list) or len(raw_tasks) != len(requests):
        raise _resume_conflict(
            output_root,
            "The existing classifier task state does not match the task plan.",
        )
    normalized_tasks: List[Dict[str, object]] = []
    for request, raw_task in zip(requests, raw_tasks):
        if not isinstance(raw_task, Mapping):
            raise _resume_conflict(
                output_root,
                "The existing Classifier Task state is invalid.",
                context=_task_context(request.task),
            )
        status = raw_task.get("status")
        expected_checkpoint = _checkpoint_path(request)
        if (
            raw_task.get("task_name") != request.task.task_name
            or raw_task.get("taxonomy_level") != request.task.taxonomy_level
            or raw_task.get("checkpoint") != expected_checkpoint
            or status not in {"pending", "running", "failed", "trained"}
        ):
            raise _resume_conflict(
                output_root,
                "The existing Classifier Task state does not match the task plan.",
                context=_task_context(request.task),
            )
        if status == "trained":
            if set(raw_task) != {
                "task_name",
                "taxonomy_level",
                "status",
                "checkpoint",
                "measurements",
            }:
                raise _resume_conflict(
                    output_root,
                    "The retained Classifier Task state is incomplete.",
                    context=_task_context(request.task),
                )
            measurements = _validate_resumed_checkpoint(
                output_root, request, raw_task
            )
            normalized_tasks.append(
                _task_state(
                    request,
                    "trained",
                    measurements=measurements,
                )
            )
        else:
            if set(raw_task) != {
                "task_name",
                "taxonomy_level",
                "status",
                "checkpoint",
            }:
                raise _resume_conflict(
                    output_root,
                    "The unpublished Classifier Task state is invalid.",
                    context=_task_context(request.task),
                )
            if os.path.lexists(output_root / expected_checkpoint):
                raise _resume_conflict(
                    output_root,
                    "An unpublished Classifier Task has a visible checkpoint.",
                    context=_task_context(request.task),
                )
            normalized_tasks.append(_task_state(request, "pending"))
    if state["status"] == "complete" and any(
        task["status"] != "trained" for task in normalized_tasks
    ):
        raise _resume_conflict(
            output_root,
            "The complete classifier run has unfinished tasks.",
        )
    summary_exists = os.path.lexists(output_root / "summary.json")
    if summary_exists != (state["status"] == "complete"):
        raise _resume_conflict(
            output_root,
            "The classifier run state and success summary disagree.",
        )
    payload: Dict[str, object] = {
        "status": state["status"],
        "tasks": normalized_tasks,
    }
    if state["status"] == "complete":
        payload["result"] = _read_completed_summary(output_root)
    return payload


def _reconstruct_resume(
    requests: Tuple[_TaskTrainingRequest, ...],
    payload: Mapping[str, object],
) -> Tuple[List[Dict[str, object]], List[_PublishedTask]]:
    raw_tasks = payload["tasks"]
    if not isinstance(raw_tasks, list) or len(raw_tasks) != len(requests):
        raise RuntimeError("classifier resume payload is invalid")
    task_states: List[Dict[str, object]] = []
    published_tasks: List[_PublishedTask] = []
    for request, raw_task in zip(requests, raw_tasks):
        if not isinstance(raw_task, Mapping):
            raise RuntimeError("classifier resume task payload is invalid")
        task_state = dict(raw_task)
        task_states.append(task_state)
        if task_state.get("status") == "trained":
            measurements = _state_measurements(
                task_state.get("measurements")
            )
            published_tasks.append(
                _PublishedTask(
                    request=request,
                    measurements=measurements,
                    checkpoint_path=_checkpoint_path(request),
                    disposition="reused",
                )
            )
    return task_states, published_tasks


def _write_json_atomically(path: Path, value: Mapping[str, object]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        write_json(temporary, value)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _persist_run_state(
    output_root: Path,
    status: str,
    task_states: List[Dict[str, object]],
    training_run_identity: _TrainingRunIdentity,
) -> None:
    try:
        _write_json_atomically(
            output_root / "state.json",
            _run_state(status, task_states, training_run_identity),
        )
    except (OSError, UnicodeError) as error:
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "publication_failed",
            "Unable to persist classifier run state.",
            context={
                "output_root": str(output_root),
                "reason": str(error),
            },
        ) from error


def _extend_operation_error(
    error: OperationError, additional_context: Mapping[str, object]
) -> OperationError:
    context = dict(error.result["error"]["context"])
    context.update(additional_context)
    return operation_error(
        TRAIN_CLASSIFIERS_OPERATION,
        error.code,
        str(error),
        context=context,
    )


def _combine_state_persistence_failure(
    task_error: OperationError, state_error: OperationError
) -> OperationError:
    context = dict(task_error.result["error"]["context"])
    context["state_persistence_failure"] = dict(
        state_error.result["error"]
    )
    return operation_error(
        TRAIN_CLASSIFIERS_OPERATION,
        state_error.code,
        str(state_error),
        context=context,
    )


def _filesystem_failure(error: OSError, path: Path) -> Dict[str, str]:
    return {
        "failure_type": type(error).__name__,
        "path": str(path),
        "reason": str(error),
    }


def _discard_staging(
    staging: Path,
    *,
    context: Mapping[str, object],
) -> Optional[OperationError]:
    try:
        discard_private_staging(staging)
    except OSError as error:
        try:
            shutil.rmtree(staging, ignore_errors=True)
        except OSError:
            pass
        return operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "publication_failed",
            "Unable to remove private classifier publication staging.",
            context={
                **context,
                **_filesystem_failure(error, staging),
            },
        )
    return None


def _directory_publication_error(
    error: OSError,
    *,
    conflict_message: str,
    failure_message: str,
    context: Mapping[str, object],
) -> OperationError:
    code = (
        "output_conflict"
        if error.errno in (errno.EEXIST, errno.ENOTEMPTY)
        else "publication_failed"
    )
    return operation_error(
        TRAIN_CLASSIFIERS_OPERATION,
        code,
        conflict_message if code == "output_conflict" else failure_message,
        context={**context, "reason": str(error)},
    )


def _claim_output_root(
    output_root: Path,
    task_states: List[Dict[str, object]],
    training_run_identity: _TrainingRunIdentity,
) -> None:
    try:
        staging = create_private_sibling_staging(output_root)
    except OSError as error:
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "publication_failed",
            "Unable to create private classifier publication staging.",
            context={
                "output_root": str(output_root),
                "reason": str(error),
            },
        ) from error
    failure: Optional[OperationError] = None
    interruption: Optional[BaseException] = None
    try:
        try:
            write_json(
                staging / "state.json",
                _run_state(
                    "running", task_states, training_run_identity
                ),
            )
        except (OSError, UnicodeError) as error:
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "publication_failed",
                "Unable to stage the initial classifier run state.",
                context={
                    "output_root": str(output_root),
                    "reason": str(error),
                },
            ) from error
        try:
            publish_directory_no_replace(staging, output_root)
        except OSError as error:
            raise _directory_publication_error(
                error,
                conflict_message="The Operation Output Root already exists.",
                failure_message=(
                    "Unable to claim the classifier Operation Output Root."
                ),
                context={"output_root": str(output_root)},
            ) from error
    except OperationError as error:
        failure = error
    except Exception as error:
        failure = operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "internal_error",
            "Claiming the classifier Operation Output Root failed unexpectedly.",
            context={
                "output_root": str(output_root),
                "failure_type": type(error).__name__,
                "reason": str(error),
            },
        )
    except BaseException as error:
        interruption = error
    cleanup_error = _discard_staging(
        staging, context={"output_root": str(output_root)}
    )
    if interruption is not None:
        raise interruption
    if failure is not None:
        if cleanup_error is not None:
            failure = _extend_operation_error(
                failure,
                {
                    "staging_cleanup_failure": dict(
                        cleanup_error.result["error"]
                    )
                },
            )
        raise failure
    if cleanup_error is None:
        return
    try:
        shutil.rmtree(output_root)
    except OSError as output_cleanup_error:
        cleanup_error = _extend_operation_error(
            cleanup_error,
            {
                "output_cleanup_failure": _filesystem_failure(
                    output_cleanup_error, output_root
                )
            },
        )
        try:
            _persist_run_state(
                output_root,
                "incomplete",
                task_states,
                training_run_identity,
            )
        except OperationError as state_error:
            cleanup_error = _combine_state_persistence_failure(
                cleanup_error, state_error
            )
        raise _partial_run_error(cleanup_error, output_root, [])
    raise cleanup_error


def _remove_private_training_directory(
    training_directory: Path,
) -> Optional[Dict[str, str]]:
    try:
        shutil.rmtree(training_directory)
    except OSError as error:
        try:
            shutil.rmtree(training_directory, ignore_errors=True)
        except OSError:
            pass
        return _filesystem_failure(error, training_directory)
    return None


def _train_task(
    request: _TaskTrainingRequest,
    adapter: Any,
    selected_device: str,
    output_root: Path,
    context: DistributedOperationContext,
    task_index: int,
) -> Any:
    training_directory = Path(
        rank_zero_phase(
            context,
            f"task_{task_index}_training_directory",
            lambda: str(_private_training_directory(output_root)),
            unexpected_code="execution_failed",
            unexpected_message=(
                "Unable to create private Classifier Task training state."
            ),
        )
    )
    training_error: Optional[OperationError] = None
    try:
        outcome = coordinated_phase(
            context,
            lambda: adapter.train(
                request, training_directory, selected_device
            ),
            unexpected_code="execution_failed",
            unexpected_message=(
                "Classifier Task training stopped after an execution "
                "failure."
            ),
        )
    except OperationError as error:
        training_error = error
    resumable_checkpoint = rank_zero_phase(
        context,
        f"task_{task_index}_resume_checkpoint",
        lambda: str(_latest_training_checkpoint(training_directory) or ""),
        unexpected_code="execution_failed",
        unexpected_message=(
            "Unable to inspect private Classifier Task training state."
        ),
    )
    if training_error is not None and resumable_checkpoint:
        raise training_error
    try:
        cleanup_failure = rank_zero_phase(
            context,
            f"task_{task_index}_training_cleanup",
            lambda: _remove_private_training_directory(
                training_directory
            ),
            unexpected_code="execution_failed",
            unexpected_message=(
                "Unable to remove private Classifier Task training state."
            ),
        )
    except OperationError as cleanup_error:
        if training_error is None:
            raise
        raise _extend_operation_error(
            training_error,
            {
                "training_cleanup_failure": dict(
                    cleanup_error.result["error"]
                )
            },
        ) from cleanup_error
    if training_error is not None:
        if cleanup_failure is not None:
            training_error = _extend_operation_error(
                training_error,
                {"training_cleanup_failure": cleanup_failure},
            )
        raise training_error
    if cleanup_failure is not None:
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "execution_failed",
            "Unable to remove private Classifier Task training state.",
            context={
                **_task_context(request.task),
                **cleanup_failure,
            },
        )
    return outcome


def _snapshot_outcome(outcome: Any) -> _TaskOutcomeSnapshot:
    return _TaskOutcomeSnapshot(
        train_loss=float(outcome.train_loss),
        validation_loss=float(outcome.validation_loss),
        macro_f1=float(outcome.macro_f1),
        accuracy=float(outcome.accuracy),
        best_macro_f1=float(outcome.best_macro_f1),
        completed_steps=int(outcome.completed_steps),
        evaluation_count=int(outcome.evaluation_count),
        stopped_early=bool(outcome.stopped_early),
        train_samples_per_second=float(outcome.train_samples_per_second),
        validation_samples_per_second=float(
            outcome.validation_samples_per_second
        ),
    )


def _publish_task(
    output_root: Path,
    request: _TaskTrainingRequest,
    outcome: Any,
) -> _TaskPublicationOutcome:
    checkpoint_path = _checkpoint_path(request)
    destination = output_root / checkpoint_path
    try:
        staging = create_private_sibling_staging(destination)
    except OSError as error:
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "publication_failed",
            "Unable to create private Classifier Task publication staging.",
            context={
                "checkpoint": checkpoint_path,
                "reason": str(error),
                **_task_context(request.task),
            },
        ) from error
    checkpoint = staging / "checkpoint"
    failure: Optional[OperationError] = None
    interruption: Optional[BaseException] = None
    published_task: Optional[_PublishedTask] = None
    try:
        measurements = _snapshot_outcome(outcome)
        metadata = {
            "schema_version": 2,
            "checkpoint_type": "sequence_classifier",
            "num_labels": len(request.label2id),
            "label2id": dict(request.label2id),
            "id2label": {
                str(identifier): label
                for identifier, label in request.id2label.items()
            },
        }
        try:
            save_thin_model_checkpoint(checkpoint, outcome.model, metadata)
        except ModelCheckpointError as error:
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "publication_failed",
                "Unable to stage the classifier Thin Model Checkpoint.",
                context={
                    "reason": str(error),
                    **_task_context(request.task),
                },
            ) from error
        try:
            publish_directory_no_replace(checkpoint, destination)
        except OSError as error:
            raise _directory_publication_error(
                error,
                conflict_message=(
                    "The Classifier Task destination already exists."
                ),
                failure_message=(
                    "Unable to publish the Classifier Task checkpoint."
                ),
                context={
                    "checkpoint": checkpoint_path,
                    **_task_context(request.task),
                },
            ) from error
        published_task = _PublishedTask(
            request=request,
            measurements=measurements,
            checkpoint_path=checkpoint_path,
        )
    except OperationError as error:
        failure = error
    except OSError as error:
        failure = operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "publication_failed",
            "Unable to stage the classifier Thin Model Checkpoint.",
            context={
                "checkpoint": checkpoint_path,
                "reason": str(error),
                **_task_context(request.task),
            },
        )
    except Exception as error:
        failure = operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "internal_error",
            "Classifier Task publication failed unexpectedly.",
            context={
                "checkpoint": checkpoint_path,
                "failure_type": type(error).__name__,
                "reason": str(error),
                **_task_context(request.task),
            },
        )
    except BaseException as error:
        interruption = error
    cleanup_error = _discard_staging(
        staging,
        context={
            "checkpoint": checkpoint_path,
            **_task_context(request.task),
        },
    )
    if interruption is not None:
        raise interruption
    if failure is not None:
        if cleanup_error is not None:
            failure = _extend_operation_error(
                failure,
                {
                    "staging_cleanup_failure": dict(
                        cleanup_error.result["error"]
                    )
                },
            )
        raise failure
    if published_task is None:
        raise RuntimeError("classifier publication produced no outcome")
    return _TaskPublicationOutcome(
        published_task=published_task,
        cleanup_error=cleanup_error,
    )


def _task_publication_payload(
    publication: _TaskPublicationOutcome,
) -> Dict[str, object]:
    published = publication.published_task
    return {
        "measurements": asdict(published.measurements),
        "checkpoint_path": published.checkpoint_path,
        "cleanup_error": (
            publication.cleanup_error.to_dict()
            if publication.cleanup_error is not None
            else None
        ),
    }


def _task_publication_from_payload(
    request: _TaskTrainingRequest,
    payload: Mapping[str, object],
) -> _TaskPublicationOutcome:
    raw_measurements = payload["measurements"]
    if not isinstance(raw_measurements, Mapping):
        raise RuntimeError("classifier publication measurements are invalid")
    measurement_fields = {field.name for field in fields(_TaskOutcomeSnapshot)}
    if set(raw_measurements) != measurement_fields:
        raise RuntimeError("classifier publication measurements are incomplete")
    published = _PublishedTask(
        request=request,
        measurements=_TaskOutcomeSnapshot(**dict(raw_measurements)),
        checkpoint_path=str(payload["checkpoint_path"]),
    )
    cleanup_error = payload["cleanup_error"]
    return _TaskPublicationOutcome(
        published_task=published,
        cleanup_error=(
            OperationError(cleanup_error)
            if isinstance(cleanup_error, Mapping)
            else None
        ),
    )


def _published_task_metrics(published: _PublishedTask) -> Dict[str, object]:
    request = published.request
    measurements = published.measurements
    metrics: Dict[str, object] = dict(request.data_metrics)
    metrics.update(
        {
            "train_loss": measurements.train_loss,
            "validation_loss": measurements.validation_loss,
            "macro_f1": measurements.macro_f1,
            "accuracy": measurements.accuracy,
            "best_macro_f1": measurements.best_macro_f1,
            "requested_max_steps": request.requested_max_steps,
            "one_epoch_steps": request.one_epoch_steps,
            "effective_max_steps": request.effective_max_steps,
            "completed_steps": measurements.completed_steps,
            "evaluation_count": measurements.evaluation_count,
        }
    )
    return metrics


def _published_task_detail(published: _PublishedTask) -> Dict[str, object]:
    request = published.request
    return {
        "task_name": request.task.task_name,
        "taxonomy_level": request.task.taxonomy_level,
        "disposition": published.disposition,
        "checkpoint": published.checkpoint_path,
        "labels": [request.id2label[index] for index in sorted(request.id2label)],
    }


def _split_detail(request: _TaskTrainingRequest) -> Dict[str, object]:
    return {
        "strategy": request.split_strategy,
        "seed": request.seed,
        "validation_ratio": request.task.validation_ratio,
        "deduplicate": request.task.deduplicate,
    }


def _early_stopping_detail(
    config: TrainClassifiersConfiguration,
    measurements: _TaskOutcomeSnapshot,
) -> Dict[str, object]:
    return {
        "metric": "macro_f1",
        "condition": "consecutive_non_improvement",
        "patience": config.early_stopping_patience,
        "minimum_improvement": config.early_stopping_minimum_improvement,
        "training_loss_threshold": config.training_loss_threshold,
        "best_model_selected": True,
        "stopped_early": measurements.stopped_early,
    }


def _throughput(measurements: _TaskOutcomeSnapshot) -> Dict[str, float]:
    return {
        "train_samples_per_second": measurements.train_samples_per_second,
        "validation_samples_per_second": (
            measurements.validation_samples_per_second
        ),
    }


def _build_success_result(
    config: TrainClassifiersConfiguration,
    published_tasks: List[_PublishedTask],
    *,
    selected_device: str,
    world_size: int,
    started: float,
) -> Dict[str, object]:
    task_details = [
        _published_task_detail(published) for published in published_tasks
    ]
    task_metrics = [
        _published_task_metrics(published) for published in published_tasks
    ]
    task_throughput = [
        _throughput(published.measurements) for published in published_tasks
    ]
    if len(published_tasks) == 1:
        published = published_tasks[0]
        metrics: Mapping[str, object] = task_metrics[0]
        details: Mapping[str, object] = {
            "tasks": task_details,
            "split": _split_detail(published.request),
            "early_stopping": _early_stopping_detail(
                config, published.measurements
            ),
        }
        throughput: object = task_throughput[0]
    else:
        metrics = {
            "task_count": len(published_tasks),
            "tasks": task_metrics,
        }
        details = {
            "tasks": [
                {
                    **task_detail,
                    "split": _split_detail(published.request),
                    "early_stopping": _early_stopping_detail(
                        config, published.measurements
                    ),
                }
                for task_detail, published in zip(
                    task_details, published_tasks
                )
            ]
        }
        throughput = {"tasks": task_throughput}
    return operation_result(
        TRAIN_CLASSIFIERS_OPERATION,
        config.output_root,
        artifacts=[
            {
                "kind": "thin_model_checkpoint",
                "path": published.checkpoint_path,
                "media_type": (
                    "application/vnd.sixteen-s-bert.thin-model-checkpoint"
                ),
            }
            for published in published_tasks
        ],
        metrics=metrics,
        details=details,
        execution={
            "device": selected_device,
            "precision": config.precision,
            "world_size": world_size,
            "dataloader_workers": config.dataloader_workers,
            "elapsed_seconds": max(0.0, time.monotonic() - started),
            "throughput": throughput,
        },
    )


def _publish_summary(output_root: Path, result: Mapping[str, object]) -> None:
    try:
        _write_json_atomically(output_root / "summary.json", result)
    except (OSError, UnicodeError) as error:
        raise operation_error(
            TRAIN_CLASSIFIERS_OPERATION,
            "publication_failed",
            "Unable to publish the classifier success summary.",
            context={
                "output_root": str(output_root),
                "reason": str(error),
            },
        ) from error


def _partial_run_error(
    error: OperationError,
    output_root: Path,
    published_tasks: List[_PublishedTask],
) -> OperationError:
    context = dict(error.result["error"]["context"])
    context.update(
        {
            "partial_output_root": str(output_root),
            "published_tasks": [
                {
                    "task_name": published.request.task.task_name,
                    "taxonomy_level": published.request.task.taxonomy_level,
                    "checkpoint": published.checkpoint_path,
                }
                for published in published_tasks
            ],
        }
    )
    return operation_error(
        TRAIN_CLASSIFIERS_OPERATION,
        error.code,
        str(error),
        context=context,
    )


def _unexpected_task_error(
    error: Exception, request: _TaskTrainingRequest
) -> OperationError:
    return operation_error(
        TRAIN_CLASSIFIERS_OPERATION,
        "internal_error",
        "Classifier Task processing failed unexpectedly.",
        context={
            "failure_type": type(error).__name__,
            "reason": str(error),
            **_task_context(request.task),
        },
    )


def _unexpected_finalization_error(error: Exception) -> OperationError:
    code = (
        "publication_failed"
        if isinstance(error, (OSError, UnicodeError))
        else "internal_error"
    )
    return operation_error(
        TRAIN_CLASSIFIERS_OPERATION,
        code,
        "Classifier run finalization failed unexpectedly.",
        context={
            "failure_type": type(error).__name__,
            "reason": str(error),
        },
    )


def _build_success_result_or_error(
    config: TrainClassifiersConfiguration,
    published_tasks: List[_PublishedTask],
    *,
    selected_device: str,
    world_size: int,
    started: float,
) -> Dict[str, object]:
    try:
        return _build_success_result(
            config,
            published_tasks,
            selected_device=selected_device,
            world_size=world_size,
            started=started,
        )
    except OperationError:
        raise
    except Exception as error:
        raise _unexpected_finalization_error(error) from error


def _retain_incomplete_run(
    error: OperationError,
    output_root: Path,
    task_states: List[Dict[str, object]],
    published_tasks: List[_PublishedTask],
    training_run_identity: _TrainingRunIdentity,
) -> OperationError:
    try:
        _persist_run_state(
            output_root,
            "incomplete",
            task_states,
            training_run_identity,
        )
    except OperationError as state_error:
        error = _combine_state_persistence_failure(error, state_error)
    return _partial_run_error(error, output_root, published_tasks)


def _remove_unpublished_run_or_report(
    error: OperationError,
    output_root: Path,
    task_states: List[Dict[str, object]],
    training_run_identity: _TrainingRunIdentity,
) -> OperationError:
    try:
        shutil.rmtree(output_root)
    except OSError as cleanup_error:
        error = _extend_operation_error(
            error,
            {
                "output_cleanup_failure": _filesystem_failure(
                    cleanup_error, output_root
                )
            },
        )
        return _retain_incomplete_run(
            error,
            output_root,
            task_states,
            [],
            training_run_identity,
        )
    return error


def _prepare_classifier_requests(
    config: TrainClassifiersConfiguration,
    world_size: int,
) -> Tuple[_TaskTrainingRequest, ...]:
    for task in config.tasks:
        if not task.input_path.is_file():
            raise operation_error(
                TRAIN_CLASSIFIERS_OPERATION,
                "invalid_input",
                "The declared Classifier Task input must be an existing "
                "regular CSV file.",
                context={
                    "field": (
                        f"input.tasks[{task.declaration_index}].path"
                    ),
                    "path": str(task.input_path),
                    **_task_context(task),
                },
            )
    requests = tuple(
        _prepare_task(config, task, world_size) for task in config.tasks
    )
    _require_declared_resources(config)
    return requests


def _train_classifiers(configuration: ConfigurationSource) -> Dict[str, object]:
    started = time.monotonic()
    context = create_distributed_context(
        TRAIN_CLASSIFIERS_OPERATION,
        channel_name="train-classifiers",
    )
    task_states: List[Dict[str, object]] = []
    published_tasks: List[_PublishedTask] = []
    try:
        config = coordinated_phase(
            context,
            lambda: load_operation_config(
                configuration,
                expected_operation=TRAIN_CLASSIFIERS_OPERATION,
            ),
            unexpected_code="internal_error",
            unexpected_message=(
                "Unable to load the classifier operation configuration."
            ),
        )
        if not isinstance(config, TrainClassifiersConfiguration):
            raise RuntimeError(
                "train_classifiers received the wrong configuration type"
            )
        try:
            requests = coordinated_phase(
                context,
                lambda: _prepare_classifier_requests(
                    config, context.world_size
                ),
                unexpected_code="internal_error",
                unexpected_message="Unable to prepare the Classifier Tasks.",
            )
        except OperationError as error:
            if os.path.lexists(config.output_root):
                raise _resume_conflict(
                    config.output_root,
                    "The existing classifier run dependencies cannot be "
                    "validated for resume.",
                    context={"cause": dict(error.result["error"])},
                ) from error
            raise
        selected_device = coordinated_phase(
            context,
            lambda: _selected_device(
                config,
                local_rank=context.local_rank,
                world_size=context.world_size,
            ),
            unexpected_code="invalid_resource",
            unexpected_message=(
                "Unable to select the classifier training device."
            ),
        )
        _require_agreed_task_plan(
            context, config, requests, selected_device
        )
        identity_payload = rank_zero_phase(
            context,
            "training_run_identity",
            lambda: _training_run_identity(
                config,
                requests,
                selected_device,
                context.world_size,
            ).to_dict(),
            unexpected_code="invalid_resource",
            unexpected_message=(
                "Unable to establish the classifier Training Run Identity."
            ),
        )
        training_run_identity = _TrainingRunIdentity.from_dict(
            identity_payload
        )
        resume_payload = rank_zero_phase(
            context,
            "resume_boundary",
            lambda: _resume_existing_run(
                config.output_root,
                requests,
                training_run_identity,
            ),
            unexpected_code="output_conflict",
            unexpected_message=(
                "Unable to validate the classifier resume boundary."
            ),
        )
        if (
            isinstance(resume_payload, Mapping)
            and resume_payload.get("status") == "complete"
        ):
            completed_result = resume_payload.get("result")
            if not isinstance(completed_result, Mapping):
                raise RuntimeError(
                    "completed classifier resume result is invalid"
                )
            return dict(completed_result)
        if resume_payload is None:
            task_states = [
                _task_state(request, "pending") for request in requests
            ]
        elif isinstance(resume_payload, Mapping):
            task_states, published_tasks = _reconstruct_resume(
                requests, resume_payload
            )
        else:
            raise RuntimeError("classifier resume payload is invalid")
        has_pending_work = any(
            task_state["status"] != "trained"
            for task_state in task_states
        )
        adapter: Any = None
        if has_pending_work:
            context = start_process_group(
                context, selected_device
            )
            coordinated_phase(
                context,
                enforce_offline_environment,
                unexpected_code="internal_error",
                unexpected_message=(
                    "Unable to enforce the offline classifier runtime."
                ),
            )
            adapter = coordinated_phase(
                context,
                _TASK_ADAPTER_FACTORY,
                unexpected_code="internal_error",
                unexpected_message=(
                    "Unable to initialize the Classifier Task adapter."
                ),
            )
        if resume_payload is None:
            rank_zero_phase(
                context,
                "claim_output_root",
                lambda: _claim_output_root(
                    config.output_root,
                    task_states,
                    training_run_identity,
                ),
                unexpected_code="publication_failed",
                unexpected_message=(
                    "Unable to claim the classifier Operation Output Root."
                ),
            )
        for index, request in enumerate(requests):
            if task_states[index]["status"] == "trained":
                continue
            if adapter is None:
                raise RuntimeError(
                    "classifier pending work has no training adapter"
                )
            task_states[index] = _task_state(request, "running")
            current_task_published = False
            try:
                rank_zero_phase(
                    context,
                    f"task_{index}_running_state",
                    lambda: _persist_run_state(
                        config.output_root,
                        "running",
                        task_states,
                        training_run_identity,
                    ),
                    unexpected_code="publication_failed",
                    unexpected_message=(
                        "Unable to persist classifier run state."
                    ),
                )
                outcome = _train_task(
                    request,
                    adapter,
                    selected_device,
                    config.output_root,
                    context,
                    index,
                )
                publication_payload = rank_zero_phase(
                    context,
                    f"task_{index}_publication",
                    lambda: _task_publication_payload(
                        _publish_task(
                            config.output_root, request, outcome
                        )
                    ),
                    unexpected_code="publication_failed",
                    unexpected_message=(
                        "Unable to publish the Classifier Task checkpoint."
                    ),
                )
                publication = _task_publication_from_payload(
                    request, publication_payload
                )
                published = publication.published_task
                cleanup_error = publication.cleanup_error
                published_tasks.insert(index, published)
                current_task_published = True
                task_states[index] = _task_state(
                    request,
                    "trained",
                    measurements=published.measurements,
                )
                del outcome
                del publication
                if cleanup_error is not None:
                    raise cleanup_error
                rank_zero_phase(
                    context,
                    f"task_{index}_trained_state",
                    lambda: _persist_run_state(
                        config.output_root,
                        "running",
                        task_states,
                        training_run_identity,
                    ),
                    unexpected_code="publication_failed",
                    unexpected_message=(
                        "Unable to persist classifier run state."
                    ),
                )
            except Exception as caught:
                error = (
                    _extend_operation_error(
                        caught, _task_context(request.task)
                    )
                    if isinstance(caught, OperationError)
                    else _unexpected_task_error(caught, request)
                )
                if not current_task_published:
                    task_states[index] = _task_state(request, "failed")

                def finalize_task_failure() -> Dict[str, object]:
                    finalized = (
                        _remove_unpublished_run_or_report(
                            error,
                            config.output_root,
                            task_states,
                            training_run_identity,
                        )
                        if not published_tasks
                        else _retain_incomplete_run(
                            error,
                            config.output_root,
                            task_states,
                            published_tasks,
                            training_run_identity,
                        )
                    )
                    return finalized.to_dict()

                error_result = rank_zero_phase(
                    context,
                    f"task_{index}_failure",
                    finalize_task_failure,
                    unexpected_code="publication_failed",
                    unexpected_message=(
                        "Unable to finalize the failed classifier run."
                    ),
                )
                raise OperationError(error_result) from caught

        try:
            result = rank_zero_phase(
                context,
                "build_success_result",
                lambda: _build_success_result_or_error(
                    config,
                    published_tasks,
                    selected_device=selected_device,
                    world_size=context.world_size,
                    started=started,
                ),
                unexpected_code="internal_error",
                unexpected_message=(
                    "Classifier run finalization failed unexpectedly."
                ),
            )
            rank_zero_phase(
                context,
                "complete_run_state",
                lambda: _persist_run_state(
                    config.output_root,
                    "complete",
                    task_states,
                    training_run_identity,
                ),
                unexpected_code="publication_failed",
                unexpected_message=(
                    "Unable to persist the complete classifier run state."
                ),
            )
            rank_zero_phase(
                context,
                "publish_success_summary",
                lambda: _publish_summary(config.output_root, result),
                unexpected_code="publication_failed",
                unexpected_message=(
                    "Unable to publish the classifier success summary."
                ),
            )
        except Exception as caught:
            error = (
                caught
                if isinstance(caught, OperationError)
                else _unexpected_finalization_error(caught)
            )

            def finalize_run_failure() -> Dict[str, object]:
                return _retain_incomplete_run(
                    error,
                    config.output_root,
                    task_states,
                    published_tasks,
                    training_run_identity,
                ).to_dict()

            error_result = rank_zero_phase(
                context,
                "run_finalization_failure",
                finalize_run_failure,
                unexpected_code="publication_failed",
                unexpected_message=(
                    "Unable to retain the incomplete classifier run."
                ),
            )
            raise OperationError(error_result) from caught
        return result
    finally:
        close_distributed_context(context)


def train_classifiers(configuration: ConfigurationSource) -> Dict[str, object]:
    return run_python_operation(
        TRAIN_CLASSIFIERS_OPERATION, _train_classifiers, configuration
    )
