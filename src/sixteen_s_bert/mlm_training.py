import json
import shutil
import tempfile
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from ._distributed_operation import (
    DistributedOperationContext,
    close_distributed_context,
    coordinated_phase,
    create_distributed_context,
    rank_zero_phase,
    start_process_group,
)
from ._publication import (
    create_private_sibling_staging,
    discard_private_staging,
    publish_operation_output,
    require_unowned_output_root,
)
from .config import (
    ConfigurationSource,
    TrainMlmConfiguration,
    load_operation_config,
)
from .contracts import (
    OperationError,
    TRAIN_MLM_OPERATION,
    operation_error,
    operation_result,
    run_python_operation,
)
from .model_checkpoint import (
    InitializedMaskedLM,
    ModelCheckpointError,
    initialize_masked_lm,
    save_thin_model_checkpoint,
)
from .offline import enforce_offline_environment


_PUBLICATION_CONTROL_TIMEOUT_SECONDS = 60
_PUBLICATION_OUTCOME_KEY = "train_mlm_publication_outcome"
_PUBLICATION_ACK_PREFIX = "train_mlm_publication_seen_"


@dataclass(frozen=True)
class _PreparedTraining:
    config: TrainMlmConfiguration
    initialized_model: InitializedMaskedLM
    selected_device: str
    train_samples: int
    validation_samples: int


@dataclass(frozen=True)
class _StagedTrainingResult:
    directory: Path
    result: Dict[str, object]


def _unexpected_operation_error(
    code: str,
    message: str,
    error: Exception,
) -> OperationError:
    return operation_error(
        TRAIN_MLM_OPERATION,
        code,
        message,
        context={
            "failure_type": type(error).__name__,
            "reason": str(error),
        },
    )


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


class _SequenceWindowDataset:
    def __init__(
        self,
        path: Path,
        tokenizer: Any,
        max_length: int,
        *,
        random_crop: bool,
        seed: int,
    ):
        self.path = path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.random_crop = random_crop
        self.seed = seed
        self._offsets = self._build_offsets()
        self._handle = None
        self._special_tokens = tokenizer.num_special_tokens_to_add(pair=False)

    def _build_offsets(self):
        offsets = []
        offset = 0
        with self.path.open("rb") as handle:
            for line in handle:
                if line.strip():
                    offsets.append(offset)
                offset += len(line)
        return offsets

    def _get_handle(self):
        if self._handle is None:
            self._handle = self.path.open("r", encoding="utf-8")
        return self._handle

    def __len__(self):
        return len(self._offsets)

    def __getitem__(self, index: int):
        import random

        handle = self._get_handle()
        handle.seek(self._offsets[index])
        sequence = handle.readline().strip()
        token_ids = self.tokenizer(
            sequence, add_special_tokens=False
        )["input_ids"]
        available = max(1, self.max_length - self._special_tokens)
        if len(token_ids) > available:
            if self.random_crop:
                start = random.Random(self.seed + index).randint(
                    0, len(token_ids) - available
                )
            else:
                start = (len(token_ids) - available) // 2
            token_ids = token_ids[start : start + available]
        return self.tokenizer.prepare_for_model(
            token_ids,
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_attention_mask=True,
            return_token_type_ids=True,
        )


def _inspect_text_input(path: Path, field: str) -> int:
    if not path.is_file():
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "invalid_input",
            "The declared MLM text input must be an existing regular file.",
            context={"field": field, "path": str(path)},
        )
    try:
        with path.open("r", encoding="utf-8") as handle:
            samples = sum(1 for line in handle if line.strip())
    except (OSError, UnicodeError) as error:
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "invalid_input",
            "The declared MLM text input must be readable UTF-8 text.",
            context={
                "field": field,
                "path": str(path),
                "reason": str(error),
            },
        ) from error
    if samples == 0:
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "invalid_input",
            "The declared MLM text input must contain a non-empty sequence.",
            context={"field": field, "path": str(path)},
        )
    return samples


def _require_resource(path: Path, field: str, *, directory: bool) -> None:
    exists = path.is_dir() if directory else path.is_file()
    if not exists:
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "invalid_resource",
            "A declared MLM resource is missing or has the wrong type.",
            context={"field": field, "path": str(path)},
        )


def _selected_device(
    config: TrainMlmConfiguration,
    *,
    local_rank: int,
    world_size: int,
) -> str:
    import torch
    import torch.distributed as distributed

    cuda_available = torch.cuda.is_available()
    if config.device == "cuda" and not cuda_available:
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "invalid_resource",
            "training.device requests CUDA, but CUDA is unavailable.",
            context={"field": "training.device", "device": "cuda"},
        )
    selected = "cuda" if config.device == "auto" and cuda_available else config.device
    if selected == "auto":
        selected = "cpu"
    if selected == "cpu" and config.precision == "fp16":
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "invalid_resource",
            "fp16 MLM training requires CUDA.",
            context={
                "field": "training.precision",
                "device": selected,
                "precision": config.precision,
            },
        )
    if selected == "cuda":
        if world_size > 1 and not distributed.is_nccl_available():
            raise operation_error(
                TRAIN_MLM_OPERATION,
                "invalid_resource",
                "CUDA torchrun training requires NCCL support.",
            )
        device_count = torch.cuda.device_count()
        if local_rank >= device_count:
            raise operation_error(
                TRAIN_MLM_OPERATION,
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
                TRAIN_MLM_OPERATION,
                "invalid_resource",
                "Unable to select the CUDA device for LOCAL_RANK.",
                context={
                    "LOCAL_RANK": local_rank,
                    "reason": str(error),
                },
            ) from error
    return selected


def _private_training_directory(output_root: Path) -> Path:
    output_root.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.",
            suffix=".training",
            dir=str(output_root.parent),
        )
    )


def _train_one_model(
    config: TrainMlmConfiguration,
    initialized_model: InitializedMaskedLM,
    training_directory: Path,
    selected_device: str,
):
    with _suppress_dependency_warnings():
        from transformers import (
            DataCollatorForLanguageModeling,
            PrinterCallback,
            ProgressCallback,
            Trainer,
            TrainingArguments,
        )
        from transformers.utils import logging as transformers_logging

    model = initialized_model.model
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    train_dataset = _SequenceWindowDataset(
        config.train_path,
        initialized_model.tokenizer,
        config.sequence_length,
        random_crop=True,
        seed=config.seed,
    )
    validation_dataset = _SequenceWindowDataset(
        config.validation_path,
        initialized_model.tokenizer,
        config.sequence_length,
        random_crop=False,
        seed=config.seed,
    )
    arguments = TrainingArguments(
        output_dir=str(training_directory),
        overwrite_output_dir=True,
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=config.warmup_steps,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        evaluation_strategy="steps",
        eval_steps=config.evaluation_steps,
        save_strategy="steps",
        save_steps=config.evaluation_steps,
        save_total_limit=1,
        logging_strategy="no",
        dataloader_num_workers=config.dataloader_workers,
        report_to=[],
        remove_unused_columns=False,
        no_cuda=selected_device == "cpu",
        fp16=config.precision == "fp16",
        bf16=config.precision == "bf16",
        seed=config.seed,
        data_seed=config.seed,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_safetensors=True,
        disable_tqdm=True,
    )
    collator = DataCollatorForLanguageModeling(
        tokenizer=initialized_model.tokenizer,
        mlm=True,
        mlm_probability=config.mlm_probability,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        tokenizer=initialized_model.tokenizer,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
    )
    trainer.remove_callback(PrinterCallback)
    trainer.remove_callback(ProgressCallback)
    previous_verbosity = transformers_logging.get_verbosity()
    transformers_logging.set_verbosity_error()
    try:
        with _suppress_dependency_warnings():
            train_output = trainer.train()
            evaluation = trainer.evaluate()
    finally:
        transformers_logging.set_verbosity(previous_verbosity)
    return trainer, train_output, evaluation


def _prepare_training(
    config: TrainMlmConfiguration,
    selected_device: str,
) -> _PreparedTraining:
    from transformers import set_seed

    train_samples = _inspect_text_input(config.train_path, "input.train")
    validation_samples = _inspect_text_input(
        config.validation_path, "input.validation"
    )
    _require_resource(
        config.tokenizer_bundle,
        "resources.tokenizer_bundle",
        directory=True,
    )
    _require_resource(
        config.model_definition,
        "resources.model_definition",
        directory=False,
    )
    _require_resource(
        config.model_runtime,
        "resources.model_runtime",
        directory=True,
    )
    enforce_offline_environment()
    set_seed(config.seed)
    try:
        with _suppress_dependency_warnings():
            initialized_model = initialize_masked_lm(
                config.model_definition,
                config.tokenizer_bundle,
                config.model_runtime,
            )
    except ModelCheckpointError as error:
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "incompatible_model",
            "The declared MLM model resources are incompatible.",
            context={"reason": str(error)},
        ) from error
    if (
        config.sequence_length
        > initialized_model.config["max_position_embeddings"]
        or config.sequence_length
        > initialized_model.tokenizer.model_max_length
    ):
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "incompatible_model",
            "training.sequence_length exceeds the declared model resources.",
            context={
                "sequence_length": config.sequence_length,
                "model_capacity": initialized_model.config[
                    "max_position_embeddings"
                ],
                "tokenizer_capacity": (
                    initialized_model.tokenizer.model_max_length
                ),
            },
        )
    return _PreparedTraining(
        config=config,
        initialized_model=initialized_model,
        selected_device=selected_device,
        train_samples=train_samples,
        validation_samples=validation_samples,
    )


def _require_best_checkpoint(trainer: Any) -> None:
    if trainer.state.best_model_checkpoint is None:
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "execution_failed",
            "MLM training did not select a best validation checkpoint.",
        )


def _stage_training_result(
    prepared: _PreparedTraining,
    trainer: Any,
    train_output: Any,
    evaluation: Dict[str, object],
    *,
    world_size: int,
    started: float,
) -> _StagedTrainingResult:
    config = prepared.config
    publication_staging = create_private_sibling_staging(config.output_root)
    try:
        try:
            save_thin_model_checkpoint(
                publication_staging / "checkpoint",
                trainer.model,
                {"schema_version": 2, "checkpoint_type": "masked_lm"},
            )
        except ModelCheckpointError as error:
            raise operation_error(
                TRAIN_MLM_OPERATION,
                "publication_failed",
                "Unable to stage the final Thin Model Checkpoint.",
                context={"reason": str(error)},
            ) from error
        metrics = {
            "train_loss": float(train_output.metrics["train_loss"]),
            "eval_loss": float(evaluation["eval_loss"]),
            "train_samples": prepared.train_samples,
            "validation_samples": prepared.validation_samples,
            "requested_steps": config.max_steps,
            "completed_steps": int(trainer.state.global_step),
        }
        result = operation_result(
            TRAIN_MLM_OPERATION,
            config.output_root,
            artifacts=[
                {
                    "kind": "thin_model_checkpoint",
                    "path": "checkpoint",
                    "media_type": (
                        "application/vnd.sixteen-s-bert."
                        "thin-model-checkpoint"
                    ),
                }
            ],
            metrics=metrics,
            details={
                "architecture": "BertForMaskedLM",
                "best_model_selected": True,
                "initialization": "from_scratch",
            },
            execution={
                "device": prepared.selected_device,
                "precision": config.precision,
                "world_size": world_size,
                "dataloader_workers": config.dataloader_workers,
                "elapsed_seconds": max(0.0, time.monotonic() - started),
                "throughput": {
                    "train_samples_per_second": float(
                        train_output.metrics["train_samples_per_second"]
                    ),
                    "validation_samples_per_second": float(
                        evaluation["eval_samples_per_second"]
                    ),
                },
            },
        )
        return _StagedTrainingResult(publication_staging, result)
    except Exception:
        discard_private_staging(publication_staging)
        raise


def _staged_training_payload(
    prepared: _PreparedTraining,
    trainer: Any,
    train_output: Any,
    evaluation: Dict[str, object],
    *,
    world_size: int,
    started: float,
) -> Dict[str, object]:
    staged = _stage_training_result(
        prepared,
        trainer,
        train_output,
        evaluation,
        world_size=world_size,
        started=started,
    )
    return {
        "directory": str(staged.directory),
        "result": staged.result,
    }


def _share_publication_outcome(
    context: DistributedOperationContext,
    rank_zero_payload: Optional[Dict[str, object]],
) -> Dict[str, object]:
    if not context.enabled:
        if rank_zero_payload is None:
            raise RuntimeError(
                "rank zero did not provide a publication outcome"
            )
        return rank_zero_payload
    if context.rank == 0:
        try:
            context.control_store.set(
                _PUBLICATION_OUTCOME_KEY,
                json.dumps(rank_zero_payload, sort_keys=True),
            )
        except Exception:
            pass
    try:
        context.control_store.wait(
            [_PUBLICATION_OUTCOME_KEY],
            timedelta(seconds=_PUBLICATION_CONTROL_TIMEOUT_SECONDS),
        )
        payload = json.loads(
            context.control_store.get(_PUBLICATION_OUTCOME_KEY).decode(
                "utf-8"
            )
        )
        if not isinstance(payload, dict) or not (
            (set(payload) == {"committed"} and payload["committed"] is True)
            or (
                set(payload) == {"error"}
                and isinstance(payload["error"], dict)
            )
        ):
            raise ValueError("invalid publication outcome")
        acknowledgment = f"{_PUBLICATION_ACK_PREFIX}{context.rank}"
        context.control_store.set(acknowledgment, "seen")
        context.control_store.wait(
            [
                f"{_PUBLICATION_ACK_PREFIX}{rank}"
                for rank in range(context.world_size)
            ],
            timedelta(seconds=_PUBLICATION_CONTROL_TIMEOUT_SECONDS),
        )
        return payload
    except Exception as error:
        raise operation_error(
            TRAIN_MLM_OPERATION,
            "execution_failed",
            "Unable to coordinate the terminal MLM publication outcome.",
        ) from error


def _publish_staged_result(
    context: DistributedOperationContext,
    publication_staging: Path,
    output_root: Path,
    result: Dict[str, object],
) -> Dict[str, object]:
    payload = None
    if context.rank == 0:
        try:
            publish_operation_output(
                TRAIN_MLM_OPERATION,
                publication_staging,
                output_root,
                result,
            )
            payload = {"committed": True}
        except OperationError as error:
            payload = {"error": error.to_dict()}
        except Exception as error:
            payload = {
                "error": _unexpected_operation_error(
                    "publication_failed",
                    "Unable to publish the MLM training result.",
                    error,
                ).to_dict()
            }
    shared_payload = _share_publication_outcome(context, payload)
    if "error" in shared_payload:
        raise OperationError(shared_payload["error"])
    return result


def _train_mlm(configuration: ConfigurationSource) -> Dict[str, object]:
    started = time.monotonic()
    context = create_distributed_context(
        TRAIN_MLM_OPERATION,
        channel_name="train-mlm",
    )
    training_directory = None
    staged_publication = None
    try:
        config = coordinated_phase(
            context,
            lambda: load_operation_config(
                configuration,
                expected_operation=TRAIN_MLM_OPERATION,
            ),
            unexpected_code="internal_error",
            unexpected_message=(
                "Unable to load the MLM operation configuration."
            ),
        )
        if not isinstance(config, TrainMlmConfiguration):
            raise RuntimeError("train_mlm received the wrong configuration type")
        coordinated_phase(
            context,
            lambda: require_unowned_output_root(
                TRAIN_MLM_OPERATION, config.output_root
            ),
            unexpected_code="publication_failed",
            unexpected_message=(
                "Unable to inspect the MLM Operation Output Root."
            ),
        )
        selected_device = coordinated_phase(
            context,
            lambda: _selected_device(
                config,
                local_rank=context.local_rank,
                world_size=context.world_size,
            ),
            unexpected_code="invalid_resource",
            unexpected_message="Unable to select the MLM training device.",
        )
        context = start_process_group(context, selected_device)
        prepared = coordinated_phase(
            context,
            lambda: _prepare_training(config, selected_device),
            unexpected_code="internal_error",
            unexpected_message="Unable to prepare MLM training.",
        )
        training_directory = Path(
            rank_zero_phase(
                context,
                "training_directory",
                lambda: str(
                    _private_training_directory(prepared.config.output_root)
                ),
                unexpected_code="execution_failed",
                unexpected_message=(
                    "Unable to create the private MLM training directory."
                ),
            )
        )
        trainer, train_output, evaluation = coordinated_phase(
            context,
            lambda: _train_one_model(
                prepared.config,
                prepared.initialized_model,
                training_directory,
                prepared.selected_device,
            ),
            unexpected_code="execution_failed",
            unexpected_message=(
                "MLM training stopped after an execution failure."
            ),
        )
        coordinated_phase(
            context,
            lambda: _require_best_checkpoint(trainer),
            unexpected_code="execution_failed",
            unexpected_message="Unable to select the best MLM checkpoint.",
        )
        rank_zero_phase(
            context,
            "training_cleanup",
            lambda: shutil.rmtree(training_directory),
            unexpected_code="execution_failed",
            unexpected_message=(
                "Unable to remove the private MLM training state."
            ),
        )
        training_directory = None
        staged_payload = rank_zero_phase(
            context,
            "stage_training_result",
            lambda: _staged_training_payload(
                prepared,
                trainer,
                train_output,
                evaluation,
                world_size=context.world_size,
                started=started,
            ),
            unexpected_code="publication_failed",
            unexpected_message="Unable to stage the MLM training result.",
        )
        staged_publication = _StagedTrainingResult(
            Path(staged_payload["directory"]),
            staged_payload["result"],
        )
        return _publish_staged_result(
            context,
            staged_publication.directory,
            prepared.config.output_root,
            staged_publication.result,
        )
    finally:
        if training_directory is not None and context.rank == 0:
            shutil.rmtree(training_directory, ignore_errors=True)
        if staged_publication is not None and context.rank == 0:
            discard_private_staging(
                staged_publication.directory
            )
        close_distributed_context(context)


def train_mlm(configuration: ConfigurationSource) -> Dict[str, object]:
    return run_python_operation(TRAIN_MLM_OPERATION, _train_mlm, configuration)
