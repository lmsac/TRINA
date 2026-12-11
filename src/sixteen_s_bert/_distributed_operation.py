import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .contracts import OperationError, operation_error


_PROCESS_GROUP_TIMEOUT_SECONDS = 100
_CONTROL_TIMEOUT_SECONDS = 100


@dataclass(frozen=True)
class DistributedOperationContext:
    operation: str
    channel_name: str
    world_size: int
    rank: int
    local_rank: int
    enabled: bool
    owns_process_group: bool
    control_group: Any
    control_store: Any
    control_store_path: Optional[Path]


def _control_store_path(operation: str, channel_name: str) -> Path:
    identity = "\0".join(
        (
            operation,
            os.environ.get("TORCHELASTIC_RUN_ID", ""),
            os.environ.get("MASTER_ADDR", ""),
            os.environ.get("MASTER_PORT", ""),
        )
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return Path(tempfile.gettempdir()) / (
        f"sixteen-s-bert-{channel_name}-{digest}.store"
    )


def create_distributed_context(
    operation: str,
    *,
    channel_name: str,
) -> DistributedOperationContext:
    raw_world_size = os.environ.get("WORLD_SIZE", "1")
    try:
        world_size = int(raw_world_size)
    except ValueError as error:
        raise operation_error(
            operation,
            "invalid_resource",
            "WORLD_SIZE must be a positive integer.",
            context={"WORLD_SIZE": raw_world_size},
        ) from error
    if world_size <= 0:
        raise operation_error(
            operation,
            "invalid_resource",
            "WORLD_SIZE must be a positive integer.",
            context={"WORLD_SIZE": raw_world_size},
        )
    if world_size == 1:
        return DistributedOperationContext(
            operation,
            channel_name,
            1,
            0,
            0,
            False,
            False,
            None,
            None,
            None,
        )

    required = ("RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
    missing = [name for name in required if os.environ.get(name) is None]
    if missing:
        raise operation_error(
            operation,
            "invalid_resource",
            "The single-host torchrun environment is incomplete.",
            context={"missing": missing},
        )
    try:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        local_world_size = int(
            os.environ.get("LOCAL_WORLD_SIZE", raw_world_size)
        )
        group_rank = int(os.environ.get("GROUP_RANK", "0"))
    except ValueError as error:
        raise operation_error(
            operation,
            "invalid_resource",
            "The torchrun rank fields must be integers.",
        ) from error
    if (
        not 0 <= rank < world_size
        or not 0 <= local_rank < local_world_size
        or local_world_size != world_size
        or group_rank != 0
    ):
        raise operation_error(
            operation,
            "invalid_resource",
            f"{operation} supports one torchrun host with consistent ranks.",
            context={
                "WORLD_SIZE": world_size,
                "RANK": rank,
                "LOCAL_RANK": local_rank,
                "LOCAL_WORLD_SIZE": local_world_size,
                "GROUP_RANK": group_rank,
            },
        )

    import torch.distributed as distributed

    if not distributed.is_available():
        raise operation_error(
            operation,
            "invalid_resource",
            "This PyTorch runtime does not support distributed execution.",
        )
    store_path = _control_store_path(operation, channel_name)
    try:
        store = distributed.FileStore(str(store_path), world_size)
        control_group = distributed.ProcessGroupGloo(
            distributed.PrefixStore(f"{channel_name}_control", store),
            rank,
            world_size,
            timedelta(seconds=_CONTROL_TIMEOUT_SECONDS),
        )
    except Exception as error:
        if rank == 0:
            try:
                store_path.unlink()
            except FileNotFoundError:
                pass
        raise operation_error(
            operation,
            "execution_failed",
            f"Unable to initialize the {operation} torchrun control group.",
            context={"reason": str(error)},
        ) from error
    return DistributedOperationContext(
        operation,
        channel_name,
        world_size,
        rank,
        local_rank,
        True,
        False,
        control_group,
        store,
        store_path,
    )


def _unexpected_operation_error(
    operation: str,
    code: str,
    message: str,
    error: Exception,
) -> OperationError:
    return operation_error(
        operation,
        code,
        message,
        context={
            "failure_type": type(error).__name__,
            "reason": str(error),
        },
    )


def _agreed_error(
    context: DistributedOperationContext,
    local_error: Optional[OperationError],
    observed_at_ns: Optional[int],
) -> Optional[OperationError]:
    if not context.enabled:
        return local_error

    import torch.distributed as distributed

    gathered = [None] * context.world_size
    local_observation = None
    if local_error is not None:
        local_observation = {
            "error": local_error.to_dict(),
            "observed_at_ns": (
                time.monotonic_ns()
                if observed_at_ns is None
                else observed_at_ns
            ),
            "rank": context.rank,
        }
    try:
        distributed.all_gather_object(
            gathered,
            local_observation,
            group=context.control_group,
        )
    except Exception as error:
        return operation_error(
            context.operation,
            "execution_failed",
            f"Unable to coordinate the {context.operation} torchrun ranks.",
            context={"reason": str(error)},
        )
    observations = [result for result in gathered if result is not None]
    if not observations:
        return None
    first = min(
        observations,
        key=lambda result: (result["observed_at_ns"], result["rank"]),
    )
    return OperationError(first["error"])


def coordinated_phase(
    context: DistributedOperationContext,
    invoke: Callable[[], Any],
    *,
    unexpected_code: str,
    unexpected_message: str,
) -> Any:
    value = None
    local_error = None
    observed_at_ns = None
    try:
        value = invoke()
    except OperationError as error:
        local_error = error
        observed_at_ns = time.monotonic_ns()
    except Exception as error:
        observed_at_ns = time.monotonic_ns()
        local_error = _unexpected_operation_error(
            context.operation,
            unexpected_code,
            unexpected_message,
            error,
        )
    agreed_error = _agreed_error(context, local_error, observed_at_ns)
    if agreed_error is not None:
        raise agreed_error
    return value


def gathered_values(
    context: DistributedOperationContext,
    value: Any,
    *,
    failure_message: str,
) -> List[Any]:
    if not context.enabled:
        return [value]

    import torch.distributed as distributed

    gathered = [None] * context.world_size
    try:
        distributed.all_gather_object(
            gathered, value, group=context.control_group
        )
    except Exception as error:
        raise operation_error(
            context.operation,
            "execution_failed",
            failure_message,
            context={"reason": str(error)},
        ) from error
    return gathered


def broadcast_value(
    context: DistributedOperationContext,
    value: Any,
    *,
    failure_message: str,
) -> Any:
    if not context.enabled:
        return value

    import torch.distributed as distributed

    gathered = [None] * context.world_size
    try:
        distributed.all_gather_object(
            gathered,
            value if context.rank == 0 else None,
            group=context.control_group,
        )
    except Exception as error:
        raise operation_error(
            context.operation,
            "execution_failed",
            failure_message,
            context={"reason": str(error)},
        ) from error
    return gathered[0]


def rank_zero_phase(
    context: DistributedOperationContext,
    phase: str,
    invoke: Callable[[], Any],
    *,
    unexpected_code: str,
    unexpected_message: str,
) -> Any:
    payload: Optional[Dict[str, object]] = None
    if context.rank == 0:
        try:
            payload = {"result": invoke()}
        except OperationError as error:
            payload = {"error": error.to_dict()}
        except Exception as error:
            payload = {
                "error": _unexpected_operation_error(
                    context.operation,
                    unexpected_code,
                    unexpected_message,
                    error,
                ).to_dict()
            }
    if not context.enabled:
        if payload is None:
            raise RuntimeError(
                f"rank zero did not provide the {phase} outcome"
            )
    else:
        outcome_key = f"{phase}_outcome"
        if context.rank == 0:
            try:
                context.control_store.set(
                    outcome_key, json.dumps(payload, sort_keys=True)
                )
            except Exception:
                pass
        try:
            context.control_store.wait(
                [outcome_key],
                timedelta(seconds=_CONTROL_TIMEOUT_SECONDS),
            )
            decoded = json.loads(
                context.control_store.get(outcome_key).decode("utf-8")
            )
            if not isinstance(decoded, dict) or set(decoded) not in (
                {"result"},
                {"error"},
            ):
                raise ValueError("invalid rank-zero phase outcome")
            payload = decoded
            acknowledgment = f"{phase}_seen_{context.rank}"
            context.control_store.set(acknowledgment, "seen")
            context.control_store.wait(
                [
                    f"{phase}_seen_{rank}"
                    for rank in range(context.world_size)
                ],
                timedelta(seconds=_CONTROL_TIMEOUT_SECONDS),
            )
        except Exception as error:
            raise operation_error(
                context.operation,
                "execution_failed",
                f"Unable to coordinate the {phase} rank-zero outcome.",
                context={"reason": str(error)},
            ) from error
    if payload is None:
        raise RuntimeError(f"rank zero did not provide the {phase} outcome")
    if "error" in payload:
        raise OperationError(payload["error"])
    return payload["result"]


def start_process_group(
    context: DistributedOperationContext,
    selected_device: str,
) -> DistributedOperationContext:
    if not context.enabled:
        return context

    import torch.distributed as distributed

    expected_backend = "nccl" if selected_device == "cuda" else "gloo"
    created = False

    def initialize() -> None:
        nonlocal created
        if distributed.is_initialized():
            if (
                distributed.get_world_size() != context.world_size
                or distributed.get_rank() != context.rank
                or distributed.get_backend() != expected_backend
            ):
                raise operation_error(
                    context.operation,
                    "invalid_resource",
                    "The existing process group does not match the operation.",
                    context={
                        "expected_backend": expected_backend,
                        "expected_world_size": context.world_size,
                        "expected_rank": context.rank,
                    },
                )
            return
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        distributed.init_process_group(
            backend=expected_backend,
            rank=context.rank,
            world_size=context.world_size,
            timeout=timedelta(seconds=_PROCESS_GROUP_TIMEOUT_SECONDS),
        )
        created = True

    try:
        coordinated_phase(
            context,
            initialize,
            unexpected_code="execution_failed",
            unexpected_message=(
                f"Unable to initialize the {context.operation} process "
                "group."
            ),
        )
    except OperationError:
        if created and distributed.is_initialized():
            try:
                distributed.destroy_process_group()
            except Exception:
                pass
        raise
    return replace(context, owns_process_group=created)


def close_distributed_context(context: DistributedOperationContext) -> None:
    if not context.enabled:
        return

    import torch.distributed as distributed

    if distributed.is_initialized() and context.owns_process_group:
        try:
            distributed.destroy_process_group()
        except Exception:
            pass
    if context.rank == 0 and context.control_store_path is not None:
        try:
            context.control_store_path.unlink()
        except OSError:
            pass
