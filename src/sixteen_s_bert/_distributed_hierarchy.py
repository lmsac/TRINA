"""Single-host coordination for one logical hierarchy prediction run."""

import hashlib
import json
import time
from dataclasses import asdict
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple

from ._distributed_operation import (
    DistributedOperationContext,
    broadcast_value,
    close_distributed_context,
    coordinated_phase,
    create_distributed_context,
    gathered_values,
    rank_zero_phase,
    start_process_group,
)
from ._hierarchy_contract import DOWNSTREAM_RANKS, ROUTABLE_LABELS
from ._hierarchy_core import (
    HierarchyCheckpoint,
    HierarchyPredictionCore,
    HierarchyRuntime,
    HierarchyWorkChunk,
    run_local_hierarchy_prediction,
)
from .config import (
    ConfigurationSource,
    PredictHierarchyConfiguration,
    load_operation_config,
)
from .contracts import PREDICT_HIERARCHY_OPERATION, operation_error
from .offline import enforce_offline_environment


_CHANNEL_NAME = "predict-hierarchy"


def _configuration_digest(config: PredictHierarchyConfiguration) -> str:
    encoded = json.dumps(
        asdict(config),
        default=str,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_agreed_configuration(
    context: DistributedOperationContext,
    config: PredictHierarchyConfiguration,
) -> None:
    digests = gathered_values(
        context,
        _configuration_digest(config),
        failure_message=(
            "Unable to compare the hierarchy configuration across torchrun "
            "ranks."
        ),
    )
    if any(digest != digests[0] for digest in digests):
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "invalid_configuration",
            "The torchrun ranks resolved different hierarchy configurations.",
            context={
                "rank_configuration_digests": {
                    str(rank): digest
                    for rank, digest in enumerate(digests)
                }
            },
        )


def _selected_distributed_device(
    config: PredictHierarchyConfiguration,
    context: DistributedOperationContext,
) -> str:
    selected = HierarchyPredictionCore.select_device(config)
    if selected != "cuda":
        return selected

    import torch
    import torch.distributed as distributed

    if not distributed.is_nccl_available():
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "invalid_resource",
            "CUDA torchrun hierarchy prediction requires NCCL support.",
        )
    device_count = torch.cuda.device_count()
    if context.local_rank >= device_count:
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "invalid_resource",
            "LOCAL_RANK does not name an available CUDA device.",
            context={
                "LOCAL_RANK": context.local_rank,
                "cuda_device_count": device_count,
            },
        )
    try:
        torch.cuda.set_device(context.local_rank)
    except Exception as error:
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "invalid_resource",
            "Unable to select the CUDA device for LOCAL_RANK.",
            context={
                "LOCAL_RANK": context.local_rank,
                "reason": str(error),
            },
        ) from error
    return selected


def _token_mapping(message: Mapping[str, Any]) -> Dict[str, Tuple[int, ...]]:
    sequences = tuple(message["sequences"])
    token_ids = tuple(message["token_ids"])
    if len(sequences) != len(token_ids):
        raise operation_error(
            PREDICT_HIERARCHY_OPERATION,
            "execution_failed",
            "A distributed prediction task has mismatched token IDs.",
        )
    return {
        str(sequence): tuple(int(token) for token in tokens)
        for sequence, tokens in zip(sequences, token_ids)
    }


def _router_message(
    context: DistributedOperationContext,
    iterator: Iterator[HierarchyWorkChunk],
) -> Dict[str, Any]:
    try:
        chunk = next(iterator)
    except StopIteration:
        return {"kind": "router_done"}
    tasks = []
    for owner_rank in range(context.world_size):
        indices = tuple(
            range(
                owner_rank,
                len(chunk.sequence_ids),
                context.world_size,
            )
        )
        if not indices:
            tasks.append(None)
            continue
        tasks.append(
            {
                "sequence_ids": tuple(
                    chunk.sequence_ids[index] for index in indices
                ),
                "sequences": tuple(
                    chunk.sequences[index] for index in indices
                ),
                "token_ids": tuple(
                    chunk.token_ids[index] for index in indices
                ),
            }
        )
    return {"kind": "router", "tasks": tuple(tasks)}


def _execute_router_task(
    runtime: HierarchyRuntime,
    task: Optional[Mapping[str, Any]],
) -> Any:
    if task is None:
        return None
    sequence_ids = tuple(int(value) for value in task["sequence_ids"])
    sequences = tuple(str(value) for value in task["sequences"])
    predictions = runtime.predict_chunk(
        runtime.router,
        sequence_ids,
        sequences,
        token_ids_by_sequence=_token_mapping(task),
        observe=False,
    )
    return {
        "sequence_ids": sequence_ids,
        "predictions": predictions,
    }


def _record_router_reports(
    core: HierarchyPredictionCore,
    reports: Sequence[Any],
    assignment_samples: Dict[int, int],
) -> int:
    rows = []
    chunks = 0
    for process_rank, report in enumerate(reports):
        if report is None:
            continue
        sequence_ids = tuple(report["sequence_ids"])
        predictions = tuple(report["predictions"])
        if len(sequence_ids) != len(predictions):
            raise RuntimeError("router report count mismatch")
        assignment_samples[process_rank] = (
            assignment_samples.get(process_rank, 0) + len(predictions)
        )
        rows.extend(zip(sequence_ids, predictions))
        chunks += 1
    rows.sort(key=lambda row: row[0])
    core.record_router_chunk(
        tuple(row[0] for row in rows),
        tuple(row[1] for row in rows),
    )
    return chunks


def _run_router(
    context: DistributedOperationContext,
    core: HierarchyPredictionCore,
) -> Tuple[int, ...]:
    iterator = (
        iter(core.router_chunks())
        if context.rank == 0
        else iter(())
    )
    assignment_samples: Dict[int, int] = {}
    task_chunks = 0
    round_index = 0
    while True:
        outgoing = coordinated_phase(
            context,
            lambda: (
                _router_message(context, iterator)
                if context.rank == 0
                else None
            ),
            unexpected_code="execution_failed",
            unexpected_message="Unable to prepare a hierarchy router chunk.",
        )
        message = broadcast_value(
            context,
            outgoing,
            failure_message="Unable to distribute a hierarchy router chunk.",
        )
        if message.get("kind") == "router_done":
            break
        tasks = message.get("tasks")
        if not isinstance(tasks, (list, tuple)) or len(tasks) != context.world_size:
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "The distributed router task protocol diverged.",
            )
        local_report = coordinated_phase(
            context,
            lambda: _execute_router_task(
                core.runtime, tasks[context.rank]
            ),
            unexpected_code="execution_failed",
            unexpected_message="Routing Classifier prediction failed.",
        )
        reports = gathered_values(
            context,
            local_report,
            failure_message="Unable to gather a hierarchy router chunk.",
        )
        recorded_chunks = rank_zero_phase(
            context,
            f"router_chunk_{round_index}",
            lambda: _record_router_reports(
                core, reports, assignment_samples
            ),
            unexpected_code="execution_failed",
            unexpected_message="Unable to record a hierarchy router chunk.",
        )
        task_chunks += int(recorded_chunks)
        round_index += 1

    def finish_router() -> Tuple[int, ...]:
        assignments = [
            {"process_rank": rank, "samples": samples}
            for rank, samples in sorted(assignment_samples.items())
        ]
        core.finish_router(
            chunks=task_chunks,
            assignments=assignments,
        )
        return tuple(sorted(assignment_samples))

    participating = rank_zero_phase(
        context,
        "router_complete",
        finish_router,
        unexpected_code="execution_failed",
        unexpected_message="Unable to finalize distributed routing.",
    )
    return tuple(int(rank) for rank in participating)


def _downstream_owner(
    context: DistributedOperationContext,
    contract: HierarchyCheckpoint,
) -> int:
    checkpoint_index = (
        ROUTABLE_LABELS.index(contract.branch) * len(DOWNSTREAM_RANKS)
        + DOWNSTREAM_RANKS.index(contract.rank)
    )
    return checkpoint_index % context.world_size


def _next_owned_contracts(
    context: DistributedOperationContext,
    plan: Sequence[HierarchyCheckpoint],
) -> Tuple[HierarchyCheckpoint, ...]:
    return tuple(
        contract
        for contract in plan
        if _downstream_owner(context, contract) == context.rank
    )


def _downstream_message(chunk: HierarchyWorkChunk) -> Dict[str, Any]:
    return {
        "kind": "downstream_chunk",
        "sequence_ids": chunk.sequence_ids,
        "sequences": chunk.sequences,
        "routes": chunk.routes,
        "token_ids": chunk.token_ids,
        "legal_label_ids": chunk.legal_label_ids,
    }


def _execute_downstream_chunk(
    runtime: HierarchyRuntime,
    loaded: Any,
    message: Mapping[str, Any],
) -> Any:
    sequence_ids = tuple(int(value) for value in message["sequence_ids"])
    sequences = tuple(str(value) for value in message["sequences"])
    raw_legal_ids = message.get("legal_label_ids")
    legal_ids = None
    if raw_legal_ids is not None:
        if len(raw_legal_ids) != len(sequences):
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "A distributed Full task has mismatched legal labels.",
            )
        legal_ids = {
            sequence: tuple(int(label_id) for label_id in label_ids)
            for sequence, label_ids in zip(sequences, raw_legal_ids)
        }
    predictions = runtime.predict_chunk(
        loaded,
        sequence_ids,
        sequences,
        legal_ids,
        token_ids_by_sequence=_token_mapping(message),
        observe=False,
    )
    return {
        "sequence_ids": sequence_ids,
        "predictions": predictions,
    }


def _record_downstream_report(
    core: HierarchyPredictionCore,
    contract: HierarchyCheckpoint,
    message: Mapping[str, Any],
    reports: Sequence[Any],
    owner_rank: int,
) -> int:
    report = reports[owner_rank]
    if report is None or any(
        value is not None
        for rank, value in enumerate(reports)
        if rank != owner_rank
    ):
        raise RuntimeError("distributed checkpoint ownership diverged")
    sequence_ids = tuple(report["sequence_ids"])
    predictions = tuple(report["predictions"])
    if len(sequence_ids) != len(predictions):
        raise RuntimeError("downstream report count mismatch")
    core.record_checkpoint_chunk(
        contract,
        HierarchyWorkChunk(
            sequence_ids=sequence_ids,
            sequences=tuple(message["sequences"]),
            routes=tuple(message["routes"]),
            token_ids=tuple(message["token_ids"]),
            legal_label_ids=(
                None
                if message.get("legal_label_ids") is None
                else tuple(message["legal_label_ids"])
            ),
        ),
        predictions,
    )
    return len(predictions)


def _poll_prefetch(
    context: DistributedOperationContext,
    runtime: HierarchyRuntime,
) -> None:
    coordinated_phase(
        context,
        runtime.raise_if_prefetch_failed,
        unexpected_code="execution_failed",
        unexpected_message=(
            "Checkpoint prefetch failed; hierarchy prediction stopped."
        ),
    )


def _run_downstream_plan(
    context: DistributedOperationContext,
    core: HierarchyPredictionCore,
    plan: Sequence[HierarchyCheckpoint],
    plan_name: str,
) -> None:
    runtime = core.runtime
    owned = _next_owned_contracts(context, plan)
    coordinated_phase(
        context,
        lambda: runtime.prepare_tasks(owned),
        unexpected_code="execution_failed",
        unexpected_message=(
            "Checkpoint prefetch failed; hierarchy prediction stopped."
        ),
    )
    _poll_prefetch(context, runtime)
    owned_index = 0
    for task_index, contract in enumerate(plan):
        owner_rank = _downstream_owner(context, contract)
        loaded = None

        def activate() -> None:
            nonlocal loaded, owned_index
            if context.rank != owner_rank:
                return
            next_contract = (
                owned[owned_index + 1]
                if owned_index + 1 < len(owned)
                else None
            )
            loaded = runtime.activate_task(contract, next_contract)
            owned_index += 1

        coordinated_phase(
            context,
            activate,
            unexpected_code="execution_failed",
            unexpected_message=(
                "Unable to activate a distributed hierarchy checkpoint."
            ),
        )
        _poll_prefetch(context, runtime)
        iterator = (
            iter(core.checkpoint_chunks(contract))
            if context.rank == 0
            else iter(())
        )
        samples = 0
        chunks = 0
        while True:

            def next_chunk() -> Optional[Dict[str, Any]]:
                if context.rank != 0:
                    return None
                try:
                    return _downstream_message(next(iterator))
                except StopIteration:
                    return {"kind": "downstream_done"}

            outgoing = coordinated_phase(
                context,
                next_chunk,
                unexpected_code="execution_failed",
                unexpected_message=(
                    "Unable to prepare a hierarchy checkpoint chunk."
                ),
            )
            message = broadcast_value(
                context,
                outgoing,
                failure_message=(
                    "Unable to distribute a hierarchy checkpoint chunk."
                ),
            )
            if message.get("kind") == "downstream_done":
                break
            _poll_prefetch(context, runtime)
            local_report = coordinated_phase(
                context,
                lambda: (
                    _execute_downstream_chunk(runtime, loaded, message)
                    if context.rank == owner_rank
                    else None
                ),
                unexpected_code="execution_failed",
                unexpected_message=(
                    "A distributed hierarchy checkpoint prediction failed."
                ),
            )
            reports = gathered_values(
                context,
                local_report,
                failure_message=(
                    "Unable to gather a hierarchy checkpoint chunk."
                ),
            )
            observed = rank_zero_phase(
                context,
                f"{plan_name}_{task_index}_chunk_{chunks}",
                lambda: _record_downstream_report(
                    core,
                    contract,
                    message,
                    reports,
                    owner_rank,
                ),
                unexpected_code="execution_failed",
                unexpected_message=(
                    "Unable to record a hierarchy checkpoint chunk."
                ),
            )
            samples += int(observed)
            chunks += 1
            _poll_prefetch(context, runtime)

        coordinated_phase(
            context,
            lambda: (
                runtime.finish_task(
                    contract,
                    samples=samples,
                    chunks=chunks,
                    process_rank=context.rank,
                )
                if context.rank == owner_rank
                else None
            ),
            unexpected_code="execution_failed",
            unexpected_message=(
                "Unable to finalize a distributed hierarchy checkpoint."
            ),
        )
        if owner_rank != 0:
            rank_zero_phase(
                context,
                f"{plan_name}_{task_index}_complete",
                lambda: core.record_external_task(
                    contract,
                    samples=samples,
                    chunks=chunks,
                    process_rank=owner_rank,
                ),
                unexpected_code="execution_failed",
                unexpected_message=(
                    "Unable to record distributed checkpoint ownership."
                ),
            )
        _poll_prefetch(context, runtime)


def _run_downstream(
    context: DistributedOperationContext,
    core: HierarchyPredictionCore,
) -> None:
    config = core.config
    ranks: Tuple[Optional[str], ...]
    if config.mode == "standard":
        ranks = tuple(reversed(DOWNSTREAM_RANKS))
    else:
        ranks = (None,)
    for plan_index, rank in enumerate(ranks):
        local_plan = coordinated_phase(
            context,
            lambda: (
                core.checkpoint_plan(rank)
                if context.rank == 0
                else None
            ),
            unexpected_code="execution_failed",
            unexpected_message="Unable to prepare the hierarchy task plan.",
        )
        plan = broadcast_value(
            context,
            local_plan,
            failure_message="Unable to distribute the hierarchy task plan.",
        )
        if not isinstance(plan, (list, tuple)):
            raise operation_error(
                PREDICT_HIERARCHY_OPERATION,
                "execution_failed",
                "The distributed hierarchy task plan is invalid.",
            )
        _run_downstream_plan(
            context,
            core,
            tuple(plan),
            f"downstream_plan_{plan_index}",
        )
    rank_zero_phase(
        context,
        "prediction_fields",
        core.finish_predictions,
        unexpected_code="execution_failed",
        unexpected_message="Unable to assemble hierarchy predictions.",
    )


def _distributed_observations(
    context: DistributedOperationContext,
    selected_device: str,
    participating_ranks: Sequence[int],
) -> Dict[str, Any]:
    return {
        "enabled": True,
        "world_size": context.world_size,
        "control_backend": "gloo",
        "compute_backend": "nccl" if selected_device == "cuda" else "gloo",
        "rank_zero_lifecycle_owner": True,
        "result_broadcast": True,
        "first_error_policy": "safe_chunk_boundary",
        "router_strategy": "data_parallel",
        "router_participating_ranks": list(participating_ranks),
        "downstream_strategy": "model_major_single_rank",
    }


def _run_distributed(
    context: DistributedOperationContext,
    config: PredictHierarchyConfiguration,
    selected_device: str,
    started: float,
) -> Dict[str, object]:
    core = HierarchyPredictionCore(config, selected_device)
    runtime_closed = False
    try:
        rank_zero_phase(
            context,
            "owner_preflight",
            core.prepare_owner,
            unexpected_code="execution_failed",
            unexpected_message="Unable to prepare hierarchy prediction.",
        )
        coordinated_phase(
            context,
            lambda: core.prepare_rank_runtime(owner=context.rank == 0),
            unexpected_code="execution_failed",
            unexpected_message="Unable to prepare a hierarchy worker runtime.",
        )
        participating_ranks = _run_router(context, core)
        _run_downstream(context, core)
        runtime_metrics = gathered_values(
            context,
            core.runtime.distributed_runtime_metrics(),
            failure_message=(
                "Unable to gather hierarchy runtime observations."
            ),
        )
        rank_zero_phase(
            context,
            "runtime_observations",
            lambda: core.set_distributed_prefetch(
                attempts=sum(
                    int(metrics["prefetch_attempts"])
                    for metrics in runtime_metrics
                ),
                max_in_flight=max(
                    (int(metrics["max_prefetched"]) for metrics in runtime_metrics),
                    default=0,
                ),
            ),
            unexpected_code="execution_failed",
            unexpected_message="Unable to finalize runtime observations.",
        )
        rank_zero_phase(
            context,
            "stage_result",
            lambda: core.stage_result(
                started=started,
                world_size=context.world_size,
                distributed=_distributed_observations(
                    context, selected_device, participating_ranks
                ),
            ),
            unexpected_code="publication_failed",
            unexpected_message="Unable to stage hierarchy predictions.",
        )
        coordinated_phase(
            context,
            core.close_runtime,
            unexpected_code="execution_failed",
            unexpected_message="Unable to close a hierarchy runtime.",
        )
        runtime_closed = True
        rank_zero_phase(
            context,
            "workspace_cleanup",
            core.cleanup_workspace,
            unexpected_code="execution_failed",
            unexpected_message=(
                "Unable to remove the transient Prediction Workspace."
            ),
        )
        return rank_zero_phase(
            context,
            "publish_result",
            core.publish_result,
            unexpected_code="publication_failed",
            unexpected_message="Unable to publish hierarchy predictions.",
        )
    finally:
        if not runtime_closed:
            try:
                core.close_runtime()
            except Exception:
                pass
        if context.rank == 0:
            core.cleanup_after_failure()


def run_hierarchy_prediction(
    configuration: ConfigurationSource,
) -> Dict[str, object]:
    started = time.monotonic()
    context = create_distributed_context(
        PREDICT_HIERARCHY_OPERATION,
        channel_name=_CHANNEL_NAME,
    )
    try:
        config = coordinated_phase(
            context,
            lambda: load_operation_config(
                configuration,
                expected_operation=PREDICT_HIERARCHY_OPERATION,
            ),
            unexpected_code="internal_error",
            unexpected_message=(
                "Unable to load the hierarchy operation configuration."
            ),
        )
        if not isinstance(config, PredictHierarchyConfiguration):
            raise RuntimeError(
                "predict_hierarchy received the wrong configuration type"
            )
        _require_agreed_configuration(context, config)
        if not context.enabled:
            return run_local_hierarchy_prediction(config, started=started)
        selected_device = coordinated_phase(
            context,
            lambda: _selected_distributed_device(config, context),
            unexpected_code="invalid_resource",
            unexpected_message=(
                "Unable to select the hierarchy prediction device."
            ),
        )
        context = start_process_group(context, selected_device)
        coordinated_phase(
            context,
            enforce_offline_environment,
            unexpected_code="internal_error",
            unexpected_message="Unable to enforce offline prediction.",
        )
        return _run_distributed(
            context, config, selected_device, started
        )
    finally:
        close_distributed_context(context)
