import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, TypeVar


SCHEMA_VERSION = 2
PREPARE_CORPUS_OPERATION = "prepare_corpus"
TRAIN_TOKENIZER_OPERATION = "train_tokenizer"
TRAIN_MLM_OPERATION = "train_mlm"
TRAIN_CLASSIFIERS_OPERATION = "train_classifiers"
EVALUATE_CLASSIFIER_OPERATION = "evaluate_classifier"
PREDICT_CLASSIFIER_OPERATION = "predict_classifier"
PREDICT_HIERARCHY_OPERATION = "predict_hierarchy"
ERROR_CODES = frozenset(
    {
        "invalid_configuration",
        "invalid_input",
        "invalid_resource",
        "incompatible_model",
        "output_conflict",
        "execution_failed",
        "publication_failed",
        "internal_error",
    }
)
OperationReturn = TypeVar("OperationReturn")


class OperationError(RuntimeError):
    """A failed Public Operation carrying its complete Error Result."""

    def __init__(self, result: Mapping[str, Any]):
        self.result = dict(result)
        error = self.result["error"]
        super().__init__(str(error["message"]))

    @property
    def code(self) -> str:
        return str(self.result["error"]["code"])

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.result)


def _json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(child) for child in value]
    return repr(value)


def operation_error(
    operation: str,
    code: str,
    message: str,
    *,
    context: Optional[Mapping[str, Any]] = None,
) -> OperationError:
    if code not in ERROR_CODES:
        raise ValueError(f"Unknown operation error code: {code}")
    return OperationError(
        {
            "schema_version": SCHEMA_VERSION,
            "operation": operation,
            "status": "error",
            "error": {
                "code": code,
                "message": message,
                "context": _json_compatible(context or {}),
            },
        }
    )


def operation_result(
    operation: str,
    output_root: Path,
    *,
    artifacts: Iterable[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    details: Mapping[str, Any],
    execution: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "operation": operation,
        "status": "success",
        "output_root": str(output_root.resolve()),
        "artifacts": [dict(artifact) for artifact in artifacts],
        "metrics": dict(metrics),
        "details": dict(details),
        "execution": dict(execution),
    }


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def serialize_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def is_rank_zero_process() -> bool:
    rank = os.environ.get("RANK")
    if rank is not None:
        return rank == "0"
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None:
        return local_rank == "0"
    return True


def emit_operation_error(error: OperationError, *, human: bool) -> None:
    if not is_rank_zero_process():
        return
    if human:
        print(f"{error.code}: {error}", file=sys.stderr)
    else:
        print(serialize_json(error.result), end="", file=sys.stderr)


def run_operation_command(
    operation: str,
    invoke: Callable[[Any], Mapping[str, Any]],
    configuration: Any,
    *,
    human: bool,
) -> int:
    try:
        result = invoke(configuration)
    except OperationError as error:
        emit_operation_error(error, human=human)
        return 1
    if is_rank_zero_process():
        if human:
            print(f"{operation} succeeded: {result['output_root']}")
        else:
            print(serialize_json(result), end="")
    return 0


def run_python_operation(
    operation: str,
    invoke: Callable[[Any], OperationReturn],
    configuration: Any,
) -> OperationReturn:
    try:
        return invoke(configuration)
    except OperationError:
        raise
    except OSError as error:
        raise operation_error(
            operation,
            "publication_failed",
            "Unable to create or write the private publication staging directory.",
            context={"reason": str(error)},
        ) from error
    except Exception as error:
        raise operation_error(
            operation,
            "internal_error",
            "The operation failed unexpectedly.",
            context={"reason": str(error)},
        ) from error
