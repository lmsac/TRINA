"""Version-two hierarchy prediction Public Operation."""

from typing import Dict

from ._distributed_hierarchy import run_hierarchy_prediction
from .config import ConfigurationSource
from .contracts import (
    PREDICT_HIERARCHY_OPERATION,
    run_python_operation,
)


def predict_hierarchy(configuration: ConfigurationSource) -> Dict[str, object]:
    return run_python_operation(
        PREDICT_HIERARCHY_OPERATION,
        run_hierarchy_prediction,
        configuration,
    )
