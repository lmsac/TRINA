"""Package-module entry point for single-host distributed operations."""

import argparse
import sys

from .cli import (
    predict_hierarchy_main,
    train_classifiers_main,
    train_mlm_main,
)


_DISTRIBUTED_OPERATIONS = {
    "predict_hierarchy": predict_hierarchy_main,
    "train_classifiers": train_classifiers_main,
    "train_mlm": train_mlm_main,
}


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Launch a distributed sixteen-s-bert operation."
    )
    parser.add_argument(
        "operation",
        choices=sorted(_DISTRIBUTED_OPERATIONS),
    )
    parsed, operation_arguments = parser.parse_known_args(arguments)
    return _DISTRIBUTED_OPERATIONS[parsed.operation](operation_arguments)


if __name__ == "__main__":
    raise SystemExit(main())
