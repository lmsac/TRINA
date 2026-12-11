import argparse
import sys

from .contracts import (
    EVALUATE_CLASSIFIER_OPERATION,
    PREDICT_CLASSIFIER_OPERATION,
    PREDICT_HIERARCHY_OPERATION,
    PREPARE_CORPUS_OPERATION,
    TRAIN_CLASSIFIERS_OPERATION,
    TRAIN_MLM_OPERATION,
    TRAIN_TOKENIZER_OPERATION,
    emit_operation_error,
    operation_error,
    run_operation_command,
)
from .classifier import evaluate_classifier, predict_classifier
from .classifier_training import train_classifiers
from .hierarchy import predict_hierarchy
from .mlm_training import train_mlm
from .prep import prepare_corpus
from .tokenizer_train import train_tokenizer


class _OperationArgumentError(ValueError):
    pass


class _OperationArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise _OperationArgumentError(message)


def _operation_main(operation, description, invoke, argv=None):
    parser = _OperationArgumentParser(
        description=description,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config", required=True, help="Path to the Operation Configuration."
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Present the same operation outcome for a human reader.",
    )
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parser.parse_args(arguments)
    except _OperationArgumentError as argument_error:
        error = operation_error(
            operation,
            "invalid_configuration",
            str(argument_error),
        )
        emit_operation_error(error, human="--human" in arguments)
        return 1
    return run_operation_command(
        operation,
        invoke,
        args.config,
        human=args.human,
    )


def prepare_corpus_main(argv=None):
    return _operation_main(
        PREPARE_CORPUS_OPERATION,
        "Publish a version-two Prepared Corpus Asset.",
        prepare_corpus,
        argv,
    )


def train_tokenizer_main(argv=None):
    return _operation_main(
        TRAIN_TOKENIZER_OPERATION,
        "Publish a version-two Tokenizer Bundle.",
        train_tokenizer,
        argv,
    )


def train_mlm_main(argv=None):
    return _operation_main(
        TRAIN_MLM_OPERATION,
        "Train a version-two masked-language model from scratch.",
        train_mlm,
        argv,
    )


def train_classifiers_main(argv=None):
    return _operation_main(
        TRAIN_CLASSIFIERS_OPERATION,
        "Train version-two taxonomy Classifier Tasks.",
        train_classifiers,
        argv,
    )


def evaluate_classifier_main(argv=None):
    return _operation_main(
        EVALUATE_CLASSIFIER_OPERATION,
        "Evaluate one explicit classifier dataset.",
        evaluate_classifier,
        argv,
    )


def predict_classifier_main(argv=None):
    return _operation_main(
        PREDICT_CLASSIFIER_OPERATION,
        "Predict one classifier over a version-two Prediction Input Set.",
        predict_classifier,
        argv,
    )


def predict_hierarchy_main(argv=None):
    return _operation_main(
        PREDICT_HIERARCHY_OPERATION,
        "Predict a taxonomy hierarchy over a version-two Prediction Input Set.",
        predict_hierarchy,
        argv,
    )
