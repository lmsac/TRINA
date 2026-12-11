import time
from pathlib import Path
from typing import Dict

from ._publication import (
    create_private_sibling_staging,
    discard_private_staging,
    publish_operation_output,
    require_unowned_output_root,
)
from .config import ConfigurationSource, load_operation_config
from .contracts import (
    TRAIN_TOKENIZER_OPERATION,
    operation_error,
    operation_result,
    run_python_operation,
    write_json,
)


SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
INITIAL_ALPHABET = list("ACGTN")


def _validate_training_text(path: Path) -> int:
    if not path.is_file():
        raise operation_error(
            TRAIN_TOKENIZER_OPERATION,
            "invalid_input",
            "The tokenizer input must be an existing regular text file.",
            context={"path": str(path)},
        )
    try:
        with path.open("r", encoding="utf-8") as handle:
            training_sequences = sum(1 for line in handle if line.strip())
    except (OSError, UnicodeError) as error:
        raise operation_error(
            TRAIN_TOKENIZER_OPERATION,
            "invalid_input",
            "Unable to read the tokenizer input as UTF-8 text.",
            context={"path": str(path), "reason": str(error)},
        ) from error
    if training_sequences == 0:
        raise operation_error(
            TRAIN_TOKENIZER_OPERATION,
            "invalid_input",
            "The tokenizer input must contain at least one non-empty line.",
            context={"path": str(path)},
        )
    return training_sequences


def _train_tokenizer(configuration: ConfigurationSource) -> Dict[str, object]:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    started = time.monotonic()
    config = load_operation_config(
        configuration, expected_operation=TRAIN_TOKENIZER_OPERATION
    )
    output_root = config.output_root
    require_unowned_output_root(TRAIN_TOKENIZER_OPERATION, output_root)
    training_sequences = _validate_training_text(config.input_path)

    staging = create_private_sibling_staging(output_root)
    try:
        tokenizer_dir = staging / "tokenizer"
        tokenizer_dir.mkdir()
        try:
            tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
            trainer = trainers.BpeTrainer(
                vocab_size=config.vocab_size,
                min_frequency=config.min_frequency,
                special_tokens=SPECIAL_TOKENS,
                initial_alphabet=INITIAL_ALPHABET,
                show_progress=False,
            )
            tokenizer.train([str(config.input_path)], trainer=trainer)
            cls_id = tokenizer.token_to_id("[CLS]")
            sep_id = tokenizer.token_to_id("[SEP]")
            if cls_id is None or sep_id is None:
                raise ValueError("trained tokenizer is missing required special tokens")
            tokenizer.post_processor = processors.TemplateProcessing(
                single="[CLS] $A [SEP]",
                pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
            )
            wrapped = PreTrainedTokenizerFast(
                tokenizer_object=tokenizer,
                unk_token="[UNK]",
                cls_token="[CLS]",
                sep_token="[SEP]",
                pad_token="[PAD]",
                mask_token="[MASK]",
            )
            wrapped.model_max_length = config.model_max_length
        except Exception as error:
            raise operation_error(
                TRAIN_TOKENIZER_OPERATION,
                "execution_failed",
                "Tokenizer training failed.",
                context={"reason": str(error)},
            ) from error

        try:
            tokenizer.save(str(tokenizer_dir / "tokenizer.json"))
            write_json(
                tokenizer_dir / "tokenizer_config.json",
                {
                    "clean_up_tokenization_spaces": True,
                    "cls_token": "[CLS]",
                    "mask_token": "[MASK]",
                    "model_max_length": config.model_max_length,
                    "pad_token": "[PAD]",
                    "sep_token": "[SEP]",
                    "tokenizer_class": "PreTrainedTokenizerFast",
                    "unk_token": "[UNK]",
                },
            )
            write_json(
                tokenizer_dir / "special_tokens_map.json",
                {
                    "cls_token": "[CLS]",
                    "mask_token": "[MASK]",
                    "pad_token": "[PAD]",
                    "sep_token": "[SEP]",
                    "unk_token": "[UNK]",
                },
            )
        except Exception as error:
            raise operation_error(
                TRAIN_TOKENIZER_OPERATION,
                "publication_failed",
                "Unable to write the private Tokenizer Bundle staging directory.",
                context={"output_root": str(output_root), "reason": str(error)},
            ) from error

        metrics = {
            "training_sequences": training_sequences,
            "vocab_size": len(wrapped),
        }
        details = {
            "model_type": "BPE",
            "pre_tokenizer": "WhitespaceSplit",
            "special_tokens": list(SPECIAL_TOKENS),
            "initial_alphabet": list(INITIAL_ALPHABET),
            "requested_vocab_size": config.vocab_size,
            "min_frequency": config.min_frequency,
            "model_max_length": config.model_max_length,
        }
        result = operation_result(
            TRAIN_TOKENIZER_OPERATION,
            output_root,
            artifacts=[
                {
                    "kind": "tokenizer_bundle",
                    "path": "tokenizer",
                    "media_type": (
                        "application/vnd.sixteen-s-bert.tokenizer-bundle"
                    ),
                }
            ],
            metrics=metrics,
            details=details,
            execution={"elapsed_seconds": max(0.0, time.monotonic() - started)},
        )
        publish_operation_output(
            TRAIN_TOKENIZER_OPERATION, staging, output_root, result
        )
        return result
    finally:
        discard_private_staging(staging)


def train_tokenizer(configuration: ConfigurationSource) -> Dict[str, object]:
    return run_python_operation(
        TRAIN_TOKENIZER_OPERATION, _train_tokenizer, configuration
    )
