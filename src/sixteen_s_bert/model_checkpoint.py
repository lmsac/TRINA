import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from ._publication import (
    create_private_sibling_staging,
    discard_private_staging,
    publish_directory_no_replace,
)
from .contracts import write_json
from .vendor_loader import load_vendor_package


THIN_MODEL_CHECKPOINT_FILES = frozenset(
    {"model.safetensors", "config.json", "metadata.json"}
)
TOKENIZER_BUNDLE_FILES = frozenset(
    {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"}
)
MODEL_RUNTIME_FILES = frozenset(
    {
        "__init__.py",
        "configuration_bert.py",
        "bert_layers.py",
        "bert_padding.py",
        "flash_attn_triton.py",
        "config.json",
        "LICENSE",
    }
)
_CHECKPOINT_ARCHITECTURES = {
    "masked_lm": "BertForMaskedLM",
    "sequence_classifier": "BertForSequenceClassification",
}
_RUNTIME_AUTO_MAP = {
    "AutoConfig": "configuration_bert.BertConfig",
    "AutoModel": "bert_layers.BertModel",
    "AutoModelForMaskedLM": "bert_layers.BertForMaskedLM",
    "AutoModelForSequenceClassification": (
        "bert_layers.BertForSequenceClassification"
    ),
}
_CANONICAL_SPECIAL_TOKENS = {
    "pad_token": ("[PAD]", 0),
    "unk_token": ("[UNK]", 1),
    "cls_token": ("[CLS]", 2),
    "sep_token": ("[SEP]", 3),
    "mask_token": ("[MASK]", 4),
}
_MASKED_LM_DEFINITION_FIELDS = frozenset(
    {
        "architectures",
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
        "max_position_embeddings",
        "alibi_starting_size",
        "hidden_dropout_prob",
        "attention_probs_dropout_prob",
        "hidden_act",
        "initializer_range",
        "layer_norm_eps",
        "type_vocab_size",
        "position_embedding_type",
        "use_cache",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        "mask_token_id",
    }
)
_HIERARCHY_PREPROCESSING = "uppercase-iupac-v1"


class ModelCheckpointError(RuntimeError):
    """A Thin Model Checkpoint is invalid or incompatible with its resources."""


@dataclass(frozen=True)
class LoadedModelCheckpoint:
    checkpoint: Path
    tokenizer_bundle: Path
    model_runtime: Path
    model: Any
    tokenizer: Any
    config: Dict[str, Any]
    metadata: Dict[str, Any]


@dataclass(frozen=True)
class InitializedMaskedLM:
    model_definition: Path
    tokenizer_bundle: Path
    model_runtime: Path
    model: Any
    tokenizer: Any
    config: Dict[str, Any]


@dataclass(frozen=True)
class InitializedSequenceClassifier:
    base_checkpoint: Path
    tokenizer_bundle: Path
    model_runtime: Path
    model: Any
    tokenizer: Any
    config: Dict[str, Any]
    metadata: Dict[str, Any]


@dataclass(frozen=True)
class ValidatedThinModelCheckpoint:
    checkpoint: Path
    checkpoint_type: str
    config: Dict[str, Any]
    metadata: Dict[str, Any]


def _read_json_mapping(path: Path, description: str) -> Dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ModelCheckpointError(
            f"Unable to read {description} as UTF-8 JSON: {path}: {error}"
        ) from error
    if not isinstance(value, dict):
        raise ModelCheckpointError(f"{description} must be a JSON object: {path}")
    return value


def _require_exact_directory(
    path: Path, expected: frozenset, description: str
) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir() or resolved.is_symlink():
        raise ModelCheckpointError(
            f"{description} must be an existing regular directory: {resolved}"
        )
    observed = {child.name for child in resolved.iterdir()}
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ModelCheckpointError(
            f"{description} has the wrong contents; missing={missing}, extra={extra}."
        )
    invalid = sorted(
        name
        for name in expected
        if not (resolved / name).is_file() or (resolved / name).is_symlink()
    )
    if invalid:
        raise ModelCheckpointError(
            f"{description} requires regular, non-linked files: {invalid}."
        )
    return resolved


def _validate_metadata(metadata: Mapping[str, Any]) -> str:
    common = {"schema_version", "checkpoint_type"}
    if not common.issubset(metadata):
        raise ModelCheckpointError(
            "metadata.json requires schema_version and checkpoint_type."
        )
    if type(metadata["schema_version"]) is not int or metadata["schema_version"] != 2:
        raise ModelCheckpointError("metadata schema_version must be the integer 2.")
    checkpoint_type = metadata["checkpoint_type"]
    if (
        not isinstance(checkpoint_type, str)
        or checkpoint_type not in _CHECKPOINT_ARCHITECTURES
    ):
        raise ModelCheckpointError(
            f"Unsupported checkpoint_type: {checkpoint_type!r}."
        )
    if checkpoint_type == "masked_lm":
        if set(metadata) != common:
            raise ModelCheckpointError(
                "Masked-LM metadata must contain exactly schema_version and "
                "checkpoint_type."
            )
    else:
        required = common | {"num_labels", "label2id", "id2label"}
        allowed = required | {"temperature"}
        if not required <= set(metadata) or not set(metadata) <= allowed:
            raise ModelCheckpointError(
                "Classifier metadata must contain schema_version, "
                "checkpoint_type, num_labels, label2id, and id2label, with "
                "only an optional temperature."
            )
        _validate_classifier_labels(metadata)
        if "temperature" in metadata:
            temperature = metadata["temperature"]
            if (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature)
                or temperature <= 0
            ):
                raise ModelCheckpointError(
                    "Classifier temperature must be finite and positive."
                )
    return str(checkpoint_type)


def _validate_classifier_labels(metadata: Mapping[str, Any]) -> None:
    num_labels = metadata.get("num_labels")
    if (
        isinstance(num_labels, bool)
        or not isinstance(num_labels, int)
        or num_labels <= 0
    ):
        raise ModelCheckpointError(
            "Classifier num_labels must be a positive integer."
        )
    label2id = metadata.get("label2id")
    id2label = metadata.get("id2label")
    if not isinstance(label2id, dict) or not isinstance(id2label, dict):
        raise ModelCheckpointError(
            "Classifier label2id and id2label must be JSON objects."
        )
    expected_ids = set(range(num_labels))
    observed_ids = set()
    for label, identifier in label2id.items():
        if not isinstance(label, str) or not label:
            raise ModelCheckpointError(
                "Classifier labels must be non-empty strings."
            )
        if isinstance(identifier, bool) or not isinstance(identifier, int):
            raise ModelCheckpointError(
                "Classifier label identifiers must be integers."
            )
        observed_ids.add(identifier)
    if len(label2id) != num_labels or observed_ids != expected_ids:
        raise ModelCheckpointError(
            "Classifier label2id must cover contiguous identifiers from zero."
        )
    expected_id2label = {
        str(identifier): label for label, identifier in label2id.items()
    }
    if id2label != expected_id2label:
        raise ModelCheckpointError(
            "Classifier id2label must be the exact inverse of label2id."
        )


def _model_config(
    model: Any,
    checkpoint_type: str,
    metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    expected_architecture = _CHECKPOINT_ARCHITECTURES[checkpoint_type]
    if model.__class__.__name__ != expected_architecture:
        raise ModelCheckpointError(
            f"checkpoint_type {checkpoint_type!r} requires {expected_architecture}."
        )
    config = getattr(model, "config", None)
    if config is None or not callable(getattr(config, "to_dict", None)):
        raise ModelCheckpointError("The model must expose a serializable config.")
    payload = dict(config.to_dict())
    payload["architectures"] = [expected_architecture]
    payload.pop("auto_map", None)
    payload.pop("_name_or_path", None)
    if checkpoint_type == "sequence_classifier":
        expected_label2id = metadata["label2id"]
        expected_id2label = {
            int(identifier): label
            for identifier, label in metadata["id2label"].items()
        }
        if (
            getattr(config, "num_labels", None) != metadata["num_labels"]
            or getattr(config, "label2id", None) != expected_label2id
            or getattr(config, "id2label", None) != expected_id2label
        ):
            raise ModelCheckpointError(
                "Classifier model config does not match checkpoint metadata."
            )
        payload["num_labels"] = metadata["num_labels"]
        payload["label2id"] = dict(expected_label2id)
        payload["id2label"] = dict(metadata["id2label"])
    return payload


def _safetensors_state(model: Any) -> Dict[str, Any]:
    try:
        state = model.state_dict()
    except Exception as error:
        raise ModelCheckpointError(f"Unable to read model state: {error}") from error
    if not isinstance(state, Mapping) or not state:
        raise ModelCheckpointError("The model state must be a non-empty mapping.")
    tensors: Dict[str, Any] = {}
    for name, tensor in state.items():
        if not isinstance(name, str) or not name:
            raise ModelCheckpointError("Model state keys must be non-empty strings.")
        if not hasattr(tensor, "detach"):
            raise ModelCheckpointError(f"Model state entry {name!r} is not a tensor.")
        tensors[name] = tensor.detach().cpu().contiguous().clone()
    return tensors


def save_thin_model_checkpoint(
    checkpoint: Path,
    model: Any,
    metadata: Mapping[str, Any],
) -> Path:
    destination = Path(checkpoint).expanduser().resolve()
    if os.path.lexists(destination):
        raise ModelCheckpointError(
            f"Thin Model Checkpoint destination already exists: {destination}"
        )
    checkpoint_type = _validate_metadata(metadata)
    config = _model_config(model, checkpoint_type, metadata)
    tensors = _safetensors_state(model)
    staging = create_private_sibling_staging(destination)
    try:
        save_file(tensors, str(staging / "model.safetensors"))
        write_json(staging / "config.json", config)
        write_json(staging / "metadata.json", dict(metadata))
        publish_directory_no_replace(staging, destination)
    except ModelCheckpointError:
        raise
    except Exception as error:
        raise ModelCheckpointError(
            f"Unable to save Thin Model Checkpoint at {destination}: {error}"
        ) from error
    finally:
        discard_private_staging(staging)
    return destination


def _positive_integer(config: Mapping[str, Any], name: str) -> int:
    value = config.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelCheckpointError(
            f"config.json requires positive integer {name}."
        )
    return value


def _validate_config(
    config: Mapping[str, Any], metadata: Mapping[str, Any]
) -> str:
    checkpoint_type = _validate_metadata(metadata)
    architecture = _CHECKPOINT_ARCHITECTURES[checkpoint_type]
    if config.get("architectures") != [architecture]:
        raise ModelCheckpointError(
            f"config.json must declare exactly architecture {architecture}."
        )
    for name in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
        "max_position_embeddings",
    ):
        _positive_integer(config, name)
    if checkpoint_type == "sequence_classifier":
        _validate_classifier_labels(config)
        if (
            config.get("num_labels") != metadata["num_labels"]
            or config.get("label2id") != metadata["label2id"]
            or config.get("id2label") != metadata["id2label"]
        ):
            raise ModelCheckpointError(
                "Classifier config labels do not match metadata.json."
            )
    return architecture


def validate_thin_model_checkpoint_structure(
    checkpoint: Path,
    *,
    expected_checkpoint_type: str = "",
) -> ValidatedThinModelCheckpoint:
    checkpoint_path = _require_exact_directory(
        Path(checkpoint), THIN_MODEL_CHECKPOINT_FILES, "Thin Model Checkpoint"
    )
    config = _read_json_mapping(
        checkpoint_path / "config.json", "config.json"
    )
    metadata = _read_json_mapping(
        checkpoint_path / "metadata.json", "metadata.json"
    )
    _validate_config(config, metadata)
    checkpoint_type = str(metadata["checkpoint_type"])
    if (
        expected_checkpoint_type
        and checkpoint_type != expected_checkpoint_type
    ):
        raise ModelCheckpointError(
            "Thin Model Checkpoint has the wrong checkpoint_type; "
            f"expected={expected_checkpoint_type!r}, "
            f"observed={checkpoint_type!r}."
        )
    return ValidatedThinModelCheckpoint(
        checkpoint=checkpoint_path,
        checkpoint_type=checkpoint_type,
        config=config,
        metadata=metadata,
    )


def validate_sequence_classifier_checkpoint_structure(
    checkpoint: Path,
    base_checkpoint: Path,
    expected_label2id: Mapping[str, int],
) -> ValidatedThinModelCheckpoint:
    validated = validate_thin_model_checkpoint_structure(
        checkpoint,
        expected_checkpoint_type="sequence_classifier",
    )
    base = validate_thin_model_checkpoint_structure(
        base_checkpoint,
        expected_checkpoint_type="masked_lm",
    )
    incompatible_fields = sorted(
        name
        for name in _MASKED_LM_DEFINITION_FIELDS - {"architectures"}
        if validated.config.get(name) != base.config.get(name)
    )
    if incompatible_fields:
        raise ModelCheckpointError(
            "Classifier config.json is incompatible with the Base Checkpoint; "
            f"fields={incompatible_fields}."
        )
    if validated.config.get("problem_type") != "single_label_classification":
        raise ModelCheckpointError(
            "Classifier config.json must declare single_label_classification."
        )
    if validated.metadata.get("label2id") != dict(expected_label2id):
        raise ModelCheckpointError(
            "Classifier metadata labels do not match the Classifier Task."
        )
    hidden_size = int(validated.config["hidden_size"])
    num_labels = int(validated.metadata["num_labels"])
    try:
        with safe_open(
            str(base.checkpoint / "model.safetensors"),
            framework="pt",
            device="cpu",
        ) as base_weights:
            expected_shapes = {
                name: tuple(base_weights.get_slice(name).get_shape())
                for name in base_weights.keys()
                if name.startswith("bert.")
            }
        expected_shapes.update(
            {
                "bert.pooler.dense.weight": (hidden_size, hidden_size),
                "bert.pooler.dense.bias": (hidden_size,),
                "classifier.weight": (num_labels, hidden_size),
                "classifier.bias": (num_labels,),
            }
        )
        with safe_open(
            str(validated.checkpoint / "model.safetensors"),
            framework="pt",
            device="cpu",
        ) as classifier_weights:
            observed_names = set(classifier_weights.keys())
            missing = sorted(set(expected_shapes) - observed_names)
            extra = sorted(observed_names - set(expected_shapes))
            wrong_shapes = sorted(
                name
                for name in observed_names & set(expected_shapes)
                if tuple(classifier_weights.get_slice(name).get_shape())
                != expected_shapes[name]
            )
    except Exception as error:
        raise ModelCheckpointError(
            "Unable to validate classifier checkpoint tensor structure: "
            f"{error}"
        ) from error
    if missing or extra or wrong_shapes:
        raise ModelCheckpointError(
            "Classifier checkpoint tensors are incompatible; "
            f"missing={missing}, extra={extra}, wrong_shapes={wrong_shapes}."
        )
    return validated


def validate_hierarchy_classifier_checkpoint_compatibility(
    checkpoint: Path,
    reference: LoadedModelCheckpoint,
) -> ValidatedThinModelCheckpoint:
    """Validate a hierarchy classifier against one composed routing peer."""

    if reference.metadata.get("checkpoint_type") != "sequence_classifier":
        raise ModelCheckpointError(
            "The reference checkpoint must be a composed sequence classifier."
        )
    validated = validate_thin_model_checkpoint_structure(
        checkpoint,
        expected_checkpoint_type="sequence_classifier",
    )
    incompatible_fields = sorted(
        field
        for field in _MASKED_LM_DEFINITION_FIELDS - {"architectures"}
        if validated.config.get(field) != reference.config.get(field)
    )
    if incompatible_fields:
        raise ModelCheckpointError(
            "Sequence-classifier checkpoint is runtime incompatible; "
            f"fields={incompatible_fields}."
        )
    reference_contract = _hierarchy_classifier_runtime_contract(
        reference.config,
        tokenizer_max_length=reference.tokenizer.model_max_length,
        checkpoint=reference.checkpoint,
    )
    candidate_contract = _hierarchy_classifier_runtime_contract(
        validated.config,
        tokenizer_max_length=reference.tokenizer.model_max_length,
        checkpoint=validated.checkpoint,
    )
    hierarchy_fields = (
        "hierarchy_preprocessing",
        "hierarchy_sequence_length",
    )
    hierarchy_mismatches = [
        field
        for field, expected, observed in zip(
            hierarchy_fields, reference_contract, candidate_contract
        )
        if observed != expected
    ]
    if hierarchy_mismatches:
        raise ModelCheckpointError(
            "Sequence-classifier hierarchy runtime is incompatible; "
            f"fields={hierarchy_mismatches}."
        )

    expected_shapes = {
        name: tuple(tensor.shape)
        for name, tensor in reference.model.state_dict().items()
    }
    num_labels = int(validated.metadata["num_labels"])
    if "classifier.weight" in expected_shapes:
        expected_shapes["classifier.weight"] = (
            num_labels,
            *expected_shapes["classifier.weight"][1:],
        )
    if "classifier.bias" in expected_shapes:
        expected_shapes["classifier.bias"] = (num_labels,)
    weights_path = validated.checkpoint / "model.safetensors"
    try:
        with safe_open(
            str(weights_path), framework="pt", device="cpu"
        ) as weights:
            observed_names = set(weights.keys())
            missing = sorted(set(expected_shapes) - observed_names)
            extra = sorted(observed_names - set(expected_shapes))
            if missing or extra:
                raise ModelCheckpointError(
                    "Checkpoint tensor keys are incomplete; "
                    f"missing={missing}, extra={extra}."
                )
            wrong_shapes = sorted(
                name
                for name, expected_shape in expected_shapes.items()
                if tuple(weights.get_slice(name).get_shape())
                != expected_shape
            )
            if wrong_shapes:
                raise ModelCheckpointError(
                    "Checkpoint tensor shapes do not match the model; "
                    f"tensors={wrong_shapes}."
                )
    except ModelCheckpointError:
        raise
    except Exception as error:
        raise ModelCheckpointError(
            f"Unable to validate checkpoint tensor state: {weights_path}: {error}"
        ) from error
    return validated


def _hierarchy_classifier_runtime_contract(
    config: Mapping[str, Any],
    *,
    tokenizer_max_length: int,
    checkpoint: Path,
) -> Tuple[str, int]:
    preprocessing = config.get(
        "hierarchy_preprocessing", _HIERARCHY_PREPROCESSING
    )
    if preprocessing != _HIERARCHY_PREPROCESSING:
        raise ModelCheckpointError(
            "Unsupported hierarchy_preprocessing in classifier checkpoint "
            f"{checkpoint}: {preprocessing!r}."
        )
    sequence_length = config.get(
        "hierarchy_sequence_length", tokenizer_max_length
    )
    if (
        isinstance(sequence_length, bool)
        or not isinstance(sequence_length, int)
        or sequence_length <= 0
        or sequence_length > tokenizer_max_length
        or sequence_length > config["max_position_embeddings"]
    ):
        raise ModelCheckpointError(
            "hierarchy_sequence_length must be a positive integer within "
            f"the shared tokenizer and model capacity at {checkpoint}."
        )
    return preprocessing, sequence_length


def hierarchy_classifier_sequence_length(
    checkpoint: LoadedModelCheckpoint,
) -> int:
    """Return the validated shared hierarchy token sequence length."""

    _, sequence_length = _hierarchy_classifier_runtime_contract(
        checkpoint.config,
        tokenizer_max_length=checkpoint.tokenizer.model_max_length,
        checkpoint=checkpoint.checkpoint,
    )
    return sequence_length


def _load_tokenizer(tokenizer_bundle: Path, config: Mapping[str, Any]) -> Any:
    from transformers import PreTrainedTokenizerFast

    try:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(
            tokenizer_bundle, local_files_only=True
        )
    except Exception as error:
        raise ModelCheckpointError(
            f"Unable to load Tokenizer Bundle {tokenizer_bundle}: {error}"
        ) from error
    if len(tokenizer) != config["vocab_size"]:
        raise ModelCheckpointError(
            "Tokenizer Bundle vocabulary does not match config.json vocab_size."
        )
    for name, (expected_token, expected_id) in _CANONICAL_SPECIAL_TOKENS.items():
        if (
            getattr(tokenizer, name) != expected_token
            or tokenizer.convert_tokens_to_ids(expected_token) != expected_id
        ):
            raise ModelCheckpointError(
                f"Tokenizer Bundle {name} does not match canonical token "
                f"{expected_token!r} at identifier {expected_id}."
            )
    token_ids = {
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.cls_token_id,
        "eos_token_id": tokenizer.sep_token_id,
        "mask_token_id": tokenizer.mask_token_id,
    }
    for name, observed in token_ids.items():
        if config.get(name) != observed:
            raise ModelCheckpointError(
                f"Tokenizer Bundle does not match config.json {name}."
            )
    model_max_length = tokenizer.model_max_length
    if (
        isinstance(model_max_length, bool)
        or not isinstance(model_max_length, int)
        or model_max_length <= 0
        or model_max_length > config["max_position_embeddings"]
    ):
        raise ModelCheckpointError(
            "Tokenizer Bundle model_max_length exceeds checkpoint sequence capacity."
        )
    return tokenizer


def _validate_runtime_template(model_runtime: Path) -> None:
    template = _read_json_mapping(
        model_runtime / "config.json", "Vendored Model Runtime config.json"
    )
    if template.get("auto_map") != _RUNTIME_AUTO_MAP:
        raise ModelCheckpointError(
            "Vendored Model Runtime config.json has incompatible MosaicBERT "
            "architecture mappings."
        )


def _require_runtime_class(runtime_package: Any, name: str) -> Any:
    candidate = getattr(runtime_package, name, None)
    package_prefix = f"{runtime_package.__name__}."
    if not isinstance(candidate, type) or not candidate.__module__.startswith(
        package_prefix
    ):
        raise ModelCheckpointError(
            f"Vendored Model Runtime does not provide local {name}."
        )
    return candidate


def initialize_masked_lm(
    model_definition: Path,
    tokenizer_bundle: Path,
    model_runtime: Path,
) -> InitializedMaskedLM:
    definition_path = Path(model_definition).expanduser().resolve()
    if not definition_path.is_file() or definition_path.is_symlink():
        raise ModelCheckpointError(
            "Model Definition must be an existing regular JSON file: "
            f"{definition_path}"
        )
    tokenizer_path = _require_exact_directory(
        Path(tokenizer_bundle), TOKENIZER_BUNDLE_FILES, "Tokenizer Bundle"
    )
    runtime_path = _require_exact_directory(
        Path(model_runtime), MODEL_RUNTIME_FILES, "Vendored Model Runtime"
    )
    config = _read_json_mapping(definition_path, "Model Definition")
    missing_definition_fields = sorted(
        _MASKED_LM_DEFINITION_FIELDS - set(config)
    )
    if missing_definition_fields:
        raise ModelCheckpointError(
            "Model Definition is incomplete; missing="
            f"{missing_definition_fields}."
        )
    architecture = _validate_config(
        config,
        {"schema_version": 2, "checkpoint_type": "masked_lm"},
    )
    tokenizer = _load_tokenizer(tokenizer_path, config)
    _validate_runtime_template(runtime_path)
    try:
        runtime_package = load_vendor_package(
            runtime_path, force_reload=True, write_bytecode=False
        )
        config_type = _require_runtime_class(runtime_package, "BertConfig")
        model_type = _require_runtime_class(runtime_package, architecture)
        config_object = config_type(**config)
        model = model_type(config_object)
    except ModelCheckpointError:
        raise
    except Exception as error:
        raise ModelCheckpointError(
            f"Unable to initialize the masked-language model: {error}"
        ) from error
    return InitializedMaskedLM(
        model_definition=definition_path,
        tokenizer_bundle=tokenizer_path,
        model_runtime=runtime_path,
        model=model,
        tokenizer=tokenizer,
        config=config,
    )


def initialize_sequence_classifier(
    base_checkpoint: Path,
    tokenizer_bundle: Path,
    model_runtime: Path,
    label2id: Mapping[str, int],
) -> InitializedSequenceClassifier:
    metadata = {
        "schema_version": 2,
        "checkpoint_type": "sequence_classifier",
        "num_labels": len(label2id),
        "label2id": dict(label2id),
        "id2label": {
            str(identifier): label
            for label, identifier in label2id.items()
        },
    }
    _validate_metadata(metadata)
    validated = validate_thin_model_checkpoint_structure(
        Path(base_checkpoint), expected_checkpoint_type="masked_lm"
    )
    tokenizer_path = _require_exact_directory(
        Path(tokenizer_bundle), TOKENIZER_BUNDLE_FILES, "Tokenizer Bundle"
    )
    runtime_path = _require_exact_directory(
        Path(model_runtime), MODEL_RUNTIME_FILES, "Vendored Model Runtime"
    )
    config = dict(validated.config)
    config.update(
        {
            "architectures": ["BertForSequenceClassification"],
            "num_labels": metadata["num_labels"],
            "label2id": dict(metadata["label2id"]),
            "id2label": {
                int(identifier): label
                for identifier, label in metadata["id2label"].items()
            },
            "problem_type": "single_label_classification",
        }
    )
    config.pop("auto_map", None)
    config.pop("_name_or_path", None)
    try:
        tokenizer = _load_tokenizer(tokenizer_path, config)
        _validate_runtime_template(runtime_path)
        runtime_package = load_vendor_package(
            runtime_path, force_reload=True, write_bytecode=False
        )
        config_type = _require_runtime_class(runtime_package, "BertConfig")
        model_type = _require_runtime_class(
            runtime_package, "BertForSequenceClassification"
        )
        config_object = config_type(**config)
        model = model_type(config_object)
        classifier_state = model.state_dict()
        expected_encoder_names = {
            name
            for name in classifier_state
            if name.startswith("bert.")
            and not name.startswith("bert.pooler.")
        }
        weights_path = validated.checkpoint / "model.safetensors"
        with safe_open(
            str(weights_path), framework="pt", device="cpu"
        ) as weights:
            base_encoder_names = {
                name for name in weights.keys() if name.startswith("bert.")
            }
            missing = sorted(expected_encoder_names - base_encoder_names)
            extra = sorted(base_encoder_names - set(classifier_state))
            if missing or extra:
                raise ModelCheckpointError(
                    "Base Checkpoint encoder tensors are incomplete; "
                    f"missing={missing}, extra={extra}."
                )
            wrong_shapes = sorted(
                name
                for name in base_encoder_names
                if tuple(weights.get_slice(name).get_shape())
                != tuple(classifier_state[name].shape)
            )
            if wrong_shapes:
                raise ModelCheckpointError(
                    "Base Checkpoint encoder tensor shapes do not match the "
                    f"classifier: {wrong_shapes}."
                )
            transferable = {
                name: weights.get_tensor(name)
                for name in sorted(base_encoder_names)
            }
        load_result = model.load_state_dict(transferable, strict=False)
    except ModelCheckpointError:
        raise
    except Exception as error:
        raise ModelCheckpointError(
            f"Unable to initialize the sequence classifier: {error}"
        ) from error
    if load_result.unexpected_keys:
        raise ModelCheckpointError(
            "Classifier initialization produced unexpected encoder tensors: "
            f"{sorted(load_result.unexpected_keys)}."
        )
    model.train()
    return InitializedSequenceClassifier(
        base_checkpoint=validated.checkpoint,
        tokenizer_bundle=tokenizer_path,
        model_runtime=runtime_path,
        model=model,
        tokenizer=tokenizer,
        config=config,
        metadata=metadata,
    )


def load_thin_model_checkpoint(
    checkpoint: Path,
    tokenizer_bundle: Path,
    model_runtime: Path,
) -> LoadedModelCheckpoint:
    validated = validate_thin_model_checkpoint_structure(Path(checkpoint))
    checkpoint_path = validated.checkpoint
    tokenizer_path = _require_exact_directory(
        Path(tokenizer_bundle), TOKENIZER_BUNDLE_FILES, "Tokenizer Bundle"
    )
    runtime_path = _require_exact_directory(
        Path(model_runtime), MODEL_RUNTIME_FILES, "Vendored Model Runtime"
    )
    config = validated.config
    metadata = validated.metadata
    architecture = _CHECKPOINT_ARCHITECTURES[validated.checkpoint_type]
    tokenizer = _load_tokenizer(tokenizer_path, config)
    _validate_runtime_template(runtime_path)
    try:
        runtime_package = load_vendor_package(
            runtime_path, force_reload=True, write_bytecode=False
        )
        config_type = _require_runtime_class(runtime_package, "BertConfig")
        model_type = _require_runtime_class(runtime_package, architecture)
        config_object = config_type(**config)
        model = model_type(config_object)
        state = dict(
            load_file(
                str(checkpoint_path / "model.safetensors"), device="cpu"
            )
        )
    except ModelCheckpointError:
        raise
    except Exception as error:
        raise ModelCheckpointError(
            f"Unable to compose the Thin Model Checkpoint: {error}"
        ) from error

    expected_state = model.state_dict()
    missing = sorted(set(expected_state) - set(state))
    extra = sorted(set(state) - set(expected_state))
    if missing or extra:
        raise ModelCheckpointError(
            f"Checkpoint tensor keys are incomplete; missing={missing}, extra={extra}."
        )
    wrong_shapes = sorted(
        name
        for name, tensor in state.items()
        if tuple(tensor.shape) != tuple(expected_state[name].shape)
    )
    if wrong_shapes:
        raise ModelCheckpointError(
            f"Checkpoint tensor shapes do not match the model: {wrong_shapes}."
        )
    try:
        model.load_state_dict(state, strict=True)
    except Exception as error:
        raise ModelCheckpointError(
            f"Checkpoint state cannot be loaded completely: {error}"
        ) from error
    model.eval()
    return LoadedModelCheckpoint(
        checkpoint=checkpoint_path,
        tokenizer_bundle=tokenizer_path,
        model_runtime=runtime_path,
        model=model,
        tokenizer=tokenizer,
        config=config,
        metadata=metadata,
    )
