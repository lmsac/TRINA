"""Fit or restore a training-only k-mer reference in the original format."""

import json
import os
import re
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from .assets import read_json, sha256, verify_sha256

_SEQUENCE_GAPS = re.compile(r"[\s\-.]+")
_NON_DNA_BASES = re.compile(r"[^ATCG]")


def normalize_sequence(sequence):
    """Apply the released genus model's sequence normalization."""
    bases = _SEQUENCE_GAPS.sub("", sequence.upper()).replace("U", "T")
    return _NON_DNA_BASES.sub("X", bases)


def _training_rows(path, *, normalize_sequences):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if (not isinstance(row, dict) or set(row) != {"sequence", "label_id"}
                    or not isinstance(row["sequence"], str) or type(row["label_id"]) is not int):
                raise ValueError(f"Invalid training row {number}: expected sequence and integer label_id")
            sequence = normalize_sequence(row["sequence"]) if normalize_sequences else row["sequence"]
            if not sequence.strip() or row["label_id"] < 0 or (normalize_sequences and len(sequence) < 4):
                raise ValueError(f"Invalid sequence or label_id in training row {number}")
            yield sequence, row["label_id"]


def build_reference(training, output, *, k, labels, fit_classifier=False):
    from .kmer import fit_classifiers, fit_representation

    if labels < 1:
        raise ValueError("--labels must be positive")
    if fit_classifier and k != 8:
        raise ValueError("The released linear classifier uses --k 8")
    sequences, targets = [], []
    for sequence, target in _training_rows(training, normalize_sequences=True):
        sequences.append(sequence)
        targets.append(target)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    from sixteen_s_bert._publication import publish_directory_no_replace
    with TemporaryDirectory(prefix=".reference-", dir=output.parent) as tmp:
        staging = Path(tmp) / "reference"
        model = fit_representation(sequences, targets, labels, k, staging)
        if fit_classifier:
            fit_classifiers(model, model.x, model.train_y, staging / "classifiers")
        publish_directory_no_replace(staging, output)
    return sha256(output / "train_vectors.npz")


def restore_reference(training, frozen, output, *, expected_sha256=None):
    import joblib
    import numpy as np
    from scipy import sparse
    from .kmer import _normalized

    if output.exists():
        raise FileExistsError(output)
    if output.suffix != ".npz":
        raise ValueError("--output must name an .npz file")
    metadata = read_json(frozen / "representation.json")
    nrows, ncols, nnz = (metadata[key] for key in ("training_rows", "feature_columns", "nonzero"))
    vectorizer = joblib.load(frozen / "vectorizer.joblib")
    idf = np.load(frozen / "idf.npy", allow_pickle=False)
    targets = np.load(frozen / "train_y.npy", allow_pickle=False)
    if (targets.shape != (nrows,) or idf.shape != (ncols,) or len(vectorizer.vocabulary_) != ncols
            or vectorizer.ngram_range != (metadata["k"], metadata["k"])):
        raise ValueError("Inconsistent frozen representation metadata")

    index_type = np.int64 if max(nrows, ncols, nnz) > np.iinfo(np.int32).max else np.int32
    values = np.empty(nnz, dtype=np.float32)
    indices = np.empty(nnz, dtype=index_type)
    pointers = np.empty(nrows + 1, dtype=index_type)
    pointers[0] = 0
    start = offset = 0
    pairs = _training_rows(training, normalize_sequences=False)
    while batch := list(islice(pairs, 4096)):
        sequences, labels = zip(*batch)
        end = start + len(batch)
        if end > nrows or not np.array_equal(targets[start:end], labels):
            raise ValueError(f"Frozen reference labels or row order differ at row {start + 1}")
        presence = vectorizer.transform(sequences).tocsr()
        presence.data[:] = 1.0
        block = _normalized(presence, idf)
        stop = offset + block.nnz
        if stop > nnz:
            raise ValueError("Rebuilt matrix has more stored entries than the original")
        values[offset:stop] = block.data
        indices[offset:stop] = block.indices
        pointers[start + 1:end + 1] = block.indptr[1:].astype(index_type, copy=False) + offset
        start, offset = end, stop
    if (start, offset) != (nrows, nnz):
        raise ValueError("Rebuilt matrix row or sparse entry count differs from the original")
    matrix = sparse.csr_matrix((values, indices, pointers), shape=(nrows, ncols), copy=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".reference-", dir=output.parent) as tmp:
        candidate = Path(tmp) / output.name
        sparse.save_npz(candidate, matrix, compressed=False)
        digest = verify_sha256(candidate, expected_sha256) if expected_sha256 else sha256(candidate)
        os.link(candidate, output)
    return digest
