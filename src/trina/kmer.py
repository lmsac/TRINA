"""Reloadable train-only k-mer models and exhaustive genus-max retrieval.

Sequence normalization belongs to the caller. Character windows deliberately
retain X and every other supplied character, matching genus_idf_v3.py.
Retrieval visits every reference; blocking changes resource use, not coverage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from gpu_classifier import fit_classifiers as fit_gpu_classifiers


INACTIVE_SCORE = np.float32(-1e6)
FORMAT_VERSION = 1


def _emit(event, kind, **data):
    if event is not None:
        event(kind, **data)


def _dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _labels(y, nlabels, nrows):
    original = np.asarray(y)
    if original.ndim != 1 or len(original) != nrows:
        raise ValueError("One training label is required for every reference row")
    if not np.issubdtype(original.dtype, np.integer):
        raise ValueError("Label IDs must be integers")
    result = original.astype(np.int64, copy=False)
    if nlabels < 1 or (len(result) and (result.min() < 0 or result.max() >= nlabels)):
        raise ValueError("Training label IDs are outside the fixed model label space")
    return result


def _csr(x, name):
    if not sparse.issparse(x):
        raise TypeError(name + " must be a scipy sparse matrix")
    result = x.tocsr().astype(np.float32, copy=False)
    if not result.has_canonical_format:
        result = result.copy()
        result.sum_duplicates()
        result.sort_indices()
    if not np.isfinite(result.data).all() or (len(result.data) and result.data.min() < 0):
        raise ValueError(name + " must contain finite nonnegative features")
    return result


def _row_squared_norms(x, batch_size=4096):
    # Avoid another full-size CSR allocation when the reference bank is large.
    values = np.empty(x.shape[0], dtype=np.float32)
    for start in range(0, x.shape[0], batch_size):
        stop = min(start + batch_size, x.shape[0])
        block = x[start:stop]
        values[start:stop] = np.asarray(block.multiply(block).sum(axis=1)).ravel()
    return values


def _zero_rows(x):
    # Stored explicit zeros are uncommon, but count them correctly as well.
    return int(np.count_nonzero(_row_squared_norms(x) == 0))


def _normalized(presence, idf):
    x = presence.multiply(idf).tocsr().astype(np.float32, copy=False)
    x = normalize(x, norm="l2", copy=False)
    norms = _row_squared_norms(x)
    nonzero = norms != 0
    if not np.isfinite(x.data).all() or (nonzero.any() and np.max(abs(norms[nonzero] - 1)) > 2e-5):
        raise ValueError("Nonzero k-mer vectors failed L2 normalization checks")
    return x


@dataclass
class KmerRepresentation:
    vectorizer: CountVectorizer
    idf: np.ndarray
    support: np.ndarray
    train_vectors: sparse.csr_matrix
    train_y: np.ndarray
    k: int
    nlabels: int
    out: Path
    metadata: dict
    last_transform_stats: dict = field(default_factory=dict)

    @property
    def x(self):
        return self.train_vectors


def fit_representation(sequences, y, nlabels, k, out, event=None):
    """Fit binary character TF / rho=.5 genus IDF on unique training rows.

    Duplicate input strings are rejected rather than silently reordering or
    changing the caller's reference/label ledger. Individual zero-feature rows
    are allowed. An entirely empty training vocabulary cannot train a model.
    """
    if k not in (8, 10):
        raise ValueError("The k-mer representation requires k=8 or k=10")
    strings = list(sequences)
    if not strings or any(not isinstance(s, str) for s in strings):
        raise ValueError("Training sequences must be a nonempty collection of strings")
    target = _labels(y, int(nlabels), len(strings))
    seen = {}
    for index, sequence in enumerate(strings):
        previous = seen.get(sequence)
        if previous is not None:
            reason = "conflicting labels" if target[previous] != target[index] else "duplicate sequence"
            raise ValueError("Training inputs must be unique: " + reason)
        seen[sequence] = index
    del seen
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = ("vectorizer.joblib", "idf.npy", "support.npy", "train_y.npy", "train_vectors.npz", "representation.json")
    if any((out / name).exists() for name in names):
        raise FileExistsError("Representation artifacts already exist: " + str(out))
    started = time.monotonic()
    vectorizer = CountVectorizer(analyzer="char", ngram_range=(k, k),
                                 lowercase=False, binary=True, dtype=np.float32)
    presence = vectorizer.fit_transform(strings).tocsr()
    support = np.bincount(target, minlength=nlabels).astype(np.int64)
    active = support > 0
    # Double-precision accumulation of DF/GF precedes the declared FP32 vectors.
    document_frequency = np.bincount(presence.indices, minlength=presence.shape[1]).astype(np.float64)
    genus_frequency = np.asarray(presence.T @ (1.0 / support[target])).ravel()
    ordinary = np.log((1.0 + len(target)) / (1.0 + document_frequency)) + 1.0
    balanced = np.log((1.0 + int(active.sum())) / (1.0 + genus_frequency)) + 1.0
    idf = (0.5 * ordinary + 0.5 * balanced).astype(np.float32)
    x = _normalized(presence, idf)
    metadata = dict(format_version=FORMAT_VERSION, k=k, rho=0.5, tf="binary",
                    analyzer="char", lowercase=False, sequence_normalization="caller-owned; no character filtering",
                    training_rows=len(target), feature_columns=x.shape[1], nonzero=int(x.nnz),
                    nlabels=int(nlabels), active_labels=int(active.sum()), zero_feature_rows=_zero_rows(x),
                    vector_dtype="float32", idf_accumulation_dtype="float64",
                    sparse_bytes=int(x.data.nbytes + x.indices.nbytes + x.indptr.nbytes))
    joblib.dump(vectorizer, out / "vectorizer.joblib")
    np.save(out / "idf.npy", idf, allow_pickle=False)
    np.save(out / "support.npy", support, allow_pickle=False)
    np.save(out / "train_y.npy", target, allow_pickle=False)
    sparse.save_npz(out / "train_vectors.npz", x, compressed=False)
    np.savez(out / "frequency_counts.npz", document_frequency=document_frequency,
             genus_frequency=genus_frequency, ordinary_idf=ordinary, genus_balanced_idf=balanced)
    _dump(out / "representation.json", metadata)
    _emit(event, "representation_fitted", seconds=time.monotonic() - started, **metadata)
    return KmerRepresentation(vectorizer, idf, support, x, target, k, nlabels, out, metadata)


def load_representation(out):
    """Reload a trusted locally produced representation without original text."""
    out = Path(out)
    metadata = json.loads((out / "representation.json").read_text())
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported representation format")
    vectorizer = joblib.load(out / "vectorizer.joblib")
    idf = np.load(out / "idf.npy", allow_pickle=False)
    support = np.load(out / "support.npy", allow_pickle=False)
    x = _csr(sparse.load_npz(out / "train_vectors.npz"), "reference matrix")
    y = _labels(np.load(out / "train_y.npy", allow_pickle=False), metadata["nlabels"], x.shape[0])
    if x.shape != (metadata["training_rows"], metadata["feature_columns"]):
        raise ValueError("Saved reference matrix shape does not match its metadata")
    if idf.shape != (x.shape[1],) or idf.dtype != np.float32 or not np.isfinite(idf).all():
        raise ValueError("Invalid saved IDF")
    if not np.array_equal(support, np.bincount(y, minlength=metadata["nlabels"])):
        raise ValueError("Saved training support does not match reference labels")
    if len(vectorizer.vocabulary_) != x.shape[1] or vectorizer.ngram_range != (metadata["k"], metadata["k"]):
        raise ValueError("Saved vectorizer does not match the reference geometry")
    return KmerRepresentation(vectorizer, idf, support, x, y, metadata["k"], metadata["nlabels"], out, metadata)


def transform(model, seqs, event=None):
    """Transform new text using only frozen vocabulary and IDF; retain zero rows."""
    strings = list(seqs)
    if any(not isinstance(s, str) for s in strings):
        raise ValueError("Query sequences must be strings")
    if strings:
        presence = model.vectorizer.transform(strings).tocsr()
        presence.data[:] = 1.0
        x = _normalized(presence, model.idf)
    else:
        x = sparse.csr_matrix((0, len(model.idf)), dtype=np.float32)
    model.last_transform_stats = dict(rows=x.shape[0], features=x.shape[1], nonzero=int(x.nnz),
                                      zero_feature_rows=_zero_rows(x))
    _emit(event, "representation_transformed", **model.last_transform_stats)
    return x


def fit_classifiers(model, x, y, out, event=None, device="cuda"):
    """Fit the independent FP32 GPU Adam campaign; CPU is for synthetic checks."""
    return fit_gpu_classifiers(model, x, y, out, event=event, device=device)


def _score_array(out_path, shape):
    if out_path is None:
        return np.empty(shape, dtype=np.float32)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(str(out_path))
    return np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=shape)


def classifier_scores(model, x, nlabels, out_path=None, batch_size=2048):
    """Export reloaded OVR scores in the fixed model label order."""
    if isinstance(model, (str, Path)):
        model = joblib.load(model)
    x = _csr(x, "classifier queries")
    classes = _labels(model.classes_, int(nlabels), len(model.classes_))
    if batch_size < 1 or x.shape[1] != model.coef_.shape[1]:
        raise ValueError("Invalid classifier feature shape or batch size")
    result = _score_array(out_path, (x.shape[0], nlabels))
    for start in range(0, x.shape[0], batch_size):
        stop = min(start + batch_size, x.shape[0])
        raw = np.asarray(model.decision_function(x[start:stop]))
        if len(classes) == 2 and raw.ndim == 1:
            raw = np.column_stack((-raw, raw))
        if raw.shape != (stop - start, len(classes)) or not np.isfinite(raw).all():
            raise ValueError("Invalid classifier decision score output")
        result[start:stop] = INACTIVE_SCORE
        result[start:stop, classes] = raw.astype(np.float32)
    if isinstance(result, np.memmap):
        result.flush()
    return result


def _reference_boundaries(x, query_batch, reference_batch, bytes_available):
    """Account for int64 GPU CSR, FP32 values, dense product and workspace copy."""
    boundaries = []
    start = 0
    while start < x.shape[0]:
        high = min(start + reference_batch, x.shape[0])
        low = start + 1
        best = start
        while low <= high:
            stop = (low + high) // 2
            nnz = int(x.indptr[stop] - x.indptr[start])
            needed = nnz * 12 + (stop - start + 1) * 8 + (stop - start) * query_batch * 4 * 2
            if needed <= bytes_available:
                best = stop
                low = stop + 1
            else:
                high = stop - 1
        if best == start:
            raise MemoryError("One sparse reference row exceeds the conservative GPU budget")
        boundaries.append((start, best))
        start = best
    return boundaries


def retrieval_scores(reference_csr, y, query_csr, nlabels, out_path, device="cuda",
                     event=None, query_batch=128, reference_batch=32768):
    """Exhaustive FP32 max cosine per genus, returned as a .npy memmap.

    CUDA uses sparse-reference @ dense-query.T and disables TF32. CPU uses
    scipy sparse products for independent small-data checks. Neither path
    truncates candidates, references, sequence characters, or classes.
    Active labels have score zero for an all-zero query; inactive columns use
    -1e6. The caller owns the declared zero-query fallback or fusion policy.
    """
    if out_path is None:
        raise ValueError("Retrieval requires an output path for its score memmap")
    reference = _csr(reference_csr, "retrieval references")
    query = _csr(query_csr, "retrieval queries")
    y = _labels(y, int(nlabels), reference.shape[0])
    if not len(y) or reference.shape[1] != query.shape[1] or query_batch < 1 or reference_batch < 1:
        raise ValueError("Invalid retrieval shapes or batch sizes")
    active = np.flatnonzero(np.bincount(y, minlength=nlabels))
    if str(device) != "cpu" and not str(device).startswith("cuda"):
        raise ValueError("Retrieval device must be cpu or cuda[:index]")
    result = _score_array(out_path, (query.shape[0], nlabels))
    for start in range(0, query.shape[0], query_batch):
        result[start:start + query_batch] = INACTIVE_SCORE
        result[start:start + query_batch, active] = 0.0
    started = time.monotonic()
    plan = dict(device=str(device), dtype="float32", tf32=False, query_rows=query.shape[0],
                reference_rows=reference.shape[0], features=reference.shape[1], nlabels=int(nlabels),
                active_labels=len(active), query_zero_feature_rows=_zero_rows(query),
                reference_zero_feature_rows=_zero_rows(reference), exhaustive=True,
                inactive_score=float(INACTIVE_SCORE))
    metadata_path = Path(str(out_path) + ".metadata.json")

    if str(device) == "cpu":
        boundaries = [(lo, min(lo + reference_batch, len(y))) for lo in range(0, len(y), reference_batch)]
        plan.update(query_batch=query_batch, reference_batch=reference_batch, reference_blocks=len(boundaries),
                    method="scipy sparse reference @ sparse query.T")
        _dump(metadata_path, dict(status="running", **plan))
        _emit(event, "retrieval_started", **plan)
        for block_index, (lo, hi) in enumerate(boundaries):
            ref = reference[lo:hi]
            for start in range(0, query.shape[0], query_batch):
                stop = min(start + query_batch, query.shape[0])
                similarity = (ref @ query[start:stop].T).toarray().astype(np.float32, copy=False)
                if not np.isfinite(similarity).all():
                    raise ValueError("Non-finite CPU retrieval products")
                values = np.full((nlabels, stop - start), INACTIVE_SCORE, np.float32)
                np.maximum.at(values, y[lo:hi], similarity)
                np.maximum(result[start:stop], values.T, out=result[start:stop])
            _emit(event, "retrieval_reference_block_completed", block=block_index + 1,
                  blocks=len(boundaries), references_completed=hi, seconds=time.monotonic() - started)
    else:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA retrieval requested but CUDA is unavailable; use device='cpu' for synthetic checks")
        cuda_device = torch.device(device)
        if cuda_device.index is None:
            cuda_device = torch.device('cuda', torch.cuda.current_device())
        with torch.cuda.device(cuda_device), torch.inference_mode():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            free, total = torch.cuda.mem_get_info(cuda_device)
            cap = min(16 * 1024**3, int(free * 0.5))
            reserve = max(256 * 1024**2, int(cap * 0.25))
            # Two dense-query buffers and two class-reduction buffers, plus CSR
            # and products budgeted separately. Reduction index tensors expand
            # existing labels as a view instead of materializing R x Q indices.
            while query_batch > 1:
                fixed = 2 * query_batch * reference.shape[1] * 4 + 2 * query_batch * nlabels * 4
                if cap - reserve - fixed > 128 * 1024**2:
                    break
                query_batch = max(1, query_batch // 2)
            fixed = 2 * query_batch * reference.shape[1] * 4 + 2 * query_batch * nlabels * 4
            available = cap - reserve - fixed
            if available <= 0:
                raise MemoryError("GPU budget cannot accommodate one dense query and its reduction buffers")
            boundaries = _reference_boundaries(reference, query_batch, reference_batch, available)
            plan.update(query_batch=query_batch, reference_batch=max(hi - lo for lo, hi in boundaries),
                        reference_blocks=len(boundaries), allocation_cap_bytes=cap, initial_free_bytes=int(free),
                        reserve_bytes=reserve, method="torch sparse CSR reference @ dense query.T")
            _dump(metadata_path, dict(status="running", **plan))
            _emit(event, "retrieval_started", **plan)
            for block_index, (lo, hi) in enumerate(boundaries):
                ref = reference[lo:hi]
                indptr = torch.as_tensor(ref.indptr.astype(np.int64), device=cuda_device)
                indices = torch.as_tensor(ref.indices.astype(np.int64), device=cuda_device)
                data = torch.as_tensor(ref.data, device=cuda_device, dtype=torch.float32)
                bank = torch.sparse_csr_tensor(indptr, indices, data, size=ref.shape,
                                              device=cuda_device, dtype=torch.float32)
                targets = torch.as_tensor(y[lo:hi], device=cuda_device, dtype=torch.long)
                for start in range(0, query.shape[0], query_batch):
                    stop = min(start + query_batch, query.shape[0])
                    q = torch.as_tensor(query[start:stop].toarray(), device=cuda_device, dtype=torch.float32)
                    qt = q.T.contiguous()
                    similarity = torch.sparse.mm(bank, qt)
                    if not bool(torch.isfinite(similarity).all()):
                        raise ValueError("Non-finite CUDA retrieval products")
                    values = torch.full((nlabels, stop - start), float(INACTIVE_SCORE),
                                        device=cuda_device, dtype=torch.float32)
                    values.scatter_reduce_(0, targets[:, None].expand(-1, stop - start), similarity,
                                           reduce="amax", include_self=True)
                    block_values = values.T.cpu().numpy()
                    np.maximum(result[start:stop], block_values, out=result[start:stop])
                    del q, qt, similarity, values, block_values
                del bank, targets, indptr, indices, data, ref
                _emit(event, "retrieval_reference_block_completed", block=block_index + 1,
                      blocks=len(boundaries), references_completed=hi, seconds=time.monotonic() - started)
            torch.cuda.synchronize(cuda_device)
    result.flush()
    plan.update(status="completed", elapsed_seconds=time.monotonic() - started,
                shape=list(result.shape), score_path=str(out_path))
    _dump(metadata_path, plan)
    _emit(event, "retrieval_completed", **plan)
    return result
