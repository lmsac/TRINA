"""Independent FP32 minibatch Adam experiment on frozen sparse k8 features.

This optimizer is not the original sklearn per-example SGD experiment.  The
production entry point fixes its protocol and accepts training data only.  Saved
models contain NumPy arrays and can predict with SciPy without a CUDA runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import joblib
import numpy as np
from scipy import sparse
import scipy


_FIXED_PROTOCOL = {
    "format_version": 1,
    "experiment": "independent_sparse_k8_fp32_minibatch_adam",
    "representation_k": 8,
    "objective": "sum_classes(mean_rows(sample_weight * squared_hinge)) + alpha/2 * sum(W**2)",
    "one_vs_rest_targets": "true class +1; other active classes -1",
    "sample_weight": "sqrt(N / (active_classes * train_support[y])), normalized to global mean 1",
    "optimizer": "torch.optim.Adam",
    "optimizer_foreach": False,
    "weight_decay": "coupled L2: alpha on W, zero on bias; not AdamW",
    "alphas": [1e-5, 1e-4],
    "lr": 0.01,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "amsgrad": False,
    "epochs": 60,
    "batch_size": 1024,
    "seed": 42,
    "initialization": "zero W and bias",
    "shuffle": "fresh numpy.random.RandomState(seed) per alpha; permutation(N) each epoch",
    "last_batch": "retained; loss divided by actual batch rows",
    "sample_weight_batch_normalization": False,
    "input_layout": "SciPy CSR on CPU; one sparse COO minibatch on training device",
    "parameter_layout": "features by active classes",
    "dtype": "float32",
    "tf32": False,
    "determinism": "fixed seed and row order; CUDA sparse reductions need not be bitwise deterministic",
    "epoch_loss": "row-weighted mean of pre-update minibatch data losses; end-of-epoch L2 reported separately",
    "memory_limit_bytes": 32 * 1024**3,
    "free_memory_reserve_bytes": 4 * 1024**3,
    "memory_parameter_multiplier": 8,
    "memory_workspace_reserve_bytes": 512 * 1024**2,
}
# A normal dict is intentional: callers can embed it directly in JSON manifests.
# fit_classifiers uses the private protocol so callers cannot alter formal defaults.
TRAINING_PROTOCOL = copy.deepcopy(_FIXED_PROTOCOL)


def _emit(event, kind, **data):
    if event is not None:
        event(kind, **data)


def _dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _csr(x):
    if not sparse.issparse(x):
        raise TypeError("Classifier features must be a SciPy sparse matrix")
    result = x.tocsr().astype(np.float32, copy=False)
    if not result.has_canonical_format:
        result = result.copy()
        result.sum_duplicates()
        result.sort_indices()
    if not np.isfinite(result.data).all() or (result.nnz and result.data.min() < 0):
        raise ValueError("Classifier features must be finite and nonnegative")
    return result


def _training_inputs(model, x, y):
    if int(model.k) != 8:
        raise ValueError("The GPU classifier protocol uses frozen k8 features only")
    x = _csr(x)
    original_y = np.asarray(y)
    if (original_y.ndim != 1 or len(original_y) != x.shape[0]
            or not np.issubdtype(original_y.dtype, np.integer)):
        raise ValueError("One integer training label is required per feature row")
    y = original_y.astype(np.int64, copy=False)
    nlabels = int(model.nlabels)
    if not len(y) or x.shape[1] < 1 or y.min() < 0 or y.max() >= nlabels:
        raise ValueError("Empty training data or labels outside the frozen label space")
    if not np.array_equal(y, model.train_y):
        raise ValueError("Classifier labels must match the frozen training reference ledger")
    if x.shape != model.train_vectors.shape:
        raise ValueError("Classifier features must match the frozen training representation shape")
    support = np.bincount(y, minlength=nlabels).astype(np.int64)
    if not np.array_equal(support, model.support):
        raise ValueError("Classifier support must match the frozen training representation")
    classes = np.flatnonzero(support).astype(np.int64)
    if len(classes) < 2:
        raise ValueError("At least two active training classes are required")
    local_y = np.searchsorted(classes, y).astype(np.int64)
    weights = np.sqrt(len(y) / (len(classes) * support[y].astype(np.float64)))
    weights /= weights.mean()
    return x, local_y, weights.astype(np.float32), classes


@dataclass
class GPULinearClassifier:
    """Portable active-class OVR model with sklearn-compatible score attributes."""

    classes_: np.ndarray
    coef_: np.ndarray
    intercept_: np.ndarray
    n_iter_: int
    alpha: float
    training_protocol_: dict
    loss_history_: list
    environment_: dict
    memory_: dict
    sample_weight_summary_: dict

    @property
    def n_features_in_(self):
        return int(self.coef_.shape[1])

    def decision_function(self, x):
        """Return FP32 columns in classes_ order, including the two-class case."""
        x = _csr(x)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Query features do not match the frozen classifier")
        return np.asarray(x @ self.coef_.T + self.intercept_, dtype=np.float32)

    def predict(self, x):
        return self.classes_[np.argmax(self.decision_function(x), axis=1)]


def _resolve_device(device):
    import torch

    resolved = torch.device(device)
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; CPU fallback is forbidden")
        index = torch.cuda.current_device() if resolved.index is None else resolved.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError("Requested CUDA device does not exist")
        return torch.device("cuda", index)
    if resolved.type != "cpu":
        raise ValueError("This protocol supports CUDA, or CPU for synthetic verification")
    return resolved


def _memory_plan(x, nclasses, device, config):
    """Bound Adam temporaries conservatively without changing any batch sizes."""
    import torch

    batch_rows = min(int(config["batch_size"]), x.shape[0])
    row_nnz = np.diff(x.indptr).astype(np.int64, copy=False)
    # Sum of the densest rows bounds any shuffled minibatch, without densifying X.
    if batch_rows < len(row_nnz):
        worst_batch_nnz = int(np.partition(row_nnz, len(row_nnz) - batch_rows)[-batch_rows:].sum())
    else:
        worst_batch_nnz = int(row_nnz.sum())
    parameter_bytes = int((x.shape[1] + 1) * nclasses * 4)
    sparse_workspace_bytes = worst_batch_nnz * 20 * 3
    dense_batch_workspace_bytes = batch_rows * nclasses * 4 * 16
    estimate = (parameter_bytes * int(config["memory_parameter_multiplier"])
                + sparse_workspace_bytes + dense_batch_workspace_bytes
                + int(config["memory_workspace_reserve_bytes"]))
    plan = {
        "parameter_bytes": parameter_bytes,
        "parameter_multiplier": int(config["memory_parameter_multiplier"]),
        "worst_minibatch_rows": batch_rows,
        "worst_minibatch_nnz": worst_batch_nnz,
        "sparse_workspace_bytes": sparse_workspace_bytes,
        "dense_batch_workspace_bytes": dense_batch_workspace_bytes,
        "fixed_workspace_reserve_bytes": int(config["memory_workspace_reserve_bytes"]),
        "estimated_peak_additional_bytes": estimate,
        "configured_limit_bytes": int(config["memory_limit_bytes"]),
        "cuda_initial_allocated_bytes": None,
        "cuda_initial_reserved_bytes": None,
        "cuda_free_bytes": None,
        "cuda_total_bytes": None,
        "effective_budget_bytes": None,
    }
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        budget = min(int(config["memory_limit_bytes"]),
                     int(free) - int(config["free_memory_reserve_bytes"]))
        plan.update(cuda_initial_allocated_bytes=int(torch.cuda.memory_allocated(device)),
                    cuda_initial_reserved_bytes=int(torch.cuda.memory_reserved(device)),
                    cuda_free_bytes=int(free), cuda_total_bytes=int(total),
                    effective_budget_bytes=budget)
        if estimate > budget:
            raise MemoryError("Fixed GPU training protocol exceeds memory budget: "
                              + json.dumps(plan, sort_keys=True))
        torch.cuda.reset_peak_memory_stats(device)
    return plan


def _environment(device):
    import torch

    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "torch_cuda_build": torch.version.cuda,
        "device": str(device),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_device_name": None,
        "cuda_device_capability": None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if device.type == "cuda":
        result["cuda_device_name"] = torch.cuda.get_device_name(device)
        result["cuda_device_capability"] = list(torch.cuda.get_device_capability(device))
    return result


def _sparse_batch(x, indices, device):
    import torch

    block = x[indices].tocoo(copy=False)
    coordinates = np.vstack((block.row, block.col)).astype(np.int64, copy=False)
    index_tensor = torch.from_numpy(coordinates).to(device=device)
    values = torch.from_numpy(block.data).to(device=device, dtype=torch.float32)
    return torch.sparse_coo_tensor(index_tensor, values, block.shape,
                                  dtype=torch.float32, device=device).coalesce()


def _weighted_squared_hinge(scores, local_y, sample_weight):
    """Sum the per-class weighted row means; do not divide by class count."""
    import torch

    if scores.ndim != 2 or scores.shape[0] == 0:
        raise ValueError("Scores must contain a nonempty rows-by-active-classes matrix")
    targets = torch.full_like(scores, -1.0)
    targets.scatter_(1, local_y[:, None], 1.0)
    margin = torch.relu(1.0 - targets * scores)
    return (margin.square() * sample_weight[:, None]).sum() / scores.shape[0]


def _make_optimizer(weight, bias, alpha, config):
    import torch

    return torch.optim.Adam(
        [{"params": [weight], "weight_decay": float(alpha)},
         {"params": [bias], "weight_decay": 0.0}],
        lr=float(config["lr"]), betas=tuple(config["betas"]),
        eps=float(config["eps"]), amsgrad=bool(config["amsgrad"]),
        foreach=False,
    )


def _check_cpu_parameters(*arrays):
    for array in arrays:
        flat = array.reshape(-1)
        for start in range(0, flat.size, 4 * 1024**2):
            if not np.isfinite(flat[start:start + 4 * 1024**2]).all():
                raise FloatingPointError("Training produced non-finite classifier parameters")


def _train_candidate(*, x, local_y, sample_weight, classes, alpha, device, config, event=None):
    """Internal engine; tests may explicitly supply a tiny marked config.

    The public fit_classifiers entry point always supplies the fixed protocol.
    L2 is applied once by Adam's weight parameter group.  Only the data term is
    backpropagated, so the bias is unregularized and L2 is not double-counted.
    """
    import torch

    started = time.monotonic()
    config = copy.deepcopy(config)
    if int(config["epochs"]) < 1 or int(config["batch_size"]) < 1:
        raise ValueError("Epochs and batch size must be positive")
    device = _resolve_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(int(config["seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(config["seed"]))
    plan = _memory_plan(x, len(classes), device, config)
    environment = _environment(device)
    _emit(event, "gpu_classifier_preflight", alpha=float(alpha),
          memory=plan, environment=environment, training_protocol=config)
    weight = torch.zeros((x.shape[1], len(classes)), dtype=torch.float32,
                         device=device, requires_grad=True)
    bias = torch.zeros(len(classes), dtype=torch.float32, device=device, requires_grad=True)
    optimizer = _make_optimizer(weight, bias, alpha, config)
    rng = np.random.RandomState(int(config["seed"]))
    history = []
    steps = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        epoch_started = time.monotonic()
        order = rng.permutation(x.shape[0])
        online_data_sum = 0.0
        for start in range(0, len(order), int(config["batch_size"])):
            rows = order[start:start + int(config["batch_size"])]
            batch = _sparse_batch(x, rows, device)
            batch_y = torch.from_numpy(local_y[rows]).to(device=device, dtype=torch.int64)
            batch_weights = torch.from_numpy(sample_weight[rows]).to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            scores = torch.sparse.mm(batch, weight) + bias
            data_loss = _weighted_squared_hinge(scores, batch_y, batch_weights)
            loss_value = float(data_loss.detach().item())
            if not math.isfinite(loss_value):
                raise FloatingPointError("Non-finite squared-hinge training loss")
            data_loss.backward()
            optimizer.step()
            online_data_sum += loss_value * len(rows)
            steps += 1
            # Release graph, batch and score buffers before preparing the next COO.
            del data_loss, scores, batch, batch_y, batch_weights
        with torch.no_grad():
            regularizer = float((0.5 * float(alpha) * torch.linalg.vector_norm(weight).square()).item())
        if not math.isfinite(regularizer):
            raise FloatingPointError("Non-finite classifier regularization loss")
        entry = {
            "epoch": epoch,
            "optimizer_steps": steps,
            "rows_seen": int(epoch * x.shape[0]),
            "online_data_loss": online_data_sum / x.shape[0],
            "end_epoch_l2": regularizer,
            "online_data_plus_end_epoch_l2": online_data_sum / x.shape[0] + regularizer,
            "seconds": time.monotonic() - epoch_started,
            "cuda_peak_allocated_bytes": None,
            "cuda_peak_additional_allocated_bytes": None,
            "cuda_peak_reserved_bytes": None,
        }
        if device.type == "cuda":
            peak = int(torch.cuda.max_memory_allocated(device))
            additional = peak - plan["cuda_initial_allocated_bytes"]
            entry.update(cuda_peak_allocated_bytes=peak,
                         cuda_peak_additional_allocated_bytes=additional,
                         cuda_peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
            if additional > plan["effective_budget_bytes"]:
                raise MemoryError("Measured GPU memory exceeded the declared fixed-protocol budget")
        history.append(entry)
        _emit(event, "gpu_classifier_epoch", alpha=float(alpha), **entry)
    coefficients = np.ascontiguousarray(weight.detach().cpu().numpy().T, dtype=np.float32)
    intercept = np.array(bias.detach().cpu().numpy(), dtype=np.float32, copy=True)
    _check_cpu_parameters(coefficients, intercept)
    plan.update(cuda_peak_allocated_bytes=history[-1]["cuda_peak_allocated_bytes"],
                cuda_peak_additional_allocated_bytes=history[-1]["cuda_peak_additional_allocated_bytes"],
                cuda_peak_reserved_bytes=history[-1]["cuda_peak_reserved_bytes"])
    weight_summary = {
        "min": float(sample_weight.min()), "max": float(sample_weight.max()),
        "mean": float(sample_weight.mean(dtype=np.float64)),
        "sum": float(sample_weight.sum(dtype=np.float64)),
        "normalization_rows": int(len(sample_weight)),
    }
    result = GPULinearClassifier(
        classes_=np.array(classes, dtype=np.int64, copy=True), coef_=coefficients,
        intercept_=intercept, n_iter_=int(config["epochs"]), alpha=float(alpha),
        training_protocol_=config, loss_history_=history, environment_=environment,
        memory_=plan, sample_weight_summary_=weight_summary,
    )
    _emit(event, "gpu_classifier_training_complete", alpha=float(alpha),
          seconds=time.monotonic() - started, optimizer_steps=steps, memory=plan)
    return result


def fit_classifiers(model, x, y, out, event=None, device="cuda"):
    """Train and persist the two fixed-protocol candidates on training rows only."""
    x, local_y, sample_weight, classes = _training_inputs(model, x, y)
    device = _resolve_device(device)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidates = []
    for alpha in _FIXED_PROTOCOL["alphas"]:
        path = out / ("gpu-adam-alpha-" + format(alpha, ".0e") + ".joblib")
        for artifact in (path, path.with_suffix(".json"), path.with_suffix(".training.json")):
            if artifact.exists():
                raise FileExistsError("Classifier artifact already exists: " + str(artifact))
    for alpha in _FIXED_PROTOCOL["alphas"]:
        path = out / ("gpu-adam-alpha-" + format(alpha, ".0e") + ".joblib")
        progress_path = path.with_suffix(".training.json")
        progress = {
            "alpha": float(alpha), "completed": False,
            "training_rows": int(x.shape[0]), "feature_columns": int(x.shape[1]),
            "active_classes": classes.tolist(), "training_protocol": copy.deepcopy(_FIXED_PROTOCOL),
            "loss_history": [],
        }
        _dump(progress_path, progress)

        def record(kind, **data):
            if kind == "gpu_classifier_preflight":
                progress.update(memory=data["memory"], environment=data["environment"],
                                training_protocol=data["training_protocol"])
            elif kind == "gpu_classifier_epoch":
                progress["loss_history"].append({key: value for key, value in data.items() if key != "alpha"})
            elif kind == "gpu_classifier_training_complete":
                progress["memory"] = data["memory"]
                progress["training_seconds"] = data["seconds"]
            _dump(progress_path, progress)
            _emit(event, kind, **data)

        fitted = _train_candidate(
            x=x, local_y=local_y, sample_weight=sample_weight, classes=classes,
            alpha=alpha, device=device, config=copy.deepcopy(_FIXED_PROTOCOL), event=record,
        )
        temporary = path.with_name(path.name + ".tmp")
        joblib.dump(fitted, temporary, compress=0)
        temporary.replace(path)
        metadata = {
            "format_version": 1, "alpha": float(alpha), "path": str(path),
            "model_type": "gpu_classifier.GPULinearClassifier",
            "training_rows": int(x.shape[0]), "feature_columns": int(x.shape[1]),
            "nlabels": int(model.nlabels), "classes": classes.tolist(),
            "coef_shape": list(fitted.coef_.shape), "coef_dtype": str(fitted.coef_.dtype),
            "n_iter": int(fitted.n_iter_), "training_protocol": fitted.training_protocol_,
            "sample_weight": fitted.sample_weight_summary_, "environment": fitted.environment_,
            "memory": fitted.memory_, "loss_history": fitted.loss_history_,
        }
        _dump(path.with_suffix(".json"), metadata)
        progress["completed"] = True
        progress["model_path"] = str(path)
        _dump(progress_path, progress)
        _emit(event, "classifier_fitted", alpha=float(alpha), path=str(path),
              optimizer="torch.optim.Adam", n_iter=int(fitted.n_iter_))
        candidates.append({"alpha": float(alpha), "path": str(path), "model": fitted})
    return candidates
