"""Full-view TRINA prediction with the development-selected fusion models."""

import csv
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .assets import read_json, sha256, write_json


def _event(output, stage, **details):
    value = dict(stage=stage, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **details)
    line = json.dumps(value)
    print(line, flush=True)
    with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def _route(model, rows, output):
    import numpy as np
    import torch
    from sixteen_s_bert.model_checkpoint import load_thin_model_checkpoint

    from .fusion import combine, probabilities
    from .kmer import classifier_scores, load_representation, transform
    from .retrieval import scores as exact_scores

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("Full-view inference requires a CUDA device")

    native = Path(model["native_root"])
    cfg = model["full"]["config"]
    labels = model["labels"]
    sequences = [row["sequence"] for row in rows]
    _event(output, "router_loading")
    rep = load_representation(native / "fusion" / f"k{cfg['k']}")
    queries = transform(rep, sequences)
    classifier_file = native / "fusion" / f"classifier-{cfg['alpha']:g}" / "model.joblib"
    classifier = classifier_scores(classifier_file, queries, len(labels))
    loaded = load_thin_model_checkpoint(**{key: Path(value) for key, value in model["bert"].items()})
    if loaded.metadata["label2id"] != {label: i for i, label in enumerate(labels)}:
        raise ValueError("Router checkpoint and registry have different label orders")
    bert = loaded.model.cuda().eval()
    logits = []
    with torch.inference_mode():
        for start in range(0, len(rows), 64):
            batch = loaded.tokenizer(
                sequences[start:start + 64], add_special_tokens=True, truncation=True,
                max_length=512, padding=True, return_tensors="pt", return_token_type_ids=False,
            )
            logits.append(bert(input_ids=batch["input_ids"].cuda(),
                               attention_mask=batch["attention_mask"].cuda()).logits.float().cpu().numpy())
    bert_logits = np.concatenate(logits)
    del bert, loaded
    gc.collect()
    torch.cuda.empty_cache()

    out = output / "router"
    out.mkdir()
    _event(output, "router_retrieval", reference_rows=rep.x.shape[0])
    retrieval = exact_scores(rep.x, rep.train_y, queries, len(labels), out / "retrieval.npy",
                             event=lambda kind, **kw: _event(output, kind, **kw))
    fusion = combine(
        cfg, probabilities(bert_logits),
        probabilities(classifier, cfg["classifier_temperature"]),
        probabilities(retrieval, cfg["retrieval_temperature"]),
        np.asarray(model["support"]),
    )
    if not np.isfinite(fusion).all():
        raise ValueError("Non-finite router fusion scores")
    best = fusion.argmax(1)
    routes = [
        dict(id=row["id"], routing_label=labels[int(best[i])], routing_fusion_score=float(fusion[i, best[i]]))
        for i, row in enumerate(rows)
    ]
    np.savez_compressed(out / "components.npz", bert=bert_logits, classifier=classifier, fusion=fusion)
    write_json(out / "predictions.json", routes)
    write_json(out / "result.json", {
        "status": "completed", "rows": len(routes), "reference_rows": rep.x.shape[0],
        "predictions_sha256": sha256(out / "predictions.json"),
    })
    _event(output, "router_complete", counts=dict(Counter(row["routing_label"] for row in routes)))
    del rep, queries, classifier, retrieval, fusion
    gc.collect()
    torch.cuda.empty_cache()
    return routes


def _genus(genus, rows, routes, output):
    groups = defaultdict(list)
    for row, route in zip(rows, routes):
        if route["routing_label"] != "Other":
            groups[route["routing_label"]].append(row)
    by_route = {item["routing_label"]: (task, item) for task, item in genus["tasks"].items()}
    predictions = {}
    for branch, subset in groups.items():
        task, item = by_route[branch]
        folder = output / "genus" / task
        folder.mkdir(parents=True)
        inp = folder / "input.jsonl"
        inp.write_text("".join(json.dumps(row) + "\n" for row in subset), encoding="utf-8")
        result = folder / "inference"
        command = [
            sys.executable, "-B", "-u", "-m", "trina.genus_worker",
            "--model", item["model_manifest"], "--input-jsonl", str(inp), "--output", str(result),
        ]
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4",
               "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
        _event(output, "genus_started", task=task, rows=len(subset))
        log = folder / "inference.log"
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.run(command, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f"Genus inference failed for {task}. See {log}")
        receipt = read_json(result / "result.json")
        table = result / "predictions.csv"
        if (receipt["status"] != "completed" or receipt["rows"] != len(subset)
                or receipt["view"] != "full"
                or receipt["model_sha256"] != item["model_sha256"]
                or receipt["predictions_sha256"] != sha256(table)):
            raise ValueError(f"Unexpected inference receipt for {task}")
        with table.open(newline="", encoding="utf-8") as stream:
            preds = list(csv.DictReader(stream))
        if [p["id"] for p in preds] != [r["id"] for r in subset]:
            raise ValueError(f"Unexpected prediction order for {task}")
        for pred in preds:
            if item["labels"][int(pred["label_id"])] != pred["label"]:
                raise ValueError(f"Unexpected genus label for {task}")
            predictions[pred["id"]] = pred
        _event(output, "genus_completed", task=task, rows=len(subset))
    return predictions


def _write_predictions(routes, genera, contracts, path):
    ranks = ("domain", "phylum", "class", "order", "family", "genus")
    fields = ["sequence_id"]
    fields += [field for rank in ranks for field in (f"predicted_{rank}", f"confidence_{rank}")]
    fields += ["routing_label", "routing_fusion_score", "genus_fusion_score", "prediction_status"]
    statuses = Counter()
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for route in routes:
            ident, branch = route["id"], route["routing_label"]
            row = dict(sequence_id=ident, routing_label=branch, routing_fusion_score=route["routing_fusion_score"],
                       prediction_status="terminal_other")
            if branch != "Other":
                pred = genera[ident]
                label = pred["label"]
                lineage = contracts[branch]["lineages"][label]
                row.update(predicted_genus=label, genus_fusion_score=float(pred["fusion_score"]),
                           prediction_status="success" if lineage else "lineage_unresolved")
                if lineage:
                    row.update({f"predicted_{rank}": name for rank, name in zip(ranks, lineage)})
                else:
                    row["predicted_domain"] = "Archaea" if branch == "Archaea" else "Bacteria"
                    if branch not in ("Other Bacteria", "Archaea"):
                        row["predicted_phylum"] = branch
            statuses[row["prediction_status"]] += 1
            writer.writerow(row)
    return statuses


def predict(router, genus, contracts, rows, input_path, output):
    started = time.monotonic()
    routes = _route(router, rows, output)
    genera = _genus(genus, rows, routes, output)
    table = output / "predictions_latest.csv"
    statuses = _write_predictions(routes, genera, contracts, table)
    write_json(output / "completion.json", {
        "status": "completed", "unique_sequences": len({row["sequence"] for row in rows}),
        "rows": len(rows), "router_id": router["model_id"], "genus_id": genus["model_id"],
        "router_view": "full", "genus_view": "full", "threshold": None,
        "input_sha256": sha256(input_path), "prediction_sha256": sha256(table),
        "seconds": time.monotonic() - started,
        "routing_counts": dict(Counter(route["routing_label"] for route in routes)),
        "prediction_status_counts": dict(statuses),
    })
    _event(output, "completed", seconds=time.monotonic() - started)
