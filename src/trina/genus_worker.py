"""Score one full-view genus branch from its prepared model manifest."""

import argparse
import csv
from pathlib import Path

from .assets import read_json, sha256, write_json
from .cli import read_queries
from .reference import normalize_sequence


def _bert_logits(resources, labels, sequences):
    import numpy as np
    import torch
    from transformers import DataCollatorWithPadding

    from sixteen_s_bert.model_checkpoint import load_thin_model_checkpoint

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("Full-view genus inference requires a CUDA device")

    loaded = load_thin_model_checkpoint(**{key: Path(value) for key, value in resources.items()})
    id2label = loaded.metadata["id2label"]
    if [id2label[str(index)] for index in range(len(labels))] != labels:
        raise ValueError("Genus checkpoint and model manifest have different label orders")

    model = loaded.model.cuda().float().eval()
    tokenizer = loaded.tokenizer
    capacity = 512 - tokenizer.num_special_tokens_to_add(pair=False)
    collate = DataCollatorWithPadding(tokenizer)
    logits = []
    with torch.inference_mode():
        for start in range(0, len(sequences), 96):
            token_ids = tokenizer(sequences[start:start + 96], add_special_tokens=False)["input_ids"]
            inputs = []
            for ids in token_ids:
                left = max(0, (len(ids) - capacity) // 2)
                inputs.append(tokenizer.prepare_for_model(
                    ids[left:left + capacity], add_special_tokens=True, padding=False,
                    truncation=False, return_attention_mask=True, return_token_type_ids=True,
                ))
            batch = {key: value.cuda() for key, value in collate(inputs).items()}
            logits.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(logits)


def _score(model, sequences, output):
    import numpy as np

    from .fusion import combine, probabilities
    from .kmer import classifier_scores, load_representation, retrieval_scores, transform

    config = model["config"]
    labels = model["labels"]
    support = np.asarray(model["support"])
    bert = probabilities(_bert_logits(model["bert"], labels, sequences))
    representation = load_representation(model["representations"]["8"])
    queries = transform(representation, sequences)
    classifier = classifier_scores(Path(model["classifier"]), queries, len(labels))

    if config["k"] == 8:
        bank, retrieval_queries = representation, queries
    else:
        bank = load_representation(model["representations"][str(config["k"])])
        retrieval_queries = transform(bank, sequences)
    retrieval = retrieval_scores(bank.x, bank.train_y, retrieval_queries, len(labels),
                                 output / "retrieval.npy", device="cuda", query_batch=512)
    return combine(
        config, bert,
        probabilities(classifier, config["classifier_temperature"], support > 0),
        probabilities(retrieval, config["retrieval_temperature"], support > 0),
        support,
    )


def predict_genus(model_path, input_path, output):
    model = read_json(model_path)
    rows = read_queries(input_path)
    sequences = [normalize_sequence(row["sequence"]) for row in rows]
    output.mkdir(parents=True, exist_ok=False)

    scores = _score(model, sequences, output)
    best = scores.argmax(1)

    table = output / "predictions.csv"
    with table.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "label_id", "label", "fusion_score"))
        writer.writeheader()
        for index, (row, predicted) in enumerate(zip(rows, best)):
            label_id = int(predicted)
            writer.writerow(dict(id=row["id"], label_id=label_id, label=model["labels"][label_id],
                                 fusion_score=float(scores[index, label_id])))
    write_json(output / "result.json", {
        "status": "completed", "rows": len(rows), "view": "full",
        "task_name": model["task_name"], "model_sha256": sha256(model_path),
        "predictions_sha256": sha256(table),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    predict_genus(args.model, args.input_jsonl, args.output)


if __name__ == "__main__":
    main()
