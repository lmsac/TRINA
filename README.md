# TRINA

TRINA classifies 16S rRNA nucleotide sequences from domain to genus. Its
full-view pipeline combines a BERT classifier, a k-mer linear classifier,
and exact retrieval against a training reference. A thirteen-label router
selects one of twelve genus classifiers or returns the terminal label
`Other`. A Taxonomy Tree supplies the ancestors of the predicted genus.

The source includes corpus preparation, BERT and k-mer training,
reference matrix reconstruction, and full-view inference.
To run the trained pipeline, supply its model registries, tokenizer,
checkpoints, classifiers, reference matrices, and Taxonomy Tree separately.
[Source provenance](docs/source-provenance.md)

## Install

TRINA uses Python 3.10. Run the examples from the repository root. Full-view
fusion inference and GPU training require a CUDA-capable Linux host. Install
the CUDA build of PyTorch before installing TRINA on that host.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==1.13.1+cu117' --index-url https://download.pytorch.org/whl/cu117
python -m pip install .
trina --help
```

For CPU workflows such as corpus preparation, tokenizer training, and
reference matrix construction, activate a Python 3.10 environment and run
`python -m pip install .`. The BERT operations that take a device and
precision can be configured with `device: cpu` and `precision: fp32`.

| To do this | Use |
| --- | --- |
| Run the full-view TRINA model on sequence JSONL | `trina check-assets` and `trina predict` |
| Build or reproduce a k-mer reference matrix | `trina build-reference` or `trina restore-reference` |
| Locate the installed MosaicBERT files | `trina model-runtime` |
| Prepare data and train BERT | `prepare_corpus`, `train_tokenizer`, `train_mlm`, and `train_classifiers` |
| Evaluate a single BERT classifier on labeled CSV | `evaluate_classifier` |
| Predict with one BERT classifier | `predict_classifier` |
| Predict with a BERT router and rank-specific classifiers | `predict_hierarchy` |

## Full-view TRINA inference

Copy the bundle descriptor into the Git-ignored `.local/` directory. Use
`schema_version: 1`. Set `asset_root` relative to the descriptor or use an
absolute path. Set
`router_registry`, `genus_registry`, and `lineage_registry` to paths inside
that asset root. Use trusted assets because the pipeline loads fitted
vectorizers and classifiers through joblib.
[Example bundle descriptor](examples/bundle.json)

```bash
mkdir -p .local
cp -n examples/bundle.json .local/bundle.json
```

### `trina check-assets`

Use `--bundle` for the edited descriptor and `--output` for a new directory
outside the asset root. This checks required files, registered SHA-256
digests, ordered labels, and lineage assignments. It can run without a GPU
and writes `asset_hashes.json` plus run-local metadata.

```bash
trina check-assets --bundle .local/bundle.json --output runs/asset-check
```

### `trina predict`

Use `--input` for a UTF-8 JSONL file. Each line contains exactly `id` and
`sequence`. Use a nonempty, unique string ID and an ungapped nucleotide
sequence of at least four bases. The
same asset checks run before prediction. Use a fresh `--output` directory
for the prediction run. [Example queries](examples/queries.jsonl)

```jsonl
{"id":"synthetic-1","sequence":"ACGTACGTGCTAGCTAGATCGTACGATCGACT"}
{"id":"synthetic-2","sequence":"TTAGCATCGATCCGATGAACGGTTGACTAACT"}
```

```bash
CUDA_VISIBLE_DEVICES=0 trina predict --bundle .local/bundle.json \
  --input examples/queries.jsonl --output runs/prediction
```

`predictions_latest.csv` follows input order and records `sequence_id`, the
predicted ranks, the routing label, routing and genus fusion scores, and the
row status. Fusion scores are uncalibrated ranking values. The per-rank
confidence columns are blank. `terminal_other` marks a terminal router
prediction. `lineage_unresolved` marks a predicted genus with a declared
missing lineage. `completion.json` records row counts and input and output
SHA-256 digests, and `asset_hashes.json` records the checked resources.

## Reference matrices and model runtime

### `trina build-reference`

Use `--training` for a training-only JSONL file whose rows contain a string
`sequence` and an integer `label_id`. Set `--labels` to the size of your
ordered label table. Label IDs range from zero to `--labels` minus one.
Use `--k 8` or `--k 10` and
give `--output` a new directory. TRINA normalizes the sequences, rejects
duplicate normalized sequences, and preserves matrix row order.
[Example training JSONL](examples/reference-training.jsonl)

```bash
trina build-reference --training examples/reference-training.jsonl \
  --k 8 --labels 2 --output runs/synthetic-k8
```

This writes `train_vectors.npz` as a float32 CSR matrix, along with the fitted
vectorizer, IDF, training labels, label support, and representation metadata.
The command prints the matrix SHA-256. Add `--fit-classifier` with `--k 8`
on CUDA to fit the k-mer linear classifiers under `classifiers/`.

### `trina restore-reference`

Use the exact training strings and label IDs in the original matrix row
order. Set `--frozen` to the directory containing the original
`representation.json`, `vectorizer.joblib`, `idf.npy`, and `train_y.npy`.
Set `--output` to a new `.npz` file. `--sha256` optionally checks the
recorded digest before writing the result. The command prints the restored
matrix SHA-256. Use the pinned Python, NumPy,
and SciPy versions for a byte-level comparison.
[Training ledger and reconstruction details](docs/training.md#reconstruct-a-reference-matrix)

```bash
digest=$(shasum -a 256 runs/synthetic-k8/train_vectors.npz | cut -d ' ' -f1)
trina restore-reference --training examples/reference-training.jsonl \
  --frozen runs/synthetic-k8 --output runs/restored-k8.npz --sha256 "$digest"
```

## BERT operations

Each command takes `--config PATH` with a `schema_version: 2` YAML file.
Set `operation` to the command name. Relative paths resolve from the YAML
file's directory. Use a fresh `output.root` for a new run. On success the
operation writes `summary.json` and prints a JSON result. `--human` changes
the terminal display. Failures return a nonzero exit status and report the
error on stderr.

Copy the templates into `.local/` and set the input and resource paths
before running the commands below. The suggested paths connect the
training examples in order.
[Configuration templates](configs)

```bash
mkdir -p .local
cp -n configs/*.yaml .local/
```

A Tokenizer Bundle contains `tokenizer.json`, `tokenizer_config.json`, and
`special_tokens_map.json`. A Thin Model Checkpoint contains
`model.safetensors`, `config.json`, and `metadata.json`. Supply each resource
as a directory when a configuration asks for it.

### `prepare_corpus`

Set `input.path` to a sequence CSV, `input.sequence_column` to the
sequence column, and `input.split_key_column` to the column used for the
deterministic train/validation split. Set the filtering, deduplication,
and validation fraction under `preparation`. The bundled template works
with the synthetic sequence CSV.
[YAML template](configs/prepare_corpus.yaml) · [Example CSV](examples/sequence-training.csv)

```bash
prepare_corpus --config .local/prepare_corpus.yaml --human
```

The example writes `runs/prepare_corpus/corpus/train.txt`, `val.txt`, and
`stats.json`. The sequence files contain one sequence per line.

### `train_tokenizer`

Set `input.path` to a UTF-8 training sequence file, such as
`../runs/prepare_corpus/corpus/train.txt` from the copied YAML. Set
`tokenizer.vocab_size`, `tokenizer.min_frequency`, and
`tokenizer.model_max_length` for BPE training.
[YAML template](configs/train_tokenizer.yaml)

```bash
train_tokenizer --config .local/train_tokenizer.yaml
```

The example publishes a Tokenizer Bundle at `runs/train_tokenizer/tokenizer/`.

### `train_mlm`

Set `input.train` and `input.validation` to the train and validation text
files from corpus preparation. Set `resources.tokenizer_bundle` to the
Tokenizer Bundle, such as `../runs/train_tokenizer/tokenizer`. The template
uses the bundled MosaicBERT runtime and its model definition. Set
`training.max_steps`, `training.sequence_length`, and the device, batch
sizes, and precision for the run.
[YAML template](configs/train_mlm.yaml)

```bash
train_mlm --config .local/train_mlm.yaml
```

This trains a Masked Language Model from scratch and publishes the selected
checkpoint at `runs/train_mlm/checkpoint/` with training and validation
metrics in `summary.json`.

### `train_classifiers`

In `input.tasks`, add one entry per Classifier Task. Set `task_name`,
`taxonomy_level`, `path`, `sequence_column`, and `label_column` and keep
the per-task filtering and split policies explicit. Set
`resources.base_checkpoint` to an MLM checkpoint, such as
`../runs/train_mlm/checkpoint`, and point `resources.tokenizer_bundle` at
the matching tokenizer. Set `training.requested_max_steps` and the
positive `training.training_loss_threshold`. Early stopping also checks
whether validation macro F1 has stopped improving.
[YAML template](configs/train_classifiers.yaml)

```bash
train_classifiers --config .local/train_classifiers.yaml
```

Each task publishes a sequence-classifier checkpoint under
`classifiers/<taxonomy_level>/<task_name>/` within the run output. The
example task writes `runs/train_classifiers/classifiers/phylum/bacteria-phylum/`.

### `evaluate_classifier`

Set `input.path` to the labeled evaluation CSV and configure
`input.sequence_column` and `input.label_column`. Labels in the evaluated
rows must match the checkpoint's label table. Set `resources.checkpoint`
to a trained classifier directory and set the matching Tokenizer Bundle and
MosaicBERT runtime. The evaluation uses the supplied data as its evaluation
set.
[YAML template](configs/evaluate_classifier.yaml)

```bash
evaluate_classifier --config .local/evaluate_classifier.yaml
```

`runs/evaluate_classifier/summary.json` records evaluated row counts, loss,
accuracy, and macro F1.

### `predict_classifier`

Set `input.path` to a UTF-8 `.csv` file or a directory of CSVs and name the
sequence column in `input.sequence_column`. Directory input searches for
visible lowercase `.csv` files recursively. Set `resources.checkpoint` to
a single trained classifier and supply its tokenizer and runtime. Use
separate paths for inputs, outputs, and model resources.
Set `prediction.include_logits: true` to append a JSON-encoded logit vector.
[YAML template](configs/predict_classifier.yaml)

```bash
predict_classifier --config .local/predict_classifier.yaml
```

Each output CSV preserves the input columns and row order, and appends the
selected label, label ID, confidence, and row status. Rows with invalid
sequences are retained with error details. Directory input preserves each
CSV's relative path under `output.root`.

### `predict_hierarchy`

Use the same CSV input format as `predict_classifier`. Set
`resources.router_checkpoint` to the thirteen-label BERT Routing
Classifier. Within `resources.model_root`, provide one directory per
routable label with `class/`, `order/`, `family/`, and `genus/`
checkpoints. The twelve routable branches require 48 downstream checkpoints.
Set `resources.taxonomy_tree` to a CSV with the columns `domain`, `phylum`,
`class`, `order`, `family`, and `genus`, and set the matching tokenizer
and runtime.
[YAML template](configs/predict_hierarchy.yaml) · [Routing labels](src/sixteen_s_bert/_hierarchy_contract.py)

Set `prediction.mode` to one of the following values and set
`prediction.confidence_threshold` between zero and one.

| Mode | How it assigns ranks |
| --- | --- |
| `fast` | Uses the genus classifier and fills ancestors from the Taxonomy Tree. |
| `standard` | Runs from genus upward until reaching the confidence threshold and fills higher ranks from the Taxonomy Tree. |
| `full` | Runs from class to genus, constraining each next rank to valid descendants. |

```bash
predict_hierarchy --config .local/predict_hierarchy.yaml
```

The output preserves the input CSV paths, rows, and columns. It appends
routing and lineage predictions, confidence and rank-source fields, and
row status. `Other` is a terminal routing result.

### Single-host distributed runs

Use the package launcher with `torchrun` for `train_mlm`,
`train_classifiers`, or `predict_hierarchy`. This example runs a training
configuration on two visible CUDA devices. Set `training.device: cuda`
for the training example. For hierarchy prediction the device setting is
`prediction.device`.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  -m sixteen_s_bert.distributed train_mlm --config .local/train_mlm.yaml
```

### Python API

The seven commands in [BERT operations](#bert-operations) have matching
functions exported from `sixteen_s_bert`. Each function accepts a path
to its YAML file or a Python mapping with the same fields. Paths in a
mapping resolve from the current working directory. Successful calls
return the operation result as a dictionary. Failures raise
`OperationError` with a code and a structured error result.

```python
from sixteen_s_bert import prepare_corpus
from sixteen_s_bert.contracts import OperationError

try:
    result = prepare_corpus(".local/prepare_corpus.yaml")
except OperationError as error:
    print(error.code, error.result)
else:
    print(result["output_root"])
    print(result["metrics"])
```

## Third-party code

[MosaicBERT's license and attribution](THIRD_PARTY_NOTICES.md) apply to the
bundled runtime.
