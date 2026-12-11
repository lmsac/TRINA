# Training and reconstruction

## BERT

The installed `sixteen_s_bert` operations take a schema-version-2 YAML
configuration. Resolve relative paths from the configuration directory.
Each operation publishes into its own new output directory.

| Operation | Inputs |
| --- | --- |
| `prepare_corpus` | Sequence CSV and an explicit preparation and validation split policy |
| `train_tokenizer` | Prepared training sequences and tokenizer settings |
| `train_mlm` | Prepared training and validation sequences, Tokenizer Bundle, architecture config and runtime |
| `train_classifiers` | Labeled Classifier Tasks, base MLM checkpoint, Tokenizer Bundle and runtime |
| `evaluate_classifier` | Explicit labeled evaluation CSV and classifier resources |
| `predict_classifier` | Unlabeled prediction CSV and classifier resources |
| `predict_hierarchy` | Router, rank-specific classifier resources, Taxonomy Tree and unlabeled prediction CSV |

Start with the [operation configurations](../configs) and run the corpus
example with `prepare_corpus --config configs/prepare_corpus.yaml`. Other
configurations name caller-supplied artifacts. Update those paths to the
outputs of the preceding operations. `trina model-runtime` returns the
runtime directory and `config.json` in that directory is the model
definition.

## Reconstruct a reference matrix

The builder uses character k-mers of length 8 or 10. It records binary
presence, averages ordinary and label-balanced IDF, and L2-normalizes each
row into a float32 SciPy CSR matrix. The saved label array and matrix rows
follow the ordered input. Use only the training fold to fit features and
populate the retrieval bank.

To restore an existing reference, supply one `{"sequence": ..., "label_id": ...}`
record per original matrix row. Use the exact strings consumed during
training, including ambiguity characters, and preserve their original
ordering. For a genus task, use the training ledger selected by the dataset
manifest and the integer labels from its frozen representation. Join the
ledger sequences to those label IDs in matrix row order. Keep the original
`representation.json`, `vectorizer.joblib`, `idf.npy`, and `train_y.npy`.
`restore-reference` validates the row count, label IDs, feature count, and
sparse entry count, then writes the uncompressed `.npz` with the pinned
NumPy and SciPy versions. Use `--sha256` to verify the archive digest.

Exact matrix reconstruction assumes an identical input ledger and the
frozen fitted features. Retraining neural weights and reserializing
predictions involve separate reproducibility checks.
