# Source provenance

The full-view inference and training code derives from the archived TRINA
source snapshot verified on 2026-11-24. Its SHA-256 is
`02cd39b29370c86eda13e076ba713f5576dc606d11c9610eb083f48209a3b434`.

| Directory | Source |
| --- | --- |
| `src/sixteen_s_bert` | Identical vendored runtime source from the full-length genus campaign and router bundle |
| `src/trina` | Full-view inference, lineage validation, and k-mer reference operations |
| `src/gpu_classifier.py` | K-mer classifier and class name used by saved model files |
| `src/trina/vendor/mosaicbert` | Identical MosaicBERT runtime shared by the archived model bundles |

The packaged entry point binds the same three fusion components and lineage
rules to caller-supplied model assets. It accepts arbitrary-size query
JSONL files. The release includes a separate matrix reconstruction command
and synthetic examples.

Model artifacts, raw and evaluation sequences, one-off infrastructure
transfer scripts, and experiment logs stay in their original environments.
