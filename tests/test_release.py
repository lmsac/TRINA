"""Regression checks for publishing a standalone source tree."""

import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sixteen_s_bert._hierarchy_contract import ROUTABLE_LABELS, ROUTING_LABELS, TAXONOMY_RANKS

from trina.assets import prepare_assets, read_json, sha256, write_json
from trina.cli import read_queries
from trina import genus_worker, inference


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.workspace = Path(context.name)
        self.assets = self.workspace / "assets"
        self.model_dir = self.assets / "16S-BERT-finetune-v2.2"
        self.model_dir.mkdir(parents=True)

    def _model(self, filename):
        path = self.model_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic asset\n", encoding="utf-8")
        return path

    def _descriptor(self):
        checkpoint = "checkpoint"
        tokenizer = "tokenizer"
        for directory in (checkpoint, "selected-checkpoint"):
            for name in ("model.safetensors", "config.json", "metadata.json"):
                self._model(f"{directory}/{name}")
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            self._model(f"{tokenizer}/{name}")
        for name in ("representation.json", "vectorizer.joblib", "idf.npy", "support.npy",
                     "train_y.npy", "train_vectors.npz"):
            self._model(f"bank/{name}")
        classifier = self._model("classifier.joblib")
        old_root = Path("/archive/16S-BERT-finetune-v2.2")
        router = {
            "model_id": "fixture-router",
            "labels": list(ROUTING_LABELS), "native_root": str(old_root),
            "bert_checkpoint": str(old_root / checkpoint), "tokenizer_bundle": tokenizer,
            "native_assets": {str(old_root / classifier.name): sha256(classifier)},
            "bert_assets": {},
        }
        write_json(self.model_dir / "router.json", router)

        genus_tasks, lineage_branches = {}, {}
        tree_path = self.model_dir / "tree.csv"
        with tree_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(TAXONOMY_RANKS)
            for i, branch in enumerate(ROUTABLE_LABELS):
                task = f"task-{i}"
                labels = [f"ExampleGenus{i}"]
                domain = "Archaea" if branch == "Archaea" else "Bacteria"
                phylum = {"Archaea": "ExampleArchaeaPhylum",
                          "Other Bacteria": "ExampleBacteriaPhylum"}.get(branch, branch)
                writer.writerow([domain, phylum, f"Class{i}", f"Order{i}", f"Family{i}", labels[0]])
                bundle = self.model_dir / f"{task}-bundle.json"
                write_json(bundle, {
                    "labels": labels, "support": [1],
                    "bert": {"tokenizer_bundle": tokenizer, "checkpoint": "other-checkpoint"},
                    "representations": {"8": "bank"},
                    "classifier_paths": {"0.0001": classifier.name},
                    "selected": {"bert_kmer_retrieval": {"config": {"k": 8, "alpha": 0.0001}}},
                })
                selected = self.model_dir / task / "selected-model.json"
                selected.parent.mkdir()
                write_json(selected, {
                    "original_bundle": str(old_root / bundle.name),
                    "bert_checkpoint": "../selected-checkpoint",
                    "reference_matrix": "../unavailable.npy",
                })
                genus_tasks[task] = {
                    "routing_label": branch, "labels": labels, "original_bundle": bundle.name,
                    "original_bundle_sha256": sha256(bundle), "selected_model": f"{task}/{selected.name}",
                    "selected_model_sha256": sha256(selected),
                }
                lineage_branches[branch] = {"bundle": bundle.name, "labels": labels}
        write_json(self.model_dir / "genus.json", {"tasks": genus_tasks})
        write_json(self.model_dir / "lineage.json", {
            "schema_version": 1, "model_id": "synthetic-lineages", "taxonomy_tree": tree_path.name,
            "router": router, "backend": {}, "branches": lineage_branches,
        })
        descriptor = self.workspace / "bundle.json"
        write_json(descriptor, {
            "schema_version": 1, "asset_root": "assets",
            "router_registry": f"{self.model_dir.name}/router.json",
            "genus_registry": f"{self.model_dir.name}/genus.json",
            "lineage_registry": f"{self.model_dir.name}/lineage.json",
        })
        return descriptor

    def test_external_bundle_relocation(self):
        descriptor = self._descriptor()
        first_digest = sha256(self.model_dir / "router.json")
        output = self.workspace / "check"
        router, genus, contracts = prepare_assets(descriptor, output)
        self.assertEqual(router["native_root"], str(self.model_dir.resolve()))
        self.assertEqual(len(genus["tasks"]), 12)
        for task in genus["tasks"].values():
            manifest = read_json(task["model_manifest"])
            checkpoint = self.model_dir / "selected-checkpoint"
            self.assertEqual(manifest["bert"]["checkpoint"], str(checkpoint.resolve()))
            self.assertEqual(sha256(task["model_manifest"]), task["model_sha256"])
            self.assertEqual(set(manifest["representations"]), {"8"})
            self.assertNotIn("reference_matrix", manifest)
        branch = "Acidobacteriota"
        self.assertEqual(contracts[branch]["lineages"]["ExampleGenus0"][:2], ("Bacteria", branch))
        self.assertEqual(sha256(self.model_dir / "router.json"), first_digest)
        self.assertTrue((output / "asset_hashes.json").is_file())
        with self.assertRaises(FileExistsError):
            prepare_assets(descriptor, output)

    def test_asset_digest_drift_is_rejected(self):
        descriptor = self._descriptor()
        (self.model_dir / "classifier.joblib").write_text("modified")
        output = self.workspace / "check"
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            prepare_assets(descriptor, output)
        self.assertFalse(output.exists())

    def test_restoration_preserves_archived_sequence_characters(self):
        from trina.cli import main

        train = self.workspace / "records.jsonl"
        pairs = [("ACGTACGTNCGTACGT", 0), ("GGTTGATTGGTTGATT", 1)]
        train.write_text("".join(json.dumps({"sequence": s, "label_id": y}) + "\n" for s, y in pairs))
        # A router bank was fitted to its exact (already normalized) inputs.
        from trina.kmer import fit_representation

        reference = self.workspace / "frozen"
        fit_representation([s for s, _ in pairs], [y for _, y in pairs], 2, 8, reference)
        expected = sha256(reference / "train_vectors.npz")
        output = self.workspace / "restored.npz"
        self.assertEqual(main(["restore-reference", "--training", str(train), "--frozen", str(reference),
                               "--output", str(output), "--sha256", expected]), 0)
        self.assertEqual(sha256(output), expected)

    def test_saved_kmer_classifier_keeps_its_serialized_class_name(self):
        import joblib
        import numpy as np
        from scipy import sparse

        from gpu_classifier import GPULinearClassifier

        from trina.kmer import classifier_scores

        self.assertEqual(GPULinearClassifier.__module__, "gpu_classifier")
        model = GPULinearClassifier(
            classes_=np.array([0, 2]),
            coef_=np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32),
            intercept_=np.array([0.25, 0.0], dtype=np.float32),
            n_iter_=1, alpha=1e-4, training_protocol_={}, loss_history_=[],
            environment_={}, memory_={}, sample_weight_summary_={},
        )
        path = self.workspace / "model.joblib"
        joblib.dump(model, path)
        scores = classifier_scores(path, sparse.csr_matrix([[1.0, 2.0]]), nlabels=3)
        np.testing.assert_array_equal(scores, [[1.25, -1e6, 4.0]])

    def test_query_order_and_terminal_route(self):
        inp = self.workspace / "queries.jsonl"
        inp.write_text('{"id":"first","sequence":"acgtn"}\n{"id":"second","sequence":"ACGTN"}\n')
        self.assertEqual(read_queries(inp), [{"id": "first", "sequence": "ACGTN"},
                                             {"id": "second", "sequence": "ACGTN"}])
        output = self.workspace / "out.csv"
        statuses = inference._write_predictions(
            [{"id": "first", "routing_label": "Other", "routing_fusion_score": 0.5}],
            {}, {}, output,
        )
        self.assertEqual(statuses, {"terminal_other": 1})
        with output.open(newline="") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["predicted_genus"], "")
        self.assertEqual(row["sequence_id"], "first")

    def test_full_prediction_invokes_genus_worker_with_selected_model(self):
        import numpy as np

        output = self.workspace / "prediction"
        router, genus, contracts = prepare_assets(self._descriptor(), output)
        input_path = self.workspace / "queries.jsonl"
        input_path.write_text('{"id":"first","sequence":"ACGTN"}\n{"id":"second","sequence":"GTACG"}\n')
        rows = read_queries(input_path)
        routes = [
            dict(id="first", routing_label="Acidobacteriota", routing_fusion_score=0.9),
            dict(id="second", routing_label="Other", routing_fusion_score=0.8),
        ]

        def run_worker(command, **kwargs):
            self.assertEqual(command[3:5], ["-m", "trina.genus_worker"])
            genus_worker.main(command[5:])
            return subprocess.CompletedProcess(command, 0)

        with patch.object(inference, "_route", return_value=routes), patch.object(
            inference.subprocess, "run", side_effect=run_worker
        ), patch.object(genus_worker, "_score", return_value=np.array([[0.75]])) as score:
            inference.predict(router, {**genus, "model_id": "fixture"},
                                  contracts, rows, input_path, output)

        self.assertEqual(score.call_args.args[1], ["ACGTX"])
        manifest = score.call_args.args[0]
        self.assertEqual(manifest["task_name"], "task-0")
        self.assertEqual(Path(manifest["bert"]["checkpoint"]).name, "selected-checkpoint")
        table = output / "predictions_latest.csv"
        with table.open(newline="") as stream:
            first, second = csv.DictReader(stream)
        self.assertEqual((first["sequence_id"], first["predicted_genus"], first["genus_fusion_score"]),
                         ("first", "ExampleGenus0", "0.75"))
        self.assertEqual((second["sequence_id"], second["prediction_status"]), ("second", "terminal_other"))
        self.assertEqual(read_json(output / "completion.json")["prediction_sha256"], sha256(table))


if __name__ == "__main__":
    unittest.main()
