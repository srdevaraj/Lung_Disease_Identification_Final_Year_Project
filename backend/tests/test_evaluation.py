"""Unit tests for multilabel evaluation metrics, model comparison, and CSV/JSON export."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts.evaluate_ensemble import (  # noqa: E402
    EVALUATION_LIMITATIONS_DOC,
    EVALUATION_METHODOLOGY_DOC,
    compute_average_precision,
    compute_roc_auc,
    evaluate_models_and_ensemble,
    evaluate_predictions,
    prepare_disjoint_splits,
    write_comparison_csv,
    write_model_comparison_csv,
)

CURA_DISEASES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pleural_Thickening",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Hernia",
]


class TestEvaluationMetricsAndExport(unittest.TestCase):
    """Tests for multilabel metric math, confusion matrices, and CSV/JSON serialization."""

    def test_roc_auc_and_average_precision_with_ties_and_edge_cases(self) -> None:
        y_true = np.array([1, 0, 1, 0], dtype=np.int32)
        y_score = np.array([0.9, 0.2, 0.7, 0.1], dtype=np.float64)
        self.assertEqual(compute_roc_auc(y_true, y_score), 1.0)
        self.assertEqual(compute_average_precision(y_true, y_score), 1.0)

        # Tied scores: average rank gives AUC = 0.5
        tied_scores = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        self.assertEqual(compute_roc_auc(y_true, tied_scores), 0.5)

        # Single-class edge cases must return None rather than crashing or fabricating values
        all_neg = np.array([0, 0, 0, 0], dtype=np.int32)
        all_pos = np.array([1, 1, 1, 1], dtype=np.int32)
        self.assertIsNone(compute_roc_auc(all_neg, y_score))
        self.assertIsNone(compute_roc_auc(all_pos, y_score))
        self.assertIsNone(compute_average_precision(all_neg, y_score))
        self.assertIsNone(compute_average_precision(all_pos, y_score))

    def test_evaluate_predictions_multilabel_macro_micro_and_confusion_matrices(self) -> None:
        diseases = ["DiseaseA", "DiseaseB", "DiseaseC"]
        thresholds = {"DiseaseA": 0.5, "DiseaseB": 0.5, "DiseaseC": 0.6}

        # 4 samples: first 3 abnormal, last 1 normal ("No Finding")
        gt_mat = np.array(
            [
                [1, 0, 1],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 0],
            ],
            dtype=np.int32,
        )
        is_normal = np.array([False, False, False, True], dtype=bool)
        probs_mat = np.array(
            [
                [0.8, 0.6, 0.3],  # A:TP, B:FP, C:FN
                [0.4, 0.7, 0.2],  # A:FN, B:TP, C:TN
                [0.2, 0.3, 0.1],  # A:TN, B:FN, C:TN
                [0.1, 0.2, 0.1],  # A:TN, B:TN, C:TN
            ],
            dtype=np.float64,
        )

        result = evaluate_predictions(probs_mat, gt_mat, is_normal, diseases, thresholds)
        overall = result["overall"]
        per_class = {row["disease"]: row for row in result["per_class"]}

        # DiseaseA: TP=1, FP=1 (wait sample 0 TP, sample 1 FN, sample 2 TN, sample 3 TN -> TP=1, FP=0, TN=2, FN=1)
        self.assertEqual(
            per_class["DiseaseA"]["confusion_matrix"],
            {"tn": 2, "fp": 0, "fn": 1, "tp": 1, "matrix_2x2": [[2, 0], [1, 1]]},
        )
        self.assertEqual(per_class["DiseaseA"]["precision"], 1.0)
        self.assertEqual(per_class["DiseaseA"]["recall"], 0.5)
        self.assertEqual(per_class["DiseaseA"]["f1"], round(2 / 3, 4))

        # DiseaseB: TP=1, FP=1, TN=1, FN=1
        self.assertEqual(
            per_class["DiseaseB"]["confusion_matrix"],
            {"tn": 1, "fp": 1, "fn": 1, "tp": 1, "matrix_2x2": [[1, 1], [1, 1]]},
        )
        self.assertEqual(per_class["DiseaseB"]["precision"], 0.5)
        self.assertEqual(per_class["DiseaseB"]["recall"], 0.5)
        self.assertEqual(per_class["DiseaseB"]["f1"], 0.5)

        # DiseaseC: TP=0, FP=0, TN=3, FN=1 -> precision is None (0/0), recall=0.0, f1=0.0
        self.assertEqual(
            per_class["DiseaseC"]["confusion_matrix"],
            {"tn": 3, "fp": 0, "fn": 1, "tp": 0, "matrix_2x2": [[3, 0], [1, 0]]},
        )
        self.assertIsNone(per_class["DiseaseC"]["precision"])
        self.assertEqual(per_class["DiseaseC"]["recall"], 0.0)
        self.assertEqual(per_class["DiseaseC"]["f1"], 0.0)

        # Totals: TP=2, FP=1, TN=6, FN=3
        self.assertEqual(
            overall["micro_confusion_matrix"],
            {"tn": 6, "fp": 1, "fn": 3, "tp": 2, "matrix_2x2": [[6, 1], [3, 2]]},
        )
        self.assertEqual(overall["micro_precision"], round(2 / 3, 4))
        self.assertEqual(overall["micro_recall"], round(2 / 5, 4))
        self.assertEqual(overall["micro_f1"], round(4 / 8, 4))

        # Macro averages (zero_division=0.0 for undefined DiseaseC precision)
        self.assertEqual(overall["macro_precision"], round((1.0 + 0.5 + 0.0) / 3, 4))
        self.assertEqual(overall["macro_precision_defined_only"], round((1.0 + 0.5) / 2, 4))
        self.assertEqual(overall["macro_recall"], round((0.5 + 0.5 + 0.0) / 3, 4))
        self.assertEqual(overall["macro_f1"], round((0.6667 + 0.5 + 0.0) / 3, 4))

    def test_evaluate_models_and_ensemble_and_csv_json_serialization(self) -> None:
        rng = np.random.default_rng(42)
        n_samples = 20
        n_classes = len(CURA_DISEASES)
        gt_mat = (rng.random((n_samples, n_classes)) > 0.75).astype(np.int32)
        # Ensure at least one positive and negative per class for valid AUROC
        gt_mat[0, :] = 1
        gt_mat[-1, :] = 0
        is_normal = gt_mat.sum(axis=1) == 0

        per_model_probs = {
            "densenet121": rng.uniform(0.1, 0.9, size=(n_samples, n_classes)),
            "densenet169": rng.uniform(0.1, 0.9, size=(n_samples, n_classes)),
            "convnext_tiny": rng.uniform(0.1, 0.9, size=(n_samples, n_classes)),
        }
        ensemble_probs = np.mean(list(per_model_probs.values()), axis=0)
        thresholds = {d: 0.5 for d in CURA_DISEASES}

        res = evaluate_models_and_ensemble(
            per_model_probs=per_model_probs,
            ensemble_probs=ensemble_probs,
            gt_mat=gt_mat,
            is_normal=is_normal,
            diseases=CURA_DISEASES,
            thresholds=thresholds,
        )

        self.assertEqual(
            set(res["individual_models"].keys()),
            {"densenet121", "densenet169", "convnext_tiny"},
        )
        self.assertEqual(
            set(res["comparison_summary"].keys()),
            {"densenet121", "densenet169", "convnext_tiny", "ensemble"},
        )
        for arch in ("densenet121", "densenet169", "convnext_tiny"):
            self.assertEqual(len(res["individual_models"][arch]["per_class"]), 14)
            self.assertIn("macro_f1", res["individual_models"][arch]["overall"])
            self.assertIn("micro_f1", res["individual_models"][arch]["overall"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            prof_csv = tmp_path / "profile_comp.csv"
            model_csv = tmp_path / "model_comp.csv"
            metrics_json = tmp_path / "metrics.json"

            write_comparison_csv(prof_csv, {"official": res["ensemble"]}, CURA_DISEASES)
            write_model_comparison_csv(
                model_csv,
                {**res["individual_models"], "ensemble": res["ensemble"]},
            )
            metrics_json.write_text(
                json.dumps(
                    {
                        "evaluation_methodology": EVALUATION_METHODOLOGY_DOC,
                        "limitations": EVALUATION_LIMITATIONS_DOC,
                        "comparison": res["comparison_summary"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            with prof_csv.open("r", encoding="utf-8") as handle:
                prof_rows = list(csv.DictReader(handle))
            self.assertEqual(len(prof_rows), 14)
            self.assertIn("precision", prof_rows[0])
            self.assertIn("recall", prof_rows[0])
            self.assertIn("f1", prof_rows[0])

            with model_csv.open("r", encoding="utf-8") as handle:
                model_rows = list(csv.DictReader(handle))
            # 4 models * (1 macro + 1 micro + 14 per_class) = 64 rows
            self.assertEqual(len(model_rows), 64)

            parsed_json = json.loads(metrics_json.read_text(encoding="utf-8"))
            self.assertEqual(
                parsed_json["evaluation_methodology"]["ensemble_method"],
                "probability_space_simple_averaging",
            )

    def test_local_only_dataset_guard_and_offline_manifest_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_dir = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                prepare_disjoint_splits(
                    cache_dir=cache_dir,
                    val_target=2,
                    test_target=2,
                    local_only=True,
                )

            # Populate minimal offline cache and verify local_only=True succeeds without network
            for fname in ("valid_000.png", "test_000.png"):
                Image.new("RGB", (64, 64), color=(120, 120, 120)).save(cache_dir / fname)
            manifest = {
                "metadata": {"source_dataset": "local_test", "patient_overlap_count": 0},
                "valid": [{"filename": "valid_000.png", "labels": ["Effusion"], "is_normal": False}],
                "test": [{"filename": "test_000.png", "labels": ["No Finding"], "is_normal": True}],
            }
            (cache_dir / "splits_v1_t1.json").write_text(json.dumps(manifest), encoding="utf-8")

            val_items, test_items, meta = prepare_disjoint_splits(
                cache_dir=cache_dir,
                val_target=1,
                test_target=1,
                local_only=True,
            )
            self.assertEqual(len(val_items), 1)
            self.assertEqual(len(test_items), 1)
            self.assertEqual(meta["patient_overlap_count"], 0)

    def test_existing_research_artifacts_consistency(self) -> None:
        eval_dir = REPO_ROOT / "research" / "model_evaluation"
        split_doc = json.loads((eval_dir / "split_documentation.json").read_text(encoding="utf-8"))
        test_metrics = json.loads((eval_dir / "heldout_test_metrics.json").read_text(encoding="utf-8"))
        config_data = json.loads(
            (BACKEND_DIR / "models" / "cura" / "config.json").read_text(encoding="utf-8")
        )

        self.assertEqual(split_doc["patient_overlap_count"], 0)
        self.assertEqual(split_doc["valid_split_summary"]["total_images"], 200)
        self.assertEqual(split_doc["test_split_summary"]["total_images"], 200)
        self.assertEqual(config_data["diseases"], CURA_DISEASES)

        for profile_name, rows in test_metrics["per_class_by_profile"].items():
            self.assertEqual([r["disease"] for r in rows], CURA_DISEASES, msg=profile_name)
            for row in rows:
                self.assertEqual(row["tp"] + row["fn"], row["n_pos"])
                self.assertEqual(row["tn"] + row["fp"], row["n_neg"])
                self.assertEqual(row["n_pos"] + row["n_neg"], 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
