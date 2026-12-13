"""Isolated evaluation, threshold comparison, and calibration script for the Cura ensemble.

Uses patient-disjoint `valid` (threshold selection & calibration fitting) and held-out
`test` splits from `BahaaEldin0/NIH-Chest-Xray-14` without altering official model weights
or `ensemble_thresholds.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.ai.model_loader import CuraModelBundle, get_cura_model_bundle  # noqa: E402
from app.utils.image_processing import preprocess_xray_image  # noqa: E402

DEFAULT_CACHE_DIR = BACKEND_DIR / "research_cache"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "research" / "model_evaluation"

MIN_POS_FOR_CALIBRATION = 8
MIN_POS_FOR_THRESHOLD_FIT = 5

EVALUATION_METHODOLOGY_DOC: dict[str, Any] = {
    "task_type": "multilabel_classification",
    "num_classes": 14,
    "ensemble_method": "probability_space_simple_averaging",
    "calibration_note": (
        "Raw sigmoid probabilities are averaged across DenseNet121, DenseNet169, and ConvNeXt-Tiny. "
        "Outputs are uncalibrated model scores, not calibrated clinical probabilities."
    ),
    "zero_division_policy": (
        "Per-class precision is None when (TP + FP) == 0; macro_precision treats undefined "
        "per-class precision as 0.0 across all evaluated classes (consistent with macro_f1). "
        "Classes with n_pos == 0 are excluded from macro_recall and macro_roc_auc."
    ),
    "confusion_matrix_format": "multilabel_per_class_2x2_[[tn,fp],[fn,tp]]",
    "thresholds_policy": (
        "Official thresholds from ensemble_thresholds.json are preserved untouched. "
        "Alternative profiles (youden_j, f1_optimized, validated_screening) are fitted strictly on "
        "the patient-disjoint validation split and evaluated once on the held-out test split."
    ),
}

EVALUATION_LIMITATIONS_DOC: list[str] = [
    "Subset evaluation (200 validation and 200 held-out test images from BahaaEldin0/NIH-Chest-Xray-14) rather than the full 112,120-image NIH ChestX-ray14 dataset.",
    "Low positive sample counts for rare classes in the 200-image splits (e.g., Hernia n=1, Cardiomegaly n=4, Fibrosis n=5, Pneumonia n=5, Pleural_Thickening n=5 in held-out test) create wide statistical uncertainty.",
    "NIH ChestX-ray14 labels are NLP-mined from radiology reports and contain documented label noise.",
    "Single-source dataset evaluation without external multi-center hospital validation; results do not establish clinical diagnostic accuracy.",
]


def _fetch_split_rows(
    client: httpx.Client,
    split: str,
    offsets: list[int],
    length: int = 40,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for offset in offsets:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=BahaaEldin0/NIH-Chest-Xray-14&config=default&split={split}"
            f"&offset={offset}&length={length}"
        )
        for attempt in range(5):
            try:
                resp = client.get(url)
                resp.raise_for_status()
                rows.extend(resp.json().get("rows", []))
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
    return rows


def prepare_disjoint_splits(
    cache_dir: Path,
    val_target: int = 220,
    test_target: int = 220,
    local_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fetch and cache patient-disjoint valid and held-out test subsets (excluding offsets < 400 on test)."""
    manifest_file = cache_dir / f"splits_v{val_target}_t{test_target}.json"
    if manifest_file.is_file():
        cached = json.loads(manifest_file.read_text(encoding="utf-8"))
        val_items = cached["valid"]
        test_items = cached["test"]
        if all((cache_dir / x["filename"]).is_file() for x in val_items + test_items):
            return val_items, test_items, cached["metadata"]

    if local_only:
        raise FileNotFoundError(
            f"Local cached dataset manifest '{manifest_file}' or images were not found in "
            f"'{cache_dir}'. Remove --local-only to fetch cached splits or place the dataset cache locally."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        # 1. Fetch validation candidates from `valid` split
        val_offsets = [0, 40, 80, 120, 160, 200, 240, 280, 320, 360]
        raw_val = _fetch_split_rows(client, "valid", val_offsets, length=40)

        # 2. Fetch held-out test candidates strictly from offset >= 400 (completely separate from 80-img diagnostic!)
        test_offsets = [400, 440, 480, 520, 560, 600, 640, 680, 720, 760]
        raw_test = _fetch_split_rows(client, "test", test_offsets, length=40)

        def _select_stratified(
            raw_rows: list[dict[str, Any]],
            total: int,
            excluded_patient_ids: set[int],
            split_tag: str,
        ) -> tuple[list[dict[str, Any]], set[int]]:
            normal_target = int(round(total * 0.35))
            abn_target = total - normal_target
            selected_norm: list[dict[str, Any]] = []
            selected_abn: list[dict[str, Any]] = []
            disease_counts: Counter[str] = Counter()
            used_patients: set[int] = set()

            for entry in raw_rows:
                row = entry["row"]
                labels = row.get("label") or []
                pid = int(row.get("Patient ID"))
                img_src = (row.get("image") or {}).get("src")
                if not img_src or not labels or pid in excluded_patient_ids:
                    continue
                record = {
                    "row_idx": int(entry["row_idx"]),
                    "patient_id": pid,
                    "labels": labels,
                    "view_position": row.get("View Position"),
                    "src": img_src,
                    "split": split_tag,
                }
                if labels == ["No Finding"]:
                    if len(selected_norm) < normal_target:
                        selected_norm.append(record)
                        used_patients.add(pid)
                else:
                    min_seen = min(disease_counts[d] for d in labels)
                    if len(selected_abn) < abn_target or min_seen < 6:
                        selected_abn.append(record)
                        used_patients.add(pid)
                        for d in labels:
                            disease_counts[d] += 1

            combined = selected_norm[:normal_target] + selected_abn[:abn_target]
            # Download images sequentially with retry
            final_records: list[dict[str, Any]] = []
            for idx, item in enumerate(combined):
                fname = f"{split_tag}_{idx:03d}_row{item['row_idx']}_p{item['patient_id']}.png"
                fpath = cache_dir / fname
                if not fpath.is_file():
                    for attempt in range(6):
                        try:
                            img_resp = client.get(item["src"])
                            img_resp.raise_for_status()
                            fpath.write_bytes(img_resp.content)
                            break
                        except Exception:
                            if attempt == 5:
                                raise
                            time.sleep(min(10.0, 1.5 * (attempt + 1)))
                            try:
                                with httpx.Client(timeout=30.0, follow_redirects=True) as retry_client:
                                    img_resp = retry_client.get(item["src"])
                                    img_resp.raise_for_status()
                                    fpath.write_bytes(img_resp.content)
                                    break
                            except Exception:
                                if attempt == 5:
                                    raise
                                time.sleep(2.0 * (attempt + 1))
                final_records.append(
                    {
                        "filename": fname,
                        "row_idx": item["row_idx"],
                        "patient_id": item["patient_id"],
                        "labels": item["labels"],
                        "view_position": item["view_position"],
                        "is_normal": item["labels"] == ["No Finding"],
                    }
                )
            return final_records, used_patients

        val_items, val_patients = _select_stratified(
            raw_val, val_target, excluded_patient_ids=set(), split_tag="valid"
        )
        # Filter test split to ensure strict patient-level disjointness from validation set
        test_items, test_patients = _select_stratified(
            raw_test, test_target, excluded_patient_ids=val_patients, split_tag="test"
        )

    overlap_patients = val_patients & test_patients
    assert len(overlap_patients) == 0, f"Patient leakage detected: {overlap_patients}"

    def _summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        counts: Counter[str] = Counter()
        for it in items:
            for lbl in it["labels"]:
                counts[lbl] += 1
        return {
            "total_images": len(items),
            "unique_patients": len({it["patient_id"] for it in items}),
            "normal_images": sum(1 for it in items if it["is_normal"]),
            "abnormal_images": sum(1 for it in items if not it["is_normal"]),
            "label_counts": dict(sorted(counts.items())),
        }

    metadata = {
        "source_dataset": "BahaaEldin0/NIH-Chest-Xray-14",
        "valid_split_summary": _summarize(val_items),
        "test_split_summary": _summarize(test_items),
        "patient_overlap_count": len(overlap_patients),
        "test_offsets_min": 400,
    }
    manifest_file.write_text(
        json.dumps({"metadata": metadata, "valid": val_items, "test": test_items}, indent=2),
        encoding="utf-8",
    )
    return val_items, test_items, metadata


def preprocess_letterbox_tensor(
    image_path: Path,
    bundle: CuraModelBundle,
) -> torch.Tensor:
    """Resize preserving aspect ratio into centered 224x224 canvas using dark padding (value=0)."""
    with Image.open(image_path) as im:
        im.load()
        rgb = im.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    target_h, target_w = bundle.input_size
    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    scaled = canvas.astype(np.float32) / 255.0
    mean_arr = np.asarray(bundle.normalization_mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(bundle.normalization_std, dtype=np.float32).reshape(1, 1, 3)
    normed = (scaled - mean_arr) / std_arr
    chw = np.transpose(normed, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0).to(dtype=torch.float32, device="cpu").contiguous()


def run_split_inference(
    items: list[dict[str, Any]],
    cache_dir: Path,
    bundle: CuraModelBundle,
    letterbox: bool = False,
) -> dict[str, Any]:
    """Collect per-model logits/probabilities, ensemble probabilities, and ground truth matrix."""
    arches = list(bundle.architectures)
    diseases = list(bundle.diseases)
    per_model_logits: dict[str, list[np.ndarray]] = {a: [] for a in arches}
    per_model_probs: dict[str, list[np.ndarray]] = {a: [] for a in arches}
    ens_probs: list[np.ndarray] = []
    gt_rows: list[np.ndarray] = []

    for item in items:
        img_path = cache_dir / item["filename"]
        if letterbox:
            tensor = preprocess_letterbox_tensor(img_path, bundle)
        else:
            tensor = preprocess_xray_image(
                img_path,
                target_size=bundle.input_size,
                mean=bundle.normalization_mean,
                std=bundle.normalization_std,
            )

        probs_for_avg: list[np.ndarray] = []
        with torch.inference_mode():
            for arch in arches:
                logits = bundle.models[arch](tensor)
                probs = torch.sigmoid(logits)
                l_np = logits.squeeze(0).numpy().astype(np.float64)
                p_np = probs.squeeze(0).numpy().astype(np.float64)
                per_model_logits[arch].append(l_np)
                per_model_probs[arch].append(p_np)
                probs_for_avg.append(p_np)

        ens_probs.append(np.mean(probs_for_avg, axis=0))
        gt_rows.append(
            np.array([1 if d in item["labels"] else 0 for d in diseases], dtype=np.int32)
        )

    return {
        "per_model_logits": {a: np.stack(per_model_logits[a], axis=0) for a in arches},
        "per_model_probs": {a: np.stack(per_model_probs[a], axis=0) for a in arches},
        "ensemble_probs": np.stack(ens_probs, axis=0),
        "ground_truth": np.stack(gt_rows, axis=0),
        "is_normal": np.array([bool(x["is_normal"]) for x in items], dtype=bool),
        "labels_list": [x["labels"] for x in items],
    }


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(y_score, dtype=np.float64)
    sorted_scores = y_score[order]
    n = len(y_score)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def compute_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0 or int((y_true == 0).sum()) == 0:
        return None
    order = np.argsort(-y_score, kind="mergesort")
    sorted_y = y_true[order]
    tp_cum = np.cumsum(sorted_y)
    ranks = np.arange(1, len(sorted_y) + 1, dtype=np.float64)
    precisions_at_pos = tp_cum[sorted_y == 1] / ranks[sorted_y == 1]
    return round(float(precisions_at_pos.mean()), 4)


def compute_calibration_stats(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    brier = float(np.mean((y_prob - y_true) ** 2))
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        avg_conf = float(y_prob[mask].mean())
        emp_acc = float(y_true[mask].mean())
        ece += (cnt / n) * abs(avg_conf - emp_acc)
        bins.append(
            {
                "range": [round(float(lo), 2), round(float(hi), 2)],
                "count": cnt,
                "mean_prob": round(avg_conf, 4),
                "empirical_pos_rate": round(emp_acc, 4),
            }
        )
    return {
        "brier_score": round(brier, 4),
        "ece_10bin": round(float(ece), 4),
        "non_empty_bins": bins,
    }


def evaluate_predictions(
    probs_mat: np.ndarray,
    gt_mat: np.ndarray,
    is_normal: np.ndarray,
    diseases: list[str],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Compute complete per-class and overall multilabel metrics at the supplied `thresholds`."""
    t_vec = np.array([float(thresholds[d]) for d in diseases], dtype=np.float64)
    preds = probs_mat >= t_vec[None, :]
    abn_mask = ~is_normal

    per_class: list[dict[str, Any]] = []
    aucs: list[float] = []
    aps: list[float] = []
    sensitivities: list[float] = []
    specificities: list[float] = []
    precisions_zero_div0: list[float] = []
    precisions_defined: list[float] = []
    f1s_zero_div0: list[float] = []

    total_tp = 0
    total_fp = 0
    total_tn = 0
    total_fn = 0

    for j, d in enumerate(diseases):
        y_t = gt_mat[:, j]
        y_p = preds[:, j]
        pos_mask = y_t == 1
        neg_mask = y_t == 0
        n_pos = int(pos_mask.sum())
        n_neg = int(neg_mask.sum())

        tp = int((y_p & pos_mask).sum())
        fp = int((y_p & neg_mask).sum())
        fn = int((~y_p & pos_mask).sum())
        tn = int((~y_p & neg_mask).sum())

        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn

        roc = compute_roc_auc(y_t, probs_mat[:, j])
        ap = compute_average_precision(y_t, probs_mat[:, j])
        sens = round(tp / n_pos, 4) if n_pos > 0 else None
        spec = round(tn / n_neg, 4) if n_neg > 0 else None
        prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
        f1 = (
            round(2 * tp / (2 * tp + fp + fn), 4)
            if (2 * tp + fp + fn) > 0 and (tp + fp > 0 or tp + fn > 0)
            else None
        )

        if roc is not None:
            aucs.append(roc)
        if ap is not None:
            aps.append(ap)
        if sens is not None:
            sensitivities.append(sens)
        if spec is not None:
            specificities.append(spec)
        if prec is not None:
            precisions_defined.append(prec)
        if n_pos > 0 or (tp + fp) > 0:
            precisions_zero_div0.append(prec if prec is not None else 0.0)
            f1s_zero_div0.append(f1 if f1 is not None else 0.0)

        per_class.append(
            {
                "disease": d,
                "threshold": float(t_vec[j]),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "confusion_matrix": {
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "matrix_2x2": [[tn, fp], [fn, tp]],
                },
                "roc_auc": roc,
                "pr_auc": ap,
                "precision": prec,
                "recall": sens,
                "sensitivity": sens,
                "specificity": spec,
                "f1": f1,
                "mean_prob_pos": round(float(probs_mat[pos_mask, j].mean()), 4) if n_pos else None,
                "mean_prob_neg": round(float(probs_mat[neg_mask, j].mean()), 4) if n_neg else None,
            }
        )

    abn_detected = int(preds[abn_mask].any(axis=1).sum()) if abn_mask.any() else 0
    n_abn = int(abn_mask.sum())
    n_norm = int(is_normal.sum())
    norm_flagged = int(preds[is_normal].any(axis=1).sum()) if is_normal.any() else 0

    micro_prec = (
        round(total_tp / (total_tp + total_fp), 4) if (total_tp + total_fp) > 0 else 0.0
    )
    micro_rec = (
        round(total_tp / (total_tp + total_fn), 4) if (total_tp + total_fn) > 0 else 0.0
    )
    micro_f1 = (
        round((2 * total_tp) / (2 * total_tp + total_fp + total_fn), 4)
        if (2 * total_tp + total_fp + total_fn) > 0
        else 0.0
    )

    return {
        "overall": {
            "macro_roc_auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "macro_pr_auc": round(float(np.mean(aps)), 4) if aps else None,
            "macro_precision": (
                round(float(np.mean(precisions_zero_div0)), 4) if precisions_zero_div0 else None
            ),
            "macro_precision_defined_only": (
                round(float(np.mean(precisions_defined)), 4) if precisions_defined else None
            ),
            "macro_recall": round(float(np.mean(sensitivities)), 4) if sensitivities else None,
            "macro_f1": round(float(np.mean(f1s_zero_div0)), 4) if f1s_zero_div0 else None,
            "micro_precision": micro_prec,
            "micro_recall": micro_rec,
            "micro_f1": micro_f1,
            "micro_confusion_matrix": {
                "tn": total_tn,
                "fp": total_fp,
                "fn": total_fn,
                "tp": total_tp,
                "matrix_2x2": [[total_tn, total_fp], [total_fn, total_tp]],
            },
            "mean_sensitivity": round(float(np.mean(sensitivities)), 4) if sensitivities else None,
            "mean_specificity": round(float(np.mean(specificities)), 4) if specificities else None,
            "abnormal_images": n_abn,
            "abnormal_detected": abn_detected,
            "abnormal_missed_as_normal": n_abn - abn_detected,
            "abnormal_detection_rate": round(abn_detected / n_abn, 4) if n_abn else None,
            "abnormal_false_negative_rate": round((n_abn - abn_detected) / n_abn, 4) if n_abn else None,
            "normal_images": n_norm,
            "normal_classified_negative": n_norm - norm_flagged,
            "normal_false_positives": norm_flagged,
            "normal_specificity": round((n_norm - norm_flagged) / n_norm, 4) if n_norm else None,
        },
        "per_class": per_class,
    }


def evaluate_models_and_ensemble(
    per_model_probs: dict[str, np.ndarray],
    ensemble_probs: np.ndarray,
    gt_mat: np.ndarray,
    is_normal: np.ndarray,
    diseases: list[str],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Evaluate each individual architecture and the ensemble at `thresholds`, plus delta comparison."""
    models_eval: dict[str, dict[str, Any]] = {}
    for arch, probs in per_model_probs.items():
        models_eval[arch] = evaluate_predictions(probs, gt_mat, is_normal, diseases, thresholds)
    ensemble_eval = evaluate_predictions(ensemble_probs, gt_mat, is_normal, diseases, thresholds)

    comparison_summary: dict[str, dict[str, Any]] = {}
    for name, res in [*models_eval.items(), ("ensemble", ensemble_eval)]:
        ov = res["overall"]
        comparison_summary[name] = {
            "macro_roc_auc": ov["macro_roc_auc"],
            "macro_pr_auc": ov["macro_pr_auc"],
            "macro_precision": ov["macro_precision"],
            "macro_recall": ov["macro_recall"],
            "macro_f1": ov["macro_f1"],
            "micro_precision": ov["micro_precision"],
            "micro_recall": ov["micro_recall"],
            "micro_f1": ov["micro_f1"],
            "mean_specificity": ov["mean_specificity"],
            "abnormal_detection_rate": ov["abnormal_detection_rate"],
            "normal_specificity": ov["normal_specificity"],
        }

    return {
        "individual_models": models_eval,
        "ensemble": ensemble_eval,
        "comparison_summary": comparison_summary,
    }


def derive_validation_threshold_profiles(
    val_probs: np.ndarray,
    val_gt: np.ndarray,
    diseases: list[str],
    official_thresholds: dict[str, float],
    target_sensitivity: float = 0.75,
) -> dict[str, dict[str, float]]:
    """Derive Youden's J, F1-optimal, and target-sensitivity screening thresholds from validation ONLY."""
    youden_t = dict(official_thresholds)
    f1_t = dict(official_thresholds)
    screening_t = dict(official_thresholds)
    notes: dict[str, str] = {}

    candidate_grid = np.round(np.linspace(0.15, 0.70, 56), 2)

    for j, d in enumerate(diseases):
        y_t = val_gt[:, j]
        n_pos = int((y_t == 1).sum())
        n_neg = int((y_t == 0).sum())
        if n_pos < MIN_POS_FOR_THRESHOLD_FIT or n_neg < 20:
            notes[d] = (
                f"Retained official threshold ({official_thresholds[d]}) because validation positives "
                f"({n_pos}) < {MIN_POS_FOR_THRESHOLD_FIT}."
            )
            continue

        pos_mask = y_t == 1
        neg_mask = y_t == 0
        scores = val_probs[:, j]

        best_j = -1.0
        best_j_t = official_thresholds[d]
        best_f1 = -1.0
        best_f1_t = official_thresholds[d]
        best_screen_t = official_thresholds[d]
        best_screen_spec = -1.0

        for cand in candidate_grid:
            pred = scores >= cand
            tp = int((pred & pos_mask).sum())
            fp = int((pred & neg_mask).sum())
            fn = int((~pred & pos_mask).sum())
            tn = int((~pred & neg_mask).sum())

            tpr = tp / n_pos
            fpr = fp / n_neg
            spec = tn / n_neg
            youden = tpr - fpr
            f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

            if youden > best_j:
                best_j = youden
                best_j_t = float(cand)
            if f1 > best_f1:
                best_f1 = f1
                best_f1_t = float(cand)
            if tpr >= target_sensitivity and spec >= 0.55:
                # Choose highest threshold meeting target sensitivity & >=55% specificity
                if spec > best_screen_spec or (spec == best_screen_spec and cand > best_screen_t):
                    best_screen_spec = spec
                    best_screen_t = float(cand)

        youden_t[d] = round(best_j_t, 2)
        f1_t[d] = round(best_f1_t, 2)
        if best_screen_spec >= 0.55:
            screening_t[d] = round(best_screen_t, 2)
            notes[d] = f"Validated screening threshold targeting sens>={target_sensitivity:.2f} with spec={best_screen_spec:.2f}."
        else:
            # Fall back to Youden's J when target sensitivity forces specificity below 0.55
            screening_t[d] = round(best_j_t, 2)
            notes[d] = (
                f"Target sensitivity {target_sensitivity:.2f} dropped specificity <0.55; "
                f"used validation Youden's J threshold ({best_j_t:.2f})."
            )

    return {
        "official": official_thresholds,
        "youden_j": youden_t,
        "f1_optimized": f1_t,
        "validated_screening": screening_t,
        "notes": notes,
    }


def fit_logit_calibration(
    val_logits_mean: np.ndarray,
    val_gt: np.ndarray,
    diseases: list[str],
) -> dict[str, Any]:
    """Fit per-class temperature scaling and Platt scaling on validation logits ONLY."""
    params: dict[str, Any] = {}
    for j, d in enumerate(diseases):
        y_t = val_gt[:, j]
        n_pos = int((y_t == 1).sum())
        n_neg = int((y_t == 0).sum())
        if n_pos < MIN_POS_FOR_CALIBRATION or n_neg < 20:
            params[d] = {
                "fitted": False,
                "reason": f"Insufficient validation positives ({n_pos} < {MIN_POS_FOR_CALIBRATION}).",
                "temperature": 1.0,
                "platt_a": 1.0,
                "platt_b": 0.0,
            }
            continue

        z_tensor = torch.tensor(val_logits_mean[:, j], dtype=torch.float64)
        y_tensor = torch.tensor(y_t, dtype=torch.float64)
        bce = torch.nn.BCEWithLogitsLoss()

        # 1. Fit temperature scaling (z / T)
        log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt_t = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

        def closure_t() -> torch.Tensor:
            opt_t.zero_grad()
            loss = bce(z_tensor / torch.exp(log_t).clamp(min=0.2, max=5.0), y_tensor)
            loss.backward()
            return loss

        opt_t.step(closure_t)
        temp_val = float(torch.exp(log_t).clamp(min=0.2, max=5.0).item())

        # 2. Fit Platt scaling (a * z + b) with mild L2 regularization toward (1, 0)
        a_param = torch.ones(1, dtype=torch.float64, requires_grad=True)
        b_param = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt_p = torch.optim.LBFGS([a_param, b_param], lr=0.1, max_iter=60)

        def closure_p() -> torch.Tensor:
            opt_p.zero_grad()
            a_clamped = a_param.clamp(min=0.1, max=5.0)
            loss = bce(a_clamped * z_tensor + b_param, y_tensor) + 0.005 * (
                (a_clamped - 1.0) ** 2 + b_param**2
            )
            loss.backward()
            return loss

        opt_p.step(closure_p)
        platt_a = float(a_param.clamp(min=0.1, max=5.0).item())
        platt_b = float(b_param.item())

        params[d] = {
            "fitted": True,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "temperature": round(temp_val, 4),
            "platt_a": round(platt_a, 4),
            "platt_b": round(platt_b, 4),
        }
    return params


def apply_calibration(
    per_model_probs: dict[str, np.ndarray],
    per_model_logits: dict[str, np.ndarray],
    cal_params: dict[str, Any],
    diseases: list[str],
    mode: str,
) -> np.ndarray:
    """Apply `temperature` or `platt` calibration across ensemble probabilities using validation-fit params."""
    arches = list(per_model_logits.keys())
    mean_logits = np.mean([per_model_logits[a] for a in arches], axis=0)
    raw_ens = np.mean([per_model_probs[a] for a in arches], axis=0)
    out = raw_ens.copy()
    for j, d in enumerate(diseases):
        p = cal_params[d]
        if not p["fitted"]:
            continue
        if mode == "temperature":
            scaled_z = np.mean([per_model_logits[a][:, j] / p["temperature"] for a in arches], axis=0)
            # Average calibrated probabilities per model cleanly
            out[:, j] = np.mean(
                [1.0 / (1.0 + np.exp(-per_model_logits[a][:, j] / p["temperature"])) for a in arches],
                axis=0,
            )
        elif mode == "platt":
            z = mean_logits[:, j]
            out[:, j] = 1.0 / (1.0 + np.exp(-(p["platt_a"] * z + p["platt_b"])))
    return out


def analyze_infiltration(
    split_data: dict[str, Any],
    diseases: list[str],
    inf_threshold: float,
    calibrated_inf_probs: dict[str, np.ndarray],
) -> dict[str, Any]:
    inf_idx = diseases.index("Infiltration")
    gt = split_data["ground_truth"]
    inf_gt = gt[:, inf_idx] == 1
    is_norm = split_data["is_normal"]
    other_abn = (~is_norm) & (~inf_gt)
    ens_inf = split_data["ensemble_probs"][:, inf_idx]

    per_model_summary: dict[str, Any] = {}
    for arch, mat in split_data["per_model_probs"].items():
        s = mat[:, inf_idx]
        per_model_summary[arch] = {
            "roc_auc": compute_roc_auc(inf_gt.astype(int), s),
            "pr_auc": compute_average_precision(inf_gt.astype(int), s),
            "mean_all": round(float(s.mean()), 4),
            "mean_true_inf": round(float(s[inf_gt].mean()), 4) if inf_gt.any() else None,
            "mean_other_abn": round(float(s[other_abn].mean()), 4) if other_abn.any() else None,
            "mean_normal": round(float(s[is_norm].mean()), 4) if is_norm.any() else None,
            "fp_other_abn": int((s[other_abn] >= inf_threshold).sum()),
            "fp_normal": int((s[is_norm] >= inf_threshold).sum()),
        }

    co_fp_breakdown: dict[str, dict[str, int]] = {}
    for j, d in enumerate(diseases):
        if d == "Infiltration":
            continue
        co_mask = other_abn & (gt[:, j] == 1)
        if co_mask.any():
            co_fp_breakdown[d] = {
                "count_without_infiltration": int(co_mask.sum()),
                "falsely_flagged_infiltration": int((ens_inf[co_mask] >= inf_threshold).sum()),
            }

    cal_evals: dict[str, Any] = {}
    for name, probs in calibrated_inf_probs.items():
        tp = int(((probs >= inf_threshold) & inf_gt).sum())
        fp = int(((probs >= inf_threshold) & (~inf_gt)).sum())
        fn = int(((probs < inf_threshold) & inf_gt).sum())
        tn = int(((probs < inf_threshold) & (~inf_gt)).sum())
        cal = compute_calibration_stats(inf_gt.astype(int), probs)
        cal_evals[name] = {
            "roc_auc": compute_roc_auc(inf_gt.astype(int), probs),
            "pr_auc": compute_average_precision(inf_gt.astype(int), probs),
            "precision_at_official_thresh": round(tp / (tp + fp), 4) if (tp + fp) else None,
            "recall_at_official_thresh": round(tp / (tp + fn), 4) if (tp + fn) else None,
            "specificity_at_official_thresh": round(tn / (tn + fp), 4) if (tn + fp) else None,
            "fp_on_other_abnormal": int((probs[other_abn] >= inf_threshold).sum()),
            "fp_on_normal": int((probs[is_norm] >= inf_threshold).sum()),
            "calibration": cal,
        }

    return {
        "n_true_infiltration": int(inf_gt.sum()),
        "n_other_abnormal": int(other_abn.sum()),
        "n_normal": int(is_norm.sum()),
        "per_model_infiltration": per_model_summary,
        "other_abnormal_fp_by_label": co_fp_breakdown,
        "calibration_comparison": cal_evals,
    }


def write_comparison_csv(
    csv_path: Path,
    profiles: dict[str, dict[str, Any]],
    diseases: list[str],
) -> None:
    fieldnames = [
        "profile",
        "disease",
        "threshold",
        "n_pos",
        "n_neg",
        "tp",
        "fp",
        "tn",
        "fn",
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "sensitivity",
        "specificity",
        "f1",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for prof_name, eval_res in profiles.items():
            for row in eval_res["per_class"]:
                writer.writerow(
                    {
                        "profile": prof_name,
                        "disease": row["disease"],
                        "threshold": row["threshold"],
                        "n_pos": row["n_pos"],
                        "n_neg": row["n_neg"],
                        "tp": row["tp"],
                        "fp": row["fp"],
                        "tn": row["tn"],
                        "fn": row["fn"],
                        "roc_auc": row["roc_auc"],
                        "pr_auc": row["pr_auc"],
                        "precision": row["precision"],
                        "recall": row.get("recall", row["sensitivity"]),
                        "sensitivity": row["sensitivity"],
                        "specificity": row["specificity"],
                        "f1": row["f1"],
                    }
                )


def write_model_comparison_csv(
    csv_path: Path,
    models_and_ensemble: dict[str, dict[str, Any]],
) -> None:
    """Write per-class and aggregate comparison CSV across all 3 individual models and ensemble."""
    fieldnames = [
        "model",
        "scope",
        "disease",
        "threshold",
        "n_pos",
        "n_neg",
        "tp",
        "fp",
        "tn",
        "fn",
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "specificity",
        "f1",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, eval_res in models_and_ensemble.items():
            ov = eval_res["overall"]
            mcm = ov.get("micro_confusion_matrix", {})
            writer.writerow(
                {
                    "model": model_name,
                    "scope": "macro_avg",
                    "disease": "ALL_14_CLASSES",
                    "threshold": "",
                    "n_pos": "",
                    "n_neg": "",
                    "tp": mcm.get("tp", ""),
                    "fp": mcm.get("fp", ""),
                    "tn": mcm.get("tn", ""),
                    "fn": mcm.get("fn", ""),
                    "roc_auc": ov.get("macro_roc_auc"),
                    "pr_auc": ov.get("macro_pr_auc"),
                    "precision": ov.get("macro_precision"),
                    "recall": ov.get("macro_recall"),
                    "specificity": ov.get("mean_specificity"),
                    "f1": ov.get("macro_f1"),
                }
            )
            writer.writerow(
                {
                    "model": model_name,
                    "scope": "micro_avg",
                    "disease": "ALL_14_CLASSES",
                    "threshold": "",
                    "n_pos": "",
                    "n_neg": "",
                    "tp": mcm.get("tp", ""),
                    "fp": mcm.get("fp", ""),
                    "tn": mcm.get("tn", ""),
                    "fn": mcm.get("fn", ""),
                    "roc_auc": ov.get("macro_roc_auc"),
                    "pr_auc": ov.get("macro_pr_auc"),
                    "precision": ov.get("micro_precision"),
                    "recall": ov.get("micro_recall"),
                    "specificity": ov.get("mean_specificity"),
                    "f1": ov.get("micro_f1"),
                }
            )
            for row in eval_res["per_class"]:
                writer.writerow(
                    {
                        "model": model_name,
                        "scope": "per_class",
                        "disease": row["disease"],
                        "threshold": row["threshold"],
                        "n_pos": row["n_pos"],
                        "n_neg": row["n_neg"],
                        "tp": row["tp"],
                        "fp": row["fp"],
                        "tn": row["tn"],
                        "fn": row["fn"],
                        "roc_auc": row["roc_auc"],
                        "pr_auc": row["pr_auc"],
                        "precision": row["precision"],
                        "recall": row.get("recall", row["sensitivity"]),
                        "specificity": row["specificity"],
                        "f1": row["f1"],
                    }
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Cura ensemble on patient-disjoint valid and test splits.")
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--test-count", type=int, default=200)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Require pre-cached dataset files in --cache-dir without downloading from Hugging Face.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = get_cura_model_bundle()
    diseases = list(bundle.diseases)

    print(f"[1/5] Preparing patient-disjoint valid ({args.val_count}) and held-out test ({args.test_count}) splits...")
    try:
        val_items, test_items, split_meta = prepare_disjoint_splits(
            args.cache_dir,
            val_target=args.val_count,
            test_target=args.test_count,
            local_only=args.local_only,
        )
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    (args.output_dir / "split_documentation.json").write_text(
        json.dumps(split_meta, indent=2), encoding="utf-8"
    )

    print("[2/5] Running validation inference (direct resize vs letterbox padding)...")
    t0 = time.perf_counter()
    val_direct = run_split_inference(val_items, args.cache_dir, bundle, letterbox=False)
    val_letterbox = run_split_inference(val_items, args.cache_dir, bundle, letterbox=True)
    val_s = round(time.perf_counter() - t0, 2)

    # Compare direct resize vs letterbox AUC on validation split (Phase 2.3 evidence)
    val_direct_eval = evaluate_predictions(
        val_direct["ensemble_probs"],
        val_direct["ground_truth"],
        val_direct["is_normal"],
        diseases,
        bundle.thresholds,
    )
    val_letterbox_eval = evaluate_predictions(
        val_letterbox["ensemble_probs"],
        val_letterbox["ground_truth"],
        val_letterbox["is_normal"],
        diseases,
        bundle.thresholds,
    )

    print("[3/5] Deriving threshold profiles and fitting calibration on validation split ONLY...")
    thresh_profiles = derive_validation_threshold_profiles(
        val_direct["ensemble_probs"],
        val_direct["ground_truth"],
        diseases,
        bundle.thresholds,
        target_sensitivity=0.75,
    )

    val_mean_logits = np.mean(
        [val_direct["per_model_logits"][a] for a in bundle.architectures], axis=0
    )
    cal_params = fit_logit_calibration(
        val_mean_logits, val_direct["ground_truth"], diseases
    )

    val_temp_probs = apply_calibration(
        val_direct["per_model_probs"], val_direct["per_model_logits"], cal_params, diseases, "temperature"
    )
    val_platt_probs = apply_calibration(
        val_direct["per_model_probs"], val_direct["per_model_logits"], cal_params, diseases, "platt"
    )

    val_profiles_eval = {
        "official": val_direct_eval,
        "youden_j": evaluate_predictions(
            val_direct["ensemble_probs"], val_direct["ground_truth"], val_direct["is_normal"], diseases, thresh_profiles["youden_j"]
        ),
        "f1_optimized": evaluate_predictions(
            val_direct["ensemble_probs"], val_direct["ground_truth"], val_direct["is_normal"], diseases, thresh_profiles["f1_optimized"]
        ),
        "validated_screening": evaluate_predictions(
            val_direct["ensemble_probs"], val_direct["ground_truth"], val_direct["is_normal"], diseases, thresh_profiles["validated_screening"]
        ),
    }
    write_comparison_csv(
        args.output_dir / "validation_threshold_comparison.csv",
        val_profiles_eval,
        diseases,
    )

    print("[4/5] Running final independent evaluation on held-out test split...")
    t1 = time.perf_counter()
    test_direct = run_split_inference(test_items, args.cache_dir, bundle, letterbox=False)
    test_s = round(time.perf_counter() - t1, 2)

    test_temp_probs = apply_calibration(
        test_direct["per_model_probs"], test_direct["per_model_logits"], cal_params, diseases, "temperature"
    )
    test_platt_probs = apply_calibration(
        test_direct["per_model_probs"], test_direct["per_model_logits"], cal_params, diseases, "platt"
    )

    test_profiles_eval = {
        "official": evaluate_predictions(
            test_direct["ensemble_probs"], test_direct["ground_truth"], test_direct["is_normal"], diseases, thresh_profiles["official"]
        ),
        "youden_j": evaluate_predictions(
            test_direct["ensemble_probs"], test_direct["ground_truth"], test_direct["is_normal"], diseases, thresh_profiles["youden_j"]
        ),
        "f1_optimized": evaluate_predictions(
            test_direct["ensemble_probs"], test_direct["ground_truth"], test_direct["is_normal"], diseases, thresh_profiles["f1_optimized"]
        ),
        "validated_screening": evaluate_predictions(
            test_direct["ensemble_probs"], test_direct["ground_truth"], test_direct["is_normal"], diseases, thresh_profiles["validated_screening"]
        ),
    }
    write_comparison_csv(
        args.output_dir / "heldout_test_comparison.csv",
        test_profiles_eval,
        diseases,
    )

    # Individual architectures vs ensemble comparison on held-out test split (official thresholds)
    test_models_comparison = evaluate_models_and_ensemble(
        per_model_probs=test_direct["per_model_probs"],
        ensemble_probs=test_direct["ensemble_probs"],
        gt_mat=test_direct["ground_truth"],
        is_normal=test_direct["is_normal"],
        diseases=diseases,
        thresholds=bundle.thresholds,
    )
    test_arch_evals = {
        arch: test_models_comparison["individual_models"][arch]["overall"]
        for arch in bundle.architectures
    }
    write_model_comparison_csv(
        args.output_dir / "heldout_test_model_comparison.csv",
        {
            **test_models_comparison["individual_models"],
            "ensemble": test_models_comparison["ensemble"],
        },
    )

    print("[5/5] Computing Phase 5 Infiltration bias & calibration reports...")
    inf_idx = diseases.index("Infiltration")
    val_inf_report = analyze_infiltration(
        val_direct,
        diseases,
        bundle.thresholds["Infiltration"],
        {
            "raw_ensemble": val_direct["ensemble_probs"][:, inf_idx],
            "temperature_scaled": val_temp_probs[:, inf_idx],
            "platt_scaled": val_platt_probs[:, inf_idx],
        },
    )
    test_inf_report = analyze_infiltration(
        test_direct,
        diseases,
        bundle.thresholds["Infiltration"],
        {
            "raw_ensemble": test_direct["ensemble_probs"][:, inf_idx],
            "temperature_scaled": test_temp_probs[:, inf_idx],
            "platt_scaled": test_platt_probs[:, inf_idx],
        },
    )

    val_payload = {
        "elapsed_seconds": val_s,
        "evaluation_methodology": EVALUATION_METHODOLOGY_DOC,
        "limitations": EVALUATION_LIMITATIONS_DOC,
        "direct_vs_letterbox": {
            "direct_overall": val_direct_eval["overall"],
            "letterbox_overall": val_letterbox_eval["overall"],
        },
        "derived_threshold_profiles": thresh_profiles,
        "profiles": {k: v["overall"] for k, v in val_profiles_eval.items()},
        "per_class_by_profile": {k: v["per_class"] for k, v in val_profiles_eval.items()},
    }
    test_payload = {
        "elapsed_seconds": test_s,
        "evaluation_methodology": EVALUATION_METHODOLOGY_DOC,
        "limitations": EVALUATION_LIMITATIONS_DOC,
        "model_comparison_overall_at_official": test_models_comparison["comparison_summary"],
        "individual_models_overall_at_official": test_arch_evals,
        "individual_models_at_official": test_models_comparison["individual_models"],
        "profiles": {k: v["overall"] for k, v in test_profiles_eval.items()},
        "per_class_by_profile": {k: v["per_class"] for k, v in test_profiles_eval.items()},
    }
    cal_payload = {
        "fitted_parameters": cal_params,
        "validation_infiltration": val_inf_report,
        "heldout_test_infiltration": test_inf_report,
    }

    (args.output_dir / "validation_metrics.json").write_text(
        json.dumps(val_payload, indent=2), encoding="utf-8"
    )
    (args.output_dir / "heldout_test_metrics.json").write_text(
        json.dumps(test_payload, indent=2), encoding="utf-8"
    )
    (args.output_dir / "calibration_and_infiltration_report.json").write_text(
        json.dumps(cal_payload, indent=2), encoding="utf-8"
    )

    print("EVAL_SUMMARY:")
    print(
        json.dumps(
            {
                "split_metadata": split_meta,
                "valid_direct_vs_letterbox": val_payload["direct_vs_letterbox"],
                "valid_profiles_overall": val_payload["profiles"],
                "test_profiles_overall": test_payload["profiles"],
                "test_individual_models": test_arch_evals,
                "derived_thresholds": thresh_profiles,
                "infiltration_val_calibration": val_inf_report["calibration_comparison"],
                "infiltration_test_calibration": test_inf_report["calibration_comparison"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
