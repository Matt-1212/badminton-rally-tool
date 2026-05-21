"""Classification and temporal segment metrics for ML evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute window-level classification metrics."""
    try:
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
    except ImportError as e:
        raise ImportError(f"scikit-learn required for metrics: {e}")

    metrics: Dict[str, Any] = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["precision_macro"] = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["recall_macro"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["precision_weighted"] = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics["recall_weighted"] = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    unique_classes = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=unique_classes)
    metrics["confusion_matrix"] = cm.tolist()
    metrics["confusion_matrix_labels"] = [str(c) for c in unique_classes]

    if y_prob is not None:
        try:
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                roc_input = y_prob[:, 1]
            else:
                roc_input = y_prob
            metrics["roc_auc"] = float(roc_auc_score(y_true, roc_input))
        except Exception:
            metrics["roc_auc"] = None

    metrics["class_distribution"] = {
        str(c): int(np.sum(y_true == c)) for c in unique_classes
    }
    return metrics


def compute_segment_iou(
    pred: Tuple[float, float],
    expert: Tuple[float, float],
) -> float:
    """IoU between two (start, end) segments."""
    inter_start = max(pred[0], expert[0])
    inter_end = min(pred[1], expert[1])
    inter = max(0.0, inter_end - inter_start)
    union = (pred[1] - pred[0]) + (expert[1] - expert[0]) - inter
    return inter / union if union > 0 else 0.0


def compute_segment_metrics(
    pred_segments: List[Dict[str, float]],
    expert_segments: List[Dict[str, float]],
) -> Dict[str, Any]:
    """
    Segment-level precision/recall/F1 and IoU metrics.

    Each segment dict must have 'start_time_sec' and 'end_time_sec'.
    Matching is greedy by best IoU.
    """
    if not pred_segments and not expert_segments:
        return {"segment_precision": 1.0, "segment_recall": 1.0, "segment_f1": 1.0, "mean_iou": 1.0}
    if not pred_segments:
        return {"segment_precision": 0.0, "segment_recall": 0.0, "segment_f1": 0.0, "mean_iou": 0.0}
    if not expert_segments:
        return {"segment_precision": 0.0, "segment_recall": 0.0, "segment_f1": 0.0, "mean_iou": 0.0}

    iou_threshold = 0.3
    matched_pred = set()
    matched_expert = set()
    ious = []

    for ei, exp in enumerate(expert_segments):
        best_iou = 0.0
        best_pi = -1
        for pi, pred in enumerate(pred_segments):
            if pi in matched_pred:
                continue
            iou = compute_segment_iou(
                (pred["start_time_sec"], pred["end_time_sec"]),
                (exp["start_time_sec"], exp["end_time_sec"]),
            )
            if iou > best_iou:
                best_iou = iou
                best_pi = pi
        if best_iou >= iou_threshold and best_pi >= 0:
            matched_pred.add(best_pi)
            matched_expert.add(ei)
            ious.append(best_iou)

    tp = len(matched_expert)
    precision = tp / len(pred_segments) if pred_segments else 0.0
    recall = tp / len(expert_segments) if expert_segments else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_iou = float(np.mean(ious)) if ious else 0.0

    return {
        "predicted_count": len(pred_segments),
        "expert_count": len(expert_segments),
        "matched_count": tp,
        "segment_precision": float(precision),
        "segment_recall": float(recall),
        "segment_f1": float(f1),
        "mean_iou": mean_iou,
        "per_segment_ious": ious,
    }


def compute_boundary_errors(
    pred_segments: List[Dict[str, float]],
    expert_segments: List[Dict[str, float]],
) -> Dict[str, Any]:
    """
    Boundary MAE/MedAE by matching each expert segment to closest predicted segment.
    """
    if not pred_segments or not expert_segments:
        return {"start_mae": None, "end_mae": None, "start_medae": None, "end_medae": None}

    start_errors = []
    end_errors = []
    for exp in expert_segments:
        # Find closest predicted segment by center distance
        exp_center = (exp["start_time_sec"] + exp["end_time_sec"]) / 2.0
        closest = min(
            pred_segments,
            key=lambda p: abs((p["start_time_sec"] + p["end_time_sec"]) / 2.0 - exp_center),
        )
        start_errors.append(abs(closest["start_time_sec"] - exp["start_time_sec"]))
        end_errors.append(abs(closest["end_time_sec"] - exp["end_time_sec"]))

    return {
        "start_mae": float(np.mean(start_errors)),
        "start_medae": float(np.median(start_errors)),
        "end_mae": float(np.mean(end_errors)),
        "end_medae": float(np.median(end_errors)),
    }
