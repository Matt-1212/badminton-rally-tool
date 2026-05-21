"""
ML evaluation: load a trained run and compute classification + segment metrics.

Outputs:
  run_dir/
    evaluation_report.md
    predictions.csv
    temporal_segments_predicted.csv
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.storage import load_expert_game_labels, load_expert_point_labels
from .metrics import (
    compute_boundary_errors,
    compute_classification_metrics,
    compute_segment_metrics,
)
from .postprocess_predictions import postprocess_window_predictions
from .train import load_model_artifacts

logger = logging.getLogger(__name__)


def evaluate_run(
    run_dir: str | Path,
    windows_df: Optional[pd.DataFrame] = None,
    features: Optional[np.ndarray] = None,
    projects_dir: Optional[str] = None,
    video_id: Optional[str] = None,
    pred_cfg: Optional[Any] = None,
    split: str = "val",
) -> Dict[str, Any]:
    """
    Load artifacts from run_dir and evaluate on windows_df (or reload from CSV).

    Returns evaluation dict.
    """
    run_dir = Path(run_dir)
    clf, scaler, meta = load_model_artifacts(run_dir)
    task = meta["task"]
    positive_label = meta.get("classes", ["game", "non_game"])[meta.get("pos_class_idx", 1)]

    # Load windows + features if not provided
    if windows_df is None:
        csv_path = run_dir / f"{split}_windows.csv"
        if not csv_path.exists():
            csv_path = run_dir / "val_windows.csv"
        windows_df = pd.read_csv(csv_path)

    if features is None:
        raise ValueError(
            "features must be provided; use extract_features.py to build them first."
        )

    X = scaler.transform(features)
    y_true = windows_df["label"].values
    y_pred_raw = clf.predict(X)
    if hasattr(clf, "_label_encoder_"):
        y_pred = clf._label_encoder_.inverse_transform(y_pred_raw.astype(int))
    else:
        y_pred = y_pred_raw
    y_prob = clf.predict_proba(X) if hasattr(clf, "predict_proba") else None

    cls_metrics = compute_classification_metrics(y_true, y_pred, y_prob)

    # Add predictions to df
    result_df = windows_df.copy()
    result_df["predicted_label"] = y_pred
    pos_idx = meta.get("pos_class_idx", 1)
    if y_prob is not None:
        result_df["prob_positive"] = y_prob[:, pos_idx]

    result_df.to_csv(run_dir / "predictions.csv", index=False)

    # Segment-level evaluation
    seg_metrics: Dict[str, Any] = {}
    boundary_errors: Dict[str, Any] = {}
    pred_segments: List[Dict] = []

    if y_prob is not None and pred_cfg is not None:
        probs_pos = y_prob[:, pos_idx].astype(np.float32)
        pred_segments = postprocess_window_predictions(
            windows_df, probs_pos, pred_cfg, label=positive_label,
            model_run_id=run_dir.name,
        )
        pred_seg_df = pd.DataFrame(pred_segments)
        pred_seg_df.to_csv(run_dir / "temporal_segments_predicted.csv", index=False)

        # Compare against expert labels
        if projects_dir and video_id:
            expert_segs = _load_expert_segments(projects_dir, video_id, task)
            seg_metrics = compute_segment_metrics(pred_segments, expert_segs)
            boundary_errors = compute_boundary_errors(pred_segments, expert_segs)

    eval_result = {
        "task": task,
        "split": split,
        "classification": cls_metrics,
        "segments": seg_metrics,
        "boundary_errors": boundary_errors,
        "predicted_segment_count": len(pred_segments),
    }

    with open(run_dir / "evaluation_metrics.json", "w") as f:
        json.dump(eval_result, f, indent=2, default=str)

    _write_evaluation_report(run_dir, eval_result, meta)

    logger.info(f"Evaluation saved to {run_dir}")
    return eval_result


def _load_expert_segments(
    projects_dir: str,
    video_id: str,
    task: str,
) -> List[Dict[str, float]]:
    if task == "game_non_game":
        gl = load_expert_game_labels(projects_dir, video_id)
        positive = {"accepted", "edited", "added"}
        return [
            {"start_time_sec": g.start_time_sec, "end_time_sec": g.end_time_sec}
            for g in gl.games
            if g.review_status.value in positive
        ]
    elif task == "point_break":
        pl = load_expert_point_labels(projects_dir, video_id)
        positive = {"accepted", "edited", "added"}
        return [
            {"start_time_sec": p.start_time_sec, "end_time_sec": p.end_time_sec}
            for p in pl.points
            if p.review_status.value in positive
        ]
    return []


def _write_evaluation_report(run_dir: Path, result: Dict, meta: Dict):
    cls = result.get("classification", {})
    seg = result.get("segments", {})
    be = result.get("boundary_errors", {})

    lines = [
        "# Evaluation Report",
        "",
        f"**Task:** {result['task']}",
        f"**Split:** {result['split']}",
        f"**Classifier:** {meta.get('classifier', '?')}",
        f"**Extractor:** {meta.get('extractor', '?')}",
        "",
        "## Classification Metrics (window-level)",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Accuracy | {cls.get('accuracy', 'N/A'):.4f} |" if isinstance(cls.get('accuracy'), float) else "| Accuracy | N/A |",
        f"| F1 (weighted) | {cls.get('f1_weighted', 'N/A'):.4f} |" if isinstance(cls.get('f1_weighted'), float) else "| F1 (weighted) | N/A |",
        f"| ROC-AUC | {cls.get('roc_auc', 'N/A'):.4f} |" if isinstance(cls.get('roc_auc'), float) else "| ROC-AUC | N/A |",
        "",
    ]

    if seg:
        lines += [
            "## Segment-Level Metrics",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Predicted segments | {seg.get('predicted_count', '?')} |",
            f"| Expert segments | {seg.get('expert_count', '?')} |",
            f"| Matched (IoU≥0.3) | {seg.get('matched_count', '?')} |",
            f"| Precision | {seg.get('segment_precision', 'N/A'):.3f} |" if isinstance(seg.get('segment_precision'), float) else "| Precision | N/A |",
            f"| Recall | {seg.get('segment_recall', 'N/A'):.3f} |" if isinstance(seg.get('segment_recall'), float) else "| Recall | N/A |",
            f"| F1 | {seg.get('segment_f1', 'N/A'):.3f} |" if isinstance(seg.get('segment_f1'), float) else "| F1 | N/A |",
            f"| Mean IoU | {seg.get('mean_iou', 'N/A'):.3f} |" if isinstance(seg.get('mean_iou'), float) else "| Mean IoU | N/A |",
            "",
        ]

    if be.get("start_mae") is not None:
        lines += [
            "## Boundary Errors",
            "",
            f"| Metric | Value (sec) |",
            f"|--------|-------------|",
            f"| Start MAE | {be['start_mae']:.2f} |",
            f"| Start MedAE | {be['start_medae']:.2f} |",
            f"| End MAE | {be['end_mae']:.2f} |",
            f"| End MedAE | {be['end_medae']:.2f} |",
            "",
        ]

    lines += [
        "## ⚠ Interpretation",
        "",
        "Results on a same-video val split only show whether the model learned from this video.",
        "They do NOT indicate generalization to new matches.",
        "Annotate more videos and evaluate on held-out videos for reliable performance estimates.",
    ]

    (run_dir / "evaluation_report.md").write_text("\n".join(lines))
