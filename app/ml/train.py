"""
ML training: fit a classifier on extracted features and save all run artifacts.

⚠  WARNING: Training on a single annotated video validates the pipeline but
   does NOT prove generalization. Please annotate at least 5–10 complete
   matches before claiming reliable performance.
"""

from __future__ import annotations

import json
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .metrics import compute_classification_metrics
from .model_registry import get_classifier

logger = logging.getLogger(__name__)

_SINGLE_VIDEO_WARNING = (
    "This project currently has only one annotated video. "
    "The model can overfit easily. Use this run to validate the pipeline and "
    "create a first personalized detector, not to claim general performance. "
    "For reliable evaluation, annotate at least 5–10 complete matches and "
    "test on held-out videos."
)


def _label_to_int(labels: np.ndarray, positive_label: str) -> np.ndarray:
    """Map string labels to binary ints (positive_label=1, else 0)."""
    return (labels == positive_label).astype(int)


def run_training(
    windows_df: pd.DataFrame,
    features: np.ndarray,
    task: str,
    cfg_training: Any,
    cfg_ml: Any,
    run_dir: Path,
    extractor_name: str,
    n_annotated_videos: int = 1,
) -> Dict[str, Any]:
    """
    Core training routine.

    task: "game_non_game" or "point_break"
    windows_df: DataFrame with 'label' and 'split' columns
    features: (N, D) feature matrix aligned with windows_df rows
    Returns metrics dict.
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    if n_annotated_videos <= 1:
        logger.warning(_SINGLE_VIDEO_WARNING)
        print(f"\n⚠  {_SINGLE_VIDEO_WARNING}\n")

    # Split
    train_mask = windows_df["split"] == "train"
    val_mask = windows_df["split"] == "val"

    X_train = features[train_mask]
    X_val = features[val_mask]
    y_train_raw = windows_df.loc[train_mask, "label"].values
    y_val_raw = windows_df.loc[val_mask, "label"].values

    if task == "game_non_game":
        positive_label = "game"
    elif task == "point_break":
        positive_label = "point"
    else:
        raise ValueError(f"Unknown task: {task!r}. Options: game_non_game, point_break")

    y_train = y_train_raw  # keep string labels for sklearn
    y_val = y_val_raw

    logger.info(
        f"Train: {len(X_train)} samples  "
        f"({dict(zip(*np.unique(y_train, return_counts=True)))})"
    )
    logger.info(
        f"Val:   {len(X_val)} samples  "
        f"({dict(zip(*np.unique(y_val, return_counts=True)))})"
    )

    if len(X_train) == 0:
        raise ValueError("No training samples. Check windows CSV and split ratio.")
    if len(np.unique(y_train)) < 2:
        raise ValueError(
            f"Training set has only one class: {np.unique(y_train)}. "
            "Add more labeled data or check label assignment."
        )

    # Encode string labels to integers (avoids sklearn 1.8 early-stopping bug with string targets)
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    le = LabelEncoder()
    le.fit(np.concatenate([y_train, y_val]) if len(y_val) > 0 else y_train)
    y_train_enc = le.transform(y_train)
    y_val_enc = le.transform(y_val) if len(y_val) > 0 else np.array([], dtype=int)
    classes_str = list(le.classes_)  # original string class names

    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val) if len(X_val) > 0 else X_val

    # Train on integer-encoded labels
    clf = get_classifier(cfg_training.classifier_type, cfg_training)
    logger.info(f"Training {cfg_training.classifier_type} on {len(X_train_s)} samples…")
    clf.fit(X_train_s, y_train_enc)

    # Predict (integer labels) → decode back to strings
    y_pred_train_enc = clf.predict(X_train_s)
    y_pred_val_enc = clf.predict(X_val_s) if len(X_val_s) > 0 else np.array([], dtype=int)
    y_pred_train = le.inverse_transform(y_pred_train_enc)
    y_pred_val = le.inverse_transform(y_pred_val_enc) if len(y_pred_val_enc) > 0 else np.array([])

    # Probabilities
    y_prob_train = y_prob_val = None
    if hasattr(clf, "predict_proba"):
        y_prob_train = clf.predict_proba(X_train_s)
        if len(X_val_s) > 0:
            y_prob_val = clf.predict_proba(X_val_s)

    train_metrics = compute_classification_metrics(y_train, y_pred_train, y_prob_train)
    val_metrics = (
        compute_classification_metrics(y_val, y_pred_val, y_prob_val)
        if len(y_val) > 0
        else {}
    )

    # Label encoder: map encoded int → original string label
    label_encoder = {i: cls for i, cls in enumerate(classes_str)}
    # Store the LabelEncoder in the clf's classes_ via a wrapper attribute so predict works
    clf._label_encoder_ = le

    pos_class_idx = classes_str.index(positive_label) if positive_label in classes_str else 1

    metrics = {
        "task": task,
        "positive_label": positive_label,
        "classifier": cfg_training.classifier_type,
        "extractor": extractor_name,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "train": train_metrics,
        "val": val_metrics,
        "n_annotated_videos": n_annotated_videos,
        "warning": _SINGLE_VIDEO_WARNING if n_annotated_videos <= 1 else None,
        "created_at": datetime.utcnow().isoformat(),
    }

    # Save artifacts
    _save_artifacts(
        run_dir=run_dir,
        clf=clf,
        scaler=scaler,
        le=le,
        label_encoder=label_encoder,
        classes_str=classes_str,
        pos_class_idx=pos_class_idx,
        metrics=metrics,
        windows_df=windows_df,
        y_pred_val=y_pred_val,
        y_prob_val=y_prob_val,
        train_mask=train_mask,
        val_mask=val_mask,
        task=task,
        extractor_name=extractor_name,
        cfg_training=cfg_training,
        cfg_ml=cfg_ml,
    )

    return metrics


def _save_artifacts(
    run_dir: Path,
    clf,
    scaler,
    le,  # LabelEncoder
    label_encoder: dict,
    classes_str: list,
    pos_class_idx: int,
    metrics: dict,
    windows_df: pd.DataFrame,
    y_pred_val: np.ndarray,
    y_prob_val: Optional[np.ndarray],
    train_mask,
    val_mask,
    task: str,
    extractor_name: str,
    cfg_training: Any,
    cfg_ml: Any,
):
    # Model + scaler + label encoder
    with open(run_dir / "model.pkl", "wb") as f:
        pickle.dump(clf, f)
    with open(run_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(run_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    meta = {
        "task": task,
        "extractor": extractor_name,
        "classifier": cfg_training.classifier_type,
        "label_encoder": {str(k): str(v) for k, v in label_encoder.items()},
        "pos_class_idx": int(pos_class_idx),
        "classes": [str(c) for c in classes_str],
        "feature_dim": int(scaler.n_features_in_),
    }
    with open(run_dir / "label_encoder.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Metrics
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # Confusion matrix CSV
    cm = metrics["val"].get("confusion_matrix")
    cm_labels = metrics["val"].get("confusion_matrix_labels")
    if cm and cm_labels:
        cm_df = pd.DataFrame(cm, index=cm_labels, columns=cm_labels)
        cm_df.to_csv(run_dir / "confusion_matrix.csv")

    # Val predictions CSV
    val_df = windows_df[val_mask].copy()
    if len(val_df) > 0 and len(y_pred_val) > 0:
        val_df["predicted_label"] = y_pred_val
        if y_prob_val is not None:
            val_df["prob_positive"] = y_prob_val[:, pos_class_idx]
        val_df.to_csv(run_dir / "predictions_val.csv", index=False)

    # Train windows
    windows_df[train_mask].to_csv(run_dir / "train_windows.csv", index=False)
    windows_df[val_mask].to_csv(run_dir / "val_windows.csv", index=False)

    # Run summary markdown
    _write_run_summary(run_dir, metrics, task, extractor_name, cfg_training)

    logger.info(f"Run artifacts saved to {run_dir}")


def _write_run_summary(run_dir: Path, metrics: dict, task: str, extractor: str, cfg):
    val = metrics.get("val", {})
    lines = [
        f"# ML Run Summary",
        f"",
        f"**Task:** {task}",
        f"**Extractor:** {extractor}",
        f"**Classifier:** {cfg.classifier_type}",
        f"**Created:** {metrics.get('created_at', '')}",
        f"",
        f"## ⚠ Warning",
        f"",
        f"{metrics.get('warning') or ''}",
        f"",
        f"## Training Data",
        f"",
        f"- Train samples: {metrics['n_train']}",
        f"- Val samples: {metrics['n_val']}",
        f"- Annotated videos: {metrics['n_annotated_videos']}",
        f"",
        f"## Validation Metrics",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Accuracy | {val.get('accuracy', 'N/A'):.4f} |" if isinstance(val.get('accuracy'), float) else f"| Accuracy | N/A |",
        f"| F1 (weighted) | {val.get('f1_weighted', 'N/A'):.4f} |" if isinstance(val.get('f1_weighted'), float) else f"| F1 (weighted) | N/A |",
        f"| Precision (weighted) | {val.get('precision_weighted', 'N/A'):.4f} |" if isinstance(val.get('precision_weighted'), float) else f"| Precision (weighted) | N/A |",
        f"| Recall (weighted) | {val.get('recall_weighted', 'N/A'):.4f} |" if isinstance(val.get('recall_weighted'), float) else f"| Recall (weighted) | N/A |",
        f"| ROC-AUC | {val.get('roc_auc', 'N/A'):.4f} |" if isinstance(val.get('roc_auc'), float) else f"| ROC-AUC | N/A |",
        f"",
        f"## Next Steps",
        f"",
        f"1. Annotate more videos (target: 5–10 complete matches)",
        f"2. Test on a held-out video to measure true generalization",
        f"3. Re-train after adding new annotations",
    ]
    (run_dir / "run_summary.md").write_text("\n".join(lines))


def load_model_artifacts(run_dir: str | Path):
    """Load trained model, scaler, LabelEncoder, and meta from a run directory."""
    run_dir = Path(run_dir)
    with open(run_dir / "model.pkl", "rb") as f:
        clf = pickle.load(f)
    with open(run_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(run_dir / "label_encoder.json") as f:
        meta = json.load(f)
    # Attach LabelEncoder if present (for decoding int predictions → string labels)
    le_path = run_dir / "label_encoder.pkl"
    if le_path.exists():
        with open(le_path, "rb") as f:
            clf._label_encoder_ = pickle.load(f)
    return clf, scaler, meta
