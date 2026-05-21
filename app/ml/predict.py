"""
Prediction module: apply a trained model to a project or a new video.

Outputs:
  data/projects/{video_id}/ml_predictions/
    game_non_game_predictions.csv
    point_break_predictions.csv
    predicted_game_segments.json
    predicted_point_segments.json
    prediction_summary.json

Expert labels are NEVER overwritten.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.config import load_ml_config
from app.storage import project_exists
from .dataset_builder import build_game_windows, build_point_windows
from .feature_extractor import CachedExtractor, get_extractor
from .postprocess_predictions import postprocess_window_predictions
from .train import load_model_artifacts

logger = logging.getLogger(__name__)


def predict_on_project(
    run_dir: str | Path,
    video_id: str,
    projects_dir: str,
    videos_dir: str,
    ml_cfg: Any,
    pred_cfg: Any,
    task: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run prediction for a single project and save results.
    Does NOT modify expert_game_labels.json or expert_point_labels.json.
    """
    run_dir = Path(run_dir)
    clf, scaler, meta = load_model_artifacts(run_dir)
    task = task or meta["task"]
    pos_idx = meta.get("pos_class_idx", 1)
    extractor_name = meta.get("extractor", "auto")
    positive_label = meta.get("classes", ["game", "point"])[pos_idx]

    # Use a wider stride for inference if configured (fewer windows, same accuracy)
    infer_cfg = ml_cfg
    infer_stride = getattr(ml_cfg.ml, "inference_stride_sec", None)
    if infer_stride and infer_stride != ml_cfg.ml.stride_sec:
        infer_ml = ml_cfg.ml.model_copy(update={"stride_sec": infer_stride})
        infer_cfg = ml_cfg.model_copy(update={"ml": infer_ml})
        logger.info(f"Inference stride overridden: {ml_cfg.ml.stride_sec}s → {infer_stride}s")

    # Build windows
    if task == "game_non_game":
        windows_df = build_game_windows(video_id, projects_dir, videos_dir, infer_cfg)
    elif task == "point_break":
        windows_df = build_point_windows(video_id, projects_dir, videos_dir, infer_cfg)
    else:
        raise ValueError(f"Unknown task: {task}")

    if len(windows_df) == 0:
        logger.warning(f"No windows generated for {video_id} task={task}")
        return {"video_id": video_id, "task": task, "predicted_segments": []}

    # Feature extraction
    cache_dir = (
        Path(projects_dir) / video_id / "ml_dataset" / "feature_cache" / extractor_name
    )
    extractor = get_extractor(
        backbone=extractor_name if extractor_name not in ("auto",) else "auto",
        device=ml_cfg.ml.device,
        cache_dir=str(cache_dir),
    )

    # Fast path: if extract_features.py has already built a consolidated feature file, use it.
    feat_path = cache_dir / f"{task}_features.npy"
    if feat_path.exists():
        existing = np.load(str(feat_path))
        if existing.shape[0] == len(windows_df):
            logger.info(f"Fast path: loaded {task} features from {feat_path.name} ({existing.shape})")
            features = existing
        else:
            logger.info(
                f"Fast path skipped: shape mismatch ({existing.shape[0]} vs {len(windows_df)}), re-extracting"
            )
            logger.info(f"Extracting features for {len(windows_df)} windows…")
            features = _extract_features(extractor, windows_df, ml_cfg.ml.frame_sample_count, video_id)
    else:
        logger.info(f"Extracting features for {len(windows_df)} windows…")
        features = _extract_features(extractor, windows_df, ml_cfg.ml.frame_sample_count, video_id)

    # Predict (clf may be trained on integer-encoded labels)
    X = scaler.transform(features)
    y_pred_raw = clf.predict(X)
    # Decode integer predictions back to string labels if LabelEncoder was stored
    if hasattr(clf, "_label_encoder_"):
        y_pred = clf._label_encoder_.inverse_transform(y_pred_raw.astype(int))
    else:
        y_pred = y_pred_raw
    y_prob = clf.predict_proba(X) if hasattr(clf, "predict_proba") else None
    probs_pos = y_prob[:, pos_idx].astype(np.float32) if y_prob is not None else (y_pred == positive_label).astype(np.float32)

    # Build output df
    result_df = windows_df.copy()
    result_df["predicted_label"] = y_pred
    result_df["prob_positive"] = probs_pos

    # Postprocess to segments
    segments = postprocess_window_predictions(
        windows_df, probs_pos, pred_cfg,
        label=positive_label,
        model_run_id=run_dir.name,
    )

    # Save
    out_dir = Path(projects_dir) / video_id / "ml_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    if task == "game_non_game":
        result_df.to_csv(out_dir / "game_non_game_predictions.csv", index=False)
        with open(out_dir / "predicted_game_segments.json", "w") as f:
            json.dump(segments, f, indent=2)
    else:
        result_df.to_csv(out_dir / "point_break_predictions.csv", index=False)
        with open(out_dir / "predicted_point_segments.json", "w") as f:
            json.dump(segments, f, indent=2)

    summary = {
        "video_id": video_id,
        "task": task,
        "model_run_id": run_dir.name,
        "extractor": extractor_name,
        "classifier": meta.get("classifier", "?"),
        "n_windows": len(windows_df),
        "predicted_segment_count": len(segments),
        "positive_label": positive_label,
        "created_at": datetime.utcnow().isoformat(),
        "warning": (
            "Predictions are candidates only. "
            "Expert labels have NOT been modified. "
            "Review predictions in the GUI before accepting."
        ),
    }

    _merge_prediction_summary(out_dir, summary)
    logger.info(f"Predictions saved to {out_dir} ({len(segments)} segments)")
    return summary


def _extract_features(extractor, windows_df: pd.DataFrame, n_frames: int, video_id: str) -> np.ndarray:
    """Extract features for all windows, handling cache transparently."""
    if isinstance(extractor, CachedExtractor):
        return extractor.extract_dataframe(windows_df, n_frames=n_frames, video_id=video_id)
    features = []
    for _, row in windows_df.iterrows():
        feat = extractor.extract_clip_features(
            row["video_path"], row["start_time_sec"], row["end_time_sec"], n_frames
        )
        features.append(feat)
    return np.array(features, dtype=np.float32)


def _merge_prediction_summary(out_dir: Path, new_entry: Dict):
    """Append/update prediction_summary.json."""
    path = out_dir / "prediction_summary.json"
    if path.exists():
        with open(path) as f:
            existing = json.load(f)
        if not isinstance(existing, list):
            existing = [existing]
    else:
        existing = []
    existing = [e for e in existing if e.get("task") != new_entry["task"]]
    existing.append(new_entry)
    with open(path, "w") as f:
        json.dump(existing, f, indent=2)


def load_predictions(
    projects_dir: str,
    video_id: str,
    task: str,
) -> Dict[str, Any]:
    """Load saved predictions for a project."""
    out_dir = Path(projects_dir) / video_id / "ml_predictions"

    if task == "game_non_game":
        seg_path = out_dir / "predicted_game_segments.json"
        csv_path = out_dir / "game_non_game_predictions.csv"
    else:
        seg_path = out_dir / "predicted_point_segments.json"
        csv_path = out_dir / "point_break_predictions.csv"

    segments = []
    if seg_path.exists():
        with open(seg_path) as f:
            segments = json.load(f)

    csv_df = pd.DataFrame()
    if csv_path.exists():
        csv_df = pd.read_csv(csv_path)

    summary_path = out_dir / "prediction_summary.json"
    summary = []
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)

    return {
        "segments": segments,
        "windows_df": csv_df,
        "summary": summary,
    }
