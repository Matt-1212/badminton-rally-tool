"""
Dataset builder: converts expert labels + video into windowed training datasets.

Outputs:
  data/projects/{video_id}/ml_dataset/
    game_windows.csv
    point_windows.csv
    feature_cache/
    dataset_summary.json
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.storage import (
    load_expert_game_labels,
    load_expert_point_labels,
    load_video_metadata,
)
from app.video_utils import seconds_to_timestamp
from .labels import get_active_game_intervals, get_active_point_intervals

logger = logging.getLogger(__name__)

_ONE_VIDEO_WARNING = (
    "Only one annotated video available. "
    "This run can validate the training pipeline, but it cannot prove generalization. "
    "Please annotate more videos for reliable evaluation."
)


def _make_windows(
    duration_sec: float,
    window_size_sec: float,
    stride_sec: float,
) -> List[Tuple[float, float, float]]:
    """Return (start, end, center) tuples for sliding windows."""
    windows = []
    start = 0.0
    while start + window_size_sec <= duration_sec + 1e-6:
        end = min(start + window_size_sec, duration_sec)
        center = (start + end) / 2.0
        windows.append((start, end, center))
        start += stride_sec
    return windows


def _center_in_interval(center: float, start: float, end: float) -> bool:
    return start <= center <= end


def build_game_windows(
    video_id: str,
    projects_dir: str,
    videos_dir: str,
    cfg: Any,
) -> pd.DataFrame:
    """
    Sliding windows over the full video; label = game or non_game based on
    whether the window center falls inside an active game boundary.

    If expert_game_labels.json is absent (inference on a new video), all windows
    are labeled 'non_game' as a placeholder — labels are ignored during inference.
    """
    meta = load_video_metadata(projects_dir, video_id)
    try:
        game_labels = load_expert_game_labels(projects_dir, video_id)
    except FileNotFoundError:
        from app.schemas import ExpertGameLabelFile
        game_labels = ExpertGameLabelFile(video_id=video_id, games=[])
        logger.info(f"{video_id}: no expert_game_labels.json — inference mode, all windows labeled non_game")
    video_path = str(Path(videos_dir) / f"{video_id}.mp4")

    active_games = get_active_game_intervals(
        game_labels, list(cfg.ml.game_label_positive_classes)
    )

    raw_windows = _make_windows(
        meta.duration_sec, cfg.ml.window_size_sec, cfg.ml.stride_sec
    )

    rows = []
    for i, (ws, we, wc) in enumerate(raw_windows):
        label = "non_game"
        source_game_id = None
        label_source = "derived"
        for g in active_games:
            if _center_in_interval(wc, g["start_time_sec"], g["end_time_sec"]):
                label = "game"
                source_game_id = g["game_id"]
                label_source = g["review_status"]
                break

        rows.append({
            "video_id": video_id,
            "video_path": video_path,
            "window_id": i,
            "start_time_sec": round(ws, 3),
            "end_time_sec": round(we, 3),
            "center_time_sec": round(wc, 3),
            "start_time": seconds_to_timestamp(ws),
            "end_time": seconds_to_timestamp(we),
            "label": label,
            "label_source": label_source,
            "source_game_id": source_game_id,
            "split": "",
            "notes": "",
        })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = _apply_temporal_split(df, cfg.ml.train_ratio)
    return df


def build_point_windows(
    video_id: str,
    projects_dir: str,
    videos_dir: str,
    cfg: Any,
) -> pd.DataFrame:
    """
    Sliding windows inside active game boundaries; label = point or break based
    on whether the window center falls inside an expert point label.

    If expert labels are absent (inference on a new video), windows cover the
    full video duration and are all labeled 'break' as a placeholder.
    """
    try:
        game_labels = load_expert_game_labels(projects_dir, video_id)
    except FileNotFoundError:
        from app.schemas import ExpertGameLabelFile
        game_labels = ExpertGameLabelFile(video_id=video_id, games=[])
        logger.info(f"{video_id}: no expert_game_labels.json — point_break inference mode, scanning full video")
    try:
        point_labels = load_expert_point_labels(projects_dir, video_id)
    except FileNotFoundError:
        from app.schemas import ExpertPointLabelFile
        point_labels = ExpertPointLabelFile(video_id=video_id, points=[])
    video_path = str(Path(videos_dir) / f"{video_id}.mp4")

    active_games = get_active_game_intervals(
        game_labels, list(cfg.ml.game_label_positive_classes)
    )
    active_points = get_active_point_intervals(
        point_labels, list(cfg.ml.point_label_positive_classes)
    )

    rows = []
    window_counter = 0

    # Inference fallback: no expert game labels → use predicted game segments if available
    if not active_games:
        pred_path = Path(projects_dir) / video_id / "ml_predictions" / "predicted_game_segments.json"
        if pred_path.exists():
            import json as _json
            with open(pred_path) as _f:
                _pred_segs = _json.load(_f)
            active_games = [
                {
                    "game_id": f"pred_{i}",
                    "start_time_sec": s["start_time_sec"],
                    "end_time_sec": s["end_time_sec"],
                    "review_status": "derived",
                }
                for i, s in enumerate(_pred_segs)
                if s["end_time_sec"] - s["start_time_sec"] >= 60.0
            ]
            logger.info(
                f"{video_id}: using {len(active_games)} predicted game segments for point_break windows"
            )
        if not active_games:
            meta = load_video_metadata(projects_dir, video_id)
            active_games = [{
                "game_id": "inferred",
                "start_time_sec": 0.0,
                "end_time_sec": meta.duration_sec,
                "review_status": "derived",
            }]

    for game in active_games:
        g_start = game["start_time_sec"]
        g_end = game["end_time_sec"]
        game_duration = g_end - g_start
        raw_windows = _make_windows(game_duration, cfg.ml.window_size_sec, cfg.ml.stride_sec)
        game_points = [p for p in active_points if p["game_id"] == game["game_id"]]

        for ws_rel, we_rel, wc_rel in raw_windows:
            ws = g_start + ws_rel
            we = min(g_start + we_rel, g_end)
            wc = g_start + wc_rel

            label = "break"
            source_point_id = None
            label_source = "derived"
            for p in game_points:
                if _center_in_interval(wc, p["start_time_sec"], p["end_time_sec"]):
                    label = "point"
                    source_point_id = p["point_id"]
                    label_source = p["review_status"]
                    break

            rows.append({
                "video_id": video_id,
                "video_path": video_path,
                "game_id": game["game_id"],
                "window_id": window_counter,
                "start_time_sec": round(ws, 3),
                "end_time_sec": round(we, 3),
                "center_time_sec": round(wc, 3),
                "start_time": seconds_to_timestamp(ws),
                "end_time": seconds_to_timestamp(we),
                "label": label,
                "label_source": label_source,
                "source_point_id": source_point_id,
                "split": "",
                "notes": "",
            })
            window_counter += 1

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = _apply_temporal_split(df, cfg.ml.train_ratio)
    return df


def _apply_temporal_split(df: pd.DataFrame, train_ratio: float) -> pd.DataFrame:
    """First train_ratio of windows (by time order) are 'train', rest 'val'."""
    n = len(df)
    split_idx = int(n * train_ratio)
    df = df.copy()
    df["split"] = "val"
    df.iloc[:split_idx, df.columns.get_loc("split")] = "train"
    return df


def build_dataset(
    video_id: str,
    projects_dir: str,
    videos_dir: str,
    cfg: Any,
    all_video_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Build the complete ML dataset for one video. Saves CSVs + dataset_summary.json.
    Returns summary dict.
    """
    ml_dataset_dir = Path(projects_dir) / video_id / "ml_dataset"
    ml_dataset_dir.mkdir(parents=True, exist_ok=True)
    (ml_dataset_dir / "feature_cache").mkdir(exist_ok=True)

    logger.info(f"Building ML dataset for video_id={video_id}")

    game_df = build_game_windows(video_id, projects_dir, videos_dir, cfg)
    point_df = build_point_windows(video_id, projects_dir, videos_dir, cfg)

    game_csv = ml_dataset_dir / "game_windows.csv"
    point_csv = ml_dataset_dir / "point_windows.csv"
    game_df.to_csv(game_csv, index=False)
    point_df.to_csv(point_csv, index=False)
    logger.info(f"Saved {game_csv} ({len(game_df)} rows)")
    logger.info(f"Saved {point_csv} ({len(point_df)} rows)")

    game_counts = game_df["label"].value_counts().to_dict() if len(game_df) > 0 else {}
    point_counts = point_df["label"].value_counts().to_dict() if len(point_df) > 0 else {}

    n_videos = len(all_video_ids) if all_video_ids else 1
    warnings = []
    if n_videos == 1:
        warnings.append(_ONE_VIDEO_WARNING)
    if point_counts.get("point", 0) < 20:
        warnings.append(
            f"Only {point_counts.get('point', 0)} point windows found. "
            "Annotate more points for reliable point_break training."
        )
    if game_counts.get("game", 0) == 0:
        warnings.append("No active game windows found. Check expert_game_labels.json.")

    summary = {
        "video_id": video_id,
        "total_game_windows": len(game_df),
        "game_windows_count": game_counts.get("game", 0),
        "non_game_windows_count": game_counts.get("non_game", 0),
        "total_point_windows": len(point_df),
        "point_windows_count": point_counts.get("point", 0),
        "break_windows_count": point_counts.get("break", 0),
        "window_size_sec": cfg.ml.window_size_sec,
        "stride_sec": cfg.ml.stride_sec,
        "created_at": datetime.utcnow().isoformat(),
        "warnings": warnings,
    }

    summary_path = ml_dataset_dir / "dataset_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved {summary_path}")

    return summary
