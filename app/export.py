"""Export reviewed labels to CSV and JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd

from app.postprocess import compute_break_durations
from app.schemas import (
    ExpertGameLabelFile,
    ExpertLabelFile,
    ExpertPointLabelFile,
    ExpertSegment,
    ReviewStatus,
)
from app.training_data import build_training_manifest, export_training_manifest_csv
from app.video_utils import seconds_to_timestamp


# ---------------------------------------------------------------------------
# Legacy rally-level export
# ---------------------------------------------------------------------------

def _build_rows(
    labels: ExpertLabelFile,
    exclude_rejected: bool = True,
    video_duration: float = 0.0,
) -> List[dict]:
    segs = labels.segments
    if exclude_rejected:
        segs = [s for s in segs if s.review_status != ReviewStatus.rejected]

    windows = [(s.start_time_sec, s.end_time_sec) for s in segs]
    breaks = compute_break_durations(windows, video_duration) if windows else []

    rows = []
    for i, seg in enumerate(segs):
        bb_sec, ba_sec = breaks[i] if breaks else (0.0, 0.0)
        source_ids_str = ",".join(seg.source_prediction_ids)
        source_count = len(seg.source_prediction_ids)

        rows.append(
            {
                "video_id": labels.video_id,
                "point_id": seg.point_id,
                "start_time": seconds_to_timestamp(seg.start_time_sec),
                "end_time": seconds_to_timestamp(seg.end_time_sec),
                "rally_duration": seconds_to_timestamp(seg.duration_sec),
                "break_before": seconds_to_timestamp(bb_sec),
                "break_after": seconds_to_timestamp(ba_sec),
                "start_time_sec": seg.start_time_sec,
                "end_time_sec": seg.end_time_sec,
                "rally_duration_sec": seg.duration_sec,
                "break_before_sec": round(bb_sec, 3),
                "break_after_sec": round(ba_sec, 3),
                "review_status": seg.review_status.value,
                "source_prediction_id": seg.source_prediction_id or "",
                "source_prediction_ids": source_ids_str,
                "source_count": source_count,
                "notes": seg.notes,
            }
        )
    return rows


def export_csv(
    labels: ExpertLabelFile,
    output_path: str | Path,
    exclude_rejected: bool = True,
    video_duration: float = 0.0,
) -> Path:
    rows = _build_rows(labels, exclude_rejected, video_duration)
    df = pd.DataFrame(rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def export_json(
    labels: ExpertLabelFile,
    output_path: str | Path,
    exclude_rejected: bool = True,
    video_duration: float = 0.0,
) -> Path:
    rows = _build_rows(labels, exclude_rejected, video_duration)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    return out


# ---------------------------------------------------------------------------
# Game-level export
# ---------------------------------------------------------------------------

def _build_game_rows(
    labels: ExpertGameLabelFile,
    exclude_rejected: bool = True,
) -> List[dict]:
    valid_statuses = {ReviewStatus.accepted, ReviewStatus.edited, ReviewStatus.added}
    games = labels.games
    if exclude_rejected:
        games = [g for g in games if g.review_status in valid_statuses]

    rows = []
    for game in games:
        rows.append({
            "video_id": labels.video_id,
            "game_id": game.game_id,
            "start_time": seconds_to_timestamp(game.start_time_sec),
            "end_time": seconds_to_timestamp(game.end_time_sec),
            "duration": seconds_to_timestamp(game.duration_sec),
            "start_time_sec": game.start_time_sec,
            "end_time_sec": game.end_time_sec,
            "duration_sec": game.duration_sec,
            "review_status": game.review_status.value,
            "source_prediction_id": game.source_prediction_id or "",
            "notes": game.notes or "",
        })
    return rows


def export_game_labels_csv(
    labels: ExpertGameLabelFile,
    output_path: str | Path,
    exclude_rejected: bool = True,
) -> Path:
    rows = _build_game_rows(labels, exclude_rejected)
    df = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=[
            "video_id", "game_id", "start_time", "end_time", "duration",
            "start_time_sec", "end_time_sec", "duration_sec",
            "review_status", "source_prediction_id", "notes",
        ]
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def export_game_labels_json(
    labels: ExpertGameLabelFile,
    output_path: str | Path,
    exclude_rejected: bool = True,
) -> Path:
    rows = _build_game_rows(labels, exclude_rejected)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    return out


# ---------------------------------------------------------------------------
# Point-level export
# ---------------------------------------------------------------------------

def _build_point_rows(
    labels: ExpertPointLabelFile,
    exclude_rejected: bool = True,
) -> List[dict]:
    valid_statuses = {ReviewStatus.accepted, ReviewStatus.edited, ReviewStatus.added}
    points = labels.points
    if exclude_rejected:
        points = [p for p in points if p.review_status in valid_statuses]

    rows = []
    for pt in points:
        rows.append({
            "video_id": labels.video_id,
            "game_id": pt.game_id,
            "point_id": pt.point_id,
            "start_time": seconds_to_timestamp(pt.start_time_sec),
            "end_time": seconds_to_timestamp(pt.end_time_sec),
            "duration": seconds_to_timestamp(pt.duration_sec),
            "start_time_sec": pt.start_time_sec,
            "end_time_sec": pt.end_time_sec,
            "duration_sec": pt.duration_sec,
            "review_status": pt.review_status.value,
            "label_source": pt.label_source,
            "notes": pt.notes or "",
        })
    return rows


def export_point_labels_csv(
    labels: ExpertPointLabelFile,
    output_path: str | Path,
    exclude_rejected: bool = True,
) -> Path:
    rows = _build_point_rows(labels, exclude_rejected)
    df = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=[
            "video_id", "game_id", "point_id",
            "start_time", "end_time", "duration",
            "start_time_sec", "end_time_sec", "duration_sec",
            "review_status", "label_source", "notes",
        ]
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def export_point_labels_json(
    labels: ExpertPointLabelFile,
    output_path: str | Path,
    exclude_rejected: bool = True,
) -> Path:
    rows = _build_point_rows(labels, exclude_rejected)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    return out


# Re-export for convenience
__all__ = [
    "export_csv",
    "export_json",
    "export_game_labels_csv",
    "export_game_labels_json",
    "export_point_labels_csv",
    "export_point_labels_json",
    "export_training_manifest_csv",
]
