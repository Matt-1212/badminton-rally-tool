"""Build training-ready dataset manifests from expert labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd

from app.schemas import ExpertGameLabelFile, ExpertPointLabelFile, ReviewStatus
from app.video_utils import seconds_to_timestamp


def build_training_manifest(
    game_labels: ExpertGameLabelFile,
    point_labels: ExpertPointLabelFile,
    video_path: str,
    exclude_rejected: bool = True,
) -> List[dict]:
    """
    Combine game-level and point-level expert labels into a flat training manifest.

    Each row represents one manually labeled point with its parent game context.
    Only accepted/edited/added points whose parent game is also accepted/edited/added
    are included (unless exclude_rejected=False).
    """
    valid_statuses = {
        ReviewStatus.accepted, ReviewStatus.edited, ReviewStatus.added
    }

    # Build a map of accepted game boundaries
    accepted_games = {
        g.game_id: g
        for g in game_labels.games
        if not exclude_rejected or g.review_status in valid_statuses
    }

    rows = []
    for pt in point_labels.points:
        if exclude_rejected and pt.review_status not in valid_statuses:
            continue
        game = accepted_games.get(pt.game_id)
        if game is None:
            continue

        rows.append({
            "video_id": point_labels.video_id,
            "game_id": pt.game_id,
            "point_id": pt.point_id,
            "video_path": video_path,
            "game_start_time_sec": game.start_time_sec,
            "game_end_time_sec": game.end_time_sec,
            "point_start_time_sec": pt.start_time_sec,
            "point_end_time_sec": pt.end_time_sec,
            "point_duration_sec": pt.duration_sec,
            "label_source": pt.label_source,
            "notes": pt.notes or "",
        })

    return rows


def export_training_manifest_csv(
    game_labels: ExpertGameLabelFile,
    point_labels: ExpertPointLabelFile,
    video_path: str,
    output_path: str | Path,
    exclude_rejected: bool = True,
) -> Path:
    rows = build_training_manifest(
        game_labels, point_labels, video_path, exclude_rejected
    )
    df = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=[
            "video_id", "game_id", "point_id", "video_path",
            "game_start_time_sec", "game_end_time_sec",
            "point_start_time_sec", "point_end_time_sec",
            "point_duration_sec", "label_source", "notes",
        ]
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
