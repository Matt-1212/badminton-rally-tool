"""Utilities for loading and filtering expert labels for ML use."""

from __future__ import annotations

from typing import List

from app.schemas import ExpertGameLabelFile, ExpertPointLabelFile
from app.storage import load_expert_game_labels, load_expert_point_labels


def load_game_labels(projects_dir: str, video_id: str) -> ExpertGameLabelFile:
    return load_expert_game_labels(projects_dir, video_id)


def load_point_labels(projects_dir: str, video_id: str) -> ExpertPointLabelFile:
    return load_expert_point_labels(projects_dir, video_id)


def get_active_game_intervals(
    game_labels: ExpertGameLabelFile,
    positive_classes: List[str],
) -> List[dict]:
    """Return game dicts whose review_status is in positive_classes."""
    positive_set = set(positive_classes)
    return [
        {
            "game_id": g.game_id,
            "start_time_sec": g.start_time_sec,
            "end_time_sec": g.end_time_sec,
            "duration_sec": g.duration_sec,
            "review_status": g.review_status.value,
        }
        for g in game_labels.games
        if g.review_status.value in positive_set
    ]


def get_active_point_intervals(
    point_labels: ExpertPointLabelFile,
    positive_classes: List[str],
) -> List[dict]:
    """Return point dicts whose review_status is in positive_classes."""
    positive_set = set(positive_classes)
    return [
        {
            "point_id": p.point_id,
            "game_id": p.game_id,
            "start_time_sec": p.start_time_sec,
            "end_time_sec": p.end_time_sec,
            "duration_sec": p.duration_sec,
            "review_status": p.review_status.value,
        }
        for p in point_labels.points
        if p.review_status.value in positive_set
    ]
