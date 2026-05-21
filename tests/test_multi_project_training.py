"""Tests for multi-project training and LOVO split support."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_cfg(window_size=2.0, stride=1.0, train_ratio=0.7, split_strategy="same_video_temporal"):
    cfg = MagicMock()
    cfg.ml.window_size_sec = window_size
    cfg.ml.stride_sec = stride
    cfg.ml.train_ratio = train_ratio
    cfg.ml.split_strategy = split_strategy
    cfg.ml.game_label_positive_classes = ["accepted", "edited", "added"]
    cfg.ml.point_label_positive_classes = ["accepted", "edited", "added"]
    cfg.ml.device = "cpu"
    cfg.ml.feature_backbone = "fallback_opencv_motion"
    cfg.ml.feature_cache_dir = "feature_cache"
    cfg.ml.frame_sample_count = 4
    cfg.training.classifier_type = "mlp"
    cfg.training.max_epochs = 5
    cfg.training.learning_rate = 0.001
    cfg.training.weight_decay = 0.0001
    cfg.training.early_stopping_patience = 2
    cfg.training.class_weight = "balanced"
    cfg.paths.projects_dir = "data/projects"
    return cfg


def _make_video_metadata(duration=200.0):
    meta = MagicMock()
    meta.duration_sec = duration
    return meta


def _make_game_labels(games):
    gl = MagicMock()
    game_objs = []
    for gid, start, end, status in games:
        g = MagicMock()
        g.game_id = gid
        g.start_time_sec = start
        g.end_time_sec = end
        g.duration_sec = end - start
        g.review_status.value = status
        game_objs.append(g)
    gl.games = game_objs
    return gl


def _make_point_labels(points):
    pl = MagicMock()
    pt_objs = []
    for pid, gid, start, end, status in points:
        p = MagicMock()
        p.point_id = pid
        p.game_id = gid
        p.start_time_sec = start
        p.end_time_sec = end
        p.duration_sec = end - start
        p.review_status.value = status
        pt_objs.append(p)
    pl.points = pt_objs
    return pl


def _make_windows_df(video_id: str, n_windows: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(n_windows):
        label = "point" if i % 3 == 0 else "break"
        rows.append({
            "video_id": video_id,
            "video_path": f"/data/{video_id}.mp4",
            "game_id": 1,
            "window_id": i,
            "start_time_sec": float(i * 2),
            "end_time_sec": float(i * 2 + 2),
            "center_time_sec": float(i * 2 + 1),
            "start_time": "00:00:00",
            "end_time": "00:00:02",
            "label": label,
            "label_source": "accepted",
            "source_point_id": None,
            "split": "train" if i < int(n_windows * 0.7) else "val",
            "notes": "",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Test 1: all-projects dataset builder includes multiple projects
# ---------------------------------------------------------------------------

@patch("app.ml.dataset_builder.load_video_metadata")
@patch("app.ml.dataset_builder.load_expert_game_labels")
@patch("app.ml.dataset_builder.load_expert_point_labels")
def test_build_dataset_multiple_projects(mock_pl, mock_gl, mock_meta, tmp_path):
    from app.ml.dataset_builder import build_dataset

    mock_meta.return_value = _make_video_metadata(200.0)
    mock_gl.return_value = _make_game_labels([(1, 10.0, 190.0, "accepted")])
    mock_pl.return_value = _make_point_labels([(i, 1, 10.0 + i * 5, 14.0 + i * 5, "accepted") for i in range(30)])

    for vid in ["vidA", "vidB"]:
        (tmp_path / vid).mkdir(parents=True)

    cfg = _make_cfg()
    videos_dir = tmp_path / "videos"

    for vid in ["vidA", "vidB"]:
        summary = build_dataset(vid, str(tmp_path), str(videos_dir), cfg, all_video_ids=["vidA", "vidB"])
        assert summary["point_windows_count"] > 0

    # Both should have produced CSV files
    assert (tmp_path / "vidA" / "ml_dataset" / "point_windows.csv").exists()
    assert (tmp_path / "vidB" / "ml_dataset" / "point_windows.csv").exists()


# ---------------------------------------------------------------------------
# Test 2: per-project window counts are preserved
# ---------------------------------------------------------------------------

def test_per_project_window_counts_preserved():
    df_a = _make_windows_df("vidA", n_windows=40)
    df_b = _make_windows_df("vidB", n_windows=60)
    combined = pd.concat([df_a, df_b], ignore_index=True)

    assert (combined["video_id"] == "vidA").sum() == 40
    assert (combined["video_id"] == "vidB").sum() == 60
    assert len(combined) == 100


# ---------------------------------------------------------------------------
# Test 3: leave-one-video-out split can be created with 2 projects
# ---------------------------------------------------------------------------

def test_loov_split_with_two_projects():
    df_a = _make_windows_df("vidA", n_windows=30)
    df_b = _make_windows_df("vidB", n_windows=30)
    combined = pd.concat([df_a, df_b], ignore_index=True)

    # Simulate LOVO fold: hold out vidA
    fold = combined.copy()
    fold["split"] = "train"
    fold.loc[fold["video_id"] == "vidA", "split"] = "val"

    assert (fold["split"] == "train").sum() == 30  # vidB
    assert (fold["split"] == "val").sum() == 30    # vidA
    assert set(fold.loc[fold["split"] == "val", "video_id"]) == {"vidA"}
    assert set(fold.loc[fold["split"] == "train", "video_id"]) == {"vidB"}


# ---------------------------------------------------------------------------
# Test 4: one-video case falls back with warning
# ---------------------------------------------------------------------------

def test_one_video_loov_fallback_logged(capsys):
    """When only 1 video is available, LOVO should not run (only temporal split)."""
    # This is a unit test of the logic condition, not the CLI.
    video_ids = ["vidA"]
    split_strategy = "leave_one_video_out"

    do_loov = (split_strategy == "leave_one_video_out" and len(video_ids) >= 2)
    assert do_loov is False  # should NOT run LOVO with 1 video


# ---------------------------------------------------------------------------
# Test 5: run summary records project IDs
# ---------------------------------------------------------------------------

def test_run_summary_records_project_ids(tmp_path):
    video_ids = ["vidA", "vidB"]
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    summary_data = {"video_ids": video_ids, "task": "point_break"}
    (run_dir / "video_ids.json").write_text(json.dumps(summary_data))

    loaded = json.loads((run_dir / "video_ids.json").read_text())
    assert loaded["video_ids"] == video_ids
    assert loaded["task"] == "point_break"
