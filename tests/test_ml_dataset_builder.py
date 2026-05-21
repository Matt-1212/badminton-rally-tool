"""Tests for app/ml/dataset_builder.py"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_cfg(window_size=2.0, stride=1.0, train_ratio=0.7):
    cfg = MagicMock()
    cfg.ml.window_size_sec = window_size
    cfg.ml.stride_sec = stride
    cfg.ml.train_ratio = train_ratio
    cfg.ml.game_label_positive_classes = ["accepted", "edited", "added"]
    cfg.ml.point_label_positive_classes = ["accepted", "edited", "added"]
    return cfg


def _make_video_metadata(duration=100.0):
    meta = MagicMock()
    meta.duration_sec = duration
    return meta


def _make_game_labels(games):
    """games: list of (game_id, start, end, status)"""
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
    """points: list of (point_id, game_id, start, end, status)"""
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


# ---------------------------------------------------------------------------
# Tests: _make_windows helper
# ---------------------------------------------------------------------------

def test_make_windows_basic():
    from app.ml.dataset_builder import _make_windows
    windows = _make_windows(10.0, 2.0, 1.0)
    assert len(windows) > 0
    for start, end, center in windows:
        assert end > start
        assert abs(center - (start + end) / 2) < 1e-6


def test_make_windows_stride():
    from app.ml.dataset_builder import _make_windows
    windows = _make_windows(10.0, 2.0, 0.5)
    starts = [w[0] for w in windows]
    for i in range(len(starts) - 1):
        assert abs(starts[i + 1] - starts[i] - 0.5) < 1e-6


# ---------------------------------------------------------------------------
# Tests: build_game_windows
# ---------------------------------------------------------------------------

@patch("app.ml.dataset_builder.load_video_metadata")
@patch("app.ml.dataset_builder.load_expert_game_labels")
def test_game_windows_csv_created(mock_gl, mock_meta):
    from app.ml.dataset_builder import build_game_windows

    mock_meta.return_value = _make_video_metadata(duration=20.0)
    mock_gl.return_value = _make_game_labels([(1, 5.0, 15.0, "accepted")])

    cfg = _make_cfg(window_size=2.0, stride=1.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        videos_dir = tmpdir
        # Create dummy video file path (just needs the dir to exist)
        df = build_game_windows("vid1", tmpdir, videos_dir, cfg)

    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert "label" in df.columns
    assert "split" in df.columns
    assert "start_time_sec" in df.columns


@patch("app.ml.dataset_builder.load_video_metadata")
@patch("app.ml.dataset_builder.load_expert_game_labels")
def test_game_window_labels_correct(mock_gl, mock_meta):
    """Windows inside game boundary get label='game'."""
    from app.ml.dataset_builder import build_game_windows

    mock_meta.return_value = _make_video_metadata(duration=20.0)
    mock_gl.return_value = _make_game_labels([(1, 5.0, 15.0, "accepted")])

    cfg = _make_cfg(window_size=2.0, stride=1.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        df = build_game_windows("v", tmpdir, tmpdir, cfg)

    # Window centers inside [5, 15] should be "game"
    game_rows = df[df["label"] == "game"]
    non_game_rows = df[df["label"] == "non_game"]

    assert len(game_rows) > 0
    assert len(non_game_rows) > 0
    # All "game" rows should have center within [5, 15]
    for _, row in game_rows.iterrows():
        assert 5.0 <= row["center_time_sec"] <= 15.0


@patch("app.ml.dataset_builder.load_video_metadata")
@patch("app.ml.dataset_builder.load_expert_game_labels")
def test_game_window_rejected_not_included(mock_gl, mock_meta):
    """Rejected game boundaries should NOT produce 'game' windows."""
    from app.ml.dataset_builder import build_game_windows

    mock_meta.return_value = _make_video_metadata(duration=20.0)
    mock_gl.return_value = _make_game_labels([(1, 5.0, 15.0, "rejected")])

    cfg = _make_cfg(window_size=2.0, stride=1.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        df = build_game_windows("v", tmpdir, tmpdir, cfg)

    assert (df["label"] == "game").sum() == 0


# ---------------------------------------------------------------------------
# Tests: build_point_windows
# ---------------------------------------------------------------------------

@patch("app.ml.dataset_builder.load_expert_game_labels")
@patch("app.ml.dataset_builder.load_expert_point_labels")
def test_point_windows_csv_created(mock_pl, mock_gl):
    from app.ml.dataset_builder import build_point_windows

    mock_gl.return_value = _make_game_labels([(1, 0.0, 40.0, "accepted")])
    mock_pl.return_value = _make_point_labels([(1, 1, 5.0, 10.0, "accepted")])

    cfg = _make_cfg(window_size=2.0, stride=1.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        df = build_point_windows("v", tmpdir, tmpdir, cfg)

    assert isinstance(df, pd.DataFrame)
    assert "label" in df.columns
    assert set(df["label"].unique()).issubset({"point", "break"})


@patch("app.ml.dataset_builder.load_expert_game_labels")
@patch("app.ml.dataset_builder.load_expert_point_labels")
def test_point_window_labels_correct(mock_pl, mock_gl):
    """Windows with center inside a point label → 'point'; else 'break'."""
    from app.ml.dataset_builder import build_point_windows

    mock_gl.return_value = _make_game_labels([(1, 0.0, 30.0, "accepted")])
    mock_pl.return_value = _make_point_labels([(1, 1, 5.0, 10.0, "accepted")])

    cfg = _make_cfg(window_size=2.0, stride=1.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        df = build_point_windows("v", tmpdir, tmpdir, cfg)

    point_rows = df[df["label"] == "point"]
    for _, row in point_rows.iterrows():
        # center within game so absolute center should be between 5 and 10
        assert 5.0 <= row["center_time_sec"] <= 10.0


# ---------------------------------------------------------------------------
# Tests: same_video_temporal split
# ---------------------------------------------------------------------------

@patch("app.ml.dataset_builder.load_video_metadata")
@patch("app.ml.dataset_builder.load_expert_game_labels")
def test_temporal_split_ratio(mock_gl, mock_meta):
    """First 70% windows → 'train', rest → 'val'."""
    from app.ml.dataset_builder import build_game_windows

    mock_meta.return_value = _make_video_metadata(duration=100.0)
    mock_gl.return_value = _make_game_labels([(1, 20.0, 80.0, "accepted")])

    cfg = _make_cfg(window_size=2.0, stride=1.0, train_ratio=0.7)
    with tempfile.TemporaryDirectory() as tmpdir:
        df = build_game_windows("v", tmpdir, tmpdir, cfg)

    n = len(df)
    n_train = (df["split"] == "train").sum()
    n_val = (df["split"] == "val").sum()
    assert n_train + n_val == n
    assert abs(n_train / n - 0.7) < 0.1


# ---------------------------------------------------------------------------
# Tests: dataset_summary.json warnings
# ---------------------------------------------------------------------------

@patch("app.ml.dataset_builder.load_video_metadata")
@patch("app.ml.dataset_builder.load_expert_game_labels")
@patch("app.ml.dataset_builder.load_expert_point_labels")
def test_summary_warning_one_video(mock_pl, mock_gl, mock_meta, tmp_path):
    from app.ml.dataset_builder import build_dataset

    mock_meta.return_value = _make_video_metadata(duration=30.0)
    mock_gl.return_value = _make_game_labels([(1, 5.0, 25.0, "accepted")])
    mock_pl.return_value = _make_point_labels([(1, 1, 8.0, 12.0, "accepted")])

    # Set up fake projects dir structure
    proj_dir = tmp_path / "projects" / "vid1"
    proj_dir.mkdir(parents=True)
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()

    cfg = _make_cfg()

    summary = build_dataset("vid1", str(tmp_path / "projects"), str(videos_dir), cfg, all_video_ids=["vid1"])

    assert len(summary["warnings"]) > 0
    warning_text = " ".join(summary["warnings"])
    assert "one annotated video" in warning_text.lower() or "only one" in warning_text.lower()
