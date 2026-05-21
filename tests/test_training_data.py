"""Tests for training manifest generation."""

import tempfile
import uuid
from pathlib import Path

import pandas as pd
import pytest

from app.schemas import (
    ExpertGameLabelFile,
    ExpertGameSegment,
    ExpertPointLabelFile,
    ExpertPointSegment,
    ReviewStatus,
)
from app.training_data import build_training_manifest, export_training_manifest_csv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _game(game_id: int, start: float, end: float, status=ReviewStatus.accepted) -> ExpertGameSegment:
    dur = round(end - start, 3)
    return ExpertGameSegment(
        game_id=game_id,
        segment_id=str(uuid.uuid4()),
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=dur,
        review_status=status,
    )


def _point(
    point_id: int,
    game_id: int,
    start: float,
    end: float,
    status=ReviewStatus.accepted,
    notes: str | None = None,
) -> ExpertPointSegment:
    dur = round(end - start, 3)
    return ExpertPointSegment(
        point_id=point_id,
        game_id=game_id,
        segment_id=str(uuid.uuid4()),
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=dur,
        label_source="manual",
        review_status=status,
        notes=notes,
    )


def _make_game_labels(video_id="test", games=None) -> ExpertGameLabelFile:
    if games is None:
        games = [
            _game(1, 100.0, 1600.0),
            _game(2, 1800.0, 3300.0),
        ]
    return ExpertGameLabelFile(video_id=video_id, games=games)


def _make_point_labels(video_id="test", points=None) -> ExpertPointLabelFile:
    if points is None:
        points = [
            _point(1, 1, 110.0, 125.0),
            _point(2, 1, 140.0, 158.0),
            _point(1, 2, 1810.0, 1825.0),
        ]
    return ExpertPointLabelFile(video_id=video_id, points=points)


# ---------------------------------------------------------------------------
# build_training_manifest
# ---------------------------------------------------------------------------

class TestBuildTrainingManifest:
    def test_manifest_can_be_created(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        rows = build_training_manifest(game_labels, point_labels, "/data/videos/test.mp4")
        assert len(rows) == 3

    def test_points_matched_to_correct_game_id(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        rows = build_training_manifest(game_labels, point_labels, "/data/videos/test.mp4")

        game1_rows = [r for r in rows if r["game_id"] == 1]
        game2_rows = [r for r in rows if r["game_id"] == 2]
        assert len(game1_rows) == 2
        assert len(game2_rows) == 1

    def test_manifest_includes_video_path(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        rows = build_training_manifest(game_labels, point_labels, "/data/videos/test.mp4")
        for row in rows:
            assert row["video_path"] == "/data/videos/test.mp4"

    def test_manifest_includes_game_timing_fields(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        rows = build_training_manifest(game_labels, point_labels, "/data/videos/test.mp4")
        for row in rows:
            assert "game_start_time_sec" in row
            assert "game_end_time_sec" in row

    def test_manifest_includes_point_timing_fields(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        rows = build_training_manifest(game_labels, point_labels, "/data/videos/test.mp4")
        for row in rows:
            assert "point_start_time_sec" in row
            assert "point_end_time_sec" in row
            assert "point_duration_sec" in row

    def test_game_boundary_correct_for_each_point(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        rows = build_training_manifest(game_labels, point_labels, "/data/videos/test.mp4")

        for row in rows:
            if row["game_id"] == 1:
                assert row["game_start_time_sec"] == 100.0
                assert row["game_end_time_sec"] == 1600.0
            elif row["game_id"] == 2:
                assert row["game_start_time_sec"] == 1800.0
                assert row["game_end_time_sec"] == 3300.0

    def test_point_duration_consistent(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        rows = build_training_manifest(game_labels, point_labels, "/data/videos/test.mp4")
        for row in rows:
            expected = round(row["point_end_time_sec"] - row["point_start_time_sec"], 3)
            assert abs(row["point_duration_sec"] - expected) < 0.01

    def test_rejected_points_excluded_by_default(self):
        game_labels = _make_game_labels()
        points = [
            _point(1, 1, 110.0, 125.0, status=ReviewStatus.accepted),
            _point(2, 1, 140.0, 158.0, status=ReviewStatus.rejected),
        ]
        point_labels = ExpertPointLabelFile(video_id="test", points=points)
        rows = build_training_manifest(game_labels, point_labels, "/path/to/video.mp4")
        assert all(r["point_id"] != 2 for r in rows)

    def test_rejected_game_excludes_all_points(self):
        games = [
            _game(1, 100.0, 1600.0, status=ReviewStatus.rejected),
            _game(2, 1800.0, 3300.0, status=ReviewStatus.accepted),
        ]
        game_labels = ExpertGameLabelFile(video_id="test", games=games)
        points = [
            _point(1, 1, 110.0, 125.0),  # game 1 rejected
            _point(1, 2, 1810.0, 1825.0),  # game 2 accepted
        ]
        point_labels = ExpertPointLabelFile(video_id="test", points=points)
        rows = build_training_manifest(game_labels, point_labels, "/path/video.mp4")
        assert len(rows) == 1
        assert rows[0]["game_id"] == 2

    def test_empty_points_returns_empty_manifest(self):
        game_labels = _make_game_labels()
        point_labels = ExpertPointLabelFile(video_id="test", points=[])
        rows = build_training_manifest(game_labels, point_labels, "/path/video.mp4")
        assert rows == []

    def test_label_source_in_manifest(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        rows = build_training_manifest(game_labels, point_labels, "/path/video.mp4")
        for row in rows:
            assert row["label_source"] == "manual"

    def test_notes_in_manifest(self):
        game_labels = _make_game_labels()
        points = [_point(1, 1, 110.0, 125.0, notes="clear smash")]
        point_labels = ExpertPointLabelFile(video_id="test", points=points)
        rows = build_training_manifest(game_labels, point_labels, "/path/video.mp4")
        assert rows[0]["notes"] == "clear smash"


# ---------------------------------------------------------------------------
# export_training_manifest_csv
# ---------------------------------------------------------------------------

class TestExportTrainingManifestCsv:
    def test_csv_is_created(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        with tempfile.TemporaryDirectory() as d:
            out = export_training_manifest_csv(
                game_labels, point_labels, "/path/video.mp4", Path(d) / "manifest.csv"
            )
            assert out.exists()

    def test_csv_has_required_columns(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        with tempfile.TemporaryDirectory() as d:
            out = export_training_manifest_csv(
                game_labels, point_labels, "/path/video.mp4", Path(d) / "manifest.csv"
            )
            df = pd.read_csv(out)
        expected_cols = [
            "video_id", "game_id", "point_id", "video_path",
            "game_start_time_sec", "game_end_time_sec",
            "point_start_time_sec", "point_end_time_sec",
            "point_duration_sec", "label_source", "notes",
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_csv_row_count_matches_manifest(self):
        game_labels = _make_game_labels()
        point_labels = _make_point_labels()
        with tempfile.TemporaryDirectory() as d:
            out = export_training_manifest_csv(
                game_labels, point_labels, "/path/video.mp4", Path(d) / "manifest.csv"
            )
            df = pd.read_csv(out)
        assert len(df) == 3

    def test_empty_points_produces_empty_csv(self):
        game_labels = _make_game_labels()
        point_labels = ExpertPointLabelFile(video_id="test", points=[])
        with tempfile.TemporaryDirectory() as d:
            out = export_training_manifest_csv(
                game_labels, point_labels, "/path/video.mp4", Path(d) / "manifest.csv"
            )
            df = pd.read_csv(out)
        assert len(df) == 0
