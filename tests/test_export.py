"""Tests for export functions."""

import json
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from app.export import (
    export_csv,
    export_game_labels_csv,
    export_game_labels_json,
    export_json,
    export_point_labels_csv,
    export_point_labels_json,
)
from app.schemas import (
    ExpertGameLabelFile,
    ExpertGameSegment,
    ExpertLabelFile,
    ExpertPointLabelFile,
    ExpertPointSegment,
    ExpertSegment,
    ReviewStatus,
)


def _seg(seg_id, start, end, status=ReviewStatus.accepted, src_ids=None, notes=""):
    dur = round(end - start, 3)
    ids = src_ids if src_ids is not None else [seg_id]
    return ExpertSegment(
        segment_id=seg_id,
        point_id=f"P_{seg_id}",
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=dur,
        review_status=status,
        source_prediction_id=seg_id,
        source_prediction_ids=ids,
        notes=notes,
    )


def _make_labels(video_id="test", segs=None):
    if segs is None:
        segs = [
            _seg("seg-1", 10.0, 20.0, src_ids=["pred-a"]),
            _seg("seg-2", 30.0, 45.0, src_ids=["pred-b", "pred-c"]),
        ]
    return ExpertLabelFile(video_id=video_id, segments=segs)


class TestExportCsv:
    def test_csv_contains_expected_columns(self):
        labels = _make_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_csv(labels, Path(d) / "out.csv", exclude_rejected=False, video_duration=60.0)
            df = pd.read_csv(path)
        expected = [
            "video_id", "point_id",
            "start_time", "end_time", "rally_duration", "break_before", "break_after",
            "start_time_sec", "end_time_sec", "rally_duration_sec",
            "break_before_sec", "break_after_sec",
            "review_status",
            "source_prediction_id", "source_prediction_ids", "source_count",
            "notes",
        ]
        for col in expected:
            assert col in df.columns, f"Missing column: {col}"

    def test_source_prediction_ids_exported(self):
        labels = _make_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_csv(labels, Path(d) / "out.csv", exclude_rejected=False, video_duration=60.0)
            df = pd.read_csv(path)
        row2 = df[df["source_count"] == 2].iloc[0]
        assert "pred-b" in row2["source_prediction_ids"]
        assert "pred-c" in row2["source_prediction_ids"]

    def test_source_count_correct(self):
        labels = _make_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_csv(labels, Path(d) / "out.csv", exclude_rejected=False, video_duration=60.0)
            df = pd.read_csv(path)
        counts = sorted(df["source_count"].tolist())
        assert counts == [1, 2]

    def test_rejected_excluded_by_default(self):
        segs = [
            _seg("a", 10, 20, status=ReviewStatus.accepted),
            _seg("b", 30, 40, status=ReviewStatus.rejected),
        ]
        labels = _make_labels(segs=segs)
        with tempfile.TemporaryDirectory() as d:
            path = export_csv(labels, Path(d) / "out.csv", exclude_rejected=True, video_duration=60.0)
            df = pd.read_csv(path)
        assert len(df) == 1
        assert "rejected" not in df["review_status"].tolist()

    def test_timestamp_columns_formatted(self):
        labels = _make_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_csv(labels, Path(d) / "out.csv", exclude_rejected=False, video_duration=60.0)
            df = pd.read_csv(path)
        # 10s → 00:10.000
        row = df.iloc[0]
        assert ":" in row["start_time"]
        assert ":" in row["end_time"]


class TestExportJson:
    def test_json_contains_source_prediction_ids(self):
        labels = _make_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_json(labels, Path(d) / "out.json", exclude_rejected=False, video_duration=60.0)
            rows = json.loads(path.read_text())
        assert any("source_prediction_ids" in row for row in rows)

    def test_merged_segment_exported_correctly(self):
        merged_seg = _seg("merged", 10, 30, src_ids=["pred-a", "pred-b", "pred-c"])
        labels = _make_labels(segs=[merged_seg])
        with tempfile.TemporaryDirectory() as d:
            path = export_json(labels, Path(d) / "out.json", exclude_rejected=False, video_duration=60.0)
            rows = json.loads(path.read_text())
        row = rows[0]
        assert row["source_count"] == 3
        ids_str = row["source_prediction_ids"]
        assert "pred-a" in ids_str
        assert "pred-b" in ids_str
        assert "pred-c" in ids_str


# ---------------------------------------------------------------------------
# Game-level export helpers
# ---------------------------------------------------------------------------

def _game_seg(game_id, start, end, status=ReviewStatus.accepted, src_pred_id=None):
    dur = round(end - start, 3)
    return ExpertGameSegment(
        game_id=game_id,
        segment_id=f"g-{game_id}",
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=dur,
        review_status=status,
        source_prediction_id=src_pred_id,
    )


def _point_seg(point_id, game_id, start, end, status=ReviewStatus.accepted, notes=None):
    dur = round(end - start, 3)
    return ExpertPointSegment(
        point_id=point_id,
        game_id=game_id,
        segment_id=f"p-{game_id}-{point_id}",
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=dur,
        label_source="manual",
        review_status=status,
        notes=notes,
    )


def _make_game_labels(video_id="test", games=None):
    if games is None:
        games = [
            _game_seg(1, 100.0, 1600.0, src_pred_id="pred-g1"),
            _game_seg(2, 1800.0, 3300.0, src_pred_id="pred-g2"),
        ]
    return ExpertGameLabelFile(video_id=video_id, games=games)


def _make_point_labels(video_id="test", points=None):
    if points is None:
        points = [
            _point_seg(1, 1, 110.0, 125.0),
            _point_seg(2, 1, 140.0, 158.0),
            _point_seg(1, 2, 1810.0, 1825.0),
        ]
    return ExpertPointLabelFile(video_id=video_id, points=points)


# ---------------------------------------------------------------------------
# export_game_labels_csv
# ---------------------------------------------------------------------------

class TestExportGameLabelsCsv:
    def test_csv_contains_expected_columns(self):
        labels = _make_game_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_game_labels_csv(labels, Path(d) / "games.csv")
            df = pd.read_csv(path)
        expected = [
            "video_id", "game_id",
            "start_time", "end_time", "duration",
            "start_time_sec", "end_time_sec", "duration_sec",
            "review_status", "source_prediction_id", "notes",
        ]
        for col in expected:
            assert col in df.columns, f"Missing column: {col}"

    def test_timestamp_fields_are_human_readable(self):
        labels = _make_game_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_game_labels_csv(labels, Path(d) / "games.csv")
            df = pd.read_csv(path)
        for col in ("start_time", "end_time", "duration"):
            assert df[col].str.contains(":").all(), f"{col} should contain ':'"

    def test_seconds_fields_preserved(self):
        labels = _make_game_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_game_labels_csv(labels, Path(d) / "games.csv")
            df = pd.read_csv(path)
        assert df["start_time_sec"].iloc[0] == 100.0
        assert df["end_time_sec"].iloc[0] == 1600.0

    def test_rejected_excluded_by_default(self):
        games = [
            _game_seg(1, 100.0, 1600.0, status=ReviewStatus.accepted),
            _game_seg(2, 1800.0, 3300.0, status=ReviewStatus.rejected),
        ]
        labels = ExpertGameLabelFile(video_id="test", games=games)
        with tempfile.TemporaryDirectory() as d:
            path = export_game_labels_csv(labels, Path(d) / "games.csv", exclude_rejected=True)
            df = pd.read_csv(path)
        assert len(df) == 1
        assert "rejected" not in df["review_status"].tolist()

    def test_empty_games_produces_empty_csv(self):
        labels = ExpertGameLabelFile(video_id="test", games=[])
        with tempfile.TemporaryDirectory() as d:
            path = export_game_labels_csv(labels, Path(d) / "games.csv")
            df = pd.read_csv(path)
        assert len(df) == 0


class TestExportGameLabelsJson:
    def test_json_is_list_of_dicts(self):
        labels = _make_game_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_game_labels_json(labels, Path(d) / "games.json")
            rows = json.loads(path.read_text())
        assert isinstance(rows, list)
        assert len(rows) == 2

    def test_json_has_game_id(self):
        labels = _make_game_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_game_labels_json(labels, Path(d) / "games.json")
            rows = json.loads(path.read_text())
        assert all("game_id" in r for r in rows)


# ---------------------------------------------------------------------------
# export_point_labels_csv
# ---------------------------------------------------------------------------

class TestExportPointLabelsCsv:
    def test_csv_contains_expected_columns(self):
        labels = _make_point_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_point_labels_csv(labels, Path(d) / "points.csv")
            df = pd.read_csv(path)
        expected = [
            "video_id", "game_id", "point_id",
            "start_time", "end_time", "duration",
            "start_time_sec", "end_time_sec", "duration_sec",
            "review_status", "label_source", "notes",
        ]
        for col in expected:
            assert col in df.columns, f"Missing column: {col}"

    def test_timestamp_fields_are_human_readable(self):
        labels = _make_point_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_point_labels_csv(labels, Path(d) / "points.csv")
            df = pd.read_csv(path)
        for col in ("start_time", "end_time", "duration"):
            assert df[col].str.contains(":").all(), f"{col} should contain ':'"

    def test_seconds_fields_preserved(self):
        labels = _make_point_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_point_labels_csv(labels, Path(d) / "points.csv")
            df = pd.read_csv(path)
        assert df["start_time_sec"].iloc[0] == pytest.approx(110.0)

    def test_game_id_in_output(self):
        labels = _make_point_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_point_labels_csv(labels, Path(d) / "points.csv")
            df = pd.read_csv(path)
        assert set(df["game_id"].tolist()) == {1, 2}

    def test_rejected_excluded_by_default(self):
        points = [
            _point_seg(1, 1, 110.0, 125.0, status=ReviewStatus.accepted),
            _point_seg(2, 1, 140.0, 158.0, status=ReviewStatus.rejected),
        ]
        labels = ExpertPointLabelFile(video_id="test", points=points)
        with tempfile.TemporaryDirectory() as d:
            path = export_point_labels_csv(labels, Path(d) / "points.csv", exclude_rejected=True)
            df = pd.read_csv(path)
        assert len(df) == 1

    def test_empty_points_produces_empty_csv(self):
        labels = ExpertPointLabelFile(video_id="test", points=[])
        with tempfile.TemporaryDirectory() as d:
            path = export_point_labels_csv(labels, Path(d) / "points.csv")
            df = pd.read_csv(path)
        assert len(df) == 0


class TestExportPointLabelsJson:
    def test_json_has_point_and_game_id(self):
        labels = _make_point_labels()
        with tempfile.TemporaryDirectory() as d:
            path = export_point_labels_json(labels, Path(d) / "points.json")
            rows = json.loads(path.read_text())
        assert all("point_id" in r and "game_id" in r for r in rows)
