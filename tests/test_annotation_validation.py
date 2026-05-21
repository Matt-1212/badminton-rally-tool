"""Tests for scripts/validate_annotations.py"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_game_labels(proj_dir: Path, games: list) -> None:
    data = {
        "video_id": proj_dir.name,
        "label_version": "1.0",
        "updated_at": "2026-01-01T00:00:00",
        "games": games,
    }
    (proj_dir / "expert_game_labels.json").write_text(json.dumps(data))


def _write_point_labels(proj_dir: Path, points: list) -> None:
    data = {
        "video_id": proj_dir.name,
        "label_version": "1.0",
        "updated_at": "2026-01-01T00:00:00",
        "points": points,
    }
    (proj_dir / "expert_point_labels.json").write_text(json.dumps(data))


def _write_metadata(proj_dir: Path, duration: float = 3600.0) -> None:
    data = {
        "video_id": proj_dir.name,
        "source_type": "youtube",
        "source_url": f"https://youtu.be/{proj_dir.name}",
        "title": proj_dir.name,
        "duration_sec": duration,
        "fps": 30.0,
        "width": 1920,
        "height": 1080,
        "local_video_path": f"/data/videos/{proj_dir.name}.mp4",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }
    (proj_dir / "video_metadata.json").write_text(json.dumps(data))


def _valid_game(gid: int, start: float, end: float) -> dict:
    return {
        "game_id": gid,
        "segment_id": f"seg-{gid}",
        "start_time_sec": start,
        "end_time_sec": end,
        "duration_sec": end - start,
        "review_status": "accepted",
        "source_prediction_id": None,
        "reviewer": "human",
        "notes": None,
    }


def _valid_point(pid: int, gid: int, start: float, end: float) -> dict:
    return {
        "point_id": pid,
        "game_id": gid,
        "segment_id": f"pt-{pid}",
        "start_time_sec": start,
        "end_time_sec": end,
        "duration_sec": end - start,
        "label_source": "manual",
        "review_status": "accepted",
        "rally_type": None,
        "notes": None,
    }


def _make_valid_project(proj_dir: Path, n_points: int = 35) -> None:
    """Create a fully valid project fixture."""
    _write_metadata(proj_dir)
    _write_game_labels(proj_dir, [
        _valid_game(1, 100.0, 1500.0),
        _valid_game(2, 1700.0, 3200.0),
    ])
    points = []
    for i in range(n_points):
        start = 200.0 + i * 35.0
        points.append(_valid_point(i + 1, 1, start, start + 10.0))
    _write_point_labels(proj_dir, points)


# ---------------------------------------------------------------------------
# Test 1: valid project passes validation
# ---------------------------------------------------------------------------

def test_valid_project_passes():
    from scripts.validate_annotations import validate_project

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        proj_dir = base / "vid1"
        proj_dir.mkdir()
        _make_valid_project(proj_dir)

        result = validate_project("vid1", base, base / "videos")

    assert result["training_ready"] is True
    assert result["errors"] == []
    assert result["game_count"] == 2
    assert result["point_count"] == 35


# ---------------------------------------------------------------------------
# Test 2: missing expert_game_labels is reported
# ---------------------------------------------------------------------------

def test_missing_game_labels_is_error():
    from scripts.validate_annotations import validate_project

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        proj_dir = base / "vid1"
        proj_dir.mkdir()
        _write_metadata(proj_dir)
        _write_point_labels(proj_dir, [])
        # no expert_game_labels.json

        result = validate_project("vid1", base, base / "videos")

    assert result["training_ready"] is False
    assert any("expert_game_labels.json" in e for e in result["errors"])


# ---------------------------------------------------------------------------
# Test 3: missing expert_point_labels is reported
# ---------------------------------------------------------------------------

def test_missing_point_labels_is_error():
    from scripts.validate_annotations import validate_project

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        proj_dir = base / "vid1"
        proj_dir.mkdir()
        _write_metadata(proj_dir)
        _write_game_labels(proj_dir, [_valid_game(1, 100.0, 1500.0), _valid_game(2, 1700.0, 3000.0)])
        # no expert_point_labels.json

        result = validate_project("vid1", base, base / "videos")

    assert result["training_ready"] is False
    assert any("expert_point_labels.json" in e for e in result["errors"])


# ---------------------------------------------------------------------------
# Test 4: point outside game boundary is reported
# ---------------------------------------------------------------------------

def test_point_outside_game_boundary_reported():
    from scripts.validate_annotations import validate_project

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        proj_dir = base / "vid1"
        proj_dir.mkdir()
        _write_metadata(proj_dir)
        _write_game_labels(proj_dir, [
            _valid_game(1, 100.0, 1500.0),
            _valid_game(2, 1700.0, 3000.0),
        ])
        points = [_valid_point(i + 1, 1, 200.0 + i * 30, 210.0 + i * 30) for i in range(35)]
        # add one point that's way outside game 1 boundary
        points.append(_valid_point(99, 1, 5000.0, 5020.0))
        _write_point_labels(proj_dir, points)

        result = validate_project("vid1", base, base / "videos")

    # Should be in warnings (within 1s tolerance it's still a warning, not error)
    all_issues = result["errors"] + result["warnings"]
    outside_issues = [msg for msg in all_issues if "outside" in msg.lower() or "boundary" in msg.lower()]
    assert len(outside_issues) > 0


# ---------------------------------------------------------------------------
# Test 5: overlapping points are reported
# ---------------------------------------------------------------------------

def test_overlapping_points_reported():
    from scripts.validate_annotations import validate_project

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        proj_dir = base / "vid1"
        proj_dir.mkdir()
        _write_metadata(proj_dir)
        _write_game_labels(proj_dir, [
            _valid_game(1, 100.0, 1500.0),
            _valid_game(2, 1700.0, 3000.0),
        ])
        points = [_valid_point(i + 1, 1, 200.0 + i * 30, 210.0 + i * 30) for i in range(35)]
        # add overlapping pair
        points.append(_valid_point(101, 1, 250.0, 270.0))
        points.append(_valid_point(102, 1, 260.0, 280.0))
        _write_point_labels(proj_dir, points)

        result = validate_project("vid1", base, base / "videos")

    overlap_warnings = [w for w in result["warnings"] if "overlap" in w.lower()]
    assert len(overlap_warnings) > 0


# ---------------------------------------------------------------------------
# Test 6: invalid end <= start is reported as error
# ---------------------------------------------------------------------------

def test_invalid_end_before_start_is_error():
    from scripts.validate_annotations import validate_project

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        proj_dir = base / "vid1"
        proj_dir.mkdir()
        _write_metadata(proj_dir)
        _write_game_labels(proj_dir, [
            _valid_game(1, 100.0, 1500.0),
            _valid_game(2, 1700.0, 3000.0),
        ])
        points = [_valid_point(i + 1, 1, 200.0 + i * 30, 210.0 + i * 30) for i in range(35)]
        # add bad point: end < start
        bad = _valid_point(99, 1, 500.0, 490.0)
        points.append(bad)
        _write_point_labels(proj_dir, points)

        result = validate_project("vid1", base, base / "videos")

    assert any("end_time_sec" in e and "start_time_sec" in e for e in result["errors"])


# ---------------------------------------------------------------------------
# Test 7: summary JSON is created by CLI
# ---------------------------------------------------------------------------

def test_summary_json_created(tmp_path):
    from scripts.validate_annotations import validate_all, write_json_summary

    proj_dir = tmp_path / "projects" / "vid1"
    proj_dir.mkdir(parents=True)
    _make_valid_project(proj_dir)

    summary = validate_all(["vid1"], tmp_path / "projects", tmp_path / "videos")
    out = tmp_path / "audit_summary.json"
    write_json_summary(summary, out)

    assert out.exists()
    data = json.loads(out.read_text())
    assert "total_projects" in data
    assert "total_point_labels" in data
    assert data["total_point_labels"] == 35
