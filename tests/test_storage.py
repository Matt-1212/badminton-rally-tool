"""Tests for the storage layer."""

import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from app.storage import backup_project_files, list_backups

from app.schemas import (
    ExpertGameLabelFile,
    ExpertGameSegment,
    ExpertLabelFile,
    ExpertPointLabelFile,
    ExpertPointSegment,
    ExpertSegment,
    GamePredictionFile,
    GamePredictionSegment,
    ModelPredictionFile,
    ModelSegment,
    ReviewStatus,
    SourceType,
    VideoMetadata,
)
from app.storage import (
    ensure_project,
    init_empty_expert_point_labels,
    init_expert_game_labels_from_predictions,
    init_expert_labels_from_predictions,
    load_expert_game_labels,
    load_expert_labels,
    load_expert_point_labels,
    load_game_predictions,
    load_model_predictions,
    load_video_metadata,
    project_exists,
    save_expert_game_labels,
    save_expert_labels,
    save_expert_point_labels,
    save_game_predictions,
    save_model_predictions,
    save_video_metadata,
)


def _make_metadata(video_id="test-vid"):
    now = datetime.utcnow()
    return VideoMetadata(
        video_id=video_id,
        source_type=SourceType.local,
        source_url="/tmp/test.mp4",
        title="Test Match",
        duration_sec=600.0,
        fps=30.0,
        width=1280,
        height=720,
        local_video_path="/tmp/test.mp4",
        created_at=now,
        updated_at=now,
    )


def _make_model_seg(seg_id="seg-1", start=10.0, end=20.0):
    return ModelSegment(
        segment_id=seg_id,
        point_id="P0001",
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=round(end - start, 3),
        confidence=0.75,
    )


def _make_predictions(video_id="test-vid"):
    return ModelPredictionFile(
        video_id=video_id,
        model_version="baseline-v1",
        segments=[
            _make_model_seg("seg-1", 10.0, 20.0),
            _make_model_seg("seg-2", 35.0, 55.0),
        ],
    )


@pytest.fixture
def tmp_projects():
    with tempfile.TemporaryDirectory() as d:
        yield d


class TestProjectDirectory:
    def test_creates_project_dir(self, tmp_projects):
        p = ensure_project(tmp_projects, "vid-abc")
        assert (Path(tmp_projects) / "vid-abc").is_dir()
        assert (Path(tmp_projects) / "vid-abc" / "exports").is_dir()

    def test_project_exists_false(self, tmp_projects):
        assert not project_exists(tmp_projects, "nonexistent")

    def test_project_exists_true(self, tmp_projects):
        meta = _make_metadata("vid-xyz")
        save_video_metadata(tmp_projects, meta)
        assert project_exists(tmp_projects, "vid-xyz")


class TestVideoMetadata:
    def test_save_and_load(self, tmp_projects):
        meta = _make_metadata()
        save_video_metadata(tmp_projects, meta)
        loaded = load_video_metadata(tmp_projects, meta.video_id)
        assert loaded.video_id == meta.video_id
        assert loaded.duration_sec == meta.duration_sec
        assert loaded.title == meta.title


class TestModelPredictions:
    def test_save_and_load(self, tmp_projects):
        preds = _make_predictions()
        save_model_predictions(tmp_projects, preds)
        loaded = load_model_predictions(tmp_projects, preds.video_id)
        assert len(loaded.segments) == 2
        assert loaded.segments[0].segment_id == "seg-1"
        assert loaded.model_version == "baseline-v1"


class TestExpertLabels:
    def test_init_from_predictions(self, tmp_projects):
        preds = _make_predictions()
        save_model_predictions(tmp_projects, preds)
        labels = init_expert_labels_from_predictions(tmp_projects, preds)
        assert len(labels.segments) == 2
        for seg in labels.segments:
            assert seg.review_status == ReviewStatus.pending
            assert seg.source_prediction_id is not None

    def test_init_does_not_overwrite_existing(self, tmp_projects):
        preds = _make_predictions()
        save_model_predictions(tmp_projects, preds)

        # Initialize once, accept a segment
        labels = init_expert_labels_from_predictions(tmp_projects, preds)
        labels.segments[0] = labels.segments[0].model_copy(
            update={"review_status": ReviewStatus.accepted}
        )
        save_expert_labels(tmp_projects, labels)

        # Init again — should NOT reset to pending
        labels2 = init_expert_labels_from_predictions(tmp_projects, preds)
        assert labels2.segments[0].review_status == ReviewStatus.accepted

    def test_save_and_load_preserves_status(self, tmp_projects):
        preds = _make_predictions()
        labels = init_expert_labels_from_predictions(tmp_projects, preds)
        labels.segments[0] = labels.segments[0].model_copy(
            update={"review_status": ReviewStatus.edited}
        )
        save_expert_labels(tmp_projects, labels)

        reloaded = load_expert_labels(tmp_projects, labels.video_id)
        assert reloaded.segments[0].review_status == ReviewStatus.edited
        assert reloaded.segments[1].review_status == ReviewStatus.pending


# ---------------------------------------------------------------------------
# Backup and overwrite tests
# ---------------------------------------------------------------------------

class TestBackup:
    def test_backup_creates_timestamped_dir(self, tmp_projects):
        meta = _make_metadata()
        preds = _make_predictions()
        save_video_metadata(tmp_projects, meta)
        save_model_predictions(tmp_projects, preds)
        backup_path = backup_project_files(tmp_projects, meta.video_id)
        assert Path(backup_path).is_dir()

    def test_backup_contains_model_predictions(self, tmp_projects):
        meta = _make_metadata()
        preds = _make_predictions()
        save_video_metadata(tmp_projects, meta)
        save_model_predictions(tmp_projects, preds)
        backup_path = backup_project_files(tmp_projects, meta.video_id)
        assert (Path(backup_path) / "model_predictions.json").exists()

    def test_backup_contains_expert_labels(self, tmp_projects):
        preds = _make_predictions()
        save_video_metadata(tmp_projects, _make_metadata())
        save_model_predictions(tmp_projects, preds)
        labels = init_expert_labels_from_predictions(tmp_projects, preds)
        backup_path = backup_project_files(tmp_projects, preds.video_id)
        assert (Path(backup_path) / "expert_labels.json").exists()

    def test_list_backups_returns_sorted(self, tmp_projects):
        preds = _make_predictions()
        save_video_metadata(tmp_projects, _make_metadata())
        save_model_predictions(tmp_projects, preds)
        backup_project_files(tmp_projects, preds.video_id)
        backup_project_files(tmp_projects, preds.video_id)
        backups = list_backups(tmp_projects, preds.video_id)
        assert len(backups) >= 2
        assert backups == sorted(backups)

    def test_backup_missing_files_skipped_gracefully(self, tmp_projects):
        # project exists but expert_labels.json not yet created
        save_video_metadata(tmp_projects, _make_metadata())
        preds = _make_predictions()
        save_model_predictions(tmp_projects, preds)
        # Should not raise even if expert_labels.json absent
        backup_path = backup_project_files(tmp_projects, preds.video_id)
        assert Path(backup_path).is_dir()


class TestInitWithOverwrite:
    def test_overwrite_false_preserves_labels(self, tmp_projects):
        preds = _make_predictions()
        labels = init_expert_labels_from_predictions(tmp_projects, preds)
        # Mark one as accepted
        labels.segments[0] = labels.segments[0].model_copy(
            update={"review_status": ReviewStatus.accepted}
        )
        save_expert_labels(tmp_projects, labels)

        # Call again with overwrite=False — should NOT reset
        labels2 = init_expert_labels_from_predictions(tmp_projects, preds, overwrite=False)
        assert labels2.segments[0].review_status == ReviewStatus.accepted

    def test_overwrite_true_resets_all_to_pending(self, tmp_projects):
        preds = _make_predictions()
        labels = init_expert_labels_from_predictions(tmp_projects, preds)
        labels.segments[0] = labels.segments[0].model_copy(
            update={"review_status": ReviewStatus.accepted}
        )
        save_expert_labels(tmp_projects, labels)

        # Overwrite — all should be pending again
        labels2 = init_expert_labels_from_predictions(tmp_projects, preds, overwrite=True, backup=False)
        for seg in labels2.segments:
            assert seg.review_status == ReviewStatus.pending

    def test_overwrite_true_with_backup_creates_backup(self, tmp_projects):
        preds = _make_predictions()
        init_expert_labels_from_predictions(tmp_projects, preds)

        # Overwrite with backup
        init_expert_labels_from_predictions(tmp_projects, preds, overwrite=True, backup=True)
        backups = list_backups(tmp_projects, preds.video_id)
        assert len(backups) >= 1

    def test_source_prediction_ids_set_on_init(self, tmp_projects):
        preds = _make_predictions()
        labels = init_expert_labels_from_predictions(tmp_projects, preds)
        for seg in labels.segments:
            assert len(seg.source_prediction_ids) == 1
            assert seg.source_prediction_ids[0] == seg.source_prediction_id

    def test_overwrite_new_labels_initialized_from_new_predictions(self, tmp_projects):
        preds = _make_predictions()
        init_expert_labels_from_predictions(tmp_projects, preds)

        # New predictions with different segment
        from app.schemas import ModelSegment
        new_seg = ModelSegment(
            segment_id="new-seg",
            point_id="P0001",
            start_time_sec=100.0,
            end_time_sec=120.0,
            duration_sec=20.0,
            confidence=0.9,
        )
        new_preds = ModelPredictionFile(
            video_id=preds.video_id,
            model_version="v2",
            segments=[new_seg],
        )
        save_model_predictions(tmp_projects, new_preds)

        labels2 = init_expert_labels_from_predictions(tmp_projects, new_preds, overwrite=True, backup=False)
        assert len(labels2.segments) == 1
        assert labels2.segments[0].segment_id == "new-seg"
        assert labels2.segments[0].review_status == ReviewStatus.pending


# ---------------------------------------------------------------------------
# Game-level storage helpers
# ---------------------------------------------------------------------------

def _make_game_pred(video_id="test-vid") -> GamePredictionFile:
    g1 = GamePredictionSegment(
        game_id=1, segment_id="gp-1",
        start_time_sec=100.0, end_time_sec=1600.0, duration_sec=1500.0, confidence=0.7,
    )
    g2 = GamePredictionSegment(
        game_id=2, segment_id="gp-2",
        start_time_sec=1800.0, end_time_sec=3300.0, duration_sec=1500.0, confidence=0.65,
    )
    return GamePredictionFile(
        video_id=video_id, model_version="game-baseline-v1", games=[g1, g2]
    )


def _make_expert_point(game_id=1, point_id=1, start=110.0, end=125.0) -> ExpertPointSegment:
    return ExpertPointSegment(
        point_id=point_id, game_id=game_id, segment_id=f"pt-{point_id}-{game_id}",
        start_time_sec=start, end_time_sec=end, duration_sec=round(end - start, 3),
        label_source="manual", review_status=ReviewStatus.accepted,
    )


class TestGamePredictions:
    def test_save_and_load(self, tmp_projects):
        preds = _make_game_pred()
        save_video_metadata(tmp_projects, _make_metadata())
        save_game_predictions(tmp_projects, preds)
        loaded = load_game_predictions(tmp_projects, preds.video_id)
        assert len(loaded.games) == 2
        assert loaded.games[0].game_id == 1
        assert loaded.model_version == "game-baseline-v1"

    def test_loaded_game_timing_correct(self, tmp_projects):
        preds = _make_game_pred()
        save_video_metadata(tmp_projects, _make_metadata())
        save_game_predictions(tmp_projects, preds)
        loaded = load_game_predictions(tmp_projects, preds.video_id)
        assert loaded.games[0].start_time_sec == 100.0
        assert loaded.games[0].end_time_sec == 1600.0


class TestExpertGameLabels:
    def test_initialized_from_predictions(self, tmp_projects):
        preds = _make_game_pred()
        save_video_metadata(tmp_projects, _make_metadata())
        save_game_predictions(tmp_projects, preds)
        labels = init_expert_game_labels_from_predictions(tmp_projects, preds)
        assert len(labels.games) == 2
        for g in labels.games:
            assert g.review_status == ReviewStatus.pending
            assert g.source_prediction_id is not None

    def test_init_does_not_overwrite_existing(self, tmp_projects):
        preds = _make_game_pred()
        save_video_metadata(tmp_projects, _make_metadata())
        labels = init_expert_game_labels_from_predictions(tmp_projects, preds)
        labels.games[0] = labels.games[0].model_copy(
            update={"review_status": ReviewStatus.accepted}
        )
        save_expert_game_labels(tmp_projects, labels)

        labels2 = init_expert_game_labels_from_predictions(tmp_projects, preds, overwrite=False)
        assert labels2.games[0].review_status == ReviewStatus.accepted

    def test_overwrite_resets_to_pending(self, tmp_projects):
        preds = _make_game_pred()
        save_video_metadata(tmp_projects, _make_metadata())
        labels = init_expert_game_labels_from_predictions(tmp_projects, preds)
        labels.games[0] = labels.games[0].model_copy(
            update={"review_status": ReviewStatus.accepted}
        )
        save_expert_game_labels(tmp_projects, labels)

        labels2 = init_expert_game_labels_from_predictions(
            tmp_projects, preds, overwrite=True, backup=False
        )
        for g in labels2.games:
            assert g.review_status == ReviewStatus.pending

    def test_save_and_load_preserves_status(self, tmp_projects):
        preds = _make_game_pred()
        save_video_metadata(tmp_projects, _make_metadata())
        labels = init_expert_game_labels_from_predictions(tmp_projects, preds)
        labels.games[0] = labels.games[0].model_copy(
            update={"review_status": ReviewStatus.edited}
        )
        save_expert_game_labels(tmp_projects, labels)

        reloaded = load_expert_game_labels(tmp_projects, labels.video_id)
        assert reloaded.games[0].review_status == ReviewStatus.edited
        assert reloaded.games[1].review_status == ReviewStatus.pending


class TestExpertPointLabels:
    def test_initialized_empty(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        labels = init_empty_expert_point_labels(tmp_projects, "test-vid")
        assert labels.points == []
        # File should exist on disk
        path = Path(tmp_projects) / "test-vid" / "expert_point_labels.json"
        assert path.exists()

    def test_save_and_load(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        pt = _make_expert_point()
        label_file = ExpertPointLabelFile(video_id="test-vid", points=[pt])
        save_expert_point_labels(tmp_projects, label_file)
        loaded = load_expert_point_labels(tmp_projects, "test-vid")
        assert len(loaded.points) == 1
        assert loaded.points[0].point_id == 1

    def test_init_does_not_overwrite_existing(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        pt = _make_expert_point()
        label_file = ExpertPointLabelFile(video_id="test-vid", points=[pt])
        save_expert_point_labels(tmp_projects, label_file)

        # Call init again without overwrite — should preserve existing point
        init_empty_expert_point_labels(tmp_projects, "test-vid", overwrite=False)
        loaded = load_expert_point_labels(tmp_projects, "test-vid")
        assert len(loaded.points) == 1

    def test_overwrite_wipes_points(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        pt = _make_expert_point()
        label_file = ExpertPointLabelFile(video_id="test-vid", points=[pt])
        save_expert_point_labels(tmp_projects, label_file)

        init_empty_expert_point_labels(tmp_projects, "test-vid", overwrite=True, backup=False)
        loaded = load_expert_point_labels(tmp_projects, "test-vid")
        assert len(loaded.points) == 0


class TestGameResetDoesNotDeletePoints:
    def test_resetting_game_labels_preserves_point_labels(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        preds = _make_game_pred()
        save_game_predictions(tmp_projects, preds)

        # Initialize game labels and add a point
        init_expert_game_labels_from_predictions(tmp_projects, preds)
        pt = _make_expert_point()
        label_file = ExpertPointLabelFile(video_id="test-vid", points=[pt])
        save_expert_point_labels(tmp_projects, label_file)

        # Reset game labels (overwrite=True) — point labels must survive
        init_expert_game_labels_from_predictions(
            tmp_projects, preds, overwrite=True, backup=False
        )
        loaded_points = load_expert_point_labels(tmp_projects, "test-vid")
        assert len(loaded_points.points) == 1

    def test_resetting_point_labels_requires_explicit_call(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        pt = _make_expert_point()
        label_file = ExpertPointLabelFile(video_id="test-vid", points=[pt])
        save_expert_point_labels(tmp_projects, label_file)

        # Without overwrite=True, point labels must survive
        init_empty_expert_point_labels(tmp_projects, "test-vid", overwrite=False)
        loaded = load_expert_point_labels(tmp_projects, "test-vid")
        assert len(loaded.points) == 1


class TestGameBackup:
    def test_backup_includes_game_predictions(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        preds = _make_game_pred()
        save_game_predictions(tmp_projects, preds)
        backup_path = backup_project_files(tmp_projects, "test-vid")
        assert (Path(backup_path) / "game_predictions.json").exists()

    def test_backup_includes_expert_game_labels(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        preds = _make_game_pred()
        save_game_predictions(tmp_projects, preds)
        init_expert_game_labels_from_predictions(tmp_projects, preds)
        backup_path = backup_project_files(tmp_projects, "test-vid")
        assert (Path(backup_path) / "expert_game_labels.json").exists()

    def test_backup_includes_expert_point_labels(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        label_file = ExpertPointLabelFile(video_id="test-vid", points=[])
        save_expert_point_labels(tmp_projects, label_file)
        backup_path = backup_project_files(tmp_projects, "test-vid")
        assert (Path(backup_path) / "expert_point_labels.json").exists()

    def test_overwrite_with_backup_creates_backup_dir(self, tmp_projects):
        save_video_metadata(tmp_projects, _make_metadata())
        preds = _make_game_pred()
        save_game_predictions(tmp_projects, preds)
        init_expert_game_labels_from_predictions(tmp_projects, preds)

        # Overwrite with backup=True — backup dir should be created
        init_expert_game_labels_from_predictions(
            tmp_projects, preds, overwrite=True, backup=True
        )
        backups = list_backups(tmp_projects, "test-vid")
        assert len(backups) >= 1
