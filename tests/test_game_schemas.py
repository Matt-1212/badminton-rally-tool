"""Tests for game-level and point-level Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.schemas import (
    ExpertGameLabelFile,
    ExpertGameSegment,
    ExpertPointLabelFile,
    ExpertPointSegment,
    GamePredictionFile,
    GamePredictionSegment,
    ReviewStatus,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _game_pred(**kwargs) -> GamePredictionSegment:
    defaults = dict(
        game_id=1,
        segment_id="game-seg-1",
        start_time_sec=100.0,
        end_time_sec=1600.0,
        duration_sec=1500.0,
        confidence=0.75,
    )
    defaults.update(kwargs)
    return GamePredictionSegment(**defaults)


def _expert_game(**kwargs) -> ExpertGameSegment:
    defaults = dict(
        game_id=1,
        segment_id="eg-1",
        start_time_sec=100.0,
        end_time_sec=1600.0,
        duration_sec=1500.0,
        review_status=ReviewStatus.pending,
    )
    defaults.update(kwargs)
    return ExpertGameSegment(**defaults)


def _expert_point(**kwargs) -> ExpertPointSegment:
    defaults = dict(
        point_id=1,
        game_id=1,
        segment_id="pt-1",
        start_time_sec=110.0,
        end_time_sec=125.0,
        duration_sec=15.0,
        label_source="manual",
        review_status=ReviewStatus.accepted,
    )
    defaults.update(kwargs)
    return ExpertPointSegment(**defaults)


# ---------------------------------------------------------------------------
# GamePredictionSegment
# ---------------------------------------------------------------------------

class TestGamePredictionSegment:
    def test_valid_segment(self):
        seg = _game_pred()
        assert seg.game_id == 1
        assert seg.start_time_sec == 100.0
        assert seg.end_time_sec == 1600.0
        assert seg.duration_sec == 1500.0
        assert seg.predicted_label == "game"

    def test_end_before_start_fails(self):
        with pytest.raises(ValidationError, match="end_time_sec must be greater than start_time_sec"):
            _game_pred(start_time_sec=500.0, end_time_sec=100.0, duration_sec=400.0)

    def test_end_equal_start_fails(self):
        with pytest.raises(ValidationError):
            _game_pred(start_time_sec=100.0, end_time_sec=100.0, duration_sec=0.0)

    def test_duration_inconsistency_fails(self):
        with pytest.raises(ValidationError, match="duration_sec"):
            _game_pred(start_time_sec=100.0, end_time_sec=1600.0, duration_sec=999.0)

    def test_duration_computed_consistently(self):
        seg = _game_pred(start_time_sec=0.0, end_time_sec=600.0, duration_sec=600.0)
        assert seg.duration_sec == 600.0

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            _game_pred(confidence=1.5)
        with pytest.raises(ValidationError):
            _game_pred(confidence=-0.1)

    def test_game_ids_sortable(self):
        games = [_game_pred(game_id=i) for i in [3, 1, 2]]
        sorted_ids = sorted(g.game_id for g in games)
        assert sorted_ids == [1, 2, 3]

    def test_optional_notes_defaults_none(self):
        seg = _game_pred()
        assert seg.notes is None

    def test_optional_notes_set(self):
        seg = _game_pred(notes="Game 1")
        assert seg.notes == "Game 1"


# ---------------------------------------------------------------------------
# GamePredictionFile
# ---------------------------------------------------------------------------

class TestGamePredictionFile:
    def test_valid_file(self):
        pred = _game_pred()
        pf = GamePredictionFile(video_id="v1", model_version="game-baseline-v1", games=[pred])
        assert pf.video_id == "v1"
        assert len(pf.games) == 1

    def test_empty_games_allowed(self):
        pf = GamePredictionFile(video_id="v1", model_version="game-baseline-v1", games=[])
        assert pf.games == []


# ---------------------------------------------------------------------------
# ExpertGameSegment
# ---------------------------------------------------------------------------

class TestExpertGameSegment:
    def test_valid_segment_pending(self):
        seg = _expert_game()
        assert seg.review_status == ReviewStatus.pending

    def test_valid_segment_accepted(self):
        seg = _expert_game(review_status=ReviewStatus.accepted)
        assert seg.review_status == ReviewStatus.accepted

    def test_valid_segment_edited(self):
        seg = _expert_game(review_status=ReviewStatus.edited)
        assert seg.review_status == ReviewStatus.edited

    def test_valid_segment_rejected(self):
        seg = _expert_game(review_status=ReviewStatus.rejected)
        assert seg.review_status == ReviewStatus.rejected

    def test_valid_segment_added(self):
        seg = _expert_game(review_status=ReviewStatus.added)
        assert seg.review_status == ReviewStatus.added

    def test_end_before_start_fails(self):
        with pytest.raises(ValidationError):
            _expert_game(start_time_sec=500.0, end_time_sec=100.0, duration_sec=400.0)

    def test_end_equal_start_fails(self):
        with pytest.raises(ValidationError):
            _expert_game(start_time_sec=100.0, end_time_sec=100.0, duration_sec=0.0)

    def test_duration_consistency(self):
        seg = _expert_game(start_time_sec=0.0, end_time_sec=900.0, duration_sec=900.0)
        assert seg.duration_sec == 900.0

    def test_from_prediction(self):
        pred = _game_pred(game_id=2, start_time_sec=1700.0, end_time_sec=3200.0, duration_sec=1500.0)
        expert = ExpertGameSegment.from_prediction(pred)
        assert expert.game_id == pred.game_id
        assert expert.start_time_sec == pred.start_time_sec
        assert expert.end_time_sec == pred.end_time_sec
        assert expert.review_status == ReviewStatus.pending
        assert expert.source_prediction_id == pred.segment_id

    def test_reviewer_defaults_to_human(self):
        seg = _expert_game()
        assert seg.reviewer == "human"


# ---------------------------------------------------------------------------
# ExpertGameLabelFile
# ---------------------------------------------------------------------------

class TestExpertGameLabelFile:
    def test_empty_games(self):
        lf = ExpertGameLabelFile(video_id="v1", games=[])
        assert lf.games == []

    def test_multiple_games(self):
        g1 = _expert_game(game_id=1, start_time_sec=100.0, end_time_sec=1600.0, duration_sec=1500.0)
        g2 = _expert_game(
            game_id=2, segment_id="eg-2",
            start_time_sec=1800.0, end_time_sec=3300.0, duration_sec=1500.0,
        )
        lf = ExpertGameLabelFile(video_id="v1", games=[g1, g2])
        assert len(lf.games) == 2


# ---------------------------------------------------------------------------
# ExpertPointSegment
# ---------------------------------------------------------------------------

class TestExpertPointSegment:
    def test_valid_point(self):
        pt = _expert_point()
        assert pt.point_id == 1
        assert pt.game_id == 1
        assert pt.label_source == "manual"

    def test_end_before_start_fails(self):
        with pytest.raises(ValidationError):
            _expert_point(start_time_sec=200.0, end_time_sec=100.0, duration_sec=100.0)

    def test_end_equal_start_fails(self):
        with pytest.raises(ValidationError):
            _expert_point(start_time_sec=110.0, end_time_sec=110.0, duration_sec=0.0)

    def test_duration_inconsistency_fails(self):
        with pytest.raises(ValidationError, match="duration_sec"):
            _expert_point(start_time_sec=110.0, end_time_sec=125.0, duration_sec=999.0)

    def test_belongs_to_game_id(self):
        pt = _expert_point(game_id=2)
        assert pt.game_id == 2

    def test_label_source_is_manual(self):
        pt = _expert_point()
        assert pt.label_source == "manual"

    def test_accepted_status(self):
        pt = _expert_point(review_status=ReviewStatus.accepted)
        assert pt.review_status == ReviewStatus.accepted

    def test_edited_status(self):
        pt = _expert_point(review_status=ReviewStatus.edited)
        assert pt.review_status == ReviewStatus.edited

    def test_added_status(self):
        pt = _expert_point(review_status=ReviewStatus.added)
        assert pt.review_status == ReviewStatus.added

    def test_optional_fields_none_by_default(self):
        pt = _expert_point()
        assert pt.rally_type is None
        assert pt.notes is None

    def test_point_ids_unique_within_game(self):
        pt1 = _expert_point(point_id=1)
        pt2 = _expert_point(point_id=2, segment_id="pt-2", start_time_sec=130.0, end_time_sec=145.0, duration_sec=15.0)
        assert pt1.point_id != pt2.point_id

    def test_duration_computed_consistently(self):
        pt = _expert_point(start_time_sec=50.0, end_time_sec=65.0, duration_sec=15.0)
        expected = round(65.0 - 50.0, 6)
        assert abs(pt.duration_sec - expected) < 0.01


# ---------------------------------------------------------------------------
# ExpertPointLabelFile
# ---------------------------------------------------------------------------

class TestExpertPointLabelFile:
    def test_empty_points(self):
        lf = ExpertPointLabelFile(video_id="v1", points=[])
        assert lf.points == []

    def test_multiple_points_different_games(self):
        p1 = _expert_point(game_id=1, point_id=1)
        p2 = _expert_point(
            game_id=2, point_id=1, segment_id="pt-2",
            start_time_sec=1810.0, end_time_sec=1825.0, duration_sec=15.0,
        )
        lf = ExpertPointLabelFile(video_id="v1", points=[p1, p2])
        assert len(lf.points) == 2
        assert lf.points[0].game_id == 1
        assert lf.points[1].game_id == 2
