"""Tests for game-level postprocessing logic."""

import uuid

import pytest

from app.postprocess import (
    clip_to_duration,
    merge_overlapping,
    postprocess_game_predictions,
    postprocess_expert_game_segments,
    remove_short,
    sort_windows,
)
from app.schemas import (
    ExpertGameSegment,
    GamePredictionSegment,
    ReviewStatus,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _game_seg(game_id: int, start: float, end: float, conf: float = 0.7) -> GamePredictionSegment:
    dur = round(end - start, 3)
    return GamePredictionSegment(
        game_id=game_id,
        segment_id=str(uuid.uuid4()),
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=dur,
        confidence=conf,
    )


def _expert_game(game_id: int, start: float, end: float, status=ReviewStatus.pending) -> ExpertGameSegment:
    dur = round(end - start, 3)
    return ExpertGameSegment(
        game_id=game_id,
        segment_id=str(uuid.uuid4()),
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=dur,
        review_status=status,
    )


# ---------------------------------------------------------------------------
# postprocess_game_predictions
# ---------------------------------------------------------------------------

class TestPostprocessGamePredictions:
    def test_empty_input(self):
        result = postprocess_game_predictions([], duration_sec=7200.0)
        assert result == []

    def test_short_games_removed(self):
        games = [
            _game_seg(1, 0.0, 120.0),    # 2 min → too short
            _game_seg(2, 300.0, 1800.0),  # 25 min → kept
        ]
        result = postprocess_game_predictions(
            games, duration_sec=7200.0, min_game_duration_sec=300.0
        )
        assert len(result) == 1
        assert result[0].start_time_sec == 300.0

    def test_nearby_game_regions_merged(self):
        # gap = 50s < merge_gap_sec=90 → merged into one long game
        games = [
            _game_seg(1, 0.0, 1200.0),    # 20 min
            _game_seg(2, 1250.0, 2400.0), # gap=50s → merge
        ]
        result = postprocess_game_predictions(
            games, duration_sec=7200.0, min_game_duration_sec=300.0, merge_gap_sec=90.0
        )
        assert len(result) == 1
        assert result[0].start_time_sec == 0.0
        assert result[0].end_time_sec == 2400.0

    def test_distant_games_not_merged(self):
        games = [
            _game_seg(1, 0.0, 1200.0),
            _game_seg(2, 1500.0, 2700.0),  # gap=300s > merge_gap_sec=90
        ]
        result = postprocess_game_predictions(
            games, duration_sec=7200.0, min_game_duration_sec=300.0, merge_gap_sec=90.0
        )
        assert len(result) == 2

    def test_candidates_clipped_to_video_duration(self):
        games = [
            _game_seg(1, 0.0, 1200.0),
            _game_seg(2, 1500.0, 8000.0),  # extends beyond video
        ]
        result = postprocess_game_predictions(
            games, duration_sec=7200.0, min_game_duration_sec=300.0
        )
        for g in result:
            assert g.end_time_sec <= 7200.0

    def test_game_ids_reassigned_sequentially(self):
        games = [
            _game_seg(5, 0.0, 1200.0),
            _game_seg(9, 1500.0, 2700.0),
        ]
        result = postprocess_game_predictions(
            games, duration_sec=7200.0, min_game_duration_sec=300.0
        )
        ids = [g.game_id for g in result]
        assert ids == list(range(1, len(result) + 1))

    def test_at_most_max_games_kept(self):
        games = [
            _game_seg(1, 0.0, 1200.0),
            _game_seg(2, 1500.0, 2700.0),
            _game_seg(3, 3000.0, 4200.0),
            _game_seg(4, 4500.0, 5700.0),
        ]
        result = postprocess_game_predictions(
            games, duration_sec=7200.0, min_game_duration_sec=300.0, max_games=3
        )
        assert len(result) <= 3

    def test_duration_recomputed_correctly(self):
        games = [_game_seg(1, 100.0, 1600.0)]
        result = postprocess_game_predictions(
            games, duration_sec=7200.0, min_game_duration_sec=300.0
        )
        assert len(result) == 1
        expected_dur = round(result[0].end_time_sec - result[0].start_time_sec, 3)
        assert abs(result[0].duration_sec - expected_dur) < 0.01

    def test_sorted_chronologically_after_processing(self):
        games = [
            _game_seg(1, 3000.0, 4200.0),
            _game_seg(2, 0.0, 1200.0),
        ]
        result = postprocess_game_predictions(
            games, duration_sec=7200.0, min_game_duration_sec=300.0
        )
        starts = [g.start_time_sec for g in result]
        assert starts == sorted(starts)

    def test_all_removed_returns_empty(self):
        games = [_game_seg(1, 0.0, 60.0)]  # 1 min → below min
        result = postprocess_game_predictions(
            games, duration_sec=7200.0, min_game_duration_sec=300.0
        )
        assert result == []


# ---------------------------------------------------------------------------
# postprocess_expert_game_segments
# ---------------------------------------------------------------------------

class TestPostprocessExpertGameSegments:
    def test_sorted_by_start_time(self):
        games = [
            _expert_game(2, 1500.0, 2700.0),
            _expert_game(1, 0.0, 1200.0),
        ]
        result = postprocess_expert_game_segments(games, duration_sec=7200.0)
        assert result[0].start_time_sec < result[1].start_time_sec

    def test_clipped_to_video_duration(self):
        games = [_expert_game(1, 6000.0, 8000.0)]
        result = postprocess_expert_game_segments(games, duration_sec=7200.0)
        assert len(result) == 1
        assert result[0].end_time_sec == 7200.0

    def test_game_ids_reassigned_sequentially(self):
        games = [
            _expert_game(5, 0.0, 1200.0),
            _expert_game(9, 1500.0, 2700.0),
            _expert_game(3, 3000.0, 4200.0),
        ]
        result = postprocess_expert_game_segments(games, duration_sec=7200.0)
        ids = [g.game_id for g in result]
        assert ids == [1, 2, 3]

    def test_duration_recomputed(self):
        games = [_expert_game(1, 100.0, 1600.0)]
        result = postprocess_expert_game_segments(games, duration_sec=7200.0)
        expected = round(result[0].end_time_sec - result[0].start_time_sec, 3)
        assert abs(result[0].duration_sec - expected) < 0.01

    def test_preserves_review_status(self):
        games = [_expert_game(1, 0.0, 1200.0, status=ReviewStatus.accepted)]
        result = postprocess_expert_game_segments(games, duration_sec=7200.0)
        assert result[0].review_status == ReviewStatus.accepted

    def test_zero_duration_after_clip_removed(self):
        # start == end after clip → should be filtered out
        games = [_expert_game(1, 7200.0, 8000.0)]
        result = postprocess_expert_game_segments(games, duration_sec=7200.0)
        assert result == []

    def test_empty_input(self):
        result = postprocess_expert_game_segments([], duration_sec=7200.0)
        assert result == []


# ---------------------------------------------------------------------------
# Generic helpers used for game-level processing
# ---------------------------------------------------------------------------

class TestSortWindows:
    def test_sorts_by_start(self):
        w = [(20.0, 30.0), (0.0, 10.0), (5.0, 15.0)]
        result = sort_windows(w)
        assert result[0][0] == 0.0

    def test_empty(self):
        assert sort_windows([]) == []


class TestRemoveShortGames:
    def test_removes_short(self):
        w = [(0.0, 60.0), (200.0, 1400.0)]
        result = remove_short(w, min_sec=300.0)
        assert result == [(200.0, 1400.0)]

    def test_keeps_at_minimum(self):
        w = [(0.0, 300.0), (400.0, 1600.0)]
        result = remove_short(w, min_sec=300.0)
        assert (0.0, 300.0) in result


class TestMergeNearbyGames:
    def test_merges_within_gap(self):
        # gap = 50s < 90s → merged
        w = [(0.0, 1200.0), (1250.0, 2400.0)]
        result = merge_overlapping(w, gap_sec=90.0)
        assert result == [(0.0, 2400.0)]

    def test_keeps_beyond_gap(self):
        # gap = 300s > 90s → not merged
        w = [(0.0, 1200.0), (1500.0, 2700.0)]
        result = merge_overlapping(w, gap_sec=90.0)
        assert len(result) == 2


class TestClipGamesToDuration:
    def test_clips_end(self):
        result = clip_to_duration([(0.0, 1200.0), (1500.0, 8000.0)], 7200.0)
        assert result[1][1] == 7200.0

    def test_removes_fully_out_of_bounds(self):
        result = clip_to_duration([(7300.0, 8000.0)], 7200.0)
        assert result == []
