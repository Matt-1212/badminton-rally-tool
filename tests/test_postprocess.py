"""Tests for postprocessing logic."""

import pytest

from app.postprocess import (
    assign_point_ids,
    auto_merge_fragments,
    clip_to_duration,
    compute_break_durations,
    compute_quality_flag,
    compute_quality_flags,
    enforce_min_gap,
    merge_overlapping,
    postprocess_expert_segments,
    postprocess_model_segments,
    remove_short,
    sort_windows,
)
from app.schemas import ExpertSegment, ModelSegment, ReviewStatus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mseg(seg_id, start, end, conf=0.8):
    dur = round(end - start, 3)
    return ModelSegment(
        segment_id=seg_id,
        point_id="P0001",
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=dur,
        confidence=conf,
    )


def _eseg(seg_id, start, end, status=ReviewStatus.pending):
    dur = round(end - start, 3)
    return ExpertSegment(
        segment_id=seg_id,
        point_id="P0001",
        start_time_sec=start,
        end_time_sec=end,
        duration_sec=dur,
        review_status=status,
    )


# ---------------------------------------------------------------------------
# merge_overlapping
# ---------------------------------------------------------------------------

class TestMergeOverlapping:
    def test_no_overlap(self):
        w = [(0, 5), (10, 15), (20, 25)]
        assert merge_overlapping(w) == [(0, 5), (10, 15), (20, 25)]

    def test_overlapping(self):
        w = [(0, 10), (8, 15), (20, 25)]
        assert merge_overlapping(w) == [(0, 15), (20, 25)]

    def test_adjacent_within_gap(self):
        assert merge_overlapping([(0, 5), (6, 10)], gap_sec=2.0) == [(0, 10)]

    def test_empty(self):
        assert merge_overlapping([]) == []

    def test_single(self):
        assert merge_overlapping([(1, 3)]) == [(1, 3)]

    def test_fully_nested(self):
        assert merge_overlapping([(0, 20), (5, 10)]) == [(0, 20)]


# ---------------------------------------------------------------------------
# enforce_min_gap
# ---------------------------------------------------------------------------

class TestEnforceMinGap:
    def test_merges_close_segments(self):
        # gap = 3s, min_gap = 5s → should merge
        w = [(0, 10), (13, 25)]
        assert enforce_min_gap(w, min_gap_sec=5.0) == [(0, 25)]

    def test_keeps_distant_segments(self):
        w = [(0, 10), (20, 30)]
        assert enforce_min_gap(w, min_gap_sec=5.0) == [(0, 10), (20, 30)]

    def test_exactly_at_min_gap(self):
        # gap = exactly 5s, min_gap = 5s → should NOT merge (gap < min_gap_sec strictly)
        w = [(0, 10), (15, 25)]
        assert enforce_min_gap(w, min_gap_sec=5.0) == [(0, 10), (15, 25)]

    def test_empty(self):
        assert enforce_min_gap([], 5.0) == []


# ---------------------------------------------------------------------------
# remove_short
# ---------------------------------------------------------------------------

class TestRemoveShort:
    def test_removes_short(self):
        w = [(0, 1), (5, 10), (15, 16.5)]
        assert remove_short(w, min_sec=4.0) == [(5, 10)]

    def test_keeps_exact_min(self):
        w = [(0, 4.0), (5, 10)]
        assert (0, 4.0) in remove_short(w, min_sec=4.0)

    def test_no_tiny_segments_remain(self):
        # With min_rally_sec=4.0, nothing under 4s should survive
        w = [(0, 1), (5, 7.9), (10, 20), (25, 26)]
        result = remove_short(w, min_sec=4.0)
        for s, e in result:
            assert e - s >= 4.0


# ---------------------------------------------------------------------------
# clip_to_duration
# ---------------------------------------------------------------------------

class TestClipToDuration:
    def test_clips_end(self):
        result = clip_to_duration([(0, 5), (90, 105)], 100.0)
        assert result == [(0, 5), (90, 100.0)]

    def test_removes_past_end(self):
        result = clip_to_duration([(0, 5), (101, 110)], 100.0)
        assert result == [(0, 5)]

    def test_clips_negative_start(self):
        result = clip_to_duration([(-2, 5)], 100.0)
        assert result == [(0, 5)]


# ---------------------------------------------------------------------------
# assign_point_ids
# ---------------------------------------------------------------------------

class TestAssignPointIds:
    def test_sequential(self):
        ids = assign_point_ids([(0, 5), (10, 15), (20, 25)])
        assert ids == ["P0001", "P0002", "P0003"]

    def test_empty(self):
        assert assign_point_ids([]) == []


# ---------------------------------------------------------------------------
# compute_break_durations
# ---------------------------------------------------------------------------

class TestBreakDurations:
    def test_basic(self):
        windows = [(10, 20), (30, 40), (50, 60)]
        breaks = compute_break_durations(windows, 70.0)
        assert breaks[0] == (10.0, 10.0)
        assert breaks[1] == (10.0, 10.0)
        assert breaks[2] == (10.0, 10.0)

    def test_single(self):
        breaks = compute_break_durations([(5, 15)], 20.0)
        assert breaks[0] == (5.0, 5.0)

    def test_empty(self):
        assert compute_break_durations([], 60.0) == []

    def test_breaks_after_merge(self):
        # After merging [(0,10),(12,22)] with gap<5, we get [(0,22)]
        merged = [(0, 22)]
        breaks = compute_break_durations(merged, 30.0)
        assert breaks[0] == (0.0, 8.0)


# ---------------------------------------------------------------------------
# postprocess_model_segments
# ---------------------------------------------------------------------------

class TestPostprocessModelSegments:
    def test_overlapping_merged(self):
        segs = [_mseg("a", 0, 10), _mseg("b", 8, 20)]
        result = postprocess_model_segments(segs, duration_sec=60.0)
        assert len(result) == 1
        assert result[0].end_time_sec == 20

    def test_short_removed_at_min_4(self):
        segs = [_mseg("a", 0, 3), _mseg("b", 10, 20)]
        result = postprocess_model_segments(segs, duration_sec=60.0, min_rally_sec=4.0)
        assert len(result) == 1
        assert result[0].start_time_sec == 10

    def test_nearby_segments_merged(self):
        # gap = 4s < min_gap_between_rallies_sec=5 → should merge
        segs = [_mseg("a", 0, 10), _mseg("b", 14, 25)]
        result = postprocess_model_segments(
            segs, duration_sec=60.0, min_gap_between_rallies_sec=5.0
        )
        assert len(result) == 1

    def test_clipped_to_duration(self):
        segs = [_mseg("a", 55, 70)]
        result = postprocess_model_segments(segs, duration_sec=60.0)
        assert result[0].end_time_sec == 60.0

    def test_point_ids_reassigned(self):
        segs = [_mseg("a", 0, 8), _mseg("b", 15, 25), _mseg("c", 35, 45)]
        result = postprocess_model_segments(segs, duration_sec=60.0)
        assert [s.point_id for s in result] == ["P0001", "P0002", "P0003"]


# ---------------------------------------------------------------------------
# postprocess_expert_segments
# ---------------------------------------------------------------------------

class TestPostprocessExpertSegments:
    def test_sorted_and_clipped(self):
        segs = [
            _eseg("b", 30, 45),
            _eseg("a", 0, 8),
            _eseg("c", 55, 70),
        ]
        result = postprocess_expert_segments(segs, duration_sec=60.0)
        assert result[0].start_time_sec == 0
        assert result[-1].end_time_sec == 60.0
        assert [s.point_id for s in result] == ["P0001", "P0002", "P0003"]

    def test_preserves_review_status(self):
        segs = [_eseg("a", 0, 10, status=ReviewStatus.accepted)]
        result = postprocess_expert_segments(segs, duration_sec=60.0)
        assert result[0].review_status == ReviewStatus.accepted

    def test_removes_short_with_min4(self):
        segs = [_eseg("a", 0, 3), _eseg("b", 10, 20)]
        result = postprocess_expert_segments(segs, duration_sec=60.0, min_rally_sec=4.0)
        assert len(result) == 1
        assert result[0].start_time_sec == 10


# ---------------------------------------------------------------------------
# quality flags
# ---------------------------------------------------------------------------

class TestQualityFlags:
    def test_normal(self):
        seg = _mseg("a", 0, 20, conf=0.8)
        flag = compute_quality_flag(seg, prev_end_sec=None, min_rally_sec=4.0)
        assert flag == "normal"

    def test_too_short(self):
        seg = _mseg("a", 0, 2, conf=0.8)
        flag = compute_quality_flag(seg, prev_end_sec=None, min_rally_sec=4.0)
        assert flag == "too_short"

    def test_low_confidence(self):
        seg = _mseg("a", 0, 20, conf=0.2)
        flag = compute_quality_flag(seg, prev_end_sec=None, min_rally_sec=4.0)
        assert flag == "low_confidence"

    def test_near_previous(self):
        seg = _mseg("a", 12, 25, conf=0.8)
        flag = compute_quality_flag(
            seg, prev_end_sec=10.0, min_rally_sec=4.0, min_gap_sec=5.0
        )
        assert flag == "near_previous_segment"

    def test_possible_false_positive(self):
        # short AND low confidence
        seg = _mseg("a", 0, 2, conf=0.2)
        flag = compute_quality_flag(seg, prev_end_sec=None, min_rally_sec=4.0)
        assert flag == "possible_false_positive"

    def test_flags_list(self):
        segs = [
            _mseg("a", 0, 20, conf=0.8),    # normal
            _mseg("b", 22, 24, conf=0.2),   # possible_false_positive (short+low)
        ]
        flags = compute_quality_flags(segs, min_rally_sec=4.0, min_gap_sec=5.0)
        assert flags[0] == "normal"
        assert flags[1] == "possible_false_positive"


# ---------------------------------------------------------------------------
# auto_merge_fragments
# ---------------------------------------------------------------------------

class TestAutoMergeFragments:
    def test_tiny_gap_merged(self):
        # gap = 1s <= fragment_merge_gap_sec=2.5 → merge
        w = [(0, 10), (11, 20)]
        result = auto_merge_fragments(w, fragment_merge_gap_sec=2.5)
        assert result == [(0.0, 20.0)]

    def test_exact_gap_merged(self):
        # gap = exactly 2.5 → merge
        w = [(0, 10), (12.5, 20)]
        result = auto_merge_fragments(w, fragment_merge_gap_sec=2.5)
        assert result == [(0.0, 20.0)]

    def test_large_gap_not_merged(self):
        # gap = 10s > fragment_merge_gap_sec=2.5 and durations > short_fragment_sec
        w = [(0, 10), (20, 30)]
        result = auto_merge_fragments(w, fragment_merge_gap_sec=2.5, short_fragment_sec=5.0)
        assert len(result) == 2

    def test_short_fragments_close_together_merged(self):
        # both durations = 4s <= short_fragment_sec=5, gap = 3s <= short_fragment_merge_gap_sec=4
        w = [(0, 4), (7, 11)]
        result = auto_merge_fragments(
            w, fragment_merge_gap_sec=2.5, short_fragment_sec=5.0, short_fragment_merge_gap_sec=4.0
        )
        assert result == [(0.0, 11.0)]

    def test_short_fragment_large_gap_not_merged(self):
        # both short, but gap = 11s > short_fragment_merge_gap_sec=4 → no merge
        w = [(0, 4), (15, 19)]
        result = auto_merge_fragments(
            w, fragment_merge_gap_sec=2.5, short_fragment_sec=5.0, short_fragment_merge_gap_sec=4.0
        )
        assert len(result) == 2

    def test_chain_of_fragments_merged(self):
        # Three tiny-gap fragments → should all merge into one
        w = [(0, 5), (6, 11), (12, 17)]
        result = auto_merge_fragments(w, fragment_merge_gap_sec=2.5)
        assert len(result) == 1
        assert result[0] == (0.0, 17.0)

    def test_empty_input(self):
        assert auto_merge_fragments([]) == []

    def test_single_window(self):
        assert auto_merge_fragments([(5, 10)]) == [(5.0, 10.0)]

    def test_no_tiny_segments_after_postprocess(self):
        # With auto-merge, 1-3s fragments close together should be absorbed
        segs = [_mseg(f"s{i}", i * 2, i * 2 + 1.5, conf=0.5) for i in range(5)]
        result = postprocess_model_segments(
            segs,
            duration_sec=60.0,
            min_rally_sec=4.0,
            do_auto_merge_fragments=True,
            fragment_merge_gap_sec=2.5,
            short_fragment_sec=5.0,
            short_fragment_merge_gap_sec=4.0,
        )
        for seg in result:
            assert seg.duration_sec >= 4.0 or len(result) == 0
