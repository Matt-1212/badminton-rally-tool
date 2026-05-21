"""Tests for review_utils merge and navigation helpers."""

import pytest

from app.review_utils import (
    get_next_active_segment,
    get_previous_active_segment,
    merge_many_segments,
    merge_two_segments,
    reassign_point_ids,
    replace_segments_with_merged,
)
from app.schemas import ExpertSegment, ReviewStatus


def _seg(seg_id, start, end, status=ReviewStatus.pending, notes="", src_ids=None):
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


# ---------------------------------------------------------------------------
# merge_two_segments
# ---------------------------------------------------------------------------

class TestMergeTwoSegments:
    def test_start_end_correct(self):
        a = _seg("a", 10, 20)
        b = _seg("b", 22, 30)
        m = merge_two_segments(a, b)
        assert m.start_time_sec == 10.0
        assert m.end_time_sec == 30.0

    def test_duration_recomputed(self):
        a = _seg("a", 10, 20)
        b = _seg("b", 22, 30)
        m = merge_two_segments(a, b)
        assert abs(m.duration_sec - 20.0) < 0.01

    def test_source_ids_combined(self):
        a = _seg("a", 10, 20, src_ids=["pred-1"])
        b = _seg("b", 22, 30, src_ids=["pred-2"])
        m = merge_two_segments(a, b)
        assert "pred-1" in m.source_prediction_ids
        assert "pred-2" in m.source_prediction_ids
        assert len(m.source_prediction_ids) == 2

    def test_source_ids_deduplicated(self):
        a = _seg("a", 10, 20, src_ids=["pred-1", "pred-2"])
        b = _seg("b", 22, 30, src_ids=["pred-2", "pred-3"])
        m = merge_two_segments(a, b)
        assert m.source_prediction_ids.count("pred-2") == 1

    def test_review_status_is_edited(self):
        a = _seg("a", 10, 20, status=ReviewStatus.accepted)
        b = _seg("b", 22, 30, status=ReviewStatus.pending)
        m = merge_two_segments(a, b)
        assert m.review_status == ReviewStatus.edited

    def test_works_regardless_of_input_order(self):
        a = _seg("a", 22, 30)
        b = _seg("b", 10, 20)
        m = merge_two_segments(a, b)  # b starts earlier
        assert m.start_time_sec == 10.0
        assert m.end_time_sec == 30.0

    def test_notes_append_merge_note(self):
        a = _seg("a", 10, 20, notes="good rally")
        b = _seg("b", 22, 30, notes="")
        m = merge_two_segments(a, b)
        assert "merged from 2 segments" in m.notes
        assert "good rally" in m.notes

    def test_notes_no_duplicate_merge_text(self):
        # If a segment already has a merge note, don't duplicate it
        a = _seg("a", 10, 20, notes="merged from 2 segments")
        b = _seg("b", 22, 30, notes="")
        m = merge_two_segments(a, b)
        # "merged from 2 segments" from a should be excluded from raw_notes
        assert m.notes.count("merged from") == 1


# ---------------------------------------------------------------------------
# merge_many_segments
# ---------------------------------------------------------------------------

class TestMergeManySegments:
    def test_three_fragments(self):
        segs = [_seg("a", 0, 5), _seg("b", 7, 12), _seg("c", 14, 20)]
        m = merge_many_segments(segs)
        assert m.start_time_sec == 0.0
        assert m.end_time_sec == 20.0
        assert len(m.source_prediction_ids) == 3

    def test_sorts_by_start(self):
        segs = [_seg("c", 14, 20), _seg("a", 0, 5), _seg("b", 7, 12)]
        m = merge_many_segments(segs)
        assert m.start_time_sec == 0.0

    def test_single_segment_returned_unchanged(self):
        seg = _seg("a", 10, 20)
        result = merge_many_segments([seg])
        assert result is seg

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            merge_many_segments([])

    def test_note_says_n_segments(self):
        segs = [_seg("a", 0, 5), _seg("b", 7, 12), _seg("c", 14, 20)]
        m = merge_many_segments(segs)
        assert "merged from 3 segments" in m.notes


# ---------------------------------------------------------------------------
# replace_segments_with_merged
# ---------------------------------------------------------------------------

class TestReplaceSegments:
    def _make_list(self):
        return [
            _seg("a", 0, 10),
            _seg("b", 15, 25),
            _seg("c", 30, 40),
        ]

    def test_removes_merged_segments(self):
        segs = self._make_list()
        merged = merge_two_segments(segs[0], segs[1])
        result = replace_segments_with_merged(segs, ["a", "b"], merged)
        ids = [s.segment_id for s in result]
        assert "a" not in ids
        assert "b" not in ids
        assert "c" in ids

    def test_inserts_merged_segment(self):
        segs = self._make_list()
        merged = merge_two_segments(segs[0], segs[1])
        result = replace_segments_with_merged(segs, ["a", "b"], merged)
        assert any(s.segment_id == merged.segment_id for s in result)

    def test_point_ids_reassigned(self):
        segs = self._make_list()
        merged = merge_two_segments(segs[0], segs[1])
        result = replace_segments_with_merged(segs, ["a", "b"], merged)
        pids = [s.point_id for s in result]
        assert pids == ["P0001", "P0002"]

    def test_sorted_by_start(self):
        segs = self._make_list()
        merged = merge_two_segments(segs[0], segs[1])
        result = replace_segments_with_merged(segs, ["a", "b"], merged)
        starts = [s.start_time_sec for s in result]
        assert starts == sorted(starts)


# ---------------------------------------------------------------------------
# reassign_point_ids
# ---------------------------------------------------------------------------

class TestReassignPointIds:
    def test_sequential(self):
        segs = [_seg("a", 20, 30), _seg("b", 0, 10), _seg("c", 40, 50)]
        result = reassign_point_ids(segs)
        assert [s.point_id for s in result] == ["P0001", "P0002", "P0003"]
        assert result[0].start_time_sec == 0.0


# ---------------------------------------------------------------------------
# Navigation helpers
# ---------------------------------------------------------------------------

class TestNavigation:
    def _segs(self):
        return [
            _seg("a", 0, 10),
            _seg("b", 15, 25),
            _seg("c", 30, 40, status=ReviewStatus.rejected),
            _seg("d", 45, 55),
        ]

    def test_previous_skips_rejected(self):
        segs = self._segs()
        # "d" is after "c" (rejected), previous active should be "b"
        prev = get_previous_active_segment(segs, "d")
        assert prev is not None
        assert prev.segment_id == "b"

    def test_previous_of_first_is_none(self):
        segs = self._segs()
        assert get_previous_active_segment(segs, "a") is None

    def test_next_skips_rejected(self):
        segs = self._segs()
        # "b" comes before "c" (rejected), next active should be "d"
        nxt = get_next_active_segment(segs, "b")
        assert nxt is not None
        assert nxt.segment_id == "d"

    def test_next_of_last_is_none(self):
        segs = self._segs()
        assert get_next_active_segment(segs, "d") is None

    def test_unknown_id_returns_none(self):
        segs = self._segs()
        assert get_previous_active_segment(segs, "zzz") is None
        assert get_next_active_segment(segs, "zzz") is None
