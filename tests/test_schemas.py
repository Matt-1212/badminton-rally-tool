"""Tests for Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.schemas import (
    ExpertSegment,
    ModelSegment,
    ReviewStatus,
)


def make_model_seg(**kwargs) -> ModelSegment:
    defaults = dict(
        segment_id="seg-1",
        point_id="P0001",
        start_time_sec=10.0,
        end_time_sec=20.0,
        duration_sec=10.0,
        confidence=0.8,
    )
    defaults.update(kwargs)
    return ModelSegment(**defaults)


def make_expert_seg(**kwargs) -> ExpertSegment:
    defaults = dict(
        segment_id="seg-1",
        point_id="P0001",
        start_time_sec=10.0,
        end_time_sec=20.0,
        duration_sec=10.0,
        review_status=ReviewStatus.pending,
    )
    defaults.update(kwargs)
    return ExpertSegment(**defaults)


class TestModelSegment:
    def test_valid_segment(self):
        seg = make_model_seg()
        assert seg.start_time_sec == 10.0
        assert seg.end_time_sec == 20.0
        assert seg.duration_sec == 10.0

    def test_end_before_start_fails(self):
        with pytest.raises(ValidationError, match="end_time_sec must be greater than start_time_sec"):
            make_model_seg(start_time_sec=20.0, end_time_sec=10.0, duration_sec=10.0)

    def test_end_equal_start_fails(self):
        with pytest.raises(ValidationError):
            make_model_seg(start_time_sec=10.0, end_time_sec=10.0, duration_sec=0.0)

    def test_duration_inconsistency_fails(self):
        with pytest.raises(ValidationError, match="duration_sec"):
            make_model_seg(start_time_sec=10.0, end_time_sec=20.0, duration_sec=5.0)

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            make_model_seg(confidence=1.5)
        with pytest.raises(ValidationError):
            make_model_seg(confidence=-0.1)

    def test_default_label(self):
        seg = make_model_seg()
        assert seg.predicted_label == "rally"


class TestExpertSegment:
    def test_valid_segment(self):
        seg = make_expert_seg()
        assert seg.review_status == ReviewStatus.pending

    def test_end_before_start_fails(self):
        with pytest.raises(ValidationError):
            make_expert_seg(start_time_sec=15.0, end_time_sec=10.0, duration_sec=5.0)

    def test_duration_consistency(self):
        seg = make_expert_seg(start_time_sec=5.0, end_time_sec=15.0, duration_sec=10.0)
        assert seg.duration_sec == 10.0

    def test_from_model_segment(self):
        model_seg = make_model_seg()
        expert = ExpertSegment.from_model_segment(model_seg)
        assert expert.review_status == ReviewStatus.pending
        assert expert.source_prediction_id == model_seg.segment_id
        assert expert.start_time_sec == model_seg.start_time_sec


class TestPointIdSortability:
    def test_point_ids_sortable(self):
        ids = ["P0010", "P0001", "P0002", "P0100"]
        assert sorted(ids) == ["P0001", "P0002", "P0010", "P0100"]


class TestSourcePredictionIds:
    def test_from_model_segment_sets_source_ids(self):
        from app.schemas import ModelSegment
        seg = ModelSegment(
            segment_id="s1", point_id="P0001",
            start_time_sec=0.0, end_time_sec=10.0, duration_sec=10.0, confidence=0.8
        )
        expert = ExpertSegment.from_model_segment(seg)
        assert expert.source_prediction_ids == ["s1"]

    def test_backfill_from_single_id(self):
        # Simulate loading old JSON without source_prediction_ids field
        seg = ExpertSegment(
            segment_id="s1", point_id="P0001",
            start_time_sec=0.0, end_time_sec=10.0, duration_sec=10.0,
            source_prediction_id="pred-abc",
            source_prediction_ids=[],  # old data has empty list
        )
        assert seg.source_prediction_ids == ["pred-abc"]

    def test_no_backfill_when_ids_already_set(self):
        seg = ExpertSegment(
            segment_id="s1", point_id="P0001",
            start_time_sec=0.0, end_time_sec=10.0, duration_sec=10.0,
            source_prediction_id="pred-abc",
            source_prediction_ids=["pred-abc", "pred-def"],
        )
        assert len(seg.source_prediction_ids) == 2
