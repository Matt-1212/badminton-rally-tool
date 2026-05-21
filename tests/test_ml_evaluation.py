"""Tests for app/ml/evaluate.py and app/ml/metrics.py"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# metrics.py tests
# ---------------------------------------------------------------------------

class TestComputeClassificationMetrics:

    def test_perfect_predictions(self):
        from app.ml.metrics import compute_classification_metrics

        y = np.array([0, 0, 1, 1, 1])
        m = compute_classification_metrics(y, y)
        assert m["accuracy"] == pytest.approx(1.0)
        assert m["f1_weighted"] == pytest.approx(1.0)

    def test_confusion_matrix_created(self):
        from app.ml.metrics import compute_classification_metrics

        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        m = compute_classification_metrics(y_true, y_pred)
        assert "confusion_matrix" in m
        assert len(m["confusion_matrix"]) == 2

    def test_roc_auc_computed(self):
        from app.ml.metrics import compute_classification_metrics

        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        y_prob = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
        m = compute_classification_metrics(y_true, y_pred, y_prob)
        assert m.get("roc_auc") is not None
        assert 0.0 <= m["roc_auc"] <= 1.0


class TestComputeSegmentMetrics:

    def test_perfect_match(self):
        from app.ml.metrics import compute_segment_metrics

        segs = [{"start_time_sec": 5.0, "end_time_sec": 10.0}]
        m = compute_segment_metrics(segs, segs)
        assert m["segment_precision"] == pytest.approx(1.0)
        assert m["segment_recall"] == pytest.approx(1.0)

    def test_no_predictions(self):
        from app.ml.metrics import compute_segment_metrics

        expert = [{"start_time_sec": 5.0, "end_time_sec": 10.0}]
        m = compute_segment_metrics([], expert)
        assert m["segment_recall"] == 0.0

    def test_no_experts(self):
        from app.ml.metrics import compute_segment_metrics

        pred = [{"start_time_sec": 5.0, "end_time_sec": 10.0}]
        m = compute_segment_metrics(pred, [])
        assert m["segment_precision"] == 0.0


class TestComputeSegmentIou:

    def test_perfect_overlap(self):
        from app.ml.metrics import compute_segment_iou

        iou = compute_segment_iou((5.0, 10.0), (5.0, 10.0))
        assert iou == pytest.approx(1.0)

    def test_no_overlap(self):
        from app.ml.metrics import compute_segment_iou

        iou = compute_segment_iou((0.0, 5.0), (10.0, 15.0))
        assert iou == pytest.approx(0.0)

    def test_partial_overlap(self):
        from app.ml.metrics import compute_segment_iou

        iou = compute_segment_iou((0.0, 10.0), (5.0, 15.0))
        # intersection = 5, union = 15
        assert iou == pytest.approx(5.0 / 15.0)


class TestComputeBoundaryErrors:

    def test_exact_match_errors_zero(self):
        from app.ml.metrics import compute_boundary_errors

        segs = [{"start_time_sec": 5.0, "end_time_sec": 10.0}]
        err = compute_boundary_errors(segs, segs)
        assert err["start_mae"] == pytest.approx(0.0)
        assert err["end_mae"] == pytest.approx(0.0)

    def test_known_error(self):
        from app.ml.metrics import compute_boundary_errors

        pred = [{"start_time_sec": 6.0, "end_time_sec": 11.0}]
        expert = [{"start_time_sec": 5.0, "end_time_sec": 10.0}]
        err = compute_boundary_errors(pred, expert)
        assert err["start_mae"] == pytest.approx(1.0)
        assert err["end_mae"] == pytest.approx(1.0)

    def test_empty_inputs_return_none(self):
        from app.ml.metrics import compute_boundary_errors

        err = compute_boundary_errors([], [{"start_time_sec": 5.0, "end_time_sec": 10.0}])
        assert err["start_mae"] is None


# ---------------------------------------------------------------------------
# postprocess_predictions.py tests
# ---------------------------------------------------------------------------

class TestThresholdToSegments:

    def test_basic_segmentation(self):
        from app.ml.postprocess_predictions import threshold_to_segments

        probs = np.array([0.1, 0.9, 0.9, 0.9, 0.1, 0.1], dtype=np.float32)
        starts = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0], dtype=np.float32)
        ends = starts + 2.0

        segs = threshold_to_segments(probs, starts, ends, threshold=0.5, min_segment_sec=1.0, merge_gap_sec=0.1)
        assert len(segs) == 1
        assert segs[0]["label"] if "label" in segs[0] else True  # may or may not have label

    def test_empty_probs(self):
        from app.ml.postprocess_predictions import threshold_to_segments

        segs = threshold_to_segments(
            np.array([]), np.array([]), np.array([]),
            threshold=0.5, min_segment_sec=1.0, merge_gap_sec=1.0,
        )
        assert segs == []

    def test_merge_gap(self):
        from app.ml.postprocess_predictions import threshold_to_segments

        # Two active segments with 1s gap → merged if merge_gap_sec=2
        probs = np.array([0.9, 0.1, 0.9], dtype=np.float32)
        starts = np.array([0.0, 2.0, 4.0], dtype=np.float32)
        ends = starts + 2.0

        segs = threshold_to_segments(probs, starts, ends, threshold=0.5, min_segment_sec=0.1, merge_gap_sec=3.0)
        assert len(segs) == 1  # merged

    def test_min_segment_filter(self):
        from app.ml.postprocess_predictions import threshold_to_segments

        # Short segment (1 window = 2s) filtered out by min_segment_sec=5
        probs = np.array([0.9], dtype=np.float32)
        starts = np.array([0.0], dtype=np.float32)
        ends = starts + 2.0

        segs = threshold_to_segments(probs, starts, ends, threshold=0.5, min_segment_sec=5.0, merge_gap_sec=1.0)
        assert len(segs) == 0


# ---------------------------------------------------------------------------
# window probabilities → predicted segments
# ---------------------------------------------------------------------------

class TestWindowProbaToSegments:

    def test_converts_to_segments_schema(self):
        from app.ml.postprocess_predictions import postprocess_window_predictions

        pred_cfg = MagicMock()
        pred_cfg.threshold = 0.5
        pred_cfg.smoothing_window_sec = 2.0
        pred_cfg.min_segment_sec = 1.0
        pred_cfg.merge_gap_sec = 1.0

        n = 20
        df = pd.DataFrame({
            "start_time_sec": np.arange(n, dtype=float) * 2,
            "end_time_sec": np.arange(n, dtype=float) * 2 + 2,
            "center_time_sec": np.arange(n, dtype=float) * 2 + 1,
        })
        probs = np.where(np.arange(n) % 4 < 2, 0.8, 0.2).astype(np.float32)

        segs = postprocess_window_predictions(df, probs, pred_cfg, label="point", model_run_id="test_run")
        assert isinstance(segs, list)
        for s in segs:
            assert "start_time_sec" in s
            assert "end_time_sec" in s
            assert "confidence" in s
            assert s["label"] == "point"
            assert s["source_model_run_id"] == "test_run"
