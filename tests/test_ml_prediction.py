"""Tests for app/ml/predict.py"""

from __future__ import annotations

import json
import pickle
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_cfg():
    cfg = MagicMock()
    cfg.ml.window_size_sec = 2.0
    cfg.ml.stride_sec = 1.0
    cfg.ml.train_ratio = 0.7
    cfg.ml.frame_sample_count = 4
    cfg.ml.device = "cpu"
    cfg.ml.feature_backbone = "fallback_opencv_motion"
    cfg.ml.game_label_positive_classes = ["accepted", "edited", "added"]
    cfg.ml.point_label_positive_classes = ["accepted", "edited", "added"]
    cfg.prediction.threshold = 0.5
    cfg.prediction.smoothing_window_sec = 2.0
    cfg.prediction.min_segment_sec = 1.0
    cfg.prediction.merge_gap_sec = 1.0
    return cfg


def _save_dummy_run(run_dir: Path, task: str = "point_break", dim: int = 12):
    """Save a tiny trained model so tests can load it."""
    run_dir.mkdir(parents=True, exist_ok=True)

    X = np.random.randn(20, dim).astype(np.float32)
    y = np.array(["point"] * 10 + ["break"] * 10)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    clf = MLPClassifier(hidden_layer_sizes=(8,), max_iter=5, random_state=42)
    clf.fit(X_s, y)

    with open(run_dir / "model.pkl", "wb") as f:
        pickle.dump(clf, f)
    with open(run_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    meta = {
        "task": task,
        "extractor": "fallback_opencv_motion",
        "classifier": "mlp",
        "label_encoder": {"0": "break", "1": "point"},
        "pos_class_idx": list(clf.classes_).index("point"),
        "classes": list(clf.classes_),
        "feature_dim": dim,
    }
    with open(run_dir / "label_encoder.json", "w") as f:
        json.dump(meta, f)

    return clf, scaler, meta


def _setup_mock_project(tmp_path: Path, video_id: str = "vid1"):
    """Create minimum project structure for prediction tests."""
    proj_dir = tmp_path / "projects" / video_id
    proj_dir.mkdir(parents=True)
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    ml_pred_dir = proj_dir / "ml_predictions"
    return tmp_path, proj_dir, videos_dir


# ---------------------------------------------------------------------------
# Tests: predict_on_project
# ---------------------------------------------------------------------------

class TestPredictOnProject:

    @patch("app.ml.predict.build_point_windows")
    @patch("app.ml.predict.get_extractor")
    def test_predict_saves_point_predictions(self, mock_ext, mock_build, tmp_path):
        from app.ml.predict import predict_on_project

        video_id = "vid1"
        _, proj_dir, videos_dir = _setup_mock_project(tmp_path, video_id)
        run_dir = tmp_path / "runs" / "run1"
        _save_dummy_run(run_dir, task="point_break")

        # Mock windows df
        n = 20
        df = pd.DataFrame({
            "video_id": [video_id] * n,
            "video_path": [str(videos_dir / f"{video_id}.mp4")] * n,
            "game_id": [1] * n,
            "window_id": list(range(n)),
            "start_time_sec": np.arange(n, dtype=float),
            "end_time_sec": np.arange(n, dtype=float) + 2.0,
            "center_time_sec": np.arange(n, dtype=float) + 1.0,
            "label": ["point"] * 5 + ["break"] * 15,
            "split": ["val"] * n,
        })
        mock_build.return_value = df

        # Mock extractor that returns 12-dim features
        mock_extractor = MagicMock()
        mock_extractor.name = "fallback_opencv_motion"
        mock_extractor.output_dim = 12
        mock_extractor.extract_dataframe.return_value = np.random.randn(n, 12).astype(np.float32)
        mock_extractor.extract_clip_features.return_value = np.random.randn(12).astype(np.float32)
        mock_ext.return_value = mock_extractor

        cfg = _make_cfg()
        summary = predict_on_project(
            run_dir=run_dir,
            video_id=video_id,
            projects_dir=str(tmp_path / "projects"),
            videos_dir=str(videos_dir),
            ml_cfg=cfg,
            pred_cfg=cfg.prediction,
            task="point_break",
        )

        # Check output files created
        out_dir = tmp_path / "projects" / video_id / "ml_predictions"
        assert (out_dir / "point_break_predictions.csv").exists()
        assert (out_dir / "predicted_point_segments.json").exists()
        assert (out_dir / "prediction_summary.json").exists()

    @patch("app.ml.predict.build_point_windows")
    @patch("app.ml.predict.get_extractor")
    def test_expert_labels_not_overwritten(self, mock_ext, mock_build, tmp_path):
        """Expert labels files must remain untouched after prediction."""
        from app.ml.predict import predict_on_project

        video_id = "vid1"
        _, proj_dir, videos_dir = _setup_mock_project(tmp_path, video_id)
        run_dir = tmp_path / "runs" / "run1"
        _save_dummy_run(run_dir, task="point_break")

        # Create expert labels file
        expert_labels_path = proj_dir / "expert_point_labels.json"
        expert_content = '{"video_id": "vid1", "label_version": "1.0", "points": []}'
        expert_labels_path.write_text(expert_content)

        n = 10
        df = pd.DataFrame({
            "video_id": [video_id] * n,
            "video_path": ["fake.mp4"] * n,
            "game_id": [1] * n,
            "window_id": list(range(n)),
            "start_time_sec": np.arange(n, dtype=float),
            "end_time_sec": np.arange(n, dtype=float) + 2.0,
            "center_time_sec": np.arange(n, dtype=float) + 1.0,
            "label": ["point"] * 5 + ["break"] * 5,
            "split": ["val"] * n,
        })
        mock_build.return_value = df

        mock_extractor = MagicMock()
        mock_extractor.name = "fallback_opencv_motion"
        mock_extractor.output_dim = 12
        mock_extractor.extract_dataframe.return_value = np.random.randn(n, 12).astype(np.float32)
        mock_extractor.extract_clip_features.return_value = np.random.randn(12).astype(np.float32)
        mock_ext.return_value = mock_extractor

        cfg = _make_cfg()
        predict_on_project(
            run_dir=run_dir,
            video_id=video_id,
            projects_dir=str(tmp_path / "projects"),
            videos_dir=str(videos_dir),
            ml_cfg=cfg,
            pred_cfg=cfg.prediction,
            task="point_break",
        )

        # Expert labels must be unchanged
        assert expert_labels_path.read_text() == expert_content

    @patch("app.ml.predict.build_point_windows")
    @patch("app.ml.predict.get_extractor")
    def test_predicted_segments_schema_valid(self, mock_ext, mock_build, tmp_path):
        """predicted_point_segments.json must have valid schema."""
        from app.ml.predict import predict_on_project

        video_id = "vid1"
        _, proj_dir, videos_dir = _setup_mock_project(tmp_path, video_id)
        run_dir = tmp_path / "runs" / "run1"
        _save_dummy_run(run_dir, task="point_break")

        n = 20
        df = pd.DataFrame({
            "video_id": [video_id] * n,
            "video_path": ["fake.mp4"] * n,
            "game_id": [1] * n,
            "window_id": list(range(n)),
            "start_time_sec": np.arange(n, dtype=float) * 2,
            "end_time_sec": np.arange(n, dtype=float) * 2 + 2.0,
            "center_time_sec": np.arange(n, dtype=float) * 2 + 1.0,
            "label": (["point"] * 5 + ["break"] * 5) * 2,
            "split": ["val"] * n,
        })
        mock_build.return_value = df

        mock_extractor = MagicMock()
        mock_extractor.name = "fallback_opencv_motion"
        mock_extractor.output_dim = 12
        mock_extractor.extract_dataframe.return_value = np.random.randn(n, 12).astype(np.float32)
        mock_extractor.extract_clip_features.return_value = np.random.randn(12).astype(np.float32)
        mock_ext.return_value = mock_extractor

        cfg = _make_cfg()
        predict_on_project(
            run_dir=run_dir,
            video_id=video_id,
            projects_dir=str(tmp_path / "projects"),
            videos_dir=str(videos_dir),
            ml_cfg=cfg,
            pred_cfg=cfg.prediction,
            task="point_break",
        )

        seg_path = tmp_path / "projects" / video_id / "ml_predictions" / "predicted_point_segments.json"
        segments = json.loads(seg_path.read_text())
        for seg in segments:
            assert "start_time_sec" in seg
            assert "end_time_sec" in seg
            assert "confidence" in seg

    @patch("app.ml.predict.build_point_windows")
    @patch("app.ml.predict.get_extractor")
    def test_prediction_summary_contains_run_id(self, mock_ext, mock_build, tmp_path):
        """prediction_summary.json must include model_run_id and task."""
        from app.ml.predict import predict_on_project

        video_id = "vid1"
        _, proj_dir, videos_dir = _setup_mock_project(tmp_path, video_id)
        run_dir = tmp_path / "runs" / "my_run_001"
        _save_dummy_run(run_dir, task="point_break")

        n = 10
        df = pd.DataFrame({
            "video_id": [video_id] * n,
            "video_path": ["fake.mp4"] * n,
            "game_id": [1] * n,
            "window_id": list(range(n)),
            "start_time_sec": np.arange(n, dtype=float),
            "end_time_sec": np.arange(n, dtype=float) + 2.0,
            "center_time_sec": np.arange(n, dtype=float) + 1.0,
            "label": ["point"] * 5 + ["break"] * 5,
            "split": ["val"] * n,
        })
        mock_build.return_value = df

        mock_extractor = MagicMock()
        mock_extractor.name = "fallback_opencv_motion"
        mock_extractor.output_dim = 12
        mock_extractor.extract_dataframe.return_value = np.random.randn(n, 12).astype(np.float32)
        mock_extractor.extract_clip_features.return_value = np.random.randn(12).astype(np.float32)
        mock_ext.return_value = mock_extractor

        cfg = _make_cfg()
        predict_on_project(
            run_dir=run_dir,
            video_id=video_id,
            projects_dir=str(tmp_path / "projects"),
            videos_dir=str(videos_dir),
            ml_cfg=cfg,
            pred_cfg=cfg.prediction,
            task="point_break",
        )

        summary_path = tmp_path / "projects" / video_id / "ml_predictions" / "prediction_summary.json"
        summary = json.loads(summary_path.read_text())
        if isinstance(summary, list):
            summary = summary[0]
        assert summary["model_run_id"] == "my_run_001"
        assert summary["task"] == "point_break"
