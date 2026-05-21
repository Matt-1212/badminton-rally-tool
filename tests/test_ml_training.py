"""Tests for app/ml/train.py"""

from __future__ import annotations

import json
import pickle
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


def _make_cfg_training(classifier_type="mlp"):
    cfg = MagicMock()
    cfg.classifier_type = classifier_type
    cfg.max_epochs = 5
    cfg.learning_rate = 0.001
    cfg.early_stopping_patience = 3
    cfg.class_weight = "balanced"
    return cfg


def _make_cfg_ml():
    cfg = MagicMock()
    cfg.window_size_sec = 2.0
    cfg.stride_sec = 1.0
    cfg.train_ratio = 0.7
    return cfg


def _make_mock_windows_df(n=50, pos_ratio=0.4):
    """Create synthetic windows DataFrame with 'label' and 'split' columns."""
    labels = ["point"] * int(n * pos_ratio) + ["break"] * (n - int(n * pos_ratio))
    np.random.shuffle(labels)
    split_idx = int(n * 0.7)
    splits = ["train"] * split_idx + ["val"] * (n - split_idx)
    return pd.DataFrame({
        "video_id": ["v"] * n,
        "window_id": list(range(n)),
        "label": labels,
        "split": splits,
        "start_time_sec": np.arange(n, dtype=float),
        "end_time_sec": np.arange(n, dtype=float) + 2.0,
    })


def _make_mock_features(n=50, dim=12):
    return np.random.randn(n, dim).astype(np.float32)


# ---------------------------------------------------------------------------
# Training runs without error
# ---------------------------------------------------------------------------

class TestRunTraining:

    def test_training_runs_with_mlp(self, tmp_path):
        from app.ml.train import run_training

        n = 50
        df = _make_mock_windows_df(n=n)
        feats = _make_mock_features(n=n)
        cfg_tr = _make_cfg_training("mlp")
        cfg_ml = _make_cfg_ml()

        metrics = run_training(
            windows_df=df,
            features=feats,
            task="point_break",
            cfg_training=cfg_tr,
            cfg_ml=cfg_ml,
            run_dir=tmp_path,
            extractor_name="fallback_opencv_motion",
            n_annotated_videos=1,
        )

        assert "val" in metrics
        assert "train" in metrics

    def test_metrics_json_created(self, tmp_path):
        from app.ml.train import run_training

        n = 50
        df = _make_mock_windows_df(n=n)
        feats = _make_mock_features(n=n)

        run_training(
            windows_df=df,
            features=feats,
            task="point_break",
            cfg_training=_make_cfg_training("logistic_regression"),
            cfg_ml=_make_cfg_ml(),
            run_dir=tmp_path,
            extractor_name="fallback_opencv_motion",
        )

        metrics_path = tmp_path / "metrics.json"
        assert metrics_path.exists()
        data = json.loads(metrics_path.read_text())
        assert "val" in data

    def test_model_artifact_saved(self, tmp_path):
        from app.ml.train import run_training

        df = _make_mock_windows_df()
        feats = _make_mock_features()

        run_training(
            windows_df=df,
            features=feats,
            task="game_non_game",
            cfg_training=_make_cfg_training("random_forest"),
            cfg_ml=_make_cfg_ml(),
            run_dir=tmp_path,
            extractor_name="fallback_opencv_motion",
        )

        assert (tmp_path / "model.pkl").exists()
        assert (tmp_path / "scaler.pkl").exists()
        assert (tmp_path / "label_encoder.json").exists()

    def test_run_summary_md_created(self, tmp_path):
        from app.ml.train import run_training

        run_training(
            windows_df=_make_mock_windows_df(),
            features=_make_mock_features(),
            task="point_break",
            cfg_training=_make_cfg_training(),
            cfg_ml=_make_cfg_ml(),
            run_dir=tmp_path,
            extractor_name="test",
        )

        assert (tmp_path / "run_summary.md").exists()

    def test_class_imbalance_does_not_crash(self, tmp_path):
        """99:1 imbalance should not crash training."""
        from app.ml.train import run_training

        n = 100
        labels = ["point"] * 2 + ["break"] * 98
        split_idx = 70
        df = pd.DataFrame({
            "video_id": ["v"] * n,
            "window_id": list(range(n)),
            "label": labels,
            "split": ["train"] * split_idx + ["val"] * (n - split_idx),
            "start_time_sec": np.arange(n, dtype=float),
            "end_time_sec": np.arange(n, dtype=float) + 2.0,
        })
        feats = _make_mock_features(n=n)

        # Should not raise
        metrics = run_training(
            windows_df=df,
            features=feats,
            task="point_break",
            cfg_training=_make_cfg_training("random_forest"),
            cfg_ml=_make_cfg_ml(),
            run_dir=tmp_path,
            extractor_name="test",
        )
        assert "val" in metrics

    def test_no_training_samples_raises(self, tmp_path):
        from app.ml.train import run_training

        n = 20
        df = pd.DataFrame({
            "video_id": ["v"] * n,
            "window_id": list(range(n)),
            "label": ["point"] * 10 + ["break"] * 10,
            "split": ["val"] * n,  # all val, no train
            "start_time_sec": np.arange(n, dtype=float),
            "end_time_sec": np.arange(n, dtype=float) + 2.0,
        })

        with pytest.raises(ValueError, match="No training samples"):
            run_training(
                windows_df=df,
                features=_make_mock_features(n=n),
                task="point_break",
                cfg_training=_make_cfg_training(),
                cfg_ml=_make_cfg_ml(),
                run_dir=tmp_path,
                extractor_name="test",
            )


# ---------------------------------------------------------------------------
# load_model_artifacts
# ---------------------------------------------------------------------------

class TestLoadModelArtifacts:

    def test_load_artifacts_roundtrip(self, tmp_path):
        from app.ml.train import run_training, load_model_artifacts

        run_training(
            windows_df=_make_mock_windows_df(),
            features=_make_mock_features(),
            task="point_break",
            cfg_training=_make_cfg_training(),
            cfg_ml=_make_cfg_ml(),
            run_dir=tmp_path,
            extractor_name="test",
        )

        clf, scaler, meta = load_model_artifacts(tmp_path)
        assert clf is not None
        assert scaler is not None
        assert "task" in meta
