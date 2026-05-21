"""Tests for configs/ml_gpu.yaml and GPU/backbone availability."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Test 1: configs/ml_gpu.yaml loads correctly
# ---------------------------------------------------------------------------

def test_ml_gpu_yaml_loads():
    from app.config import load_ml_config

    cfg = load_ml_config(ROOT / "configs" / "ml_gpu.yaml")
    assert cfg.ml.device == "cuda"
    assert cfg.ml.feature_backbone == "fallback_frame_cnn"
    assert cfg.ml.split_strategy == "leave_one_video_out"
    assert cfg.training.classifier_type == "mlp"
    assert cfg.ml.batch_size > 0
    assert cfg.ml.num_workers >= 0


# ---------------------------------------------------------------------------
# Test 2: device is cuda when requested in config
# ---------------------------------------------------------------------------

def test_device_cuda_in_gpu_config():
    from app.config import load_ml_config

    cfg = load_ml_config(ROOT / "configs" / "ml_gpu.yaml")
    assert cfg.ml.device == "cuda"


# ---------------------------------------------------------------------------
# Test 3: fallback occurs gracefully when cuda unavailable
# ---------------------------------------------------------------------------

def test_extractor_fallback_when_cuda_unavailable():
    from app.ml.feature_extractor import _resolve_device

    with patch("torch.cuda.is_available", return_value=False):
        device = _resolve_device("auto")
    assert device == "cpu"

    # Explicit "cuda" request should be passed through (caller decides)
    device_explicit = _resolve_device("cuda")
    assert device_explicit == "cuda"


# ---------------------------------------------------------------------------
# Test 4: feature backbone name is recorded in run summary
# ---------------------------------------------------------------------------

def test_backbone_name_in_run_artifacts(tmp_path):
    import json

    run_dir = tmp_path / "test_run"
    run_dir.mkdir()

    meta = {
        "task": "point_break",
        "extractor": "fallback_frame_cnn",
        "classifier": "mlp",
        "label_encoder": {"0": "break", "1": "point"},
        "pos_class_idx": 1,
        "classes": ["break", "point"],
        "feature_dim": 2048,
    }
    (run_dir / "label_encoder.json").write_text(json.dumps(meta))

    from app.ml.train import load_model_artifacts
    import pickle
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler, LabelEncoder

    clf = MLPClassifier(max_iter=1)
    scaler = StandardScaler()
    le = LabelEncoder()
    le.fit(["break", "point"])
    clf._label_encoder_ = le

    with open(run_dir / "model.pkl", "wb") as f:
        pickle.dump(clf, f)
    with open(run_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    loaded_clf, loaded_scaler, loaded_meta = load_model_artifacts(run_dir)
    assert loaded_meta["extractor"] == "fallback_frame_cnn"


# ---------------------------------------------------------------------------
# Test 5: ml_gpu.yaml split_strategy is leave_one_video_out
# ---------------------------------------------------------------------------

def test_gpu_config_split_strategy_is_loov():
    from app.config import load_ml_config

    cfg = load_ml_config(ROOT / "configs" / "ml_gpu.yaml")
    assert cfg.ml.split_strategy == "leave_one_video_out"


# ---------------------------------------------------------------------------
# Test 6: ml_default.yaml still loads correctly (no regressions)
# ---------------------------------------------------------------------------

def test_ml_default_yaml_still_loads():
    from app.config import load_ml_config

    cfg = load_ml_config(ROOT / "configs" / "ml_default.yaml")
    assert cfg.ml.split_strategy == "same_video_temporal"
    assert cfg.ml.device == "auto"
    assert cfg.ml.feature_backbone == "auto"
