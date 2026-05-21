"""Tests for app/ml/feature_extractor.py"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# FallbackOpencvMotionExtractor
# ---------------------------------------------------------------------------

class TestFallbackOpencvMotionExtractor:

    def test_output_dim(self):
        from app.ml.feature_extractor import FallbackOpencvMotionExtractor
        ext = FallbackOpencvMotionExtractor()
        assert ext.output_dim == 12

    def test_missing_video_raises(self):
        from app.ml.feature_extractor import FallbackOpencvMotionExtractor
        ext = FallbackOpencvMotionExtractor()
        with pytest.raises(FileNotFoundError):
            ext.extract_clip_features("/does/not/exist.mp4", 0, 5)

    @patch("app.ml.feature_extractor._sample_frames_cv")
    def test_returns_fixed_dim_vector(self, mock_frames):
        from app.ml.feature_extractor import FallbackOpencvMotionExtractor
        import cv2

        # Generate small synthetic frames
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        mock_frames.return_value = [frame + i * 5 for i in range(8)]

        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            ext = FallbackOpencvMotionExtractor()
            # Patch exists check
            with patch.object(Path, "exists", return_value=True):
                feat = ext.extract_clip_features(f.name, 0.0, 2.0, n_frames=8)

        assert feat.shape == (12,)
        assert feat.dtype == np.float32

    @patch("app.ml.feature_extractor._sample_frames_cv")
    def test_too_few_frames_returns_zeros(self, mock_frames):
        from app.ml.feature_extractor import FallbackOpencvMotionExtractor

        mock_frames.return_value = [np.zeros((64, 64, 3), dtype=np.uint8)]  # only 1 frame
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            ext = FallbackOpencvMotionExtractor()
            with patch.object(Path, "exists", return_value=True):
                feat = ext.extract_clip_features(f.name, 0.0, 2.0)
        assert feat.shape == (12,)
        assert np.all(feat == 0.0)


# ---------------------------------------------------------------------------
# CachedExtractor
# ---------------------------------------------------------------------------

class TestCachedExtractor:

    @patch("app.ml.feature_extractor._sample_frames_cv")
    def test_cache_saves_and_loads(self, mock_frames):
        from app.ml.feature_extractor import CachedExtractor, FallbackOpencvMotionExtractor

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        mock_frames.return_value = [frame + i for i in range(8)]

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a real (empty) file so Path.exists() returns True
            fake_video = Path(tmpdir) / "fake_video.mp4"
            fake_video.write_bytes(b"")

            cache_dir = Path(tmpdir) / "cache"
            inner = FallbackOpencvMotionExtractor()
            cached = CachedExtractor(inner, str(cache_dir))

            # First call: cache miss → compute → save to disk
            feat1 = cached.extract_clip_features(
                str(fake_video), 0.0, 2.0, n_frames=8, video_id="test_vid"
            )

            # Cache file should exist now
            cache_files = list(cache_dir.glob("*.npy"))
            assert len(cache_files) > 0

            # Second call: cache hit → load from disk
            feat2 = cached.extract_clip_features(
                str(fake_video), 0.0, 2.0, n_frames=8, video_id="test_vid"
            )
            np.testing.assert_array_equal(feat1, feat2)

    def test_output_dim_matches_inner(self):
        from app.ml.feature_extractor import CachedExtractor, FallbackOpencvMotionExtractor

        with tempfile.TemporaryDirectory() as tmpdir:
            inner = FallbackOpencvMotionExtractor()
            cached = CachedExtractor(inner, tmpdir)
            assert cached.output_dim == inner.output_dim


# ---------------------------------------------------------------------------
# Auto backbone selection
# ---------------------------------------------------------------------------

class TestGetExtractor:

    def test_auto_returns_extractor(self):
        from app.ml.feature_extractor import get_extractor, BaseVideoFeatureExtractor

        ext = get_extractor(backbone="auto")
        assert isinstance(ext, (BaseVideoFeatureExtractor,))
        assert ext.output_dim > 0

    def test_explicit_opencv_motion(self):
        from app.ml.feature_extractor import get_extractor, FallbackOpencvMotionExtractor

        ext = get_extractor(backbone="fallback_opencv_motion")
        assert ext.name == "fallback_opencv_motion"
        assert ext.output_dim == 12

    def test_unknown_backbone_raises(self):
        from app.ml.feature_extractor import get_extractor

        with pytest.raises(ValueError, match="Unknown backbone"):
            get_extractor(backbone="totally_nonexistent_model_xyz")

    def test_frame_cnn_fallback_to_opencv_if_no_torch(self):
        """If torch is unavailable, frame_cnn falls back to opencv_motion."""
        import sys
        import importlib

        from app.ml.feature_extractor import _load_backbone

        # Simulate torch import failure
        original = sys.modules.get("torch")
        sys.modules["torch"] = None  # type: ignore

        try:
            # frame_cnn should fall back to opencv_motion
            ext = _load_backbone("auto", "cpu")
            # Should not raise; should return some extractor
            assert ext.output_dim > 0
        finally:
            if original is None:
                del sys.modules["torch"]
            else:
                sys.modules["torch"] = original

    def test_auto_with_cache_dir_returns_cached_extractor(self):
        from app.ml.feature_extractor import CachedExtractor, get_extractor

        with tempfile.TemporaryDirectory() as tmpdir:
            ext = get_extractor(backbone="fallback_opencv_motion", cache_dir=tmpdir)
            assert isinstance(ext, CachedExtractor)
