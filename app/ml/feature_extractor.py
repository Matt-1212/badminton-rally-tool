"""
Video feature extractors for ML training.

Auto-selection order: FallbackFrameCNN (if torch available) → FallbackOpencvMotion.
Large video models (VideoMAE V2) must be selected explicitly via feature_backbone.

All extractors implement BaseVideoFeatureExtractor.
Feature caching is handled by CachedExtractor.
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseVideoFeatureExtractor(ABC):
    name: str = "base"
    output_dim: int = 0

    def __init__(self, device: str = "cpu", **kwargs):
        self.device = device

    @abstractmethod
    def extract_clip_features(
        self,
        video_path: str,
        start_time_sec: float,
        end_time_sec: float,
        n_frames: int = 16,
    ) -> np.ndarray:
        """Extract 1D feature vector for a clip. Shape: (output_dim,)."""
        ...

    def extract_batch(
        self,
        video_path: str,
        windows: List[Tuple[float, float]],
        n_frames: int = 16,
    ) -> np.ndarray:
        """Extract features for multiple clips. Shape: (N, output_dim)."""
        return np.array(
            [self.extract_clip_features(video_path, s, e, n_frames) for s, e in windows],
            dtype=np.float32,
        )


# ---------------------------------------------------------------------------
# Frame sampling helper
# ---------------------------------------------------------------------------

def _sample_frames_cv(
    video_path: str,
    start_sec: float,
    end_sec: float,
    n_frames: int,
) -> List[np.ndarray]:
    """Sample n_frames uniformly from [start_sec, end_sec] using OpenCV."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    duration = end_sec - start_sec
    times = np.linspace(start_sec, end_sec - duration / max(n_frames, 1), n_frames)
    frames = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
    cap.release()
    return frames


# ---------------------------------------------------------------------------
# OpenCV motion fallback (always available)
# ---------------------------------------------------------------------------

class FallbackOpencvMotionExtractor(BaseVideoFeatureExtractor):
    """
    Clip-level motion statistics computed from OpenCV frame differences.
    12-dimensional feature vector; no deep learning required.
    """
    name = "fallback_opencv_motion"
    output_dim = 12

    def _features_from_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        if len(frames) < 2:
            return np.zeros(self.output_dim, dtype=np.float32)
        grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 for f in frames]
        diffs = np.array(
            [np.mean(np.abs(grays[i + 1] - grays[i])) for i in range(len(grays) - 1)],
            dtype=np.float32,
        )
        mean_motion = float(np.mean(diffs))
        max_motion = float(np.max(diffs))
        std_motion = float(np.std(diffs))
        active_ratio = float(np.mean(diffs > 0.02))
        edge_dens = [float(np.mean(cv2.Canny((g * 255).astype(np.uint8), 50, 150) > 0)) for g in grays]
        mean_edge = float(np.mean(edge_dens))
        std_edge = float(np.std(edge_dens))
        bright = [float(np.mean(g)) for g in grays]
        mean_bright = float(np.mean(bright))
        std_bright = float(np.std(bright))
        bgr_means = np.array([np.mean(f, axis=(0, 1)) for f in frames], dtype=np.float32) / 255.0
        mean_b = float(np.mean(bgr_means[:, 0]))
        mean_g = float(np.mean(bgr_means[:, 1]))
        mean_r = float(np.mean(bgr_means[:, 2]))
        std_color = float(np.std(bgr_means))
        return np.array(
            [mean_motion, max_motion, std_motion, active_ratio,
             mean_edge, std_edge, mean_bright, std_bright,
             mean_b, mean_g, mean_r, std_color],
            dtype=np.float32,
        )

    def extract_clip_features(
        self,
        video_path: str,
        start_time_sec: float,
        end_time_sec: float,
        n_frames: int = 16,
    ) -> np.ndarray:
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        frames = _sample_frames_cv(video_path, start_time_sec, end_time_sec, n_frames)
        return self._features_from_frames(frames)

    def extract_batch_from_video(
        self,
        video_path: str,
        windows: List[Tuple[float, float]],
        n_frames: int = 16,
    ) -> np.ndarray:
        """Extract features for multiple clips with a single VideoCapture open. Shape: (N, output_dim)."""
        if not windows:
            return np.empty((0, self.output_dim), dtype=np.float32)
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        results = []
        try:
            for start_sec, end_sec in windows:
                duration = end_sec - start_sec
                times = np.linspace(start_sec, end_sec - duration / max(n_frames, 1), n_frames)
                frames = []
                for t in times:
                    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        frames.append(frame)
                results.append(self._features_from_frames(frames))
        finally:
            cap.release()
        return np.array(results, dtype=np.float32)


# ---------------------------------------------------------------------------
# Frame CNN fallback (requires torch + torchvision)
# ---------------------------------------------------------------------------

class FallbackFrameCNNExtractor(BaseVideoFeatureExtractor):
    """
    Extracts per-frame embeddings with a torchvision image backbone,
    then average-pools across frames to produce a clip embedding.
    """
    name = "fallback_frame_cnn"
    output_dim = 2048  # updated on load for actual backbone

    def __init__(self, device: str = "cpu", model_name: str = "resnet50", **kwargs):
        super().__init__(device)
        self._load_model(model_name)

    def _load_model(self, model_name: str):
        try:
            import torch
            import torchvision.models as models
            import torchvision.transforms as T

            _device = torch.device(
                self.device
                if (self.device != "auto" and torch.cuda.is_available())
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            self._device = _device
            self._torch = torch

            if model_name == "resnet50":
                backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
                self.output_dim = backbone.fc.in_features
                backbone.fc = torch.nn.Identity()
            elif model_name == "efficientnet_b0":
                backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
                self.output_dim = backbone.classifier[1].in_features
                backbone.classifier = torch.nn.Identity()
            else:
                raise ValueError(f"Unknown CNN model: {model_name}")

            backbone.eval().to(_device)
            self._model = backbone
            self._transform = T.Compose([
                T.ToPILImage(),
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            logger.info(f"Loaded {model_name} on {_device} (dim={self.output_dim})")
        except ImportError as exc:
            raise ImportError(
                f"torch + torchvision required for FallbackFrameCNNExtractor: {exc}"
            )

    def _features_from_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.zeros(self.output_dim, dtype=np.float32)
        import torch
        tensors = [self._transform(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
        batch = torch.stack(tensors).to(self._device)
        with torch.no_grad():
            embeddings = self._model(batch)
        return embeddings.mean(dim=0).cpu().numpy().astype(np.float32)

    def extract_clip_features(
        self,
        video_path: str,
        start_time_sec: float,
        end_time_sec: float,
        n_frames: int = 16,
    ) -> np.ndarray:
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        frames = _sample_frames_cv(video_path, start_time_sec, end_time_sec, n_frames)
        return self._features_from_frames(frames)

    def extract_batch_from_video(
        self,
        video_path: str,
        windows: List[Tuple[float, float]],
        n_frames: int = 16,
    ) -> np.ndarray:
        """
        Sequential dedup scan through video, then GPU batch inference.

        Collects all unique frame timestamps across overlapping windows, sorts
        them ascending, and reads via cap.grab() skips (no decode) so each frame
        is decoded at most once. For a 90-min match with stride=1s this eliminates
        ~85% of seeks, reducing extraction time from ~30 min to ~3-4 min.
        Shape: (N, output_dim).
        """
        if not windows:
            return np.empty((0, self.output_dim), dtype=np.float32)
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        import torch

        n = len(windows)
        results = np.zeros((n, self.output_dim), dtype=np.float32)

        # Build sorted unique-timestamp index: ts → [(win_idx, frame_slot)]
        ts_slots: Dict[float, List[Tuple[int, int]]] = {}
        for wi, (s, e) in enumerate(windows):
            dur = e - s
            times = np.linspace(s, e - dur / max(n_frames, 1), n_frames)
            for fi, t in enumerate(times):
                k = round(t, 4)
                ts_slots.setdefault(k, []).append((wi, fi))
        sorted_ts = sorted(ts_slots)

        # Sparse per-window frame buffers (only active windows kept in RAM)
        win_buf: Dict[int, List] = {}           # wi → [tensor|None] × n_frames
        win_needed: List[int] = [n_frames] * n  # countdown; 0 = window complete
        ready_wins: List[Tuple[int, List]] = [] # completed windows awaiting GPU

        _GPU_BATCH = 64  # flush to GPU every N completed windows

        def _flush():
            if not ready_wins:
                return
            all_t: List = []
            indices: List[int] = []
            counts: List[int] = []
            for wi, buf in ready_wins:
                valid = [t for t in buf if t is not None]
                if valid:
                    all_t.extend(valid)
                    indices.append(wi)
                    counts.append(len(valid))
            if all_t:
                _C = 256
                embs = []
                for i in range(0, len(all_t), _C):
                    b = torch.stack(all_t[i : i + _C]).to(self._device)
                    with torch.no_grad():
                        embs.append(self._model(b).cpu())
                embs = torch.cat(embs)
                cur = 0
                for wi, cnt in zip(indices, counts):
                    results[wi] = embs[cur : cur + cnt].mean(0).numpy().astype(np.float32)
                    cur += cnt
            ready_wins.clear()

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        max_fwd = int(fps * 2.0)  # grab-skip up to 2 s ahead; seek beyond that
        cur_pos = -1

        try:
            for ts in sorted_ts:
                fnum = int(ts * fps)
                skip = fnum - (cur_pos + 1)

                if cur_pos >= 0 and 0 <= skip <= max_fwd:
                    for _ in range(skip):
                        cap.grab()  # advance without decoding (fast)
                    ret, frame = cap.read()
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fnum)
                    ret, frame = cap.read()
                cur_pos = fnum

                tensor = None
                if ret and frame is not None:
                    tensor = self._transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    del frame

                for wi, fi in ts_slots[ts]:
                    if wi not in win_buf:
                        win_buf[wi] = [None] * n_frames
                    if win_buf[wi][fi] is None:  # assign once (dedup guard)
                        win_buf[wi][fi] = tensor
                        win_needed[wi] -= 1
                        if win_needed[wi] == 0:
                            ready_wins.append((wi, win_buf.pop(wi)))
                            if len(ready_wins) >= _GPU_BATCH:
                                _flush()
        finally:
            cap.release()

        # Flush any partially-filled windows (video ended before last timestamp)
        for wi, buf in win_buf.items():
            if any(t is not None for t in buf):
                ready_wins.append((wi, buf))
        _flush()

        return results


# ---------------------------------------------------------------------------
# VideoMAE V2 (HuggingFace transformers; explicit selection only)
# ---------------------------------------------------------------------------

class VideoMAEV2Extractor(BaseVideoFeatureExtractor):
    """
    VideoMAE V2 via HuggingFace transformers.
    Select via feature_backbone: "videomaev2".
    Requires: pip install transformers torch
    """
    name = "videomaev2"
    output_dim = 1024  # updated on load
    _DEFAULT_MODEL_ID = "MCG-NJU/videomae-large"

    def __init__(self, device: str = "cpu", model_id: Optional[str] = None, **kwargs):
        super().__init__(device)
        self._model_id = model_id or self._DEFAULT_MODEL_ID
        self._load_model()

    def _load_model(self):
        try:
            import torch
            from transformers import VideoMAEModel, AutoFeatureExtractor

            _device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            self._device = _device
            self._torch = torch
            logger.info(f"Loading VideoMAE V2 from {self._model_id} …")
            self._processor = AutoFeatureExtractor.from_pretrained(self._model_id)
            self._model = VideoMAEModel.from_pretrained(self._model_id)
            self._model.eval().to(_device)
            self.output_dim = self._model.config.hidden_size
            logger.info(f"VideoMAE V2 loaded (dim={self.output_dim}) on {_device}")
        except Exception as exc:
            raise ImportError(f"Could not load VideoMAE V2: {exc}")

    def extract_clip_features(
        self,
        video_path: str,
        start_time_sec: float,
        end_time_sec: float,
        n_frames: int = 16,
    ) -> np.ndarray:
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        frames = _sample_frames_cv(video_path, start_time_sec, end_time_sec, n_frames)
        if not frames:
            return np.zeros(self.output_dim, dtype=np.float32)

        import torch
        while len(frames) < n_frames:
            frames.append(frames[-1])
        frames = frames[:n_frames]
        frames_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
        inputs = self._processor(frames_rgb, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
            hidden = outputs.last_hidden_state.mean(dim=1)
        return hidden.squeeze(0).cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Feature cache wrapper
# ---------------------------------------------------------------------------

def _cache_key(video_id: str, start: float, end: float, backbone: str, n_frames: int) -> str:
    raw = f"{video_id}|{start:.3f}|{end:.3f}|{backbone}|{n_frames}"
    return hashlib.md5(raw.encode()).hexdigest()


class CachedExtractor:
    """Wraps a BaseVideoFeatureExtractor, persisting results to .npy files."""

    def __init__(self, extractor: BaseVideoFeatureExtractor, cache_dir: str):
        self._extractor = extractor
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self.name = extractor.name
        self.output_dim = extractor.output_dim
        self.device = extractor.device

    def extract_clip_features(
        self,
        video_path: str,
        start_time_sec: float,
        end_time_sec: float,
        n_frames: int = 16,
        video_id: str = "",
    ) -> np.ndarray:
        key = _cache_key(
            video_id or Path(video_path).stem,
            start_time_sec, end_time_sec, self._extractor.name, n_frames,
        )
        cache_file = self._cache_dir / f"{key}.npy"
        if cache_file.exists():
            return np.load(str(cache_file))
        feat = self._extractor.extract_clip_features(
            video_path, start_time_sec, end_time_sec, n_frames
        )
        np.save(str(cache_file), feat)
        return feat

    def extract_dataframe(
        self,
        windows_df,  # pd.DataFrame
        n_frames: int = 16,
        video_id: str = "",
    ) -> np.ndarray:
        """Extract features for every row, using batch video reads for uncached windows."""
        n = len(windows_df)
        features = np.empty((n, self._extractor.output_dim), dtype=np.float32)

        rows = list(windows_df.itertuples(index=False))
        keys: List[str] = []
        uncached: List[int] = []
        for i, row in enumerate(rows):
            vid = video_id or getattr(row, "video_id", "")
            key = _cache_key(vid, row.start_time_sec, row.end_time_sec, self._extractor.name, n_frames)
            keys.append(key)
            cache_file = self._cache_dir / f"{key}.npy"
            if cache_file.exists():
                features[i] = np.load(str(cache_file))
            else:
                uncached.append(i)

        if not uncached:
            return features

        logger.info(f"Extracting {len(uncached)} uncached windows (of {n} total)…")
        has_batch = hasattr(self._extractor, "extract_batch_from_video")

        by_video: Dict[str, List[int]] = {}
        for i in uncached:
            vpath = rows[i].video_path
            by_video.setdefault(vpath, []).append(i)

        for vpath, row_indices in by_video.items():
            windows = [(rows[i].start_time_sec, rows[i].end_time_sec) for i in row_indices]
            if has_batch:
                batch_feats = self._extractor.extract_batch_from_video(vpath, windows, n_frames)
            else:
                batch_feats = np.array([
                    self._extractor.extract_clip_features(vpath, s, e, n_frames)
                    for s, e in windows
                ], dtype=np.float32)
            for local_i, df_i in enumerate(row_indices):
                features[df_i] = batch_feats[local_i]
                np.save(str(self._cache_dir / f"{keys[df_i]}.npy"), batch_feats[local_i])

        return features


# ---------------------------------------------------------------------------
# Auto-selection factory
# ---------------------------------------------------------------------------

def get_extractor(
    backbone: str = "auto",
    device: str = "auto",
    cache_dir: Optional[str] = None,
    **kwargs,
) -> "BaseVideoFeatureExtractor | CachedExtractor":
    """
    Return the best available extractor for the given backbone name.

    auto order: FallbackFrameCNN (if torch available) → FallbackOpencvMotion
    Explicit: "videomaev2", "fallback_frame_cnn", "fallback_opencv_motion"
    """
    _device = _resolve_device(device)
    extractor = _load_backbone(backbone, _device, **kwargs)

    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        return CachedExtractor(extractor, cache_dir)
    return extractor


def _resolve_device(device: str) -> str:
    if device == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return device


def _load_backbone(backbone: str, device: str, **kwargs) -> BaseVideoFeatureExtractor:
    if backbone == "fallback_opencv_motion":
        logger.info("Using FallbackOpencvMotionExtractor")
        return FallbackOpencvMotionExtractor(device=device)

    if backbone == "fallback_frame_cnn":
        try:
            ext = FallbackFrameCNNExtractor(device=device, **kwargs)
            logger.info("Using FallbackFrameCNNExtractor (resnet50)")
            return ext
        except ImportError as exc:
            logger.warning(f"FallbackFrameCNN unavailable ({exc}); falling back to opencv_motion")
            return FallbackOpencvMotionExtractor(device=device)

    if backbone == "videomaev2":
        try:
            ext = VideoMAEV2Extractor(device=device, **kwargs)
            logger.info("Using VideoMAEV2Extractor")
            return ext
        except ImportError as exc:
            logger.warning(f"VideoMAE V2 unavailable ({exc}); falling back to auto")
            return _load_backbone("auto", device, **kwargs)

    if backbone == "auto":
        try:
            ext = FallbackFrameCNNExtractor(device=device)
            logger.info("Auto selected: FallbackFrameCNNExtractor (resnet50)")
            return ext
        except ImportError:
            logger.info("torch/torchvision not found; using FallbackOpencvMotionExtractor")
            return FallbackOpencvMotionExtractor(device=device)

    raise ValueError(
        f"Unknown backbone: {backbone!r}. "
        "Options: auto, fallback_opencv_motion, fallback_frame_cnn, videomaev2"
    )
