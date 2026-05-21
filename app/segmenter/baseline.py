"""
Baseline rally segmenter using smoothed frame-difference motion analysis.

Pipeline:
  sample frames
  → compute raw motion scores
  → smooth scores (moving average)
  → detect sustained active windows (active_ratio gate)
  → merge nearby windows (merge_gap_sec)
  → enforce minimum gap between rallies
  → trim low-motion edges
  → apply duration filter (min / max)
  → apply start/end buffers
  → clip to video duration
  → build ModelSegment objects

Design goal: prefer fewer, wider segments over many tiny fragments.
Human reviewers can reject or narrow any segment in the GUI.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Tuple

import cv2
import numpy as np

from app.config import SegmenterConfig
from app.schemas import ModelPredictionFile, ModelSegment, VideoMetadata
from app.segmenter.base import BaseSegmenter


class BaselineSegmenter(BaseSegmenter):
    model_version = "baseline-v2"

    def __init__(self, cfg: SegmenterConfig | None = None) -> None:
        self.cfg = cfg or SegmenterConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self, video_path: str, metadata: VideoMetadata
    ) -> ModelPredictionFile:
        raw_scores = self._sample_motion(video_path)
        smoothed = self._smooth(raw_scores)
        windows = self._detect_active_windows(smoothed)
        windows = self._merge_windows(windows)
        windows = self._enforce_min_gap(windows)
        if self.cfg.trim_low_motion_edges:
            windows = self._trim_edges(windows, smoothed)
        windows = self._apply_buffers(windows, metadata.duration_sec)
        windows = self._clip_to_duration(windows, metadata.duration_sec)
        windows = self._filter_by_duration(windows)
        # Final merge after buffer expansion may have re-created overlaps
        windows = self._merge_windows(windows)
        windows = self._enforce_min_gap(windows)
        windows = self._clip_to_duration(windows, metadata.duration_sec)
        segments = self._build_segments(windows, smoothed)

        return ModelPredictionFile(
            video_id=metadata.video_id,
            model_version=self.model_version,
            generated_at=datetime.utcnow(),
            segments=segments,
        )

    # ------------------------------------------------------------------
    # Step 1: sample raw motion
    # ------------------------------------------------------------------

    def _sample_motion(self, video_path: str) -> List[Tuple[float, float]]:
        """
        Read frames at sample_fps, compute normalised inter-frame difference.
        Returns [(timestamp_sec, motion_score), ...] where score in [0, 1].
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(fps / self.cfg.sample_fps))

        scores: List[Tuple[float, float]] = []
        prev_gray: np.ndarray | None = None
        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % step == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    t = frame_idx / fps
                    if prev_gray is not None:
                        diff = cv2.absdiff(gray, prev_gray).astype(np.float32)
                        score = float(diff.mean()) / 255.0
                    else:
                        score = 0.0
                    scores.append((t, score))
                    prev_gray = gray
                frame_idx += 1
        finally:
            cap.release()

        return scores

    # ------------------------------------------------------------------
    # Step 2: smooth with moving average
    # ------------------------------------------------------------------

    def _smooth(
        self, scores: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """Apply a causal moving-average window to reduce spike noise."""
        if not scores:
            return scores

        half = max(1, int(self.cfg.smoothing_window_sec * self.cfg.sample_fps / 2))
        raw = np.array([s for _, s in scores], dtype=np.float64)
        n = len(raw)
        kernel_size = 2 * half + 1
        kernel = np.ones(kernel_size) / kernel_size
        # 'same' mode; pad with edge values to avoid boundary artifacts
        padded = np.pad(raw, half, mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")[:n]

        return [(scores[i][0], float(smoothed[i])) for i in range(n)]

    # ------------------------------------------------------------------
    # Step 3: detect sustained active windows
    # ------------------------------------------------------------------

    def _detect_active_windows(
        self, scores: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """
        Detect candidate windows by first finding contiguous above-threshold
        spans, then requiring min_active_ratio of frames to be active inside.
        """
        thresh = self.cfg.motion_threshold
        step = 1.0 / self.cfg.sample_fps

        # --- find raw above-threshold spans ---
        spans: List[Tuple[int, int]] = []
        in_span = False
        span_start = 0
        for i, (_, score) in enumerate(scores):
            if score >= thresh:
                if not in_span:
                    span_start = i
                    in_span = True
            else:
                if in_span:
                    spans.append((span_start, i - 1))
                    in_span = False
        if in_span:
            spans.append((span_start, len(scores) - 1))

        # --- apply active_ratio gate ---
        windows: List[Tuple[float, float]] = []
        for si, ei in spans:
            segment_scores = [scores[j][1] for j in range(si, ei + 1)]
            active = sum(1 for v in segment_scores if v >= thresh)
            ratio = active / max(len(segment_scores), 1)
            if ratio >= self.cfg.min_active_ratio:
                t_start = scores[si][0]
                t_end = scores[ei][0] + step
                windows.append((t_start, t_end))

        return windows

    # ------------------------------------------------------------------
    # Step 4: merge nearby windows
    # ------------------------------------------------------------------

    def _merge_windows(
        self, windows: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        if not windows:
            return []
        gap = self.cfg.merge_gap_sec
        merged = [windows[0]]
        for s, e in windows[1:]:
            ps, pe = merged[-1]
            if s - pe <= gap:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        return merged

    # ------------------------------------------------------------------
    # Step 5: enforce minimum gap between segments
    # ------------------------------------------------------------------

    def _enforce_min_gap(
        self, windows: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """Merge segments whose gap is smaller than min_gap_between_rallies_sec."""
        if not windows:
            return []
        min_gap = self.cfg.min_gap_between_rallies_sec
        merged = [windows[0]]
        for s, e in windows[1:]:
            ps, pe = merged[-1]
            if s - pe < min_gap:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        return merged

    # ------------------------------------------------------------------
    # Step 6: trim low-motion edges
    # ------------------------------------------------------------------

    def _trim_edges(
        self,
        windows: List[Tuple[float, float]],
        scores: List[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """
        For each window, walk inward from start and end to find the first/last
        point that crosses edge_trim_threshold_ratio × motion_threshold.
        Removes lead-in and tail that consist mostly of low-motion frames
        (camera preparation, breaks, etc.).
        """
        if not scores:
            return windows

        edge_thresh = self.cfg.motion_threshold * self.cfg.edge_trim_threshold_ratio
        score_arr = np.array([s for _, s in scores])
        time_arr = np.array([t for t, _ in scores])
        step = 1.0 / self.cfg.sample_fps

        result = []
        for ws, we in windows:
            # indices inside this window
            mask = (time_arr >= ws) & (time_arr <= we)
            idxs = np.where(mask)[0]
            if len(idxs) == 0:
                result.append((ws, we))
                continue

            # trim start: find first index from the left that is active
            trim_start = ws
            for idx in idxs:
                if score_arr[idx] >= edge_thresh:
                    trim_start = time_arr[idx]
                    break

            # trim end: find last index from the right that is active
            trim_end = we
            for idx in reversed(idxs):
                if score_arr[idx] >= edge_thresh:
                    trim_end = time_arr[idx] + step
                    break

            # only apply if trim didn't collapse the window
            if trim_end > trim_start:
                result.append((trim_start, trim_end))
            else:
                result.append((ws, we))

        return result

    # ------------------------------------------------------------------
    # Step 7: apply buffers, clip, filter duration
    # ------------------------------------------------------------------

    def _apply_buffers(
        self, windows: List[Tuple[float, float]], duration: float
    ) -> List[Tuple[float, float]]:
        bs = self.cfg.start_buffer_sec
        be = self.cfg.end_buffer_sec
        return [(max(0.0, s - bs), min(duration, e + be)) for s, e in windows]

    def _clip_to_duration(
        self, windows: List[Tuple[float, float]], duration: float
    ) -> List[Tuple[float, float]]:
        out = []
        for s, e in windows:
            s, e = max(0.0, s), min(duration, e)
            if e > s:
                out.append((s, e))
        return out

    def _filter_by_duration(
        self, windows: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        min_d, max_d = self.cfg.min_rally_sec, self.cfg.max_rally_sec
        result = []
        for s, e in windows:
            d = e - s
            if d < min_d:
                continue
            if d > max_d:
                cur = s
                while cur < e:
                    chunk_end = min(cur + max_d, e)
                    if chunk_end - cur >= min_d:
                        result.append((cur, chunk_end))
                    cur = chunk_end
            else:
                result.append((s, e))
        return result

    # ------------------------------------------------------------------
    # Step 8: build ModelSegment objects
    # ------------------------------------------------------------------

    def _build_segments(
        self,
        windows: List[Tuple[float, float]],
        scores: List[Tuple[float, float]],
    ) -> List[ModelSegment]:
        segments: List[ModelSegment] = []
        thresh = self.cfg.motion_threshold

        for idx, (start, end) in enumerate(windows):
            window_scores = [s for t, s in scores if start <= t <= end]
            if window_scores:
                mean_score = float(np.mean(window_scores))
                # Normalise: 1.0 = motion at 3× threshold
                raw_conf = mean_score / max(thresh * 3, 1e-6)
                confidence = min(1.0, max(0.0, raw_conf))
            else:
                confidence = 0.5

            dur = round(end - start, 3)
            segments.append(
                ModelSegment(
                    segment_id=str(uuid.uuid4()),
                    point_id=f"P{idx + 1:04d}",
                    start_time_sec=round(start, 3),
                    end_time_sec=round(end, 3),
                    duration_sec=dur,
                    confidence=round(confidence, 4),
                )
            )
        return segments
