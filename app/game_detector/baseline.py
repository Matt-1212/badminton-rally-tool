"""
Baseline game boundary detector using motion-based heuristics.

Pipeline:
  sample frames at low fps (default 0.5 fps)
  → compute raw motion scores
  → smooth heavily (default 10s window)
  → detect sustained active windows above court_view_motion_threshold
  → merge nearby windows (merge_gap_sec = 90s)
  → remove short candidates (< min_game_duration_sec = 300s)
  → trim low-activity edges to improve precision
  → clip to video duration
  → keep at most max_games (default 3) by descending duration
  → assign game IDs and compute confidence
  → build GamePredictionFile

Design goal: find 2–3 long game intervals per match rather than many
short point-level fragments.  Users manually enter point labels inside
each confirmed game boundary.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Tuple

import cv2
import numpy as np

from app.config import GameDetectorConfig
from app.game_detector.base import BaseGameDetector
from app.schemas import GamePredictionFile, GamePredictionSegment, VideoMetadata


class BaselineGameDetector(BaseGameDetector):
    model_version = "game-baseline-v1"

    def __init__(self, cfg: GameDetectorConfig | None = None) -> None:
        self.cfg = cfg or GameDetectorConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict_games(
        self, video_path: str, metadata: VideoMetadata
    ) -> GamePredictionFile:
        scores = self._sample_motion(video_path)
        smoothed = self._smooth(scores)
        windows = self._detect_active_windows(smoothed)
        windows = self._merge_nearby(windows)
        windows = self._remove_short(windows)
        if self.cfg.trim_low_activity_edges and windows:
            windows = self._trim_edges(windows, smoothed)
        windows = self._clip_to_duration(windows, metadata.duration_sec)
        windows = self._remove_short(windows)  # re-check after trim + clip
        windows = self._keep_top_n(windows, scores=smoothed)

        games = self._build_segments(windows, smoothed)
        return GamePredictionFile(
            video_id=metadata.video_id,
            model_version=self.model_version,
            generated_at=datetime.utcnow(),
            games=games,
        )

    # ------------------------------------------------------------------
    # Step 1: sample motion at low fps
    # ------------------------------------------------------------------

    def _sample_motion(self, video_path: str) -> List[Tuple[float, float]]:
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
    # Step 2: heavy smoothing to suppress point-level spikes
    # ------------------------------------------------------------------

    def _smooth(
        self, scores: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        if not scores:
            return scores

        half = max(1, int(self.cfg.smoothing_window_sec * self.cfg.sample_fps / 2))
        raw = np.array([s for _, s in scores], dtype=np.float64)
        n = len(raw)
        kernel_size = 2 * half + 1
        kernel = np.ones(kernel_size) / kernel_size
        padded = np.pad(raw, half, mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")[:n]

        return [(scores[i][0], float(smoothed[i])) for i in range(n)]

    # ------------------------------------------------------------------
    # Step 3: detect contiguous active windows
    # ------------------------------------------------------------------

    def _detect_active_windows(
        self, scores: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        thresh = self.cfg.court_view_motion_threshold
        step = 1.0 / self.cfg.sample_fps

        spans: List[Tuple[float, float]] = []
        in_span = False
        span_start = 0.0

        for t, score in scores:
            if score >= thresh:
                if not in_span:
                    span_start = t
                    in_span = True
            else:
                if in_span:
                    spans.append((span_start, t))
                    in_span = False

        if in_span and scores:
            spans.append((span_start, scores[-1][0] + step))

        return spans

    # ------------------------------------------------------------------
    # Step 4: merge nearby windows (large gap tolerance for game level)
    # ------------------------------------------------------------------

    def _merge_nearby(
        self, windows: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        if not windows:
            return []
        gap = self.cfg.merge_gap_sec
        merged = [list(windows[0])]
        for s, e in windows[1:]:
            if s - merged[-1][1] <= gap:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return [(float(r[0]), float(r[1])) for r in merged]

    # ------------------------------------------------------------------
    # Step 5: remove candidates shorter than min_game_duration_sec
    # ------------------------------------------------------------------

    def _remove_short(
        self, windows: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        return [(s, e) for s, e in windows if (e - s) >= self.cfg.min_game_duration_sec]

    # ------------------------------------------------------------------
    # Step 6: trim low-activity edges
    # ------------------------------------------------------------------

    def _trim_edges(
        self,
        windows: List[Tuple[float, float]],
        scores: List[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        if not scores:
            return windows

        thresh = self.cfg.court_view_motion_threshold * 0.5
        step = 1.0 / self.cfg.sample_fps
        score_arr = np.array([s for _, s in scores])
        time_arr = np.array([t for t, _ in scores])
        # scan window in seconds
        scan = max(1, int(self.cfg.edge_trim_window_sec * self.cfg.sample_fps))

        result = []
        for ws, we in windows:
            mask = (time_arr >= ws) & (time_arr <= we)
            idxs = np.where(mask)[0]
            if len(idxs) == 0:
                result.append((ws, we))
                continue

            trim_start = ws
            for idx in idxs[:scan]:
                if score_arr[idx] >= thresh:
                    trim_start = time_arr[idx]
                    break

            trim_end = we
            for idx in reversed(idxs[-scan:]):
                if score_arr[idx] >= thresh:
                    trim_end = time_arr[idx] + step
                    break

            if trim_end > trim_start:
                result.append((trim_start, trim_end))
            else:
                result.append((ws, we))

        return result

    # ------------------------------------------------------------------
    # Step 7: clip to video duration
    # ------------------------------------------------------------------

    def _clip_to_duration(
        self, windows: List[Tuple[float, float]], duration: float
    ) -> List[Tuple[float, float]]:
        out = []
        for s, e in windows:
            s = max(0.0, s)
            e = min(duration, e)
            if e > s:
                out.append((s, e))
        return out

    # ------------------------------------------------------------------
    # Step 8: keep at most max_games by descending duration
    # ------------------------------------------------------------------

    def _keep_top_n(
        self,
        windows: List[Tuple[float, float]],
        scores: List[Tuple[float, float]] | None = None,
    ) -> List[Tuple[float, float]]:
        n = self.cfg.max_games
        if len(windows) <= n:
            return windows
        # Keep the longest n windows (most likely to be actual games)
        sorted_by_dur = sorted(windows, key=lambda w: w[1] - w[0], reverse=True)
        top = sorted_by_dur[:n]
        # Re-sort chronologically
        return sorted(top, key=lambda w: w[0])

    # ------------------------------------------------------------------
    # Step 9: build GamePredictionSegment objects
    # ------------------------------------------------------------------

    def _build_segments(
        self,
        windows: List[Tuple[float, float]],
        scores: List[Tuple[float, float]],
    ) -> List[GamePredictionSegment]:
        thresh = self.cfg.court_view_motion_threshold
        segments: List[GamePredictionSegment] = []

        for idx, (start, end) in enumerate(windows):
            window_scores = [s for t, s in scores if start <= t <= end]
            if window_scores:
                mean_score = float(np.mean(window_scores))
                raw_conf = mean_score / max(thresh * 3, 1e-6)
                confidence = min(1.0, max(0.0, raw_conf))
            else:
                confidence = 0.5

            dur = round(end - start, 3)
            segments.append(
                GamePredictionSegment(
                    game_id=idx + 1,
                    segment_id=str(uuid.uuid4()),
                    start_time_sec=round(start, 3),
                    end_time_sec=round(end, 3),
                    duration_sec=dur,
                    confidence=round(confidence, 4),
                )
            )
        return segments
