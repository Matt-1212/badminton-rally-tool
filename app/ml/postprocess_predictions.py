"""Temporal smoothing and segment extraction from window-level probabilities."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def smooth_probabilities(
    probs: np.ndarray,
    timestamps: np.ndarray,
    window_sec: float,
    stride_sec: float = 0.5,
) -> np.ndarray:
    """
    Apply sliding-window average over probability sequence.
    timestamps: center timestamps for each window (seconds).
    """
    if len(probs) == 0:
        return probs
    n = len(probs)
    smoothed = np.zeros(n, dtype=np.float32)
    for i in range(n):
        t = timestamps[i]
        mask = np.abs(timestamps - t) <= window_sec / 2.0
        smoothed[i] = np.mean(probs[mask])
    return smoothed


def threshold_to_segments(
    probs: np.ndarray,
    start_times: np.ndarray,
    end_times: np.ndarray,
    threshold: float = 0.5,
    min_segment_sec: float = 2.0,
    merge_gap_sec: float = 2.0,
) -> List[Dict[str, float]]:
    """
    Convert window-level probabilities to temporal segments.

    Returns list of dicts with start_time_sec, end_time_sec, duration_sec, confidence.
    """
    if len(probs) == 0:
        return []

    active = probs >= threshold
    segments = []
    in_seg = False
    seg_start = 0.0
    seg_probs: List[float] = []

    for i, is_active in enumerate(active):
        if is_active and not in_seg:
            in_seg = True
            seg_start = float(start_times[i])
            seg_probs = [float(probs[i])]
        elif is_active and in_seg:
            seg_probs.append(float(probs[i]))
        elif not is_active and in_seg:
            seg_end = float(end_times[i - 1])
            segments.append({
                "start_time_sec": seg_start,
                "end_time_sec": seg_end,
                "duration_sec": seg_end - seg_start,
                "confidence": float(np.mean(seg_probs)),
            })
            in_seg = False
            seg_probs = []

    if in_seg:
        seg_end = float(end_times[-1])
        segments.append({
            "start_time_sec": seg_start,
            "end_time_sec": seg_end,
            "duration_sec": seg_end - seg_start,
            "confidence": float(np.mean(seg_probs)),
        })

    # Merge nearby segments
    segments = _merge_segments(segments, merge_gap_sec)

    # Remove short segments
    segments = [s for s in segments if s["duration_sec"] >= min_segment_sec]

    return segments


def _merge_segments(
    segments: List[Dict[str, float]],
    merge_gap_sec: float,
) -> List[Dict[str, float]]:
    if not segments:
        return []
    merged = [segments[0].copy()]
    for seg in segments[1:]:
        gap = seg["start_time_sec"] - merged[-1]["end_time_sec"]
        if gap <= merge_gap_sec:
            merged[-1]["end_time_sec"] = seg["end_time_sec"]
            merged[-1]["duration_sec"] = merged[-1]["end_time_sec"] - merged[-1]["start_time_sec"]
            merged[-1]["confidence"] = (merged[-1]["confidence"] + seg["confidence"]) / 2.0
        else:
            merged.append(seg.copy())
    return merged


def postprocess_window_predictions(
    windows_df: Any,
    probs: np.ndarray,
    pred_cfg: Any,
    label: str,
    model_run_id: str = "",
) -> List[Dict[str, float]]:
    """
    Full postprocessing pipeline: smooth → threshold → merge → filter.

    windows_df: DataFrame with start_time_sec, end_time_sec, center_time_sec columns.
    probs: 1D array of positive-class probabilities.
    pred_cfg: PredictionConfig with threshold, smoothing_window_sec, min_segment_sec, merge_gap_sec.
    """
    import pandas as pd

    start_times = windows_df["start_time_sec"].values.astype(np.float32)
    end_times = windows_df["end_time_sec"].values.astype(np.float32)
    centers = windows_df["center_time_sec"].values.astype(np.float32)

    smoothed = smooth_probabilities(probs, centers, pred_cfg.smoothing_window_sec)

    segments = threshold_to_segments(
        smoothed,
        start_times,
        end_times,
        threshold=pred_cfg.threshold,
        min_segment_sec=pred_cfg.min_segment_sec,
        merge_gap_sec=pred_cfg.merge_gap_sec,
    )

    for seg in segments:
        seg["label"] = label
        seg["source_model_run_id"] = model_run_id

    return segments
