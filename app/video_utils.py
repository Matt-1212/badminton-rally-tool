"""Video reading utilities using OpenCV."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Matches: SS, SS.mmm, MM:SS, MM:SS.mmm, HH:MM:SS, HH:MM:SS.mmm
_TS_RE = re.compile(
    r"^(?:(?P<h>\d+):)?(?P<m>\d+):(?P<s>\d+(?:\.\d+)?)$"
    r"|^(?P<bare_s>\d+(?:\.\d+)?)$"
)


def seconds_to_timestamp(seconds: float) -> str:
    """
    Convert seconds to a human-readable timestamp.

    Uses MM:SS.mmm when total time < 1 hour, HH:MM:SS.mmm otherwise.

    Examples:
        83.5   -> "01:23.500"
        191.8  -> "03:11.800"
        3723.2 -> "01:02:03.200"
    """
    seconds = max(0.0, seconds)
    total_ms = round(seconds * 1000)
    ms = total_ms % 1000
    total_s = total_ms // 1000
    secs = total_s % 60
    total_m = total_s // 60
    mins = total_m % 60
    hours = total_m // 60

    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}.{ms:03d}"
    else:
        return f"{mins:02d}:{secs:02d}.{ms:03d}"


def timestamp_to_seconds(ts: str) -> float:
    """
    Convert a timestamp string to seconds.

    Accepted formats:
        SS
        SS.mmm
        MM:SS
        MM:SS.mmm
        HH:MM:SS
        HH:MM:SS.mmm

    Raises ValueError for unrecognised formats.
    """
    ts = ts.strip()
    m = _TS_RE.match(ts)
    if not m:
        raise ValueError(
            f"Invalid timestamp format: {ts!r}. "
            "Expected SS, SS.mmm, MM:SS, MM:SS.mmm, HH:MM:SS, or HH:MM:SS.mmm."
        )

    if m.group("bare_s") is not None:
        return float(m.group("bare_s"))

    h = int(m.group("h") or 0)
    mi = int(m.group("m"))
    s = float(m.group("s"))
    return h * 3600 + mi * 60 + s


def get_video_info(video_path: str | Path) -> dict:
    """Return basic metadata for a local video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = frame_count / fps if fps > 0 else 0.0
        return {
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_sec": duration_sec,
        }
    finally:
        cap.release()


def grab_frame(
    video_path: str | Path,
    timestamp_sec: float,
) -> Optional[np.ndarray]:
    """Return a BGR frame at the given timestamp, or None on failure."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        target_frame = int(timestamp_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        return frame if ret else None
    finally:
        cap.release()
