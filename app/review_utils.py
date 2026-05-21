"""
Helper utilities for the GUI review workflow.

All merge functions are pure (no Streamlit dependency) so they can be
unit-tested without a running GUI.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List, Optional

import cv2

from app.schemas import ExpertSegment, ReviewStatus


# ---------------------------------------------------------------------------
# Segment creation
# ---------------------------------------------------------------------------

def make_new_segment(
    start_sec: float,
    end_sec: float,
    reviewer: str = "",
    notes: str = "",
) -> ExpertSegment:
    dur = round(end_sec - start_sec, 3)
    return ExpertSegment(
        segment_id=str(uuid.uuid4()),
        point_id="PADD",
        start_time_sec=round(start_sec, 3),
        end_time_sec=round(end_sec, 3),
        duration_sec=dur,
        review_status=ReviewStatus.added,
        reviewer=reviewer,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Merge functions
# ---------------------------------------------------------------------------

def merge_two_segments(seg_a: ExpertSegment, seg_b: ExpertSegment) -> ExpertSegment:
    """Merge two segments into one, preserving all source tracking."""
    return merge_many_segments([seg_a, seg_b])


def merge_many_segments(segments: List[ExpertSegment]) -> ExpertSegment:
    """
    Merge a list of segments into one.

    - start_time_sec = earliest start
    - end_time_sec   = latest end
    - review_status  = edited (human intervention)
    - source_prediction_ids = union of all source ids (ordered, deduped)
    - notes = original notes (if any) + "merged from N segments"
    """
    if not segments:
        raise ValueError("Cannot merge an empty segment list.")
    if len(segments) == 1:
        return segments[0]

    sorted_segs = sorted(segments, key=lambda s: s.start_time_sec)
    start = sorted_segs[0].start_time_sec
    end = max(s.end_time_sec for s in sorted_segs)
    dur = round(end - start, 3)
    n = len(sorted_segs)

    # Combine source_prediction_ids (preserve order, deduplicate)
    seen: set[str] = set()
    combined_ids: List[str] = []
    for seg in sorted_segs:
        for sid in seg.source_prediction_ids:
            if sid not in seen:
                seen.add(sid)
                combined_ids.append(sid)

    # Combine non-empty notes, skip auto-generated merge notes to avoid duplication
    raw_notes = [
        s.notes for s in sorted_segs
        if s.notes and "merged from" not in s.notes.lower()
    ]
    existing = " | ".join(raw_notes) if raw_notes else ""
    merge_note = f"merged from {n} segments"
    notes = f"{existing} | {merge_note}" if existing else merge_note

    return ExpertSegment(
        segment_id=str(uuid.uuid4()),
        point_id="PMERGE",  # will be reassigned by reassign_point_ids
        start_time_sec=round(start, 3),
        end_time_sec=round(end, 3),
        duration_sec=dur,
        review_status=ReviewStatus.edited,
        source_prediction_id=sorted_segs[0].source_prediction_id,
        source_prediction_ids=combined_ids,
        reviewer=next((s.reviewer for s in sorted_segs if s.reviewer), ""),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Navigation helpers
# ---------------------------------------------------------------------------

def get_previous_active_segment(
    segments: List[ExpertSegment],
    current_id: str,
) -> Optional[ExpertSegment]:
    """Return the previous non-rejected segment by start time, or None."""
    active = sorted(
        [s for s in segments if s.review_status != ReviewStatus.rejected],
        key=lambda s: s.start_time_sec,
    )
    for i, seg in enumerate(active):
        if seg.segment_id == current_id and i > 0:
            return active[i - 1]
    return None


def get_next_active_segment(
    segments: List[ExpertSegment],
    current_id: str,
) -> Optional[ExpertSegment]:
    """Return the next non-rejected segment by start time, or None."""
    active = sorted(
        [s for s in segments if s.review_status != ReviewStatus.rejected],
        key=lambda s: s.start_time_sec,
    )
    for i, seg in enumerate(active):
        if seg.segment_id == current_id and i < len(active) - 1:
            return active[i + 1]
    return None


# ---------------------------------------------------------------------------
# List manipulation
# ---------------------------------------------------------------------------

def reassign_point_ids(segments: List[ExpertSegment]) -> List[ExpertSegment]:
    """Sort by start time and reassign P0001, P0002, … in order."""
    sorted_segs = sorted(segments, key=lambda s: s.start_time_sec)
    return [
        seg.model_copy(update={"point_id": f"P{i + 1:04d}"})
        for i, seg in enumerate(sorted_segs)
    ]


def replace_segments_with_merged(
    segments: List[ExpertSegment],
    ids_to_merge: List[str],
    merged: ExpertSegment,
) -> List[ExpertSegment]:
    """
    Remove the segments with the given IDs, insert the merged segment, then
    sort and reassign point IDs.
    """
    remaining = [s for s in segments if s.segment_id not in ids_to_merge]
    remaining.append(merged)
    return reassign_point_ids(remaining)


def compute_source_prediction_ids(seg: ExpertSegment) -> List[str]:
    """Return the effective list of source prediction IDs for a segment."""
    return seg.source_prediction_ids


# ---------------------------------------------------------------------------
# Video clip extraction
# ---------------------------------------------------------------------------

def extract_preview_clip(
    video_path: str | Path,
    start_sec: float,
    end_sec: float,
    output_path: str | Path,
    buffer_sec: float = 3.0,
) -> Optional[str]:
    """
    Extract a short preview clip from [start_sec - buffer, end_sec + buffer].

    Returns the output path string on success, None on failure.
    """
    preview_start = max(0.0, start_sec - buffer_sec)
    preview_end = end_sec + buffer_sec

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    start_frame = int(preview_start * fps)
    end_frame = int(preview_end * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    try:
        for _ in range(end_frame - start_frame):
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
    finally:
        writer.release()
        cap.release()

    return str(out_path) if out_path.exists() else None
