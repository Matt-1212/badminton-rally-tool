"""Postprocessing utilities for rally and game segments."""

from __future__ import annotations

import uuid
from typing import List, Literal, Optional, Tuple

from app.schemas import ExpertGameSegment, ExpertSegment, GamePredictionSegment, ModelSegment

QualityFlag = Literal[
    "normal",
    "too_short",
    "low_confidence",
    "near_previous_segment",
    "possible_false_positive",
]


# ---------------------------------------------------------------------------
# Generic helpers (work on (start, end) tuples)
# ---------------------------------------------------------------------------

def sort_windows(windows: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    return sorted(windows, key=lambda x: x[0])


def merge_overlapping(
    windows: List[Tuple[float, float]],
    gap_sec: float = 0.0,
) -> List[Tuple[float, float]]:
    """Merge windows that overlap or are within gap_sec of each other."""
    if not windows:
        return []
    sorted_w = sort_windows(windows)
    merged = [sorted_w[0]]
    for start, end in sorted_w[1:]:
        ps, pe = merged[-1]
        if start - pe <= gap_sec:
            merged[-1] = (ps, max(pe, end))
        else:
            merged.append((start, end))
    return merged


def enforce_min_gap(
    windows: List[Tuple[float, float]],
    min_gap_sec: float,
) -> List[Tuple[float, float]]:
    """Merge consecutive windows whose gap is strictly less than min_gap_sec."""
    if not windows or min_gap_sec <= 0:
        return windows
    merged = [windows[0]]
    for s, e in windows[1:]:
        ps, pe = merged[-1]
        if s - pe < min_gap_sec:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def auto_merge_fragments(
    windows: List[Tuple[float, float]],
    fragment_merge_gap_sec: float = 2.5,
    short_fragment_sec: float = 5.0,
    short_fragment_merge_gap_sec: float = 4.0,
) -> List[Tuple[float, float]]:
    """
    Aggressively merge windows that are likely fragments of the same rally.

    Merge rules (applied greedily left-to-right after sorting):
    1. Gap between adjacent windows <= fragment_merge_gap_sec → merge.
    2. Both adjacent windows are short (<= short_fragment_sec) AND
       gap <= short_fragment_merge_gap_sec → merge.
    """
    if not windows:
        return []
    sorted_w = sort_windows(windows)
    # Use mutable lists so we can extend end in place
    result: List[List[float]] = [[sorted_w[0][0], sorted_w[0][1]]]

    for s, e in sorted_w[1:]:
        prev_s, prev_e = result[-1]
        prev_dur = prev_e - prev_s
        cur_dur = e - s
        gap = s - prev_e

        should_merge = gap <= fragment_merge_gap_sec or (
            prev_dur <= short_fragment_sec
            and cur_dur <= short_fragment_sec
            and gap <= short_fragment_merge_gap_sec
        )

        if should_merge:
            result[-1][1] = max(prev_e, e)
        else:
            result.append([s, e])

    return [(float(r[0]), float(r[1])) for r in result]


def remove_short(
    windows: List[Tuple[float, float]],
    min_sec: float,
) -> List[Tuple[float, float]]:
    return [(s, e) for s, e in windows if (e - s) >= min_sec]


def clip_to_duration(
    windows: List[Tuple[float, float]],
    duration_sec: float,
) -> List[Tuple[float, float]]:
    result = []
    for s, e in windows:
        s = max(0.0, s)
        e = min(duration_sec, e)
        if e > s:
            result.append((s, e))
    return result


def assign_point_ids(windows: List[Tuple[float, float]]) -> List[str]:
    return [f"P{i + 1:04d}" for i in range(len(windows))]


def compute_break_durations(
    windows: List[Tuple[float, float]],
    video_duration: float,
) -> List[Tuple[float, float]]:
    """Return (break_before_sec, break_after_sec) for each window."""
    result = []
    for i, (s, e) in enumerate(windows):
        break_before = s if i == 0 else s - windows[i - 1][1]
        break_after = (
            video_duration - e
            if i == len(windows) - 1
            else windows[i + 1][0] - e
        )
        result.append((max(0.0, break_before), max(0.0, break_after)))
    return result


# ---------------------------------------------------------------------------
# Quality flag
# ---------------------------------------------------------------------------

def compute_quality_flag(
    seg: ModelSegment | ExpertSegment,
    prev_end_sec: Optional[float],
    min_rally_sec: float = 4.0,
    min_gap_sec: float = 5.0,
    low_confidence_thresh: float = 0.4,
) -> QualityFlag:
    duration = seg.end_time_sec - seg.start_time_sec
    confidence = getattr(seg, "confidence", 1.0)

    if duration < min_rally_sec and confidence < low_confidence_thresh:
        return "possible_false_positive"
    if duration < min_rally_sec:
        return "too_short"
    if confidence < low_confidence_thresh:
        return "low_confidence"
    if prev_end_sec is not None and (seg.start_time_sec - prev_end_sec) < min_gap_sec:
        return "near_previous_segment"
    return "normal"


def compute_quality_flags(
    segments: List[ModelSegment] | List[ExpertSegment],
    min_rally_sec: float = 4.0,
    min_gap_sec: float = 5.0,
    low_confidence_thresh: float = 0.4,
) -> List[QualityFlag]:
    flags: List[QualityFlag] = []
    prev_end: Optional[float] = None
    for seg in segments:
        flags.append(
            compute_quality_flag(
                seg, prev_end, min_rally_sec, min_gap_sec, low_confidence_thresh
            )
        )
        prev_end = seg.end_time_sec
    return flags


# ---------------------------------------------------------------------------
# High-level processors
# ---------------------------------------------------------------------------

def postprocess_model_segments(
    segments: List[ModelSegment],
    duration_sec: float,
    min_rally_sec: float = 4.0,
    merge_gap_sec: float = 0.5,
    min_gap_between_rallies_sec: float = 5.0,
    do_auto_merge_fragments: bool = True,
    fragment_merge_gap_sec: float = 2.5,
    short_fragment_sec: float = 5.0,
    short_fragment_merge_gap_sec: float = 4.0,
) -> List[ModelSegment]:
    """
    Full pipeline:
    sort → clip → merge overlapping → auto-merge fragments →
    enforce min gap → remove short → clip → reassign IDs.
    """
    windows = [(s.start_time_sec, s.end_time_sec) for s in segments]
    conf_map = {(s.start_time_sec, s.end_time_sec): s.confidence for s in segments}
    id_map = {(s.start_time_sec, s.end_time_sec): s.segment_id for s in segments}

    windows = sort_windows(windows)
    windows = clip_to_duration(windows, duration_sec)
    windows = merge_overlapping(windows, gap_sec=merge_gap_sec)
    if do_auto_merge_fragments:
        windows = auto_merge_fragments(
            windows, fragment_merge_gap_sec, short_fragment_sec, short_fragment_merge_gap_sec
        )
    windows = enforce_min_gap(windows, min_gap_between_rallies_sec)
    windows = remove_short(windows, min_rally_sec)
    windows = clip_to_duration(windows, duration_sec)
    ids = assign_point_ids(windows)

    import uuid as _uuid
    result = []
    for pid, (s, e) in zip(ids, windows):
        conf = conf_map.get((s, e), 0.5)
        seg_id = id_map.get((s, e), str(_uuid.uuid4()))
        dur = round(e - s, 3)
        result.append(
            ModelSegment(
                segment_id=seg_id,
                point_id=pid,
                start_time_sec=round(s, 3),
                end_time_sec=round(e, 3),
                duration_sec=dur,
                confidence=round(conf, 4),
            )
        )
    return result


def postprocess_expert_segments(
    segments: List[ExpertSegment],
    duration_sec: float,
    min_rally_sec: float = 4.0,
) -> List[ExpertSegment]:
    """Sort and clip expert segments, reassign point IDs preserving metadata."""
    sorted_segs = sorted(segments, key=lambda s: s.start_time_sec)
    result = []
    idx = 1
    for seg in sorted_segs:
        s = max(0.0, seg.start_time_sec)
        e = min(duration_sec, seg.end_time_sec)
        if e - s < min_rally_sec:
            continue
        dur = round(e - s, 3)
        result.append(
            seg.model_copy(
                update={
                    "point_id": f"P{idx:04d}",
                    "start_time_sec": round(s, 3),
                    "end_time_sec": round(e, 3),
                    "duration_sec": dur,
                }
            )
        )
        idx += 1
    return result


# ---------------------------------------------------------------------------
# Game-level postprocessing
# ---------------------------------------------------------------------------

def postprocess_game_predictions(
    games: List[GamePredictionSegment],
    duration_sec: float,
    min_game_duration_sec: float = 300.0,
    merge_gap_sec: float = 90.0,
    max_games: int = 3,
) -> List[GamePredictionSegment]:
    """
    Full pipeline for game candidate segments:
    sort → clip → merge nearby → remove short → keep top N → reassign IDs.
    """
    if not games:
        return []

    windows = [(g.start_time_sec, g.end_time_sec) for g in games]
    conf_map = {(g.start_time_sec, g.end_time_sec): g.confidence for g in games}
    id_map = {(g.start_time_sec, g.end_time_sec): g.segment_id for g in games}

    windows = sort_windows(windows)
    windows = clip_to_duration(windows, duration_sec)
    windows = merge_overlapping(windows, gap_sec=merge_gap_sec)
    windows = [(s, e) for s, e in windows if e - s >= min_game_duration_sec]

    # Keep at most max_games by duration then re-sort chronologically
    if len(windows) > max_games:
        top = sorted(windows, key=lambda w: w[1] - w[0], reverse=True)[:max_games]
        windows = sorted(top, key=lambda w: w[0])

    result: List[GamePredictionSegment] = []
    for game_id, (s, e) in enumerate(windows, start=1):
        conf = conf_map.get((s, e), 0.5)
        seg_id = id_map.get((s, e), str(uuid.uuid4()))
        dur = round(e - s, 3)
        result.append(
            GamePredictionSegment(
                game_id=game_id,
                segment_id=seg_id,
                start_time_sec=round(s, 3),
                end_time_sec=round(e, 3),
                duration_sec=dur,
                confidence=round(conf, 4),
            )
        )
    return result


def postprocess_expert_game_segments(
    games: List[ExpertGameSegment],
    duration_sec: float,
) -> List[ExpertGameSegment]:
    """Sort and clip expert game segments, reassign game IDs preserving metadata."""
    sorted_games = sorted(games, key=lambda g: g.start_time_sec)
    result = []
    game_id = 1
    for game in sorted_games:
        s = max(0.0, game.start_time_sec)
        e = min(duration_sec, game.end_time_sec)
        if e <= s:
            continue
        dur = round(e - s, 3)
        result.append(
            game.model_copy(
                update={
                    "game_id": game_id,
                    "start_time_sec": round(s, 3),
                    "end_time_sec": round(e, 3),
                    "duration_sec": dur,
                }
            )
        )
        game_id += 1
    return result


def reassign_point_ids_in_game(
    points: list,
    game_id: int,
) -> list:
    """Reassign sequential point_id integers for all points belonging to game_id."""
    in_game = sorted(
        [p for p in points if p.game_id == game_id],
        key=lambda p: p.start_time_sec,
    )
    others = [p for p in points if p.game_id != game_id]
    for i, pt in enumerate(in_game):
        in_game[i] = pt.model_copy(update={"point_id": i + 1})
    return others + in_game
