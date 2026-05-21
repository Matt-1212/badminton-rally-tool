#!/usr/bin/env python3
"""
Validate expert annotation files for all projects before ML training.

Usage:
  python3 scripts/validate_annotations.py --all-projects
  python3 scripts/validate_annotations.py --project-id VIDEO_ID

Outputs:
  outputs/data_audit/annotation_audit_report.md
  outputs/data_audit/annotation_audit_summary.json

This script is read-only: it never modifies any data file.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.storage import list_projects

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

AUDIT_DIR = ROOT / "outputs" / "data_audit"

# Thresholds
MIN_GAMES = 2
MIN_POINTS = 30
MIN_POINT_DURATION_SEC = 1.0
MAX_POINT_DURATION_SEC = 90.0
MIN_GAME_DURATION_SEC = 30.0


# ---------------------------------------------------------------------------
# JSON loaders (raw, to avoid schema dependency for smoke_test / legacy projects)
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        logger.warning(f"Could not parse {path}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Per-project validation
# ---------------------------------------------------------------------------

def validate_project(video_id: str, projects_dir: Path, videos_dir: Path) -> Dict[str, Any]:
    """
    Validate one project's annotation files.

    Returns a dict with:
      - video_id
      - errors: List[str]  (critical — block training)
      - warnings: List[str]  (non-critical — continue with caution)
      - game_count: int
      - point_count: int
      - training_ready: bool
    """
    proj_dir = projects_dir / video_id
    errors: List[str] = []
    warnings: List[str] = []

    # --- file existence ---
    meta_path = proj_dir / "video_metadata.json"
    game_path = proj_dir / "expert_game_labels.json"
    point_path = proj_dir / "expert_point_labels.json"
    video_path = videos_dir / f"{video_id}.mp4"

    if not meta_path.exists():
        errors.append("video_metadata.json is missing")

    game_data = _load_json(game_path)
    if game_data is None:
        errors.append("expert_game_labels.json is missing or unreadable")

    point_data = _load_json(point_path)
    if point_data is None:
        errors.append("expert_point_labels.json is missing or unreadable")

    if not video_path.exists():
        warnings.append(f"Cached video not found: {video_path}")

    if errors:
        return {
            "video_id": video_id,
            "errors": errors,
            "warnings": warnings,
            "game_count": 0,
            "point_count": 0,
            "training_ready": False,
        }

    # --- parse game labels ---
    POSITIVE_STATUSES = {"accepted", "edited", "added"}
    games = game_data.get("games", [])
    active_games = [g for g in games if g.get("review_status") in POSITIVE_STATUSES]
    game_count = len(active_games)

    game_intervals: Dict[int, Tuple[float, float]] = {}
    for g in active_games:
        gid = g.get("game_id")
        s = g.get("start_time_sec")
        e = g.get("end_time_sec")
        if s is None or e is None:
            errors.append(f"Game {gid}: missing start_time_sec or end_time_sec")
            continue
        if e <= s:
            errors.append(
                f"Game {gid}: end_time_sec ({e}) <= start_time_sec ({s})"
            )
            continue
        if e - s < MIN_GAME_DURATION_SEC:
            warnings.append(
                f"Game {gid}: very short ({e - s:.1f}s < {MIN_GAME_DURATION_SEC}s)"
            )
        if gid is not None:
            game_intervals[gid] = (s, e)

    if game_count < MIN_GAMES:
        errors.append(
            f"Only {game_count} accepted/edited/added game(s); need ≥ {MIN_GAMES}"
        )

    # --- parse point labels ---
    points = point_data.get("points", [])
    active_points = [p for p in points if p.get("review_status") in POSITIVE_STATUSES]
    point_count = len(active_points)

    if point_count < MIN_POINTS:
        errors.append(
            f"Only {point_count} accepted/edited/added point(s); need ≥ {MIN_POINTS}"
        )

    # --- validate individual points ---
    valid_game_ids = set(game_intervals.keys())
    point_segments_by_game: Dict[int, List[Tuple[float, float]]] = {}

    for p in active_points:
        pid = p.get("point_id", "?")
        gid = p.get("game_id")
        s = p.get("start_time_sec")
        e = p.get("end_time_sec")

        if s is None or e is None:
            errors.append(f"Point {pid}: missing start_time_sec or end_time_sec")
            continue

        if e <= s:
            errors.append(
                f"Point {pid} (game {gid}): end_time_sec ({e}) <= start_time_sec ({s})"
            )
            continue

        duration = e - s
        if duration < MIN_POINT_DURATION_SEC:
            warnings.append(
                f"Point {pid} (game {gid}): very short duration {duration:.2f}s < {MIN_POINT_DURATION_SEC}s"
            )
        if duration > MAX_POINT_DURATION_SEC:
            warnings.append(
                f"Point {pid} (game {gid}): very long duration {duration:.1f}s > {MAX_POINT_DURATION_SEC}s"
            )

        if gid not in valid_game_ids:
            errors.append(
                f"Point {pid}: game_id={gid} does not match any accepted game"
            )
            continue

        g_start, g_end = game_intervals[gid]
        if s < g_start - 1.0 or e > g_end + 1.0:
            warnings.append(
                f"Point {pid} (game {gid}): [{s:.1f}–{e:.1f}] partially outside game "
                f"boundary [{g_start:.1f}–{g_end:.1f}]"
            )

        point_segments_by_game.setdefault(gid, []).append((s, e))

    # --- overlap check per game ---
    for gid, segs in point_segments_by_game.items():
        segs_sorted = sorted(segs, key=lambda x: x[0])
        for i in range(len(segs_sorted) - 1):
            a_s, a_e = segs_sorted[i]
            b_s, b_e = segs_sorted[i + 1]
            if b_s < a_e - 0.1:
                warnings.append(
                    f"Game {gid}: overlapping points "
                    f"[{a_s:.1f}–{a_e:.1f}] and [{b_s:.1f}–{b_e:.1f}]"
                )

    training_ready = len(errors) == 0

    return {
        "video_id": video_id,
        "errors": errors,
        "warnings": warnings,
        "game_count": game_count,
        "point_count": point_count,
        "training_ready": training_ready,
    }


# ---------------------------------------------------------------------------
# Multi-project aggregate
# ---------------------------------------------------------------------------

def validate_all(
    video_ids: List[str],
    projects_dir: Path,
    videos_dir: Path,
) -> Dict[str, Any]:
    results = []
    for vid in video_ids:
        r = validate_project(vid, projects_dir, videos_dir)
        results.append(r)

    total_games = sum(r["game_count"] for r in results)
    total_points = sum(r["point_count"] for r in results)
    ready_projects = [r for r in results if r["training_ready"]]
    n_ready = len(ready_projects)

    # Overall training recommendation
    if n_ready >= 2:
        recommendation = "train"
        recommendation_reason = (
            f"{n_ready} projects are training-ready. "
            "Run training with --all-projects and LOVO evaluation."
        )
    elif n_ready == 1:
        recommendation = "annotate_more"
        recommendation_reason = (
            "Only 1 training-ready project found. "
            "LOVO evaluation requires ≥2 projects. "
            "Annotate another video and re-validate."
        )
    else:
        recommendation = "fix_errors"
        recommendation_reason = (
            "No training-ready projects found. "
            "Fix critical errors listed above before training."
        )

    return {
        "generated_at": datetime.utcnow().isoformat(),
        "total_projects": len(results),
        "training_ready_projects": n_ready,
        "total_game_labels": total_games,
        "total_point_labels": total_points,
        "recommendation": recommendation,
        "recommendation_reason": recommendation_reason,
        "projects": results,
    }


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

def write_markdown_report(summary: Dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Annotation Audit Report",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "## Overview",
        "",
        f"| Field | Value |",
        f"|-------|-------|",
        f"| Total projects | {summary['total_projects']} |",
        f"| Training-ready projects | {summary['training_ready_projects']} |",
        f"| Total game labels | {summary['total_game_labels']} |",
        f"| Total point labels | {summary['total_point_labels']} |",
        "",
        "## Recommendation",
        "",
        f"**{summary['recommendation'].upper()}** — {summary['recommendation_reason']}",
        "",
    ]

    for r in summary["projects"]:
        status = "✅ Training-ready" if r["training_ready"] else "❌ NOT training-ready"
        lines += [
            f"## Project: `{r['video_id']}` — {status}",
            "",
            f"- Game labels (accepted/edited/added): **{r['game_count']}**",
            f"- Point labels (accepted/edited/added): **{r['point_count']}**",
            "",
        ]
        if r["errors"]:
            lines.append("### Critical Errors (must fix before training)")
            lines.append("")
            for e in r["errors"]:
                lines.append(f"- ❌ {e}")
            lines.append("")
        if r["warnings"]:
            lines.append("### Warnings (training can proceed, but review)")
            lines.append("")
            for w in r["warnings"]:
                lines.append(f"- ⚠️  {w}")
            lines.append("")
        if not r["errors"] and not r["warnings"]:
            lines.append("No issues found.\n")

    lines += [
        "---",
        "",
        "## Files That Must Never Be Deleted",
        "",
        "- `data/projects/{video_id}/expert_game_labels.json`",
        "- `data/projects/{video_id}/expert_point_labels.json`",
        "- `data/projects/{video_id}/exports/training_manifest.csv`",
        "- `data/projects/{video_id}/backups/`",
        "",
    ]

    out_path.write_text("\n".join(lines))
    logger.info(f"Report written to {out_path}")


def write_json_summary(summary: Dict[str, Any], out_path: Path) -> None:
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    logger.info(f"JSON summary written to {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Validate expert annotation files before ML training (read-only)"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all-projects", action="store_true")
    group.add_argument("--project-id", help="Single video ID to validate")
    parser.add_argument(
        "--projects-dir",
        default=str(ROOT / "data" / "projects"),
        help="Path to projects directory",
    )
    parser.add_argument(
        "--videos-dir",
        default=str(ROOT / "data" / "videos"),
        help="Path to videos directory",
    )
    parser.add_argument(
        "--output-dir",
        default=str(AUDIT_DIR),
        help="Directory for audit report outputs",
    )
    args = parser.parse_args()

    projects_dir = Path(args.projects_dir)
    videos_dir = Path(args.videos_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.all_projects:
        video_ids = list_projects(str(projects_dir))
    else:
        video_ids = [args.project_id]

    if not video_ids:
        print("No projects found.")
        sys.exit(1)

    print(f"Validating {len(video_ids)} project(s)…")
    summary = validate_all(video_ids, projects_dir, videos_dir)

    report_path = out_dir / "annotation_audit_report.md"
    json_path = out_dir / "annotation_audit_summary.json"
    write_markdown_report(summary, report_path)
    write_json_summary(summary, json_path)

    # Print summary to stdout
    print(f"\n{'='*60}")
    print(f"Projects scanned   : {summary['total_projects']}")
    print(f"Training-ready     : {summary['training_ready_projects']}")
    print(f"Total game labels  : {summary['total_game_labels']}")
    print(f"Total point labels : {summary['total_point_labels']}")
    print(f"\nRecommendation: {summary['recommendation'].upper()}")
    print(f"  {summary['recommendation_reason']}")
    print(f"\nReport : {report_path}")
    print(f"Summary: {json_path}")
    print(f"{'='*60}")

    for r in summary["projects"]:
        tag = "✅" if r["training_ready"] else "❌"
        print(f"\n{tag} {r['video_id']}: {r['game_count']} games, {r['point_count']} points")
        for e in r["errors"]:
            print(f"    ERROR: {e}")
        for w in r["warnings"][:3]:
            print(f"    WARN : {w}")
        if len(r["warnings"]) > 3:
            print(f"    ... {len(r['warnings']) - 3} more warnings (see report)")

    # Exit non-zero if no training-ready projects
    if summary["training_ready_projects"] == 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
