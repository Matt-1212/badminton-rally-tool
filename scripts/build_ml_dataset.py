#!/usr/bin/env python3
"""
Build ML dataset (game_windows.csv + point_windows.csv) from expert labels.

Usage:
  python3 scripts/build_ml_dataset.py --project-id VIDEO_ID --config configs/ml_default.yaml
  python3 scripts/build_ml_dataset.py --all-projects --config configs/ml_default.yaml

⚠  WARNING: Only one annotated video available. This run validates the pipeline
   but cannot prove generalization to new videos.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_ml_config
from app.storage import list_projects
from app.ml.dataset_builder import build_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_ONE_VIDEO_WARNING = (
    "\n⚠  Only one annotated video was found. This run can validate the training "
    "pipeline, but it cannot prove generalization. Please annotate more videos "
    "for reliable evaluation.\n"
)


def main():
    parser = argparse.ArgumentParser(description="Build ML windowed dataset from expert labels")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--project-id", help="Single video ID to process")
    group.add_argument("--all-projects", action="store_true", help="Process all existing projects")
    parser.add_argument("--config", default="configs/ml_default.yaml", help="ML config YAML path")
    args = parser.parse_args()

    cfg = load_ml_config(ROOT / args.config)
    projects_dir = str(ROOT / cfg.paths.projects_dir)
    videos_dir = str(ROOT / "data" / "videos")

    if args.all_projects:
        video_ids = list_projects(projects_dir)
    else:
        video_ids = [args.project_id]

    if not video_ids:
        print("No projects found.")
        sys.exit(1)

    if len(video_ids) == 1:
        print(_ONE_VIDEO_WARNING)

    summaries = []
    for vid in video_ids:
        print(f"\n--- Building dataset for {vid} ---")
        try:
            summary = build_dataset(vid, projects_dir, videos_dir, cfg, all_video_ids=video_ids)
            summaries.append(summary)
            print(f"  Game windows  : {summary['total_game_windows']}"
                  f"  (game={summary['game_windows_count']}, non_game={summary['non_game_windows_count']})")
            print(f"  Point windows : {summary['total_point_windows']}"
                  f"  (point={summary['point_windows_count']}, break={summary['break_windows_count']})")
            for w in summary.get("warnings", []):
                print(f"  ⚠  {w}")
        except Exception as exc:
            logger.error(f"Failed for {vid}: {exc}", exc_info=True)

    print(f"\nDone. Processed {len(summaries)}/{len(video_ids)} projects.")


if __name__ == "__main__":
    main()
