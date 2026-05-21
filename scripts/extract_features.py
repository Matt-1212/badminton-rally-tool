#!/usr/bin/env python3
"""
Extract clip-level features from video windows and save to feature cache.

Usage:
  python3 scripts/extract_features.py --project-id VIDEO_ID --task point_break --config configs/ml_default.yaml
  python3 scripts/extract_features.py --project-id VIDEO_ID --task game_non_game --config configs/ml_default.yaml
  python3 scripts/extract_features.py --all-projects --task game_non_game --config configs/ml_gpu.yaml
  python3 scripts/extract_features.py --all-projects --task point_break   --config configs/ml_gpu.yaml

Supports backbone: auto, fallback_opencv_motion, fallback_frame_cnn, videomaev2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_ml_config
from app.ml.dataset_builder import build_game_windows, build_point_windows
from app.ml.feature_extractor import get_extractor, CachedExtractor
from app.storage import list_projects

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def extract_for_project(
    video_id: str,
    task: str,
    projects_dir: str,
    videos_dir: str,
    backbone: str,
    cfg,
    *,
    force: bool = False,
) -> bool:
    """
    Extract features for one project+task, skipping if already cached (unless force).
    Returns True on success, False on failure.
    """
    try:
        if task == "game_non_game":
            windows_df = build_game_windows(video_id, projects_dir, videos_dir, cfg)
        else:
            windows_df = build_point_windows(video_id, projects_dir, videos_dir, cfg)

        if len(windows_df) == 0:
            logger.warning(f"{video_id}: No windows found. Run build_ml_dataset.py first.")
            return False

        cache_dir = (
            Path(projects_dir) / video_id / "ml_dataset" / "feature_cache" / backbone
        )
        feat_path = cache_dir / f"{task}_features.npy"

        if feat_path.exists() and not force:
            existing = np.load(str(feat_path))
            if existing.shape[0] == len(windows_df):
                print(f"  {video_id}: cache hit ({existing.shape}) — skipping")
                return True
            else:
                logger.warning(
                    f"{video_id}: cache shape {existing.shape[0]} != {len(windows_df)} windows — re-extracting"
                )

        print(f"  {video_id}: extracting {len(windows_df)} windows…")
        extractor = get_extractor(
            backbone=backbone, device=cfg.ml.device, cache_dir=str(cache_dir)
        )
        print(f"  Extractor: {extractor.name}  output_dim={extractor.output_dim}")

        if isinstance(extractor, CachedExtractor):
            features = extractor.extract_dataframe(
                windows_df, n_frames=cfg.ml.frame_sample_count, video_id=video_id
            )
        else:
            features = np.array([
                extractor.extract_clip_features(
                    row["video_path"], row["start_time_sec"], row["end_time_sec"],
                    n_frames=cfg.ml.frame_sample_count,
                )
                for _, row in windows_df.iterrows()
            ], dtype=np.float32)

        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(feat_path), features)
        print(f"  {video_id}: saved {feat_path.name}  shape={features.shape}")
        return True

    except Exception as exc:
        logger.error(f"{video_id}: extraction failed — {exc}", exc_info=True)
        return False


def main():
    parser = argparse.ArgumentParser(description="Extract video clip features to cache")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--project-id", nargs="+", metavar="VIDEO_ID", help="One or more video IDs")
    group.add_argument("--all-projects", action="store_true", help="Process all projects")
    parser.add_argument(
        "--task",
        required=True,
        choices=["game_non_game", "point_break"],
        help="Which windows to extract features for",
    )
    parser.add_argument("--config", default="configs/ml_default.yaml")
    parser.add_argument("--backbone", default=None, help="Override feature_backbone in config")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract even if valid cache already exists",
    )
    args = parser.parse_args()

    cfg = load_ml_config(ROOT / args.config)
    projects_dir = str(ROOT / cfg.paths.projects_dir)
    videos_dir = str(ROOT / "data" / "videos")
    backbone = args.backbone or cfg.ml.feature_backbone

    if args.all_projects:
        all_ids = list_projects(projects_dir)
        # Only process projects that have expert_game_labels.json
        video_ids = [
            vid for vid in all_ids
            if (Path(projects_dir) / vid / "expert_game_labels.json").exists()
        ]
        skipped = [v for v in all_ids if v not in video_ids]
        if skipped:
            print(f"Skipping projects with no expert_game_labels.json: {skipped}")
    else:
        video_ids = args.project_id

    if not video_ids:
        print("No annotated projects found.")
        sys.exit(1)

    print(f"Backbone : {backbone}")
    print(f"Task     : {args.task}")
    print(f"Projects : {video_ids}")
    print(f"Device   : {cfg.ml.device}")

    successes = 0
    for vid in video_ids:
        print(f"\n--- {vid} ---")
        ok = extract_for_project(
            vid, args.task, projects_dir, videos_dir, backbone, cfg,
            force=args.force,
        )
        if ok:
            successes += 1

    print(f"\nDone. {successes}/{len(video_ids)} project(s) extracted successfully.")
    if successes < len(video_ids):
        sys.exit(1)


if __name__ == "__main__":
    main()
