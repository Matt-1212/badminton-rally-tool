#!/usr/bin/env python3
"""
Analyze a badminton match video: detect game boundaries and prepare for review.

Stage 1.5 primary workflow — game boundary detection + manual point labeling.

Primary usage (YouTube URL):
    python3 scripts/analyze_video.py --youtube-url "https://www.youtube.com/watch?v=..."

Re-analysis flags:
    --force-predict      Re-run game detector; backs up old game_predictions.json first.
                         Does NOT reset expert_game_labels.json (prints a warning).

    --reset-labels       Re-initialize expert_game_labels.json from new game predictions.
                         Backs up old expert_game_labels.json first.

    --reset-point-labels Reset expert_point_labels.json (wipes manually entered points).
                         Requires explicit flag — never wiped silently.
                         Backs up old expert_point_labels.json first.

    --local-video PATH   [DEV/INTERNAL ONLY] Accept a local video file instead of a
                         YouTube URL. Not the standard product workflow — use only for
                         offline development or testing without internet access.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import load_config
from app.downloader import accept_local_video, download_youtube
from app.game_detector.baseline import BaselineGameDetector
from app.schemas import SourceType, VideoMetadata
from app.storage import (
    backup_project_files,
    ensure_project,
    init_empty_expert_point_labels,
    init_expert_game_labels_from_predictions,
    load_game_predictions,
    project_exists,
    save_analysis_state,
    save_game_predictions,
    save_video_metadata,
)
from app.video_utils import get_video_info


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze a badminton match video (game boundary detection)."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--youtube-url", help="YouTube URL of a full match video (primary workflow)")
    source.add_argument(
        "--local-video",
        help=(
            "[DEV/INTERNAL ONLY] Path to a local video file. "
            "Not the standard product workflow — use --youtube-url instead."
        ),
    )
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--force-predict",
        action="store_true",
        help="Re-run game detector; backs up old game_predictions.json first.",
    )
    parser.add_argument(
        "--reset-labels",
        action="store_true",
        help=(
            "Re-initialize expert_game_labels.json from predictions; "
            "backs up old game labels first."
        ),
    )
    parser.add_argument(
        "--reset-point-labels",
        action="store_true",
        help=(
            "Reset expert_point_labels.json (wipes manually entered point labels). "
            "Requires explicit flag — never wiped silently."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # ---- 1. Obtain video file ----
    if args.local_video:
        print(
            "WARNING: --local-video is for internal development only and is not the "
            "standard product workflow. Use --youtube-url for normal annotation projects."
        )

    if args.youtube_url:
        print(f"[1/6] Downloading YouTube video: {args.youtube_url}")
        video_path, yt_info = download_youtube(
            url=args.youtube_url,
            videos_dir=cfg.paths.videos_dir,
            force=args.force_download,
            height=cfg.downloader.restrict_resolution_height,
        )
        video_id = Path(video_path).stem
        title = yt_info.get("title", video_id) if yt_info else video_id
        source_type = SourceType.youtube
        source_url = args.youtube_url
        print(f"    Video saved: {video_path}")
    else:
        print(f"[1/6] Loading local video: {args.local_video}")
        video_path, video_id = accept_local_video(args.local_video)
        title = video_id
        source_type = SourceType.local
        source_url = str(video_path)
        print(f"    Video path: {video_path}")

    # ---- 2. Extract metadata ----
    print("[2/6] Extracting video metadata...")
    info = get_video_info(video_path)
    now = datetime.utcnow()
    metadata = VideoMetadata(
        video_id=video_id,
        source_type=source_type,
        source_url=source_url,
        title=title,
        duration_sec=info["duration_sec"],
        fps=info["fps"],
        width=info["width"],
        height=info["height"],
        local_video_path=str(video_path),
        created_at=now,
        updated_at=now,
    )
    print(
        f"    Duration: {info['duration_sec']:.1f}s  |  "
        f"{info['fps']:.2f} fps  |  {info['width']}x{info['height']}"
    )

    # ---- 3. Create project folder ----
    print("[3/6] Creating project folder...")
    proj_path = ensure_project(cfg.paths.projects_dir, video_id)
    save_video_metadata(cfg.paths.projects_dir, metadata)
    print(f"    Project: {proj_path}")

    # ---- 4. Run or load game detector ----
    pred_path = proj_path / "game_predictions.json"
    backup_path: str | None = None
    reset_happened = False

    if pred_path.exists() and not args.force_predict:
        print(
            "[4/6] Game predictions already exist — loading "
            "(use --force-predict to re-run detector)."
        )
        predictions = load_game_predictions(cfg.paths.projects_dir, video_id)
    else:
        if pred_path.exists() and args.force_predict:
            print("[4/6] Backing up existing game predictions...")
            backup_path = backup_project_files(cfg.paths.projects_dir, video_id)
            print(f"    Backup: {backup_path}")
        print("[4/6] Running game boundary detector (this may take a while)...")
        detector = BaselineGameDetector(cfg.game_detector)
        predictions = detector.predict_games(video_path, metadata)
        print(f"    Detected {len(predictions.games)} candidate game(s).")

    # ---- 5. Save game predictions ----
    print("[5/6] Saving game predictions...")
    save_game_predictions(cfg.paths.projects_dir, predictions)

    # ---- 6. Initialize or reset game labels and point labels ----
    game_labels_path = proj_path / "expert_game_labels.json"

    if args.reset_labels:
        print("[6/6] Resetting game labels from new predictions...")
        game_labels = init_expert_game_labels_from_predictions(
            cfg.paths.projects_dir, predictions, overwrite=True, backup=True
        )
        reset_happened = True
        print(f"    Game labels reset: {len(game_labels.games)} game(s) (all pending).")
    elif game_labels_path.exists() and not args.force_predict:
        print("[6/6] Game labels already exist — preserving existing review progress.")
        game_labels = init_expert_game_labels_from_predictions(
            cfg.paths.projects_dir, predictions, overwrite=False
        )
    else:
        if game_labels_path.exists() and args.force_predict and not args.reset_labels:
            print(
                "[6/6] WARNING: game_predictions.json was regenerated, but existing "
                "expert_game_labels.json was preserved.\n"
                "      Use --reset-labels to reinitialize game labels from new predictions."
            )
        game_labels = init_expert_game_labels_from_predictions(
            cfg.paths.projects_dir, predictions, overwrite=False
        )
        print(f"    Game labels: {len(game_labels.games)} game(s).")

    # ---- Initialize point labels (never wiped unless explicitly requested) ----
    point_labels_path = proj_path / "expert_point_labels.json"
    point_labels_reset = False

    if args.reset_point_labels:
        print("    Resetting expert_point_labels.json (--reset-point-labels)...")
        init_empty_expert_point_labels(
            cfg.paths.projects_dir, video_id, overwrite=True, backup=True
        )
        point_labels_reset = True
        print("    Point labels reset to empty.")
    else:
        init_empty_expert_point_labels(
            cfg.paths.projects_dir, video_id, overwrite=False
        )
        if point_labels_path.exists():
            print("    expert_point_labels.json preserved (use --reset-point-labels to wipe).")
        else:
            print("    expert_point_labels.json initialized (empty).")

    # ---- Save analysis state ----
    save_analysis_state(
        cfg.paths.projects_dir,
        video_id,
        {
            "last_analyzed_at": datetime.utcnow().isoformat(),
            "model_version": predictions.model_version,
            "predictions_generated_at": predictions.generated_at.isoformat(),
            "game_labels_initialized_at": datetime.utcnow().isoformat(),
            "reset_from_predictions": reset_happened,
            "point_labels_reset": point_labels_reset,
            "backup_path": backup_path,
        },
    )

    print("\n✓ Analysis complete.")
    print(f"  Project folder : {proj_path}")
    print(f"  Games detected : {len(predictions.games)}")
    if reset_happened:
        print("  ⚠ Game labels were reset. All games are now pending.")
    if point_labels_reset:
        print("  ⚠ Point labels were wiped and reset to empty.")
    print(f"\nNext step: streamlit run gui/streamlit_app.py")


if __name__ == "__main__":
    main()
