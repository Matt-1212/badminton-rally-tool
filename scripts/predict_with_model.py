#!/usr/bin/env python3
"""
Apply a trained model to generate predictions for a project or a new YouTube video.

Usage:
  python3 scripts/predict_with_model.py --run-dir outputs/ml_runs/RUN_ID --project-id VIDEO_ID
  python3 scripts/predict_with_model.py --run-dir outputs/ml_runs/RUN_ID --youtube-url "URL"

Outputs to: data/projects/{video_id}/ml_predictions/
Expert labels are NEVER overwritten.

⚠  Predictions are candidates only. Review them in the GUI before accepting.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_ml_config
from app.ml.predict import predict_on_project
from app.ml.train import load_model_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Run model prediction on a project or YouTube video")
    parser.add_argument("--run-dir", required=True, help="Path to trained run directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--project-id", help="Existing project video ID")
    group.add_argument("--youtube-url", help="YouTube URL (will download + create project if needed)")
    parser.add_argument("--config", default="configs/ml_default.yaml")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"Run dir not found: {run_dir}")
        sys.exit(1)

    cfg = load_ml_config(ROOT / args.config)
    projects_dir = str(ROOT / cfg.paths.projects_dir)
    videos_dir = str(ROOT / "data" / "videos")

    # Determine video_id
    video_id = args.project_id
    if args.youtube_url:
        print("Downloading YouTube video and setting up project…")
        import subprocess
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "analyze_video.py"),
                "--youtube-url", args.youtube_url,
            ],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        if result.returncode != 0:
            print("Video analysis failed:")
            print(result.stderr)
            sys.exit(1)
        # Extract video_id from output
        for line in result.stdout.splitlines():
            if "Project folder" in line or "video_id" in line.lower():
                parts = line.split()
                for p in parts:
                    if len(p) == 11 and p.isalnum():
                        video_id = p
                        break
        if not video_id:
            # Try to extract from URL
            from app.downloader import extract_youtube_id
            video_id = extract_youtube_id(args.youtube_url)
        if not video_id:
            print("Could not determine video_id. Please use --project-id instead.")
            sys.exit(1)
        print(f"Video ID: {video_id}")

    # Load meta to get task
    clf, scaler, meta = load_model_artifacts(run_dir)
    task = meta["task"]

    print(f"\n--- Predicting {task} for {video_id} ---")
    print("⚠  Predictions are candidates only. Expert labels will NOT be modified.")

    summary = predict_on_project(
        run_dir=run_dir,
        video_id=video_id,
        projects_dir=projects_dir,
        videos_dir=videos_dir,
        ml_cfg=cfg,
        pred_cfg=cfg.prediction,
        task=task,
    )

    print(f"\nPredicted segments: {summary.get('predicted_segment_count', 0)}")
    out_dir = Path(projects_dir) / video_id / "ml_predictions"
    print(f"Results saved to: {out_dir}")
    print(f"\nTo view predictions in the GUI:")
    print(f"  streamlit run gui/streamlit_app.py")
    print(f"  → Open project '{video_id}' → ML Predictions tab")


if __name__ == "__main__":
    main()
