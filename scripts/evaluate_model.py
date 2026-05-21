#!/usr/bin/env python3
"""
Evaluate a trained model run.

Usage:
  python3 scripts/evaluate_model.py --run-dir outputs/ml_runs/RUN_ID
  python3 scripts/evaluate_model.py --run-dir outputs/ml_runs/RUN_ID --project-id VIDEO_ID
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_ml_config
from app.ml.dataset_builder import build_game_windows, build_point_windows
from app.ml.evaluate import evaluate_run
from app.ml.feature_extractor import CachedExtractor, get_extractor
from app.ml.train import load_model_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained ML run")
    parser.add_argument("--run-dir", required=True, help="Path to run directory")
    parser.add_argument("--project-id", default=None, help="Video ID for expert label comparison")
    parser.add_argument("--config", default="configs/ml_default.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"Run dir not found: {run_dir}")
        sys.exit(1)

    cfg = load_ml_config(ROOT / args.config)
    projects_dir = str(ROOT / cfg.paths.projects_dir)
    videos_dir = str(ROOT / "data" / "videos")

    # Load model meta
    clf, scaler, meta = load_model_artifacts(run_dir)
    task = meta["task"]
    extractor_name = meta.get("extractor", "auto")

    # Determine project_id from val_windows.csv if not given
    video_id = args.project_id
    if video_id is None:
        val_csv = run_dir / "val_windows.csv"
        if val_csv.exists():
            import pandas as pd
            df = pd.read_csv(val_csv)
            ids = df["video_id"].unique().tolist()
            video_id = ids[0] if ids else None

    # Rebuild features for val set
    val_csv = run_dir / "val_windows.csv"
    if not val_csv.exists():
        print("val_windows.csv not found in run dir.")
        sys.exit(1)

    import pandas as pd
    windows_df = pd.read_csv(val_csv)

    if video_id:
        cache_dir = (
            Path(projects_dir) / video_id / "ml_dataset" / "feature_cache" / extractor_name
        )
        feat_path = cache_dir / f"{task}_features.npy"
        if feat_path.exists():
            all_feats = np.load(str(feat_path))
            # Filter to val rows (by window_id)
            if task == "game_non_game":
                full_df = build_game_windows(video_id, projects_dir, videos_dir, cfg)
            else:
                full_df = build_point_windows(video_id, projects_dir, videos_dir, cfg)
            val_ids = set(windows_df["window_id"].values)
            val_mask = full_df["window_id"].isin(val_ids).values
            features = all_feats[val_mask] if val_mask.sum() == len(windows_df) else all_feats[:len(windows_df)]
        else:
            print(f"Feature cache not found at {feat_path}. Run extract_features.py first.")
            sys.exit(1)
    else:
        print("No video_id provided and could not determine from val_windows.csv. Skipping feature-based evaluation.")
        sys.exit(0)

    result = evaluate_run(
        run_dir=run_dir,
        windows_df=windows_df,
        features=features,
        projects_dir=projects_dir if video_id else None,
        video_id=video_id,
        pred_cfg=cfg.prediction,
        split=args.split,
    )

    cls = result.get("classification", {})
    seg = result.get("segments", {})
    print(f"\n=== Evaluation: {task} (split={args.split}) ===")
    print(f"  Accuracy        : {cls.get('accuracy', 'N/A')}")
    print(f"  F1 (weighted)   : {cls.get('f1_weighted', 'N/A')}")
    print(f"  ROC-AUC         : {cls.get('roc_auc', 'N/A')}")
    if seg:
        print(f"  Segment F1      : {seg.get('segment_f1', 'N/A')}")
        print(f"  Mean IoU        : {seg.get('mean_iou', 'N/A')}")
        print(f"  Pred segments   : {seg.get('predicted_count', '?')} / Expert: {seg.get('expert_count', '?')}")
    print(f"\nReport saved to: {run_dir / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()
