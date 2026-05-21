#!/usr/bin/env python3
"""
Train a classifier on extracted features.

Usage:
  python3 scripts/train_model.py --project-id VIDEO_ID --task game_non_game --config configs/ml_default.yaml
  python3 scripts/train_model.py --all-projects --task game_non_game --config configs/ml_gpu.yaml
  python3 scripts/train_model.py --all-projects --task point_break   --config configs/ml_gpu.yaml

When configs/ml_gpu.yaml has split_strategy: leave_one_video_out and >= 2 projects are
available, this script automatically runs leave-one-video-out (LOVO) evaluation in
addition to training the final production model.

LOVO results → outputs/ml_evaluation/
Final model  → outputs/ml_runs/

⚠  Two annotated videos is better than one, but still early.
   LOVO metrics show cross-video generalization, not final performance.
   Annotate 5–10 videos for reliable estimates.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_ml_config
from app.ml.dataset_builder import build_game_windows, build_point_windows
from app.ml.feature_extractor import CachedExtractor, get_extractor
from app.ml.train import run_training
from app.storage import list_projects

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_project_data(
    video_id: str,
    task: str,
    projects_dir: str,
    videos_dir: str,
    backbone: str,
    cfg,
) -> Optional[Tuple[pd.DataFrame, np.ndarray]]:
    """Load windows + features for one project. Returns None on failure."""
    try:
        if task == "game_non_game":
            wdf = build_game_windows(video_id, projects_dir, videos_dir, cfg)
        else:
            wdf = build_point_windows(video_id, projects_dir, videos_dir, cfg)

        if len(wdf) == 0:
            logger.warning(f"No windows for {video_id}, skipping")
            return None

        cache_dir = (
            Path(projects_dir) / video_id / "ml_dataset" / "feature_cache" / backbone
        )
        feat_path = cache_dir / f"{task}_features.npy"

        if feat_path.exists():
            feats = np.load(str(feat_path))
            if feats.shape[0] != len(wdf):
                logger.warning(
                    f"{video_id}: cached feature count ({feats.shape[0]}) != "
                    f"window count ({len(wdf)}). Re-extracting."
                )
                feats = _extract_features(video_id, wdf, backbone, cache_dir, cfg)
        else:
            feats = _extract_features(video_id, wdf, backbone, cache_dir, cfg)

        if feats.shape[0] != len(wdf):
            logger.warning(f"Feature/window count mismatch for {video_id}, skipping")
            return None

        print(f"  {video_id}: {len(wdf)} windows, features {feats.shape}")
        return wdf, feats

    except Exception as exc:
        logger.error(f"Failed loading {video_id}: {exc}", exc_info=True)
        return None


def _extract_features(
    video_id: str,
    wdf: pd.DataFrame,
    backbone: str,
    cache_dir: Path,
    cfg,
) -> np.ndarray:
    print(f"  {video_id}: extracting features (backbone={backbone}, device={cfg.ml.device})")
    extractor = get_extractor(backbone=backbone, device=cfg.ml.device, cache_dir=str(cache_dir))
    if isinstance(extractor, CachedExtractor):
        feats = extractor.extract_dataframe(
            wdf, n_frames=cfg.ml.frame_sample_count, video_id=video_id
        )
    else:
        feats = np.array([
            extractor.extract_clip_features(
                row["video_path"], row["start_time_sec"], row["end_time_sec"],
                n_frames=cfg.ml.frame_sample_count,
            )
            for _, row in wdf.iterrows()
        ], dtype=np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    task = "unknown"  # cache_dir has task embedded in feat_path, not needed here
    return feats


# ---------------------------------------------------------------------------
# Leave-one-video-out evaluation
# ---------------------------------------------------------------------------

def _run_loov(
    video_ids: List[str],
    per_video_data: Dict[str, Tuple[pd.DataFrame, np.ndarray]],
    task: str,
    cfg,
    extractor_name: str,
) -> Dict[str, Any]:
    """
    Run leave-one-video-out cross-validation.

    For each video held out:
      - train on all other videos (temporal split discarded; all becomes 'train')
      - validate on held-out video (all its windows become 'val')

    Returns loov_summary dict and writes report to outputs/ml_evaluation/.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    loov_run_name = f"{ts}_{task}_{extractor_name}_loov"
    loov_dir = ROOT / "outputs" / "ml_evaluation" / loov_run_name
    loov_dir.mkdir(parents=True, exist_ok=True)

    fold_results: List[Dict[str, Any]] = []

    for held_out in video_ids:
        train_vids = [v for v in video_ids if v != held_out]
        if not train_vids:
            continue

        # Build train split: all windows from train_vids → split=train
        train_dfs, train_feats = [], []
        for vid in train_vids:
            wdf, feats = per_video_data[vid]
            d = wdf.copy()
            d["split"] = "train"
            train_dfs.append(d)
            train_feats.append(feats)

        # Val split: all windows from held_out → split=val
        val_df, val_feats = per_video_data[held_out]
        v = val_df.copy()
        v["split"] = "val"

        fold_df = pd.concat(train_dfs + [v], ignore_index=True)
        fold_features = np.vstack(train_feats + [val_feats])

        fold_dir = loov_dir / f"fold_held_out_{held_out}"
        fold_dir.mkdir(exist_ok=True)

        print(f"\n  [LOVO] held-out: {held_out} | train: {train_vids}")
        n_train = (fold_df["split"] == "train").sum()
        n_val = (fold_df["split"] == "val").sum()
        print(f"         train windows: {n_train}  val windows: {n_val}")

        fold_metrics = run_training(
            windows_df=fold_df,
            features=fold_features,
            task=task,
            cfg_training=cfg.training,
            cfg_ml=cfg.ml,
            run_dir=fold_dir,
            extractor_name=extractor_name,
            n_annotated_videos=len(video_ids),
        )

        val_m = fold_metrics.get("val", {})
        fold_results.append({
            "held_out_video": held_out,
            "train_videos": train_vids,
            "n_train_windows": int(n_train),
            "n_val_windows": int(n_val),
            "val_accuracy": val_m.get("accuracy"),
            "val_f1_weighted": val_m.get("f1_weighted"),
            "val_roc_auc": val_m.get("roc_auc"),
            "val_precision_weighted": val_m.get("precision_weighted"),
            "val_recall_weighted": val_m.get("recall_weighted"),
        })
        print(
            f"         accuracy={val_m.get('accuracy', 'N/A')}  "
            f"f1={val_m.get('f1_weighted', 'N/A')}  "
            f"roc_auc={val_m.get('roc_auc', 'N/A')}"
        )

    # Average metrics
    def _avg(key: str) -> Optional[float]:
        vals = [f[key] for f in fold_results if isinstance(f.get(key), float)]
        return round(sum(vals) / len(vals), 4) if vals else None

    loov_summary = {
        "generated_at": datetime.utcnow().isoformat(),
        "task": task,
        "extractor": extractor_name,
        "n_videos": len(video_ids),
        "video_ids": video_ids,
        "n_folds": len(fold_results),
        "fold_results": fold_results,
        "average_metrics": {
            "val_accuracy": _avg("val_accuracy"),
            "val_f1_weighted": _avg("val_f1_weighted"),
            "val_roc_auc": _avg("val_roc_auc"),
            "val_precision_weighted": _avg("val_precision_weighted"),
            "val_recall_weighted": _avg("val_recall_weighted"),
        },
        "warning": (
            "LOVO with only 2 videos has high variance. "
            "Each fold trains on 1 video and tests on 1 video. "
            "Metrics reflect single-video generalization, not population-level performance. "
            "Annotate 5+ videos for reliable estimates."
        ),
    }

    _write_loov_report(loov_dir, loov_summary)
    json_path = loov_dir / "leave_one_video_out_summary.json"
    json_path.write_text(json.dumps(loov_summary, indent=2, default=str))

    # Also copy latest to fixed path for easy access
    fixed_report = ROOT / "outputs" / "ml_evaluation" / "leave_one_video_out_report.md"
    fixed_json = ROOT / "outputs" / "ml_evaluation" / "leave_one_video_out_summary.json"
    fixed_report.write_text((loov_dir / "leave_one_video_out_report.md").read_text())
    fixed_json.write_text(json_path.read_text())

    print(f"\nLOOV report: {loov_dir / 'leave_one_video_out_report.md'}")
    return loov_summary


def _write_loov_report(loov_dir: Path, summary: Dict[str, Any]) -> None:
    avg = summary.get("average_metrics", {})
    folds = summary.get("fold_results", [])

    def _fmt(v) -> str:
        return f"{v:.4f}" if isinstance(v, float) else "N/A"

    lines = [
        "# Leave-One-Video-Out Evaluation Report",
        "",
        f"**Task:** {summary['task']}",
        f"**Extractor:** {summary['extractor']}",
        f"**Videos:** {', '.join(summary['video_ids'])}",
        f"**Generated:** {summary['generated_at']}",
        "",
        "## ⚠ Warning",
        "",
        summary.get("warning", ""),
        "",
        "## Average Metrics (across all folds)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Accuracy | {_fmt(avg.get('val_accuracy'))} |",
        f"| F1 (weighted) | {_fmt(avg.get('val_f1_weighted'))} |",
        f"| ROC-AUC | {_fmt(avg.get('val_roc_auc'))} |",
        f"| Precision (weighted) | {_fmt(avg.get('val_precision_weighted'))} |",
        f"| Recall (weighted) | {_fmt(avg.get('val_recall_weighted'))} |",
        "",
        "## Per-Fold Results",
        "",
        "| Held-Out Video | Train Windows | Val Windows | Accuracy | F1 | ROC-AUC |",
        "|----------------|--------------|-------------|----------|----|---------|",
    ]
    for f in folds:
        lines.append(
            f"| {f['held_out_video']} "
            f"| {f['n_train_windows']} "
            f"| {f['n_val_windows']} "
            f"| {_fmt(f.get('val_accuracy'))} "
            f"| {_fmt(f.get('val_f1_weighted'))} "
            f"| {_fmt(f.get('val_roc_auc'))} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        "- Accuracy/F1/ROC-AUC above 0.70 with 2 videos is promising but not conclusive.",
        "- If metrics vary greatly between folds, the model is sensitive to video-specific features.",
        "- Use the production model (outputs/ml_runs/) for GUI predictions.",
        "- Annotate more videos and re-run to track improvement.",
        "",
        "## Is This Model Useful for Annotation Assistance?",
        "",
        "- **Yes** if avg F1 ≥ 0.60: predictions can reduce manual labeling effort.",
        "- **Marginal** if avg F1 0.45–0.60: review all predictions carefully.",
        "- **No** if avg F1 < 0.45: annotate more data before using for assistance.",
    ]

    (loov_dir / "leave_one_video_out_report.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train ML classifier from expert labels")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--project-id", nargs="+", metavar="VIDEO_ID", help="One or more video IDs")
    group.add_argument("--all-projects", action="store_true", help="Train on all annotated videos")
    parser.add_argument(
        "--task",
        required=True,
        choices=["game_non_game", "point_break"],
    )
    parser.add_argument("--config", default="configs/ml_default.yaml")
    parser.add_argument("--backbone", default=None, help="Override feature_backbone")
    parser.add_argument("--classifier", default=None, help="Override classifier_type")
    args = parser.parse_args()

    cfg = load_ml_config(ROOT / args.config)
    projects_dir = str(ROOT / cfg.paths.projects_dir)
    videos_dir = str(ROOT / "data" / "videos")

    if args.backbone:
        cfg.ml.feature_backbone = args.backbone
    if args.classifier:
        cfg.training.classifier_type = args.classifier

    backbone = cfg.ml.feature_backbone

    if args.all_projects:
        video_ids = list_projects(projects_dir)
    else:
        video_ids = args.project_id

    if not video_ids:
        print("No projects found.")
        sys.exit(1)

    if len(video_ids) == 1:
        print(
            "\n⚠  Only one annotated video was found. This run can validate the "
            "training pipeline, but it cannot prove generalization. Please annotate "
            "more videos for reliable evaluation.\n"
        )

    # --- Load data for each video ---
    per_video_data: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}
    for vid in video_ids:
        print(f"\n--- Loading data for {vid} ---")
        result = _load_project_data(vid, args.task, projects_dir, videos_dir, backbone, cfg)
        if result is not None:
            per_video_data[vid] = result

    if not per_video_data:
        print("No training data collected. Exiting.")
        sys.exit(1)

    loaded_video_ids = list(per_video_data.keys())

    # Determine actual extractor name
    sample_extractor = get_extractor(backbone=backbone, device=cfg.ml.device)
    extractor_name = sample_extractor.name

    # --- LOVO evaluation (when split_strategy == leave_one_video_out and >= 2 videos) ---
    do_loov = (
        cfg.ml.split_strategy == "leave_one_video_out"
        and len(loaded_video_ids) >= 2
    )
    if cfg.ml.split_strategy == "leave_one_video_out" and len(loaded_video_ids) == 1:
        print(
            "\n⚠  LOVO requested but only 1 video loaded. "
            "Falling back to same_video_temporal split.\n"
        )

    if do_loov:
        print(f"\n{'='*60}")
        print(f"Running leave-one-video-out evaluation ({len(loaded_video_ids)} folds)…")
        print(f"{'='*60}")
        loov_summary = _run_loov(
            loaded_video_ids, per_video_data, args.task, cfg, extractor_name
        )
        avg = loov_summary.get("average_metrics", {})
        print(f"\nLOOV average — accuracy={avg.get('val_accuracy')}  "
              f"f1={avg.get('val_f1_weighted')}  roc_auc={avg.get('val_roc_auc')}")

    # --- Production model: train on ALL data with temporal split ---
    print(f"\n{'='*60}")
    print("Training production model on all data (temporal split)…")
    print(f"{'='*60}")

    all_dfs = []
    all_feats = []
    for vid in loaded_video_ids:
        wdf, feats = per_video_data[vid]
        all_dfs.append(wdf)  # original temporal split preserved
        all_feats.append(feats)

    windows_df = pd.concat(all_dfs, ignore_index=True)
    features = np.vstack(all_feats)
    print(f"Total windows: {len(windows_df)}  Features: {features.shape}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{ts}_{args.task}_{extractor_name}_{cfg.training.classifier_type}"
    run_dir = ROOT / "outputs" / "ml_runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Record which video IDs went into this run
    (run_dir / "video_ids.json").write_text(
        json.dumps({"video_ids": loaded_video_ids, "task": args.task}, indent=2)
    )

    print(f"Run dir: {run_dir}")

    metrics = run_training(
        windows_df=windows_df,
        features=features,
        task=args.task,
        cfg_training=cfg.training,
        cfg_ml=cfg.ml,
        run_dir=run_dir,
        extractor_name=extractor_name,
        n_annotated_videos=len(loaded_video_ids),
    )

    val = metrics.get("val", {})
    print(f"\n=== Production Model Val Metrics (same-video temporal split) ===")
    print(f"  Accuracy  : {val.get('accuracy', 'N/A')}")
    print(f"  F1 (wtd)  : {val.get('f1_weighted', 'N/A')}")
    print(f"  ROC-AUC   : {val.get('roc_auc', 'N/A')}")
    print(f"\nRun saved to: {run_dir}")
    print(f"To evaluate: python3 scripts/evaluate_model.py --run-dir {run_dir}")
    print(f"To predict : python3 scripts/predict_with_model.py --run-dir {run_dir} --project-id {loaded_video_ids[0]}")

    if do_loov:
        print(f"\nLOOV report: {ROOT / 'outputs' / 'ml_evaluation' / 'leave_one_video_out_report.md'}")


if __name__ == "__main__":
    main()
