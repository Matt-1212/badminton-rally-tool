#!/usr/bin/env python3
"""
Export expert labels for a given video project.

Usage:
    python3 scripts/export_labels.py --video-id <video_id>
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import load_config
from app.export import export_csv, export_json
from app.storage import load_expert_labels, load_video_metadata


def parse_args():
    parser = argparse.ArgumentParser(description="Export expert labels to CSV and JSON.")
    parser.add_argument("--video-id", required=True, help="Video ID to export")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--include-rejected", action="store_true", help="Include rejected segments"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    labels = load_expert_labels(cfg.paths.projects_dir, args.video_id)
    meta = load_video_metadata(cfg.paths.projects_dir, args.video_id)
    exclude = not args.include_rejected

    proj_exports = Path(cfg.paths.projects_dir) / args.video_id / "exports"
    csv_path = export_csv(labels, proj_exports / "expert_labels.csv", exclude, meta.duration_sec)
    json_path = export_json(labels, proj_exports / "expert_labels.json", exclude, meta.duration_sec)

    print(f"Exported CSV : {csv_path}")
    print(f"Exported JSON: {json_path}")


if __name__ == "__main__":
    main()
