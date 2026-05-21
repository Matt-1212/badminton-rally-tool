"""
End-to-end analysis pipeline for the public user-facing app.

Downloads a YouTube video, runs game_non_game + point_break models,
and returns a structured result dict ready for display.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent.parent


def find_latest_model_run(task: str, backbone: str, runs_dir: Path) -> Optional[Path]:
    """Return the most recently trained run directory for a given task + backbone."""
    candidates = sorted(runs_dir.glob(f"*_{task}_{backbone}_*"))
    return candidates[-1] if candidates else None


def run_analysis(
    youtube_url: str,
    match_name: Optional[str] = None,
    config_path: Optional[str] = None,
    progress: Optional[Callable[[str, float], None]] = None,
    min_game_duration_sec: float = 300.0,
    manual_game_segments: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    """
    Full analysis pipeline:
      1. Download YouTube video (skips if already cached on disk)
      2. Run game_non_game model → detect game segments
      3. Run point_break model → detect rally segments
      4. Assign rallies to game segments and return structured results

    Args:
        youtube_url:  YouTube watch URL
        match_name:   Optional display name stored in project metadata
        config_path:  Optional path to YAML config; defaults to configs/ml_gpu.yaml
        progress:     Optional callback(message: str, fraction: float 0–1)

    Returns:
        {
            "video_id":      str,
            "title":         str,
            "game_segments": [{"game_num", "start_sec", "end_sec", "duration_sec", "n_rallies"}],
            "rallies":       [{"game_num", "rally_num", "start_sec", "end_sec", "duration_sec"}],
        }

    Raises:
        ValueError   if the URL cannot be parsed
        RuntimeError if no trained model is found for the configured backbone
    """
    import sys
    sys.path.insert(0, str(ROOT))

    from app.config import load_ml_config
    from app.downloader import download_youtube, extract_youtube_id
    from app.schemas import VideoMetadata, SourceType
    from app.storage import ensure_project, save_video_metadata
    from app.video_utils import get_video_info
    from app.ml.predict import predict_on_project, load_predictions

    def _prog(msg: str, pct: float = 0.0):
        logger.info("[%.0f%%] %s", pct * 100, msg)
        if progress:
            progress(msg, pct)

    cfg_path = config_path or str(ROOT / "configs" / "ml_gpu.yaml")
    cfg = load_ml_config(cfg_path)
    projects_dir = str(ROOT / cfg.paths.projects_dir)
    videos_dir = str(ROOT / "data" / "videos")
    runs_dir = ROOT / "outputs" / "ml_runs"
    backbone = cfg.ml.feature_backbone

    game_run = None if manual_game_segments else find_latest_model_run("game_non_game", backbone, runs_dir)
    point_run = find_latest_model_run("point_break", backbone, runs_dir)
    if not manual_game_segments and not game_run:
        raise RuntimeError(
            f"No trained game_non_game model found (backbone={backbone!r}). "
            "Run train_model.py first."
        )
    if not point_run:
        raise RuntimeError(
            f"No trained point_break model found (backbone={backbone!r}). "
            "Run train_model.py first."
        )

    video_id = extract_youtube_id(youtube_url)
    if not video_id:
        raise ValueError(f"Cannot parse video ID from URL: {youtube_url!r}")

    _prog("影片下載中（已下載過則直接使用）...", 0.05)
    video_path, yt_info = download_youtube(youtube_url, videos_dir)

    _prog("建立專案...", 0.15)
    ensure_project(projects_dir, video_id)
    try:
        vi = get_video_info(video_path)
        meta = VideoMetadata(
            video_id=video_id,
            source_type=SourceType.youtube,
            source_url=youtube_url,
            title=match_name or yt_info.get("title", video_id),
            duration_sec=float(vi.get("duration_sec", yt_info.get("duration") or 0)),
            fps=float(vi.get("fps", 30.0)),
            width=int(vi.get("width", 0)),
            height=int(vi.get("height", 0)),
            local_video_path=f"data/videos/{video_id}.mp4",
        )
        save_video_metadata(projects_dir, meta)
    except Exception as exc:
        logger.warning("Could not save video metadata: %s", exc)

    import json as _json
    out_dir = Path(projects_dir) / video_id / "ml_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    if manual_game_segments:
        _prog(f"使用手動局數設定（{len(manual_game_segments)} 局）", 0.25)
        with open(out_dir / "predicted_game_segments.json", "w") as _f:
            _json.dump(manual_game_segments, _f, indent=2)
    else:
        from app.config import PredictionConfig
        game_pred_cfg = PredictionConfig(
            threshold=cfg.prediction.threshold,
            smoothing_window_sec=cfg.prediction.smoothing_window_sec,
            min_segment_sec=30.0,
            merge_gap_sec=30.0,
        )
        _prog("分析比賽局數中...", 0.25)
        predict_on_project(
            run_dir=game_run,
            video_id=video_id,
            projects_dir=projects_dir,
            videos_dir=videos_dir,
            ml_cfg=cfg,
            pred_cfg=game_pred_cfg,
            task="game_non_game",
        )

    if manual_game_segments:
        all_point_segs: List[Dict] = []
        n_g = len(manual_game_segments)
        for _gi, _gseg in enumerate(manual_game_segments):
            _prog(f"分析第 {_gi + 1} / {n_g} 局中...", 0.30 + (_gi / n_g) * 0.60)
            with open(out_dir / "predicted_game_segments.json", "w") as _f:
                _json.dump([_gseg], _f, indent=2)
            predict_on_project(
                run_dir=point_run,
                video_id=video_id,
                projects_dir=projects_dir,
                videos_dir=videos_dir,
                ml_cfg=cfg,
                pred_cfg=cfg.prediction,
                task="point_break",
            )
            _pts = load_predictions(projects_dir, video_id, "point_break")
            all_point_segs.extend(_pts["segments"])
        with open(out_dir / "predicted_game_segments.json", "w") as _f:
            _json.dump(manual_game_segments, _f, indent=2)
        with open(out_dir / "predicted_point_segments.json", "w") as _f:
            _json.dump(all_point_segs, _f, indent=2)
    else:
        _prog("分析各分比賽中...", 0.60)
        predict_on_project(
            run_dir=point_run,
            video_id=video_id,
            projects_dir=projects_dir,
            videos_dir=videos_dir,
            ml_cfg=cfg,
            pred_cfg=cfg.prediction,
            task="point_break",
        )

    _prog("整理結果...", 0.92)
    point_data = load_predictions(projects_dir, video_id, "point_break")
    game_segs: List[Dict] = (
        manual_game_segments
        if manual_game_segments
        else [
            g for g in load_predictions(projects_dir, video_id, "game_non_game")["segments"]
            if g["end_time_sec"] - g["start_time_sec"] >= min_game_duration_sec
        ]
    )
    rally_segs: List[Dict] = point_data["segments"]

    rallies: List[Dict] = []
    game_counters: Dict[int, int] = {}
    for seg in rally_segs:
        center = (seg["start_time_sec"] + seg["end_time_sec"]) / 2.0
        game_num = 0
        for i, g in enumerate(game_segs):
            if g["start_time_sec"] <= center <= g["end_time_sec"]:
                game_num = i + 1
                break
        game_counters[game_num] = game_counters.get(game_num, 0) + 1
        rallies.append({
            "game_num": game_num,
            "rally_num": game_counters[game_num],
            "start_sec": seg["start_time_sec"],
            "end_sec": seg["end_time_sec"],
            "duration_sec": round(seg["end_time_sec"] - seg["start_time_sec"], 2),
        })

    games = [
        {
            "game_num": i + 1,
            "start_sec": g["start_time_sec"],
            "end_sec": g["end_time_sec"],
            "duration_sec": round(g["end_time_sec"] - g["start_time_sec"], 2),
            "n_rallies": sum(1 for r in rallies if r["game_num"] == i + 1),
        }
        for i, g in enumerate(game_segs)
    ]

    title = match_name or yt_info.get("title", video_id)
    _prog("完成！", 1.0)
    return {"video_id": video_id, "title": title, "game_segments": games, "rallies": rallies}
