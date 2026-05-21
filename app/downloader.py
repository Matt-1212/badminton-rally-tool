"""Download YouTube videos or accept local file paths."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Optional, Tuple

import yt_dlp


def extract_youtube_id(url: str) -> Optional[str]:
    patterns = [
        r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})",
        r"(?:embed|shorts)/([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def _ydl_opts(output_path: str, height: int = 720) -> dict:
    # Prefer pre-merged single-file formats so ffmpeg is not required.
    # If ffmpeg is available, also allow best-quality separate stream merging.
    if _has_ffmpeg():
        fmt = (
            f"bestvideo[height<={height}][ext=mp4]+bestaudio[ext=m4a]"
            f"/bestvideo[height<={height}]+bestaudio"
            f"/best[height<={height}][ext=mp4]"
            f"/best[height<={height}]"
        )
        extra = {"merge_output_format": "mp4"}
    else:
        # Single-file formats only — no merging needed, no ffmpeg required.
        fmt = (
            f"best[height<={height}][ext=mp4]"
            f"/best[height<={height}]"
            f"/best[ext=mp4]"
            f"/best"
        )
        extra = {}

    return {
        "outtmpl": output_path,
        "format": fmt,
        "quiet": True,
        "no_warnings": True,
        **extra,
    }


def download_youtube(
    url: str,
    videos_dir: str | Path,
    force: bool = False,
    height: int = 720,
) -> Tuple[str, dict]:
    """
    Download a YouTube video to videos_dir/{video_id}.mp4.

    Returns (local_path, info_dict).
    """
    videos_dir = Path(videos_dir)
    videos_dir.mkdir(parents=True, exist_ok=True)

    video_id = extract_youtube_id(url)
    if not video_id:
        # fall back to letting yt-dlp determine the id
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
            info = ydl.extract_info(url, download=False)
            video_id = info.get("id", "unknown")

    output_path = str(videos_dir / f"{video_id}.mp4")

    if Path(output_path).exists() and not force:
        # already downloaded — still fetch metadata
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
            info = ydl.extract_info(url, download=False)
        return output_path, info

    opts = _ydl_opts(output_path, height=height)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)

    # yt-dlp may write a slightly different filename; resolve it
    actual = Path(output_path)
    if not actual.exists():
        # try without extension
        candidates = list(videos_dir.glob(f"{video_id}.*"))
        if candidates:
            actual = candidates[0]
            output_path = str(actual)

    return output_path, info or {}


def accept_local_video(
    local_path: str | Path,
) -> Tuple[str, str]:
    """
    Accept a local video file. Returns (resolved_path, video_id).

    video_id is derived from the filename stem.
    """
    p = Path(local_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Local video not found: {p}")
    video_id = p.stem
    return str(p), video_id
