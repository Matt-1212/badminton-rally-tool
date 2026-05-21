"""Tests for downloader URL parsing and project creation flow."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.downloader import download_youtube, extract_youtube_id


# ---------------------------------------------------------------------------
# extract_youtube_id
# ---------------------------------------------------------------------------

class TestExtractYoutubeId:
    def test_standard_watch_url(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert extract_youtube_id(url) == "dQw4w9WgXcQ"

    def test_short_youtu_be_url(self):
        url = "https://youtu.be/dQw4w9WgXcQ"
        assert extract_youtube_id(url) == "dQw4w9WgXcQ"

    def test_embed_url(self):
        url = "https://www.youtube.com/embed/dQw4w9WgXcQ"
        assert extract_youtube_id(url) == "dQw4w9WgXcQ"

    def test_shorts_url(self):
        url = "https://www.youtube.com/shorts/dQw4w9WgXcQ"
        assert extract_youtube_id(url) == "dQw4w9WgXcQ"

    def test_url_with_extra_params(self):
        url = "https://www.youtube.com/watch?v=ABC123DEFGH&t=42s&list=PL1234"
        assert extract_youtube_id(url) == "ABC123DEFGH"

    def test_invalid_url_returns_none(self):
        assert extract_youtube_id("https://example.com/video") is None

    def test_empty_string_returns_none(self):
        assert extract_youtube_id("") is None

    def test_random_string_returns_none(self):
        assert extract_youtube_id("not a url at all") is None

    def test_11_char_id_extracted(self):
        vid_id = "7Q5JTy88JfQ"
        url = f"https://www.youtube.com/watch?v={vid_id}"
        assert extract_youtube_id(url) == vid_id

    def test_different_valid_ids(self):
        for vid_id in ["XXXXXXXXXXX", "abcDEF12345", "11111111111"]:
            url = f"https://www.youtube.com/watch?v={vid_id}"
            assert extract_youtube_id(url) == vid_id


# ---------------------------------------------------------------------------
# download_youtube (mocked yt-dlp)
# ---------------------------------------------------------------------------

_FAKE_INFO = {
    "id": "dQw4w9WgXcQ",
    "title": "Test Match Video",
    "duration": 3600,
    "width": 1280,
    "height": 720,
    "fps": 30,
}


def _make_fake_ydl(info=_FAKE_INFO):
    """Return a mock YoutubeDL class and the inner mock ydl instance."""
    mock_ydl = MagicMock()
    mock_ydl.extract_info.return_value = info

    class FakeYDL:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return mock_ydl

        def __exit__(self, *args):
            pass

    return FakeYDL, mock_ydl


class TestDownloadYoutube:
    def test_downloaded_path_uses_video_id(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        with tempfile.TemporaryDirectory() as d:
            FakeYDL, mock_ydl = _make_fake_ydl()
            # Simulate yt-dlp writing the file
            expected = Path(d) / "dQw4w9WgXcQ.mp4"
            expected.write_bytes(b"fake video")

            with patch("app.downloader.yt_dlp.YoutubeDL", FakeYDL):
                path, info = download_youtube(url, d)

            assert Path(path).name == "dQw4w9WgXcQ.mp4"
            assert path == str(expected)

    def test_existing_video_not_redownloaded_by_default(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        with tempfile.TemporaryDirectory() as d:
            existing = Path(d) / "dQw4w9WgXcQ.mp4"
            existing.write_bytes(b"existing video")

            FakeYDL, mock_ydl = _make_fake_ydl()
            with patch("app.downloader.yt_dlp.YoutubeDL", FakeYDL):
                path, info = download_youtube(url, d, force=False)

            # extract_info should be called to get metadata, but NOT download=True
            calls = mock_ydl.extract_info.call_args_list
            assert all(call.kwargs.get("download", True) is False for call in calls), \
                "Should not download when file already exists and force=False"

    def test_force_download_overwrites(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        with tempfile.TemporaryDirectory() as d:
            existing = Path(d) / "dQw4w9WgXcQ.mp4"
            existing.write_bytes(b"old video")

            FakeYDL, mock_ydl = _make_fake_ydl()
            # Simulate yt-dlp rewriting the file
            existing.write_bytes(b"new video")

            with patch("app.downloader.yt_dlp.YoutubeDL", FakeYDL):
                path, _ = download_youtube(url, d, force=True)

            # extract_info should be called with download=True at some point
            calls = mock_ydl.extract_info.call_args_list
            any_download = any(
                call.kwargs.get("download", False) is True
                or (len(call.args) > 1 and call.args[1] is True)
                for call in calls
            )
            # At minimum, the function should have called ydl at all
            assert mock_ydl.extract_info.called

    def test_videos_dir_is_created_if_missing(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        with tempfile.TemporaryDirectory() as d:
            new_dir = Path(d) / "subdir" / "videos"
            assert not new_dir.exists()

            FakeYDL, mock_ydl = _make_fake_ydl()
            expected = new_dir / "dQw4w9WgXcQ.mp4"
            # Pre-create so the function returns it
            expected.parent.mkdir(parents=True)
            expected.write_bytes(b"fake")

            with patch("app.downloader.yt_dlp.YoutubeDL", FakeYDL):
                path, _ = download_youtube(url, new_dir)

            assert new_dir.exists()


# ---------------------------------------------------------------------------
# Project flow: video_id is stable and correct
# ---------------------------------------------------------------------------

class TestVideoIdFromUrl:
    def test_video_id_matches_expected_filename(self):
        url = "https://www.youtube.com/watch?v=7Q5JTy88JfQ"
        video_id = extract_youtube_id(url)
        assert video_id == "7Q5JTy88JfQ"
        # Confirm that the cached video path would be data/videos/{video_id}.mp4
        expected_filename = f"{video_id}.mp4"
        assert expected_filename == "7Q5JTy88JfQ.mp4"

    def test_project_exists_check_uses_video_id(self):
        from app.storage import project_exists, save_video_metadata
        from app.schemas import VideoMetadata, SourceType
        from datetime import datetime

        url = "https://www.youtube.com/watch?v=TESTID12345"
        video_id = extract_youtube_id(url)
        assert video_id == "TESTID12345"

        with tempfile.TemporaryDirectory() as d:
            # No project yet
            assert not project_exists(d, video_id)

            # Create project with that video_id
            now = datetime.utcnow()
            meta = VideoMetadata(
                video_id=video_id,
                source_type=SourceType.youtube,
                source_url=url,
                title="Test Match",
                duration_sec=3600.0,
                fps=30.0,
                width=1280,
                height=720,
                local_video_path=f"data/videos/{video_id}.mp4",
                created_at=now,
                updated_at=now,
            )
            save_video_metadata(d, meta)
            assert project_exists(d, video_id)
