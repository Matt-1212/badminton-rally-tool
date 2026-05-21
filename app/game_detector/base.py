"""Abstract base interface for game boundary detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas import GamePredictionFile, VideoMetadata


class BaseGameDetector(ABC):
    model_version: str = "base"

    @abstractmethod
    def predict_games(
        self, video_path: str, metadata: VideoMetadata
    ) -> GamePredictionFile:
        """Detect game-level boundaries in a match video."""
        ...
