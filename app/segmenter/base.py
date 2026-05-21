"""Abstract base class for rally segmenters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from app.schemas import ModelPredictionFile, VideoMetadata


class BaseSegmenter(ABC):
    model_version: str = "base"

    @abstractmethod
    def predict(
        self, video_path: str, metadata: VideoMetadata
    ) -> ModelPredictionFile:
        """
        Run segmentation on a video file.

        Returns a ModelPredictionFile with candidate rally segments.
        Implementations should favor recall over precision.
        """
        ...
