"""Pydantic schemas for the badminton rally segmentation tool."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class SourceType(str, Enum):
    youtube = "youtube"
    local = "local"


class ReviewStatus(str, Enum):
    pending = "pending"
    accepted = "accepted"
    edited = "edited"
    rejected = "rejected"
    added = "added"


class VideoMetadata(BaseModel):
    video_id: str
    source_type: SourceType
    source_url: str
    title: str
    duration_sec: float
    fps: float
    width: int
    height: int
    local_video_path: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Legacy rally-level schemas (kept for backward compatibility)
# ---------------------------------------------------------------------------

class ModelSegment(BaseModel):
    segment_id: str
    point_id: str
    start_time_sec: float
    end_time_sec: float
    duration_sec: float
    confidence: float = Field(ge=0.0, le=1.0)
    predicted_label: str = "rally"
    notes: str = ""

    @model_validator(mode="after")
    def validate_times(self) -> "ModelSegment":
        if self.end_time_sec <= self.start_time_sec:
            raise ValueError("end_time_sec must be greater than start_time_sec")
        expected = round(self.end_time_sec - self.start_time_sec, 6)
        if abs(self.duration_sec - expected) > 0.01:
            raise ValueError(
                f"duration_sec {self.duration_sec} inconsistent with "
                f"end - start = {expected}"
            )
        return self


class ModelPredictionFile(BaseModel):
    video_id: str
    model_version: str
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    segments: List[ModelSegment] = []


class ExpertSegment(BaseModel):
    segment_id: str
    point_id: str
    start_time_sec: float
    end_time_sec: float
    duration_sec: float
    review_status: ReviewStatus = ReviewStatus.pending
    source_prediction_id: Optional[str] = None
    source_prediction_ids: List[str] = Field(default_factory=list)
    reviewer: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def validate_and_backfill(self) -> "ExpertSegment":
        if self.end_time_sec <= self.start_time_sec:
            raise ValueError("end_time_sec must be greater than start_time_sec")
        expected = round(self.end_time_sec - self.start_time_sec, 6)
        if abs(self.duration_sec - expected) > 0.01:
            raise ValueError(
                f"duration_sec {self.duration_sec} inconsistent with "
                f"end - start = {expected}"
            )
        if not self.source_prediction_ids and self.source_prediction_id:
            self.source_prediction_ids = [self.source_prediction_id]
        return self

    @classmethod
    def from_model_segment(cls, seg: ModelSegment) -> "ExpertSegment":
        return cls(
            segment_id=seg.segment_id,
            point_id=seg.point_id,
            start_time_sec=seg.start_time_sec,
            end_time_sec=seg.end_time_sec,
            duration_sec=seg.duration_sec,
            review_status=ReviewStatus.pending,
            source_prediction_id=seg.segment_id,
            source_prediction_ids=[seg.segment_id],
            notes=seg.notes,
        )


class ExpertLabelFile(BaseModel):
    video_id: str
    label_version: str = "1.0"
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    segments: List[ExpertSegment] = []


# ---------------------------------------------------------------------------
# Game-level schemas (Stage 1.5 primary workflow)
# ---------------------------------------------------------------------------

class GamePredictionSegment(BaseModel):
    game_id: int
    segment_id: str
    start_time_sec: float
    end_time_sec: float
    duration_sec: float
    confidence: float = Field(ge=0.0, le=1.0)
    predicted_label: str = "game"
    notes: Optional[str] = None

    @model_validator(mode="after")
    def validate_times(self) -> "GamePredictionSegment":
        if self.end_time_sec <= self.start_time_sec:
            raise ValueError("end_time_sec must be greater than start_time_sec")
        expected = round(self.end_time_sec - self.start_time_sec, 6)
        if abs(self.duration_sec - expected) > 0.01:
            raise ValueError(
                f"duration_sec {self.duration_sec} inconsistent with "
                f"end - start = {expected}"
            )
        return self


class GamePredictionFile(BaseModel):
    video_id: str
    model_version: str
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    games: List[GamePredictionSegment] = []


class ExpertGameSegment(BaseModel):
    game_id: int
    segment_id: str
    start_time_sec: float
    end_time_sec: float
    duration_sec: float
    review_status: ReviewStatus = ReviewStatus.pending
    source_prediction_id: Optional[str] = None
    reviewer: Optional[str] = "human"
    notes: Optional[str] = None

    @model_validator(mode="after")
    def validate_times(self) -> "ExpertGameSegment":
        if self.end_time_sec <= self.start_time_sec:
            raise ValueError("end_time_sec must be greater than start_time_sec")
        expected = round(self.end_time_sec - self.start_time_sec, 6)
        if abs(self.duration_sec - expected) > 0.01:
            raise ValueError(
                f"duration_sec {self.duration_sec} inconsistent with "
                f"end - start = {expected}"
            )
        return self

    @classmethod
    def from_prediction(cls, pred: GamePredictionSegment) -> "ExpertGameSegment":
        return cls(
            game_id=pred.game_id,
            segment_id=pred.segment_id,
            start_time_sec=pred.start_time_sec,
            end_time_sec=pred.end_time_sec,
            duration_sec=pred.duration_sec,
            review_status=ReviewStatus.pending,
            source_prediction_id=pred.segment_id,
            notes=pred.notes,
        )


class ExpertGameLabelFile(BaseModel):
    video_id: str
    label_version: str = "1.0"
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    games: List[ExpertGameSegment] = []


# ---------------------------------------------------------------------------
# Point-level schemas (manual labeling inside a game)
# ---------------------------------------------------------------------------

class ExpertPointSegment(BaseModel):
    point_id: int
    game_id: int
    segment_id: str
    start_time_sec: float
    end_time_sec: float
    duration_sec: float
    label_source: str = "manual"
    review_status: ReviewStatus = ReviewStatus.accepted
    rally_type: Optional[str] = None
    notes: Optional[str] = None

    @model_validator(mode="after")
    def validate_times(self) -> "ExpertPointSegment":
        if self.end_time_sec <= self.start_time_sec:
            raise ValueError("end_time_sec must be greater than start_time_sec")
        expected = round(self.end_time_sec - self.start_time_sec, 6)
        if abs(self.duration_sec - expected) > 0.01:
            raise ValueError(
                f"duration_sec {self.duration_sec} inconsistent with "
                f"end - start = {expected}"
            )
        return self


class ExpertPointLabelFile(BaseModel):
    video_id: str
    label_version: str = "1.0"
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    points: List[ExpertPointSegment] = []
