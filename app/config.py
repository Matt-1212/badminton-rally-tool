"""Load and expose typed configuration from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel


class PathsConfig(BaseModel):
    data_dir: str = "data"
    videos_dir: str = "data/videos"
    projects_dir: str = "data/projects"
    exports_dir: str = "data/exports"


class DownloaderConfig(BaseModel):
    restrict_resolution_height: int = 720


class SegmenterConfig(BaseModel):
    sample_fps: float = 1.0
    min_rally_sec: float = 4.0
    max_rally_sec: float = 90.0
    merge_gap_sec: float = 6.0
    start_buffer_sec: float = 0.5
    end_buffer_sec: float = 0.8
    motion_threshold: float = 0.12
    min_active_ratio: float = 0.45
    smoothing_window_sec: float = 3.0
    min_gap_between_rallies_sec: float = 5.0
    trim_low_motion_edges: bool = True
    edge_trim_threshold_ratio: float = 0.55
    auto_merge_fragments: bool = True
    fragment_merge_gap_sec: float = 2.5
    short_fragment_sec: float = 5.0
    short_fragment_merge_gap_sec: float = 4.0


class GameDetectorConfig(BaseModel):
    sample_fps: float = 0.5
    min_game_duration_sec: float = 300.0
    max_game_duration_sec: float = 1800.0
    min_gap_between_games_sec: float = 60.0
    court_view_motion_threshold: float = 0.08
    smoothing_window_sec: float = 10.0
    merge_gap_sec: float = 90.0
    trim_low_activity_edges: bool = True
    edge_trim_window_sec: float = 20.0
    max_games: int = 3


class ReviewConfig(BaseModel):
    preview_buffer_sec: float = 3.0
    allow_manual_merge: bool = True
    merge_preview_buffer_sec: float = 3.0
    backup_labels_before_reset: bool = True
    default_break_between_points_sec: float = 10.0
    default_rally_duration_sec: float = 8.0


class ExportConfig(BaseModel):
    exclude_rejected: bool = True


class AnalysisConfig(BaseModel):
    backup_previous_predictions: bool = True
    backup_previous_expert_labels: bool = True
    reset_expert_labels_on_force_predict: bool = True


class AppConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    downloader: DownloaderConfig = DownloaderConfig()
    segmenter: SegmenterConfig = SegmenterConfig()
    game_detector: GameDetectorConfig = GameDetectorConfig()
    review: ReviewConfig = ReviewConfig()
    export: ExportConfig = ExportConfig()
    analysis: AnalysisConfig = AnalysisConfig()


# ---------------------------------------------------------------------------
# ML Stage 2 config
# ---------------------------------------------------------------------------

class MLConfig(BaseModel):
    window_size_sec: float = 2.0
    stride_sec: float = 0.5
    inference_stride_sec: Optional[float] = None  # if set, overrides stride_sec during inference
    frame_sample_count: int = 16
    frame_resize_short_side: int = 256
    crop_size: int = 224
    batch_size: int = 8
    num_workers: int = 4
    device: str = "auto"
    random_seed: int = 42
    game_label_positive_classes: List[str] = ["accepted", "edited", "added"]
    point_label_positive_classes: List[str] = ["accepted", "edited", "added"]
    split_strategy: str = "same_video_temporal"
    train_ratio: float = 0.7
    val_ratio: float = 0.3
    feature_backbone: str = "auto"
    feature_cache_dir: str = "feature_cache"


class TrainingConfig(BaseModel):
    task: str = "point_break"
    classifier_type: str = "mlp"
    max_epochs: int = 30
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    early_stopping_patience: int = 5
    class_weight: str = "balanced"


class PredictionConfig(BaseModel):
    threshold: float = 0.5
    smoothing_window_sec: float = 2.0
    min_segment_sec: float = 2.0
    merge_gap_sec: float = 2.0


class MLAppConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    ml: MLConfig = MLConfig()
    training: TrainingConfig = TrainingConfig()
    prediction: PredictionConfig = PredictionConfig()


_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "default.yaml"
_ML_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "ml_default.yaml"


def load_config(config_path: str | Path | None = None) -> AppConfig:
    path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
    if not path.exists():
        return AppConfig()
    with open(path, "r") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}
    return AppConfig(**raw)


def load_ml_config(config_path: str | Path | None = None) -> MLAppConfig:
    path = Path(config_path) if config_path else _ML_CONFIG_PATH
    if not path.exists():
        return MLAppConfig()
    with open(path, "r") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}
    return MLAppConfig(**raw)
