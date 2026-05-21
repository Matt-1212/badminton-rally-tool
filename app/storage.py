"""Project storage: create folders, save/load JSON files."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from app.schemas import (
    ExpertGameLabelFile,
    ExpertGameSegment,
    ExpertLabelFile,
    ExpertPointLabelFile,
    ExpertSegment,
    GamePredictionFile,
    ModelPredictionFile,
    ReviewStatus,
    VideoMetadata,
)


def _json_default(obj):
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def project_dir(projects_dir: str | Path, video_id: str) -> Path:
    return Path(projects_dir) / video_id


def ensure_project(projects_dir: str | Path, video_id: str) -> Path:
    p = project_dir(projects_dir, video_id)
    (p / "exports").mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# VideoMetadata
# ---------------------------------------------------------------------------

def save_video_metadata(projects_dir: str | Path, meta: VideoMetadata) -> None:
    p = ensure_project(projects_dir, meta.video_id)
    (p / "video_metadata.json").write_text(meta.model_dump_json(indent=2))


def load_video_metadata(projects_dir: str | Path, video_id: str) -> VideoMetadata:
    path = project_dir(projects_dir, video_id) / "video_metadata.json"
    return VideoMetadata.model_validate_json(path.read_text())


# ---------------------------------------------------------------------------
# Legacy rally-level ModelPredictions
# ---------------------------------------------------------------------------

def save_model_predictions(
    projects_dir: str | Path, predictions: ModelPredictionFile
) -> None:
    p = ensure_project(projects_dir, predictions.video_id)
    (p / "model_predictions.json").write_text(predictions.model_dump_json(indent=2))


def load_model_predictions(
    projects_dir: str | Path, video_id: str
) -> ModelPredictionFile:
    path = project_dir(projects_dir, video_id) / "model_predictions.json"
    return ModelPredictionFile.model_validate_json(path.read_text())


# ---------------------------------------------------------------------------
# Legacy rally-level ExpertLabels
# ---------------------------------------------------------------------------

def save_expert_labels(projects_dir: str | Path, labels: ExpertLabelFile) -> None:
    p = ensure_project(projects_dir, labels.video_id)
    labels.updated_at = datetime.utcnow()
    (p / "expert_labels.json").write_text(labels.model_dump_json(indent=2))


def load_expert_labels(projects_dir: str | Path, video_id: str) -> ExpertLabelFile:
    path = project_dir(projects_dir, video_id) / "expert_labels.json"
    return ExpertLabelFile.model_validate_json(path.read_text())


def init_expert_labels_from_predictions(
    projects_dir: str | Path,
    predictions: ModelPredictionFile,
    *,
    overwrite: bool = False,
    backup: bool = True,
) -> ExpertLabelFile:
    path = project_dir(projects_dir, predictions.video_id) / "expert_labels.json"

    if path.exists() and not overwrite:
        return load_expert_labels(projects_dir, predictions.video_id)

    if path.exists() and backup:
        backup_project_files(projects_dir, predictions.video_id)

    segments = [ExpertSegment.from_model_segment(s) for s in predictions.segments]
    labels = ExpertLabelFile(video_id=predictions.video_id, segments=segments)
    save_expert_labels(projects_dir, labels)
    return labels


# ---------------------------------------------------------------------------
# Game predictions (primary Stage 1.5 workflow)
# ---------------------------------------------------------------------------

def save_game_predictions(
    projects_dir: str | Path, predictions: GamePredictionFile
) -> None:
    p = ensure_project(projects_dir, predictions.video_id)
    (p / "game_predictions.json").write_text(predictions.model_dump_json(indent=2))


def load_game_predictions(
    projects_dir: str | Path, video_id: str
) -> GamePredictionFile:
    path = project_dir(projects_dir, video_id) / "game_predictions.json"
    return GamePredictionFile.model_validate_json(path.read_text())


# ---------------------------------------------------------------------------
# Expert game labels
# ---------------------------------------------------------------------------

def save_expert_game_labels(
    projects_dir: str | Path, labels: ExpertGameLabelFile
) -> None:
    p = ensure_project(projects_dir, labels.video_id)
    labels.updated_at = datetime.utcnow()
    (p / "expert_game_labels.json").write_text(labels.model_dump_json(indent=2))


def load_expert_game_labels(
    projects_dir: str | Path, video_id: str
) -> ExpertGameLabelFile:
    path = project_dir(projects_dir, video_id) / "expert_game_labels.json"
    return ExpertGameLabelFile.model_validate_json(path.read_text())


def init_expert_game_labels_from_predictions(
    projects_dir: str | Path,
    predictions: GamePredictionFile,
    *,
    overwrite: bool = False,
    backup: bool = True,
) -> ExpertGameLabelFile:
    """
    Initialize expert_game_labels.json from game predictions.

    overwrite=False (default): skip if file already exists.
    overwrite=True: backup existing files then reinitialize all games as pending.
    """
    path = project_dir(projects_dir, predictions.video_id) / "expert_game_labels.json"

    if path.exists() and not overwrite:
        return load_expert_game_labels(projects_dir, predictions.video_id)

    if path.exists() and backup:
        backup_project_files(projects_dir, predictions.video_id)

    games = [ExpertGameSegment.from_prediction(g) for g in predictions.games]
    labels = ExpertGameLabelFile(video_id=predictions.video_id, games=games)
    save_expert_game_labels(projects_dir, labels)
    return labels


# ---------------------------------------------------------------------------
# Expert point labels
# ---------------------------------------------------------------------------

def save_expert_point_labels(
    projects_dir: str | Path, labels: ExpertPointLabelFile
) -> None:
    p = ensure_project(projects_dir, labels.video_id)
    labels.updated_at = datetime.utcnow()
    (p / "expert_point_labels.json").write_text(labels.model_dump_json(indent=2))


def load_expert_point_labels(
    projects_dir: str | Path, video_id: str
) -> ExpertPointLabelFile:
    path = project_dir(projects_dir, video_id) / "expert_point_labels.json"
    return ExpertPointLabelFile.model_validate_json(path.read_text())


def init_empty_expert_point_labels(
    projects_dir: str | Path,
    video_id: str,
    *,
    overwrite: bool = False,
    backup: bool = True,
) -> ExpertPointLabelFile:
    """
    Initialize an empty expert_point_labels.json if it doesn't exist.

    overwrite=False (default): skip if file already exists (preserves expert work).
    overwrite=True (--reset-point-labels): backup then wipe.
    """
    path = project_dir(projects_dir, video_id) / "expert_point_labels.json"

    if path.exists() and not overwrite:
        return load_expert_point_labels(projects_dir, video_id)

    if path.exists() and backup:
        backup_project_files(projects_dir, video_id)

    labels = ExpertPointLabelFile(video_id=video_id, points=[])
    save_expert_point_labels(projects_dir, labels)
    return labels


# ---------------------------------------------------------------------------
# Backup
# ---------------------------------------------------------------------------

def backup_project_files(projects_dir: str | Path, video_id: str) -> str:
    """
    Copy game_predictions.json, expert_game_labels.json, expert_point_labels.json,
    model_predictions.json, expert_labels.json, review_state.json, and
    analysis_state.json into data/projects/{video_id}/backups/{timestamp}/.

    Returns the backup directory path as a string.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:20]
    backup_dir = project_dir(projects_dir, video_id) / "backups" / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)

    for filename in [
        "game_predictions.json",
        "expert_game_labels.json",
        "expert_point_labels.json",
        "model_predictions.json",
        "expert_labels.json",
        "review_state.json",
        "analysis_state.json",
    ]:
        src = project_dir(projects_dir, video_id) / filename
        if src.exists():
            shutil.copy2(src, backup_dir / filename)

    return str(backup_dir)


def list_backups(projects_dir: str | Path, video_id: str) -> list[str]:
    """Return sorted list of backup directory paths (newest last)."""
    backup_root = project_dir(projects_dir, video_id) / "backups"
    if not backup_root.exists():
        return []
    return sorted(str(d) for d in backup_root.iterdir() if d.is_dir())


# ---------------------------------------------------------------------------
# ReviewState
# ---------------------------------------------------------------------------

def save_review_state(projects_dir: str | Path, video_id: str, state: dict) -> None:
    p = ensure_project(projects_dir, video_id)
    (p / "review_state.json").write_text(
        json.dumps(state, indent=2, default=_json_default)
    )


def load_review_state(projects_dir: str | Path, video_id: str) -> dict:
    path = project_dir(projects_dir, video_id) / "review_state.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# AnalysisState
# ---------------------------------------------------------------------------

def save_analysis_state(projects_dir: str | Path, video_id: str, state: dict) -> None:
    p = ensure_project(projects_dir, video_id)
    (p / "analysis_state.json").write_text(
        json.dumps(state, indent=2, default=_json_default)
    )


def load_analysis_state(projects_dir: str | Path, video_id: str) -> dict:
    path = project_dir(projects_dir, video_id) / "analysis_state.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# Project discovery
# ---------------------------------------------------------------------------

def project_exists(projects_dir: str | Path, video_id: str) -> bool:
    return (project_dir(projects_dir, video_id) / "video_metadata.json").exists()


def list_projects(projects_dir: str | Path) -> list[str]:
    base = Path(projects_dir)
    if not base.exists():
        return []
    return sorted(
        d.name
        for d in base.iterdir()
        if d.is_dir() and (d / "video_metadata.json").exists()
    )
