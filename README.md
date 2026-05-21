# Badminton Rally Tool — Stage 1.5

A **YouTube-only GUI annotation workspace** for labeling game boundaries and rally points in badminton match videos. Annotated labels are saved locally for future model training.

---

## What this tool does

1. **Download** — Paste a YouTube URL; the system downloads the video internally as a cache.
2. **Detect game boundaries** — A motion-based heuristic finds 2–3 game-level intervals automatically.
3. **Human review** — Confirm, correct, or add game boundaries via the GUI.
4. **Manual point labeling** — Inside each confirmed game, enter the start/end time of every rally.
5. **Export** — Save `expert_game_labels`, `expert_point_labels`, and `training_manifest.csv` for model training.

You do **not** need to upload or specify a local video file. The system manages the video cache internally.

---

## Terminology

| Term | Meaning |
|---|---|
| **Match** | One full video of a badminton match |
| **Game** | One set within the match (usually 2–3 per match) |
| **Game Boundary** | `game_start_time_sec` → `game_end_time_sec` of one game |
| **Point / Rally** | One rally inside a game; manually labeled by the user |

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick Start — GUI Workflow (primary)

### 1. Launch the GUI

```bash
streamlit run gui/streamlit_app.py
```

### 2. Paste a YouTube URL and create a project

On the welcome page, paste a full match URL and click **Create or Load Project**.

The system will:
1. Parse the YouTube video ID
2. Check if a project already exists for this video
3. If new: download the video → detect game boundaries → initialize labels
4. If existing: load the project immediately (no re-download)

### 3. Review game boundaries (Game Review tab)

- View the detected game boundaries in a table.
- Select a game and **Accept**, **Edit**, or **Reject** it.
- Add new game boundaries manually if needed.
- Every action saves immediately to `expert_game_labels.json`.

### 4. Label points inside each game (Point Labeling tab)

- Select an accepted game.
- Add each rally's start and end time (e.g. `08:13.200`).
- Use **Add Next Point (after previous)** to pre-fill from the previous end time.
- Edit or delete mislabeled points.
- Every save writes to `expert_point_labels.json`.

### 5. Export (Export tab)

- Export `expert_game_labels.csv` / `.json`
- Export `expert_point_labels.csv` / `.json`
- Export `training_manifest.csv` (flat join of game + point labels)

---

## Re-running Game Detection

In the sidebar (after a project is loaded), expand **⚠ Re-run Game Detection**:

- Backs up existing `game_predictions.json` and `expert_game_labels.json` first.
- Re-initializes all games as **pending** from fresh predictions.
- **Point labels are never touched** unless you explicitly check "Also reset point labels".
- Resetting point labels requires checking a confirmation box — it is never done silently.

---

## Project Storage Layout

```
data/projects/{video_id}/
├── video_metadata.json          # title, FPS, duration, resolution, YouTube URL
├── game_predictions.json        # model game boundary predictions
├── expert_game_labels.json      # human-reviewed game boundaries ← primary asset
├── expert_point_labels.json     # manually entered point labels ← primary asset
├── analysis_state.json          # model version, timestamps
├── backups/                     # timestamped backups before any overwrite
│   └── {timestamp}/
└── exports/
    ├── expert_game_labels.csv
    ├── expert_game_labels.json
    ├── expert_point_labels.csv
    ├── expert_point_labels.json
    └── training_manifest.csv

data/videos/{video_id}.mp4      # internal video cache — do not manage manually
```

`expert_game_labels.json` and `expert_point_labels.json` are the primary annotation assets. They are never silently overwritten. All overwrites create a timestamped backup first.

---

## Data Schemas

### expert_game_labels.json

```json
{
  "video_id": "...",
  "label_version": "1.0",
  "updated_at": "...",
  "games": [
    {
      "game_id": 1,
      "segment_id": "...",
      "start_time_sec": 100.0,
      "end_time_sec": 1600.0,
      "duration_sec": 1500.0,
      "review_status": "accepted",
      "source_prediction_id": "...",
      "reviewer": "human",
      "notes": null
    }
  ]
}
```

`review_status` values: `pending`, `accepted`, `edited`, `rejected`, `added`

### expert_point_labels.json

```json
{
  "video_id": "...",
  "label_version": "1.0",
  "updated_at": "...",
  "points": [
    {
      "point_id": 1,
      "game_id": 1,
      "segment_id": "...",
      "start_time_sec": 110.0,
      "end_time_sec": 125.0,
      "duration_sec": 15.0,
      "label_source": "manual",
      "review_status": "accepted",
      "notes": null
    }
  ]
}
```

### training_manifest.csv columns

| Column | Description |
|---|---|
| `video_id` | YouTube video ID |
| `game_id` | Game number within match |
| `point_id` | Point number within game |
| `video_path` | Internal cached video path |
| `game_start_time_sec` | Game boundary start (seconds) |
| `game_end_time_sec` | Game boundary end (seconds) |
| `point_start_time_sec` | Rally start (seconds) |
| `point_end_time_sec` | Rally end (seconds) |
| `point_duration_sec` | Rally duration (seconds) |
| `label_source` | `"manual"` |
| `notes` | Optional notes |

---

## Running Tests

```bash
pytest
```

---

## Advanced: CLI Tool

The CLI is a development/automation aid, not the primary user workflow.

```bash
# Primary (YouTube):
python3 scripts/analyze_video.py --youtube-url "https://www.youtube.com/watch?v=..."

# Re-run game detector only (preserves expert game labels):
python3 scripts/analyze_video.py --youtube-url "..." --force-predict

# Re-run and reset game labels (backs up first; point labels untouched):
python3 scripts/analyze_video.py --youtube-url "..." --force-predict --reset-labels

# Also wipe manually entered point labels (use with care — backed up first):
python3 scripts/analyze_video.py --youtube-url "..." --force-predict --reset-labels --reset-point-labels
```

`--local-video` is available for internal development only (offline testing without internet). It is not the standard product workflow.

---

## Game Boundary Detector

The baseline detector (`app/game_detector/baseline.py`) uses motion-based heuristics:

1. Sample frames at low fps (default 0.5 fps).
2. Compute mean absolute frame difference (motion score).
3. Apply heavy temporal smoothing (default 10s window) to find sustained active regions.
4. Detect contiguous windows above the motion threshold.
5. Merge nearby windows (gap < 90s) to handle brief breaks within a game.
6. Remove candidates shorter than 5 minutes.
7. Trim low-activity edges.
8. Clip to video duration.
9. Keep at most 3 candidates (longest by duration).

The detector is designed as a replaceable interface (`BaseGameDetector`). Swap in a better detector by implementing `predict_games()` and registering it in `app/game_detector/__init__.py`.

---

## Future Model Improvement Plan

### Phase A — Evaluate with expert labels
- Use `expert_game_labels.json` as ground truth for game boundary accuracy.
- Use `expert_point_labels.json` to evaluate rally detection inside games.

### Phase B — Train a temporal classifier
- Use `training_manifest.csv` as the dataset manifest.
- Train a binary classifier: `game` vs `non-game` first, then `point` vs `break`.

### Phase C — Visual embeddings
- Replace heuristic features with learned visual embeddings.
- Keep the same schema and GUI — only the detector changes.

Aim to collect 10+ matches and 500+ labeled points before starting Phase B.

---

## What is NOT in this stage

- Local video file upload or manual local path specification (use YouTube URL)
- Shot type classification
- Shuttle tracking
- Player pose analysis
- Score recognition
- Deployment or serving
- Paid APIs or cloud model calls

---

## Stage 2: Training from Expert Labels

> **⚠ Important:** Two annotated videos are better than one, but generalization is
> not yet proven. LOVO metrics (leave-one-video-out) give a more honest estimate than
> same-video split, but with N=2 the variance is high. Annotate at least **5–10 complete
> matches** before claiming reliable performance.
>
> **Expert labels are the most important asset in this project. Never overwrite or delete
> `expert_game_labels.json` or `expert_point_labels.json` without first backing up.**

---

### Stage 2 Overview

Stage 2 builds on the GUI-annotated labels from Stage 1.5 to train lightweight temporal classifiers.
Multi-project training is fully supported: run `--all-projects` to pool all annotated videos.

| Task | Input | Output |
|------|-------|--------|
| `game_non_game` | Sliding windows over the whole video | Is this window inside a game? |
| `point_break` | Sliding windows inside accepted game boundaries | Is this window a rally? |

**Architecture:** Frozen feature extractor (ResNet-50 on GPU, or OpenCV motion fallback) +
lightweight sklearn classifier. No end-to-end fine-tuning; works with limited data.

---

### Step 0: Validate Labels Before Training

Always run this first to check annotation health:

```bash
python3 scripts/validate_annotations.py --all-projects
# Or for one video:
python3 scripts/validate_annotations.py --project-id VIDEO_ID
```

Outputs:
- `outputs/data_audit/annotation_audit_report.md` — human-readable health report
- `outputs/data_audit/annotation_audit_summary.json` — machine-readable summary

The script checks:
- `expert_game_labels.json` and `expert_point_labels.json` exist
- All accepted games have valid `start_time_sec < end_time_sec`
- All points have valid timestamps and belong to a valid game
- Points fall within game boundaries
- No overlapping points within a game
- No extreme point durations (< 1s or > 90s)

Training proceeds only if each project has **≥ 2 accepted games** and **≥ 30 points**.

---

### Step 1: Build ML Dataset

```bash
# GPU config (recommended when ≥2 videos annotated):
python3 scripts/build_ml_dataset.py --all-projects --config configs/ml_gpu.yaml

# CPU fallback:
python3 scripts/build_ml_dataset.py --all-projects --config configs/ml_default.yaml

# Single project:
python3 scripts/build_ml_dataset.py --project-id VIDEO_ID --config configs/ml_gpu.yaml
```

Outputs to `data/projects/{video_id}/ml_dataset/`:
- `game_windows.csv` — windowed game/non-game labels
- `point_windows.csv` — windowed point/break labels
- `dataset_summary.json` — window counts and warnings

---

### Step 2: Extract Features

```bash
# All projects — GPU (ResNet-50):
python3 scripts/extract_features.py --all-projects --task game_non_game --config configs/ml_gpu.yaml
python3 scripts/extract_features.py --all-projects --task point_break   --config configs/ml_gpu.yaml

# Single project:
python3 scripts/extract_features.py --project-id VIDEO_ID --task game_non_game --config configs/ml_gpu.yaml

# Re-extract even if cache exists:
python3 scripts/extract_features.py --all-projects --task point_break --config configs/ml_gpu.yaml --force

# CPU fallback (no GPU):
python3 scripts/extract_features.py --project-id VIDEO_ID --task point_break --config configs/ml_default.yaml
```

Feature backbone selection (`feature_backbone` in `configs/ml_default.yaml`):

| Value | Description | Requirement |
|-------|-------------|-------------|
| `auto` | Best available: Frame-CNN if torch installed, else OpenCV motion | Always works |
| `fallback_opencv_motion` | Motion statistics (12-dim). No GPU needed. | OpenCV only |
| `fallback_frame_cnn` | ResNet-50 frame embeddings (2048-dim) | `torch + torchvision` |
| `videomaev2` | VideoMAE V2 via HuggingFace (1024-dim) | `transformers + torch` |

For best results with GPU: set `feature_backbone: fallback_frame_cnn` and `device: cuda` (see `configs/ml_gpu.yaml`).

> **Note on VideoMAE V2:** `videomaev2` requires `pip install transformers`. If not installed,
> `fallback_frame_cnn` (ResNet-50, 2048-dim) is the best available backbone and runs on GPU.
> Never claim VideoMAE is being used unless explicitly selected and confirmed to load.

---

### Step 3: Train game_non_game Model

```bash
# All projects, GPU, with LOVO evaluation:
python3 scripts/train_model.py --all-projects --task game_non_game --config configs/ml_gpu.yaml

# Single project, CPU:
python3 scripts/train_model.py --project-id VIDEO_ID --task game_non_game --config configs/ml_default.yaml
```

---

### Step 4: Train point_break Model

```bash
# All projects, GPU, with LOVO evaluation:
python3 scripts/train_model.py --all-projects --task point_break --config configs/ml_gpu.yaml
```

When `configs/ml_gpu.yaml` is used and **≥ 2 projects** are available, the training script
automatically runs **leave-one-video-out (LOVO) evaluation** before saving the final production model.

Outputs:
- **Production model** → `outputs/ml_runs/{timestamp}_{task}_{backbone}_{classifier}/`
  - `model.pkl`, `scaler.pkl`, `label_encoder.pkl` — trained artifacts
  - `metrics.json` — accuracy, F1, ROC-AUC (same-video temporal split)
  - `run_summary.md` — human-readable summary
  - `predictions_val.csv`, `video_ids.json`
- **LOVO evaluation** → `outputs/ml_evaluation/{timestamp}_{task}_{backbone}_loov/`
  - `leave_one_video_out_report.md` — per-fold and average metrics
  - `leave_one_video_out_summary.json`
  - `fold_held_out_{video_id}/` — per-fold model artifacts

Available classifiers (`classifier_type` in config):

| Value | Notes |
|-------|-------|
| `mlp` | Sklearn MLPClassifier (default) |
| `logistic_regression` | Fast, interpretable baseline |
| `random_forest` | Robust to class imbalance |
| `xgboost` | If xgboost is installed |

---

### Step 5: Evaluate

```bash
python3 scripts/evaluate_model.py --run-dir outputs/ml_runs/RUN_ID
python3 scripts/evaluate_model.py --run-dir outputs/ml_runs/RUN_ID --project-id VIDEO_ID
```

For LOVO results, see `outputs/ml_evaluation/leave_one_video_out_report.md` (automatically updated after each training run with LOVO).

Outputs: `evaluation_report.md`, `predictions.csv`, `temporal_segments_predicted.csv`

---

### Step 5b: Leave-One-Video-Out Evaluation

The LOVO evaluation runs automatically when:
- Config has `split_strategy: leave_one_video_out` (set in `configs/ml_gpu.yaml`)
- At least 2 projects with valid annotations are loaded

With **2 videos**, LOVO runs 2 folds:
- Fold 1: train on video A → validate on video B
- Fold 2: train on video B → validate on video A

Average metrics are reported in `outputs/ml_evaluation/leave_one_video_out_report.md`.

> **⚠ With only 2 videos, LOVO variance is high.** Each fold trains on 1 video and tests on 1.
> Treat LOVO metrics as directional indicators, not final performance estimates.
> Annotate 5+ videos for reliable cross-video estimates.

---

### Step 6: Predict on Existing Project

```bash
python3 scripts/predict_with_model.py --run-dir outputs/ml_runs/RUN_ID --project-id VIDEO_ID
```

Outputs to `data/projects/{video_id}/ml_predictions/`:
- `predicted_game_segments.json`
- `predicted_point_segments.json`
- `prediction_summary.json`

**Expert labels are never modified.**

---

### Step 7: Predict on a New YouTube Video

```bash
python3 scripts/predict_with_model.py --run-dir outputs/ml_runs/RUN_ID --youtube-url "https://www.youtube.com/watch?v=..."
```

This downloads the video, creates a project, extracts features, and saves predictions.

---

### Step 8: View Predictions in the GUI

```bash
streamlit run gui/streamlit_app.py
```

1. Open your project → **🤖 ML Predictions** tab
2. Select a trained run → click **▶ Run Prediction**
3. View predicted game segments and point segments
4. Select any predicted point segment → assign to a game → **✓ Accept as Expert Label**

Accepted predictions become expert labels that go into future training rounds.

---

### Why Two Videos Are Not Enough for Generalization Claims

Two annotated videos allow leave-one-video-out evaluation, which is more honest than a
same-video split. However:

- With N=2, each LOVO fold trains on **one** video and tests on **one**. Any video-specific
  quirk (camera angle, broadcast style, lighting) will dominate the result.
- Same-video val split metrics are still optimistic.
- Neither metric proves generalization to new players, venues, or broadcast styles.

**Minimum for reliable generalization estimates:** 5 videos with LOVO.
**Production-quality model:** 10+ videos.

---

### Next Steps: Which Route?

#### Route A — Test the trained model on a third video (recommended after 2 videos)

With a model trained on 2 videos, test on a fresh match to check real-world behavior:

```bash
# 1. Run prediction on a new YouTube video
python3 scripts/predict_with_model.py \
    --run-dir outputs/ml_runs/BEST_RUN_ID \
    --youtube-url "https://www.youtube.com/watch?v=NEW_VIDEO_ID"

# 2. Open the GUI
streamlit run gui/streamlit_app.py

# 3. Load the new project → ML Predictions tab → Run Prediction
# 4. Inspect predicted game and point segments
# 5. Accept correct predictions as expert labels
# 6. Manually correct wrong predictions
# 7. Fill in any missed points
# 8. Save expert labels

# 9. Rebuild dataset including the new video
python3 scripts/build_ml_dataset.py --all-projects --config configs/ml_gpu.yaml

# 10. Extract features for all projects
python3 scripts/extract_features.py --all-projects --task game_non_game --config configs/ml_gpu.yaml
python3 scripts/extract_features.py --all-projects --task point_break   --config configs/ml_gpu.yaml

# 11. Retrain on all videos
python3 scripts/train_model.py --all-projects --task game_non_game --config configs/ml_gpu.yaml
python3 scripts/train_model.py --all-projects --task point_break   --config configs/ml_gpu.yaml

# 12. Compare new vs old LOVO metrics
cat outputs/ml_evaluation/leave_one_video_out_summary.json
```

#### Route A (original) — Annotate a third video from scratch

If you want to see how the model performs on unseen footage:

```bash
# 1. Download a new match and create a project
python3 scripts/analyze_video.py --youtube-url "https://www.youtube.com/watch?v=NEW_VIDEO"

# 2. Run prediction with your trained model
python3 scripts/predict_with_model.py \
    --run-dir outputs/ml_runs/RUN_ID \
    --project-id NEW_VIDEO_ID

# 3. Open the GUI → ML Predictions tab → view predicted segments
streamlit run gui/streamlit_app.py

# 4. In the GUI, accept good predictions as expert labels, reject bad ones

# 5. Rebuild dataset including the new video's labels
python3 scripts/build_ml_dataset.py --all-projects --config configs/ml_default.yaml

# 6. Retrain on all videos
python3 scripts/train_model.py --all-projects --task point_break --config configs/ml_default.yaml
```

#### Route B — Continue annotating (if data still insufficient)

**Current status (2 annotated videos):**
- 2 videos is enough to train and run LOVO, but NOT enough to claim general performance.
- Annotation-assisted labeling (Route A) is more efficient than pure manual labeling.

**How many more videos to target:**
- Immediately after 2: test on a 3rd (Route A)
- After 5 videos: LOVO metrics become meaningful
- After 10 videos: consider VideoMAE V2 fine-tuning

**Annotation rules:**
- `game boundary` = from first point of the game to last point of the game
- `point label` = single rally from serve to point conclusion
- Points must belong to a `game_id` and fall within that game's boundary
- Do NOT label replays, ads, interviews, rest periods, or crowd shots
- If uncertain about a segment, add `uncertain` to the notes field

**Labels needed per video (minimum):**
1. Accept/edit game boundaries (Game Review tab) — 2–3 per match
2. Label all point start/end times (Point Labeling tab) — aim for 100+ points per video

**After annotating N videos:**

```bash
# Validate all labels first
python3 scripts/validate_annotations.py --all-projects

# Build dataset, extract features, train
python3 scripts/build_ml_dataset.py --all-projects --config configs/ml_gpu.yaml
python3 scripts/extract_features.py --all-projects --task game_non_game --config configs/ml_gpu.yaml
python3 scripts/extract_features.py --all-projects --task point_break   --config configs/ml_gpu.yaml
python3 scripts/train_model.py --all-projects --task game_non_game --config configs/ml_gpu.yaml
python3 scripts/train_model.py --all-projects --task point_break   --config configs/ml_gpu.yaml

# Compare LOVO metrics
cat outputs/ml_evaluation/leave_one_video_out_summary.json
```

**Recommendation:** With 2 annotated videos, the best next step is **Route A** (test on a
third video using current model predictions as a starting point). This gets you a third
video's worth of labels faster than pure manual annotation.

---

### Files That Must Never Be Deleted

These files contain irreplaceable human annotation work:

| File | Why critical |
|------|-------------|
| `data/projects/{id}/expert_game_labels.json` | Accepted game boundaries |
| `data/projects/{id}/expert_point_labels.json` | Accepted rally labels |
| `data/projects/{id}/exports/training_manifest.csv` | Export snapshot |
| `data/projects/{id}/backups/` | Auto-backups before any overwrite |

The codebase **never silently overwrites** these files. Any operation that would change
them first creates a timestamped backup in `backups/`.

---

### ML Config Reference (`configs/ml_default.yaml`)

```yaml
ml:
  window_size_sec: 2.0       # clip length for each window
  stride_sec: 0.5            # step between consecutive windows
  frame_sample_count: 16     # frames sampled per clip
  feature_backbone: "auto"   # auto, fallback_opencv_motion, fallback_frame_cnn, videomaev2
  device: "auto"             # auto, cpu, cuda
  split_strategy: "same_video_temporal"
  train_ratio: 0.7

training:
  classifier_type: "mlp"     # mlp, logistic_regression, random_forest, xgboost
  class_weight: "balanced"   # handles class imbalance automatically

prediction:
  threshold: 0.5             # lower → more segments detected (higher recall, lower precision)
  smoothing_window_sec: 2.0
  min_segment_sec: 2.0       # discard very short predicted segments
  merge_gap_sec: 2.0         # merge nearby segments
```

### GPU Config Reference (`configs/ml_gpu.yaml`)

```yaml
ml:
  device: "cuda"
  feature_backbone: "fallback_frame_cnn"  # ResNet-50 on GPU (2048-dim)
  split_strategy: "leave_one_video_out"   # auto LOVO when >= 2 projects
  batch_size: 32
  num_workers: 8

training:
  classifier_type: "mlp"
  max_epochs: 50
  early_stopping_patience: 7
```

Use `configs/ml_gpu.yaml` when you have a GPU server and ≥ 2 annotated videos.
Use `configs/ml_default.yaml` for CPU-only or single-video runs.
