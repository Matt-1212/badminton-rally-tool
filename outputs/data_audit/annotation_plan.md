# Annotation Plan and Data Architecture Reference

Generated: 2026-04-30

---

## 8.1 Current Saved Data Architecture

Each project lives under `data/projects/{video_id}/`:

```
data/projects/{video_id}/
├── video_metadata.json          # Video source, duration, fps, resolution
├── game_predictions.json        # Baseline algorithm's game-boundary predictions
├── expert_game_labels.json      # ★ Human-reviewed game boundaries (NEVER delete)
├── expert_point_labels.json     # ★ Human-labeled rally start/end times (NEVER delete)
├── expert_labels.json           # Legacy rally-level labels (Stage 1 format)
├── model_predictions.json       # Legacy model predictions
├── analysis_state.json          # GUI state (last opened tab, selected game, etc.)
├── review_state.json            # Legacy review state
├── exports/
│   ├── expert_game_labels.csv   # Snapshot export of game labels
│   ├── expert_game_labels.json  # Snapshot export (JSON)
│   ├── expert_point_labels.csv  # Snapshot export of point labels
│   ├── expert_point_labels.json # Snapshot export (JSON)
│   └── training_manifest.csv   # ★ Training-ready export (NEVER delete)
├── ml_dataset/
│   ├── game_windows.csv         # Sliding windows with game/non_game labels
│   ├── point_windows.csv        # Sliding windows with point/break labels
│   ├── dataset_summary.json     # Window counts and build warnings
│   └── feature_cache/
│       └── {backbone_name}/     # Cached feature vectors (.npy files, keyed by hash)
├── ml_predictions/
│   ├── predicted_game_segments.json
│   ├── predicted_point_segments.json
│   └── prediction_summary.json
└── backups/
    └── {timestamp}/             # ★ Auto-created before any overwrite (NEVER delete)
        ├── expert_game_labels.json
        ├── expert_point_labels.json
        └── ...
```

### File Purposes

| File | Purpose |
|------|---------|
| `video_metadata.json` | Source URL, duration, fps — required for feature extraction |
| `expert_game_labels.json` | Primary game-level annotation; drives `game_windows.csv` |
| `expert_point_labels.json` | Primary rally-level annotation; drives `point_windows.csv` |
| `game_predictions.json` | Algorithm predictions shown in GUI for human review |
| `ml_dataset/game_windows.csv` | Training input for `game_non_game` task |
| `ml_dataset/point_windows.csv` | Training input for `point_break` task |
| `ml_dataset/feature_cache/` | Extracted features; can be regenerated (expensive but safe to delete) |
| `ml_predictions/` | Model output for GUI preview; safe to regenerate |
| `exports/training_manifest.csv` | Audit trail of what was exported for training |
| `backups/` | Auto-backup before any overwrite — NEVER delete manually |

---

## 8.2 What Should Never Be Deleted Silently

The following files represent **irreversible human labor** and must never be
overwritten or deleted without a confirmed backup:

### Absolutely protected
- `data/projects/{video_id}/expert_game_labels.json`
- `data/projects/{video_id}/expert_point_labels.json`
- `data/projects/{video_id}/exports/training_manifest.csv`
- `data/projects/{video_id}/backups/` (entire directory)

### The codebase guarantee
Every function that would overwrite `expert_game_labels.json` or `expert_point_labels.json`
calls `backup_project_files()` first, which creates a timestamped snapshot in `backups/`.
This is enforced in `app/storage.py`. Do not bypass it.

### Safe to regenerate
- `ml_dataset/game_windows.csv` and `point_windows.csv` (re-run `build_ml_dataset.py`)
- `ml_dataset/feature_cache/` (re-run `extract_features.py`)
- `ml_predictions/` (re-run `predict_with_model.py`)
- `analysis_state.json` and `review_state.json` (GUI state only)

---

## 8.3 Annotation Rules

### Game boundary labels
- **Definition:** One `game_id` per badminton game (set).
- `start_time_sec` = timestamp of the first serve of the game.
- `end_time_sec` = timestamp when the last point of the game ends (not the celebration/trophy).
- `review_status` must be `accepted`, `edited`, or `added` to count for training.
- Typical duration: 20–30 minutes per game.
- A best-of-3 match has 2–3 games; best-of-5 has 3–5 games.

### Point labels
- **Definition:** One point per rally — from the moment of serve until the shuttle lands
  and the rally clearly concludes.
- `start_time_sec` = serve moment (shuttle leaves racket).
- `end_time_sec` = rally ends (shuttle hits ground / net / out of play).
- `game_id` must match a valid accepted game.
- `start_time_sec` and `end_time_sec` must both fall within the game's boundary (±1s tolerance).
- `review_status` = `accepted` for clean labels; add to `notes` if uncertain.

### Do NOT label
- Replay segments (camera cuts to slow-motion replay)
- Advertisements / broadcast logos
- Player interviews or trophy ceremonies
- Rest periods between games or during medical timeouts
- Crowd shots with no court view

### Uncertain segments
- If you're not sure whether a segment is a point or a break, add `"notes": "uncertain"`.
- Uncertain points will still be included in training (label_source tracks this).
- Review uncertain points before major training runs.

---

## 8.4 Recommended Next Annotation Amount

### Current state (as of 2026-04-30)
| Project | Games | Points | Training-ready |
|---------|-------|--------|----------------|
| `7Q5JTy88JfQ` | 2 | 78 | ✅ |
| `z51tRZP-1eQ` | 3 | 111 | ✅ |
| **Total** | **5** | **189** | **2 projects** |

### Immediate next step (recommended)
**Test on a 3rd video** using current model predictions, then accept/correct labels.
This is more efficient than fully manual annotation.

```bash
# After training with the current 2 videos:
python3 scripts/predict_with_model.py \
    --run-dir outputs/ml_runs/BEST_RUN_ID \
    --youtube-url "THIRD_VIDEO_URL"
streamlit run gui/streamlit_app.py
# → Load new project → ML Predictions tab → accept/correct → save expert labels
```

### Priority selection for new videos
1. Different broadcast source / camera angle (court-level vs. elevated)
2. Different tournament venue (different court color / background)
3. Different player nationalities or playing styles
4. Avoid selecting only top-seeded matches (variety helps generalization)

### Minimum labels per new video
- Game boundaries: all games in the match (typically 2–3)
- Point labels: **all rallies** if possible; **minimum 100 points** per video
- At least 30 points per game within each video

### Milestones
| N videos | LOVO meaningful | Action |
|----------|----------------|--------|
| 2 | Low (current) | Test on 3rd video |
| 3 | Moderate | Compare LOVO F1 trend |
| 5 | Meaningful | Evaluate backbone upgrade |
| 10 | Reliable | Consider VideoMAE V2 fine-tuning |

---

## 8.5 GPU Training Commands (for reference)

```bash
# 1. Validate all annotations
python3 scripts/validate_annotations.py --all-projects

# 2. Build windowed datasets
python3 scripts/build_ml_dataset.py --all-projects --config configs/ml_gpu.yaml

# 3. Extract ResNet-50 features on GPU
python3 scripts/extract_features.py --all-projects --task game_non_game --config configs/ml_gpu.yaml
python3 scripts/extract_features.py --all-projects --task point_break   --config configs/ml_gpu.yaml

# 4. Train (LOVO runs automatically when >= 2 projects)
python3 scripts/train_model.py --all-projects --task game_non_game --config configs/ml_gpu.yaml
python3 scripts/train_model.py --all-projects --task point_break   --config configs/ml_gpu.yaml

# 5. Evaluate production model
python3 scripts/evaluate_model.py --run-dir outputs/ml_runs/RUN_ID

# 6. Check LOVO report
cat outputs/ml_evaluation/leave_one_video_out_report.md

# 7. Test on new video (after training)
python3 scripts/predict_with_model.py \
    --run-dir outputs/ml_runs/RUN_ID \
    --youtube-url "NEW_YOUTUBE_URL"
streamlit run gui/streamlit_app.py
```
