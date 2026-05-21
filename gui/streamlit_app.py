"""
Badminton Rally Tool — Stage 1.5 + 2 GUI
YouTube-only annotation workspace: game boundary review, manual point labeling,
and ML prediction viewer (Stage 2).

Run with:
    streamlit run gui/streamlit_app.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.config import load_config
from app.downloader import extract_youtube_id
from app.export import (
    export_game_labels_csv,
    export_game_labels_json,
    export_point_labels_csv,
    export_point_labels_json,
    export_training_manifest_csv,
)
from app.schemas import (
    ExpertGameLabelFile,
    ExpertGameSegment,
    ExpertPointLabelFile,
    ExpertPointSegment,
    ReviewStatus,
    SourceType,
)
from app.storage import (
    init_empty_expert_point_labels,
    list_projects,
    load_analysis_state,
    load_expert_game_labels,
    load_expert_point_labels,
    load_game_predictions,
    load_video_metadata,
    project_exists,
    save_expert_game_labels,
    save_expert_point_labels,
)
from app.video_utils import seconds_to_timestamp, timestamp_to_seconds
from app.ml.predict import load_predictions

# ---------------------------------------------------------------------------
# Config & constants
# ---------------------------------------------------------------------------

CFG = load_config()
PROJECTS_DIR = CFG.paths.projects_dir

st.set_page_config(
    page_title="Badminton Rally Tool",
    layout="wide",
    initial_sidebar_state="expanded",
)

_GAME_STATUS_COLORS = {
    "accepted": "background-color: #0d3b1e;",
    "edited": "background-color: #1a3000;",
    "rejected": "background-color: #3b0d0d;",
    "added": "background-color: #1a1a3b;",
    "pending": "",
}


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def _ss(key, default=None):
    return st.session_state.get(key, default)


def _ss_set(key, value):
    st.session_state[key] = value


# ---------------------------------------------------------------------------
# Sidebar — project navigation only (no video input here)
# ---------------------------------------------------------------------------

def render_sidebar() -> Optional[str]:
    st.sidebar.title("Badminton Rally Tool")
    st.sidebar.caption("Stage 1.5 — Game Boundary + Manual Point Labeling")
    st.sidebar.markdown("---")

    projects = list_projects(PROJECTS_DIR)

    if projects:
        st.sidebar.subheader("Existing Projects")

        def _project_label(vid: str) -> str:
            try:
                m = load_video_metadata(PROJECTS_DIR, vid)
                title = m.title if len(m.title) <= 48 else m.title[:45] + "..."
                return f"{title}  ({vid})"
            except Exception:
                return vid

        selected = st.sidebar.selectbox(
            "Switch project", projects, key="sb_project",
            format_func=_project_label,
        )
        if st.sidebar.button("Load", key="sb_load"):
            _ss_set("video_id", selected)
            _ss_set("active_tab", "games")
            _ss_set("selected_game_id", None)
    else:
        st.sidebar.info("No projects yet. Paste a YouTube URL below to start.")

    video_id = _ss("video_id")
    if video_id and project_exists(PROJECTS_DIR, video_id):
        st.sidebar.markdown("---")
        st.sidebar.subheader(f"Project: {video_id}")

        try:
            meta = load_video_metadata(PROJECTS_DIR, video_id)
            try:
                gl = load_expert_game_labels(PROJECTS_DIR, video_id)
                n_games = len(gl.games)
            except Exception:
                n_games = 0
            try:
                pl = load_expert_point_labels(PROJECTS_DIR, video_id)
                n_points = len(pl.points)
            except Exception:
                n_points = 0

            st.sidebar.metric("Games labeled", n_games)
            st.sidebar.metric("Points labeled", n_points)
            if meta.updated_at:
                st.sidebar.caption(
                    f"Updated: {meta.updated_at.strftime('%Y-%m-%d %H:%M')}"
                )
        except Exception:
            pass

        st.sidebar.markdown("---")
        _render_rerun_expander(video_id)

    return video_id


def _render_rerun_expander(video_id: str):
    with st.sidebar.expander("⚠ Re-run Game Detection"):
        st.warning(
            "Backs up existing game labels and re-initializes all games as **pending**. "
            "Point labels are **NOT** affected unless you also check the box below."
        )
        confirm = st.checkbox(
            "I understand this will reset game labels.",
            key="sb_confirm_reset",
        )
        reset_pts = st.checkbox(
            "Also reset manually entered point labels (irreversible after backup)",
            key="sb_reset_pts",
        )
        if confirm:
            if st.button("Confirm: Re-run and Reset", type="primary", key="sb_reset_btn"):
                try:
                    meta = load_video_metadata(PROJECTS_DIR, video_id)
                    source_url = meta.source_url if meta.source_type == SourceType.youtube else None
                except Exception:
                    source_url = None

                if not source_url:
                    st.error(
                        "Cannot re-run: no YouTube URL recorded for this project. "
                        "This project may have been created with a local video (deprecated)."
                    )
                    return

                _run_analysis(
                    url=source_url,
                    force_predict=True,
                    reset_labels=True,
                    reset_point_labels=reset_pts,
                )


def _run_analysis(
    url: str,
    force_predict: bool = False,
    reset_labels: bool = False,
    force_download: bool = False,
    reset_point_labels: bool = False,
):
    cmd = [sys.executable, str(ROOT / "scripts" / "analyze_video.py"),
           "--youtube-url", url]
    if force_download:
        cmd.append("--force-download")
    if force_predict:
        cmd.append("--force-predict")
    if reset_labels:
        cmd.append("--reset-labels")
    if reset_point_labels:
        cmd.append("--reset-point-labels")

    with st.spinner("Running analysis… (this may take several minutes for a new video)"):
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))

    if result.returncode == 0:
        st.success("Analysis complete!")
        for line in result.stdout.splitlines():
            if "Project folder" in line:
                vid_id = Path(line.split(":")[-1].strip()).name
                _ss_set("video_id", vid_id)
                _ss_set("active_tab", "games")
                _ss_set("selected_game_id", None)
                break
        with st.expander("Analysis output"):
            st.code(result.stdout[-3000:])
        st.rerun()
    else:
        st.error("Analysis failed.")
        st.code(result.stderr[-2000:])


# ---------------------------------------------------------------------------
# Project entry: YouTube URL input (primary entry point)
# ---------------------------------------------------------------------------

def render_project_entry():
    st.title("Badminton Rally Tool — Stage 1.5")
    st.markdown(
        "**YouTube-only annotation workspace.** Paste a full badminton match URL to "
        "create or load a project. The system downloads the video internally — "
        "you do not need to upload or specify a local file."
    )

    col_url, col_btn = st.columns([4, 1])
    with col_url:
        url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            key="entry_url",
            label_visibility="collapsed",
        )
    with col_btn:
        clicked = st.button("Create or Load Project", type="primary", use_container_width=True)

    if clicked:
        if not url:
            st.error("Please enter a YouTube URL.")
            return

        video_id = extract_youtube_id(url)
        if not video_id:
            st.error(
                f"Could not parse a YouTube video ID from: {url!r}\n\n"
                "Make sure it is a full YouTube URL such as "
                "`https://www.youtube.com/watch?v=XXXXXXXXXXX`."
            )
            return

        if project_exists(PROJECTS_DIR, video_id):
            # Project already exists — load without re-running analysis
            try:
                meta = load_video_metadata(PROJECTS_DIR, video_id)
                gl = load_expert_game_labels(PROJECTS_DIR, video_id)
                pl = load_expert_point_labels(PROJECTS_DIR, video_id)
                st.success(f"**Project already exists.** Loaded existing annotation project.")
                st.info(
                    f"**{meta.title}**  \n"
                    f"Duration: {seconds_to_timestamp(meta.duration_sec)}  |  "
                    f"{meta.fps:.2f} fps  |  {meta.width}×{meta.height}  \n"
                    f"Game labels: **{len(gl.games)}**  |  "
                    f"Point labels: **{len(pl.points)}**  \n"
                    f"Last updated: {meta.updated_at.strftime('%Y-%m-%d %H:%M') if meta.updated_at else '—'}"
                )
            except Exception as exc:
                st.warning(f"Project exists but some data could not be loaded: {exc}")

            _ss_set("video_id", video_id)
            _ss_set("active_tab", "games")
            _ss_set("selected_game_id", None)
            st.rerun()
        else:
            # New project — download and analyze
            st.info(
                f"**New project detected** (video ID: `{video_id}`).  \n"
                "Downloading video and running game boundary detection…"
            )
            _run_analysis(url=url, force_predict=False, reset_labels=False)

    st.markdown("---")

    # Existing projects quick-load
    projects = list_projects(PROJECTS_DIR)
    if projects:
        st.subheader("Existing Projects")

        _status_rows = []
        for _vid in projects:
            try:
                _m = load_video_metadata(PROJECTS_DIR, _vid)
                _title = _m.title[:50]
            except Exception:
                _title = _vid
            try:
                _gl = load_expert_game_labels(PROJECTS_DIR, _vid)
                _n_games = sum(
                    1 for g in _gl.games
                    if g.review_status.value in {"accepted", "edited", "added"}
                )
            except Exception:
                _n_games = 0
            try:
                _pl = load_expert_point_labels(PROJECTS_DIR, _vid)
                _n_pts = len(_pl.points)
            except Exception:
                _n_pts = 0

            if _n_games > 0 and _n_pts >= 10:
                _status = "✅ 完整標注"
            elif _n_games > 0:
                _status = "🟡 局數已標注"
            else:
                _status = "⬜ 未標注"

            _status_rows.append({
                "狀態": _status,
                "標題": _title,
                "影片 ID": _vid,
                "已標注局數": _n_games,
                "已標注分數": _n_pts,
            })

        st.dataframe(pd.DataFrame(_status_rows), use_container_width=True, hide_index=True)
        st.markdown("---")

        def _fmt_proj(vid: str) -> str:
            try:
                m = load_video_metadata(PROJECTS_DIR, vid)
                return f"{m.title[:50]}  ({vid})"
            except Exception:
                return vid

        _sel = st.selectbox("選擇專案開啟", projects, format_func=_fmt_proj, key="entry_proj_sel")
        if st.button("開啟專案", type="primary", key="entry_open_btn"):
            _ss_set("video_id", _sel)
            _ss_set("active_tab", "games")
            _ss_set("selected_game_id", None)
            st.rerun()
    else:
        st.caption(
            "No projects found yet. Paste a YouTube URL above and click "
            "**Create or Load Project** to start annotating."
        )


# ---------------------------------------------------------------------------
# Project loading helper
# ---------------------------------------------------------------------------

def load_project_data(video_id: str):
    meta = load_video_metadata(PROJECTS_DIR, video_id)
    try:
        game_labels = load_expert_game_labels(PROJECTS_DIR, video_id)
    except Exception:
        game_labels = ExpertGameLabelFile(video_id=video_id, games=[])
    try:
        point_labels = load_expert_point_labels(PROJECTS_DIR, video_id)
    except Exception:
        point_labels = ExpertPointLabelFile(video_id=video_id, points=[])
    try:
        game_preds = load_game_predictions(PROJECTS_DIR, video_id)
        pred_map = {g.segment_id: g for g in game_preds.games}
    except Exception:
        pred_map = {}
    analysis_state = load_analysis_state(PROJECTS_DIR, video_id)
    return meta, game_labels, point_labels, pred_map, analysis_state


# ---------------------------------------------------------------------------
# Project info panel
# ---------------------------------------------------------------------------

def render_metadata(meta):
    c = st.columns(5)
    t = meta.title
    c[0].metric("Title", t[:28] + ("…" if len(t) > 28 else ""))
    c[1].metric("Duration", seconds_to_timestamp(meta.duration_sec))
    c[2].metric("FPS", f"{meta.fps:.2f}")
    c[3].metric("Resolution", f"{meta.width}×{meta.height}")
    c[4].metric("Source", meta.source_type.value)

    with st.expander("Debug info", expanded=False):
        st.caption(f"Video ID: `{meta.video_id}`")
        st.caption(f"YouTube URL: {meta.source_url}")
        st.caption(f"Cached video: `{meta.local_video_path}`")


def render_analysis_state(state: dict):
    with st.expander("Analysis State", expanded=False):
        if not state:
            st.caption("No analysis state recorded yet.")
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("Model", state.get("model_version", "—"))
        c2.metric(
            "Analyzed at",
            (state.get("last_analyzed_at", "")[:16] or "—").replace("T", " "),
        )
        c3.metric(
            "Games initialized",
            (state.get("game_labels_initialized_at", "")[:16] or "—").replace("T", " "),
        )
        if state.get("reset_from_predictions"):
            st.success("Game labels were reset from predictions on last analysis.")
        if state.get("point_labels_reset"):
            st.warning("Point labels were reset on last analysis.")
        if state.get("backup_path"):
            st.caption(f"Backup: `{state['backup_path']}`")


# ---------------------------------------------------------------------------
# Tab A: Game Review
# ---------------------------------------------------------------------------

def render_game_review(
    meta,
    game_labels: ExpertGameLabelFile,
    pred_map: dict,
):
    st.subheader("Game Boundaries")
    st.caption(
        "Review and confirm the game-level boundaries detected by the model. "
        "Each game spans from the first point to the last point of that set. "
        "After confirming boundaries, go to the **Point Labeling** tab."
    )

    counts = {s.value: 0 for s in ReviewStatus}
    for g in game_labels.games:
        counts[g.review_status.value] += 1
    cols = st.columns(len(ReviewStatus))
    for i, status in enumerate(ReviewStatus):
        cols[i].metric(status.value.capitalize(), counts[status.value])

    st.markdown("---")

    if game_labels.games:
        rows = []
        for g in sorted(game_labels.games, key=lambda x: x.start_time_sec):
            rows.append({
                "game_id": g.game_id,
                "start_time": seconds_to_timestamp(g.start_time_sec),
                "end_time": seconds_to_timestamp(g.end_time_sec),
                "duration": seconds_to_timestamp(g.duration_sec),
                "status": g.review_status.value,
                "notes": (g.notes or "")[:40],
            })
        df = pd.DataFrame(rows)

        selected_game_id = _ss("selected_game_id")

        def _hl(row):
            if selected_game_id and row["game_id"] == selected_game_id:
                return ["background-color: #1a3a5c;"] * len(row)
            return [_GAME_STATUS_COLORS.get(row["status"], "")] * len(row)

        st.dataframe(df.style.apply(_hl, axis=1), use_container_width=True, height=220)
    else:
        st.info("No game boundaries detected yet. Run analysis, or add a game manually below.")

    st.markdown("---")

    game_options = {
        f"Game {g.game_id} | {seconds_to_timestamp(g.start_time_sec)} → {seconds_to_timestamp(g.end_time_sec)}": g
        for g in sorted(game_labels.games, key=lambda x: x.game_id)
    }
    col_sel, col_add = st.columns([3, 1])
    with col_sel:
        if game_options:
            chosen_label = st.selectbox("Select game to review:", list(game_options.keys()))
            chosen_game = game_options[chosen_label]
            _ss_set("selected_game_id", chosen_game.game_id)
        else:
            st.caption("No games yet.")
            chosen_game = None

    with col_add:
        if st.button("+ Add New Game", use_container_width=True):
            _ss_set("adding_new_game", True)

    if _ss("adding_new_game"):
        _render_add_game_form(game_labels, meta)
        return

    if chosen_game:
        _render_game_controls(chosen_game, game_labels, meta, pred_map)


def _render_game_controls(
    game: ExpertGameSegment,
    game_labels: ExpertGameLabelFile,
    meta,
    pred_map: dict,
):
    st.markdown(f"### Game {game.game_id} — Review Controls")

    if game.source_prediction_id and game.source_prediction_id in pred_map:
        orig = pred_map[game.source_prediction_id]
        st.caption(
            f"Model predicted: {seconds_to_timestamp(orig.start_time_sec)} → "
            f"{seconds_to_timestamp(orig.end_time_sec)}  conf={orig.confidence:.2f}"
        )

    col_s, col_e = st.columns(2)
    with col_s:
        start_input = st.text_input(
            "Start time (MM:SS.mmm or HH:MM:SS.mmm)",
            value=seconds_to_timestamp(game.start_time_sec),
            key=f"g_start_{game.segment_id}",
        )
    with col_e:
        end_input = st.text_input(
            "End time (MM:SS.mmm or HH:MM:SS.mmm)",
            value=seconds_to_timestamp(game.end_time_sec),
            key=f"g_end_{game.segment_id}",
        )

    ts_error: Optional[str] = None
    new_start = game.start_time_sec
    new_end = game.end_time_sec
    try:
        new_start = timestamp_to_seconds(start_input)
    except ValueError as exc:
        ts_error = f"Start: {exc}"
    try:
        new_end = timestamp_to_seconds(end_input)
    except ValueError as exc:
        ts_error = (ts_error or "") + f"  End: {exc}"
    if ts_error is None and new_end <= new_start:
        ts_error = "End time must be after start time."

    if ts_error:
        st.error(f"Invalid timestamp — {ts_error}")
    else:
        st.caption(
            f"Duration: **{seconds_to_timestamp(new_end - new_start)}**  |  "
            f"Status: **{game.review_status.value}**"
        )

    notes_input = st.text_input(
        "Notes", value=game.notes or "", key=f"g_notes_{game.segment_id}"
    )
    valid = ts_error is None and new_end > new_start

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("✓ Accept", use_container_width=True, disabled=not valid):
            _update_game(game_labels, game, new_start, new_end, notes_input, ReviewStatus.accepted)
            save_expert_game_labels(PROJECTS_DIR, game_labels)
            st.success(f"Game {game.game_id} accepted.")
            st.rerun()
    with c2:
        if st.button("✏ Save Edit", use_container_width=True, disabled=not valid):
            _update_game(game_labels, game, new_start, new_end, notes_input, ReviewStatus.edited)
            save_expert_game_labels(PROJECTS_DIR, game_labels)
            st.success(f"Game {game.game_id} saved as edited.")
            st.rerun()
    with c3:
        if st.button("✗ Reject", use_container_width=True):
            _update_game(game_labels, game, game.start_time_sec, game.end_time_sec, notes_input, ReviewStatus.rejected)
            save_expert_game_labels(PROJECTS_DIR, game_labels)
            st.warning(f"Game {game.game_id} rejected.")
            st.rerun()
    with c4:
        if st.button("🗑 Delete", use_container_width=True):
            game_labels.games = [g for g in game_labels.games if g.segment_id != game.segment_id]
            _reassign_game_ids(game_labels)
            save_expert_game_labels(PROJECTS_DIR, game_labels)
            _ss_set("selected_game_id", None)
            st.rerun()


def _render_add_game_form(game_labels: ExpertGameLabelFile, meta):
    st.markdown("### Add New Game")
    c1, c2 = st.columns(2)
    with c1:
        ns_in = st.text_input("Start time", value="00:00.000", key="new_g_start")
    with c2:
        ne_in = st.text_input("End time", value="05:00.000", key="new_g_end")
    nn = st.text_input("Notes", key="new_g_notes")

    err = None
    ns, ne = 0.0, 300.0
    try:
        ns = timestamp_to_seconds(ns_in)
    except ValueError as exc:
        err = f"Start: {exc}"
    try:
        ne = timestamp_to_seconds(ne_in)
    except ValueError as exc:
        err = (err or "") + f"  End: {exc}"
    if err is None and ne <= ns:
        err = "End must be after start."
    if err:
        st.error(err)

    next_game_id = max((g.game_id for g in game_labels.games), default=0) + 1
    c_save, c_cancel = st.columns(2)
    with c_save:
        if st.button("Save New Game", disabled=err is not None):
            dur = round(ne - ns, 3)
            new_game = ExpertGameSegment(
                game_id=next_game_id,
                segment_id=str(uuid.uuid4()),
                start_time_sec=round(ns, 3),
                end_time_sec=round(ne, 3),
                duration_sec=dur,
                review_status=ReviewStatus.added,
                reviewer="human",
                notes=nn or None,
            )
            game_labels.games.append(new_game)
            game_labels.games.sort(key=lambda g: g.start_time_sec)
            _reassign_game_ids(game_labels)
            save_expert_game_labels(PROJECTS_DIR, game_labels)
            _ss_set("adding_new_game", False)
            _ss_set("selected_game_id", next_game_id)
            st.rerun()
    with c_cancel:
        if st.button("Cancel"):
            _ss_set("adding_new_game", False)
            st.rerun()


def _update_game(game_labels, game, new_start, new_end, notes, new_status):
    dur = round(new_end - new_start, 3)
    updated = game.model_copy(update={
        "start_time_sec": round(new_start, 3),
        "end_time_sec": round(new_end, 3),
        "duration_sec": dur,
        "notes": notes or None,
        "review_status": new_status,
    })
    game_labels.games = [
        updated if g.segment_id == game.segment_id else g
        for g in game_labels.games
    ]


def _reassign_game_ids(game_labels: ExpertGameLabelFile):
    sorted_games = sorted(game_labels.games, key=lambda g: g.start_time_sec)
    for i, g in enumerate(sorted_games):
        sorted_games[i] = g.model_copy(update={"game_id": i + 1})
    game_labels.games = sorted_games


# ---------------------------------------------------------------------------
# Tab B: Point Labeling
# ---------------------------------------------------------------------------

def render_point_labeling(
    meta,
    game_labels: ExpertGameLabelFile,
    point_labels: ExpertPointLabelFile,
):
    st.subheader("Manual Point Labeling")
    st.caption(
        "Select a confirmed game, then add point (rally) start/end times manually. "
        "These labels become the training data for future model improvement."
    )

    active_games = [
        g for g in sorted(game_labels.games, key=lambda x: x.game_id)
        if g.review_status in {ReviewStatus.accepted, ReviewStatus.edited, ReviewStatus.added}
    ]

    if not active_games:
        st.info(
            "No accepted game boundaries yet. "
            "Go to the **Game Review** tab to accept or add game boundaries first."
        )
        return

    game_options = {
        f"Game {g.game_id} | {seconds_to_timestamp(g.start_time_sec)} → "
        f"{seconds_to_timestamp(g.end_time_sec)} ({g.review_status.value})": g
        for g in active_games
    }
    chosen_label = st.selectbox("Select game for point labeling:", list(game_options.keys()))
    chosen_game = game_options[chosen_label]

    st.markdown(
        f"**Game {chosen_game.game_id}:** "
        f"{seconds_to_timestamp(chosen_game.start_time_sec)} → "
        f"{seconds_to_timestamp(chosen_game.end_time_sec)}  "
        f"({seconds_to_timestamp(chosen_game.duration_sec)})"
    )
    st.markdown("---")

    game_points = sorted(
        [p for p in point_labels.points if p.game_id == chosen_game.game_id],
        key=lambda p: p.start_time_sec,
    )

    if game_points:
        rows = []
        for pt in game_points:
            rows.append({
                "point_id": pt.point_id,
                "start_time": seconds_to_timestamp(pt.start_time_sec),
                "end_time": seconds_to_timestamp(pt.end_time_sec),
                "duration": seconds_to_timestamp(pt.duration_sec),
                "status": pt.review_status.value,
                "notes": (pt.notes or "")[:35],
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, height=250)
        st.caption(f"{len(game_points)} point(s) labeled in this game.")
    else:
        st.info("No points labeled yet for this game. Add points below.")

    st.markdown("---")

    col_add, col_next = st.columns(2)
    with col_add:
        if st.button("+ Add New Point", use_container_width=True):
            _ss_set("adding_new_point", True)
            _ss_set("point_game_id", chosen_game.game_id)

    with col_next:
        last_end = game_points[-1].end_time_sec if game_points else chosen_game.start_time_sec
        default_start = last_end + CFG.review.default_break_between_points_sec
        default_end = default_start + CFG.review.default_rally_duration_sec
        if st.button("▶ Add Next Point (after previous)", use_container_width=True):
            _ss_set("adding_new_point", True)
            _ss_set("point_game_id", chosen_game.game_id)
            _ss_set("prefill_start", default_start)
            _ss_set("prefill_end", default_end)

    if _ss("adding_new_point") and _ss("point_game_id") == chosen_game.game_id:
        _render_add_point_form(point_labels, chosen_game, game_points)

    if game_points:
        st.markdown("---")
        st.markdown("**Edit or Delete a Point:**")
        pt_options = {
            f"Point {p.point_id} | {seconds_to_timestamp(p.start_time_sec)} → {seconds_to_timestamp(p.end_time_sec)}": p
            for p in game_points
        }
        chosen_pt_label = st.selectbox("Select point:", list(pt_options.keys()), key="pt_sel")
        chosen_pt = pt_options[chosen_pt_label]
        _render_edit_point_form(point_labels, chosen_pt, chosen_game)


def _render_add_point_form(
    point_labels: ExpertPointLabelFile,
    game: ExpertGameSegment,
    existing_points: list,
):
    st.markdown("#### Add Point")

    prefill_start = _ss("prefill_start", game.start_time_sec)
    prefill_end = _ss("prefill_end", game.start_time_sec + CFG.review.default_rally_duration_sec)

    c1, c2 = st.columns(2)
    with c1:
        ns_in = st.text_input(
            "Start time (absolute video time)",
            value=seconds_to_timestamp(prefill_start),
            key="new_pt_start",
        )
    with c2:
        ne_in = st.text_input(
            "End time (absolute video time)",
            value=seconds_to_timestamp(prefill_end),
            key="new_pt_end",
        )
    nn = st.text_input("Notes (optional)", key="new_pt_notes")

    err = None
    ns, ne = prefill_start, prefill_end
    try:
        ns = timestamp_to_seconds(ns_in)
    except ValueError as exc:
        err = f"Start: {exc}"
    try:
        ne = timestamp_to_seconds(ne_in)
    except ValueError as exc:
        err = (err or "") + f"  End: {exc}"
    if err is None and ne <= ns:
        err = "End must be after start."
    if err is None and (ns < game.start_time_sec - 1.0 or ne > game.end_time_sec + 1.0):
        st.warning(
            f"Point times are outside the game boundary "
            f"({seconds_to_timestamp(game.start_time_sec)} → {seconds_to_timestamp(game.end_time_sec)}). "
            "Proceeding anyway."
        )
    if err:
        st.error(err)

    existing_ids = [p.point_id for p in existing_points]
    next_pid = max(existing_ids, default=0) + 1

    c_save, c_cancel = st.columns(2)
    with c_save:
        if st.button("Save Point", disabled=err is not None, key="save_new_pt"):
            dur = round(ne - ns, 3)
            new_pt = ExpertPointSegment(
                point_id=next_pid,
                game_id=game.game_id,
                segment_id=str(uuid.uuid4()),
                start_time_sec=round(ns, 3),
                end_time_sec=round(ne, 3),
                duration_sec=dur,
                label_source="manual",
                review_status=ReviewStatus.accepted,
                notes=nn or None,
            )
            point_labels.points.append(new_pt)
            save_expert_point_labels(PROJECTS_DIR, point_labels)
            _ss_set("adding_new_point", False)
            _ss_set("prefill_start", None)
            _ss_set("prefill_end", None)
            st.rerun()
    with c_cancel:
        if st.button("Cancel", key="cancel_new_pt"):
            _ss_set("adding_new_point", False)
            _ss_set("prefill_start", None)
            _ss_set("prefill_end", None)
            st.rerun()


def _render_edit_point_form(
    point_labels: ExpertPointLabelFile,
    pt: ExpertPointSegment,
    game: ExpertGameSegment,
):
    with st.expander(f"Edit Point {pt.point_id}", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            start_in = st.text_input(
                "Start time",
                value=seconds_to_timestamp(pt.start_time_sec),
                key=f"edit_pt_start_{pt.segment_id}",
            )
        with c2:
            end_in = st.text_input(
                "End time",
                value=seconds_to_timestamp(pt.end_time_sec),
                key=f"edit_pt_end_{pt.segment_id}",
            )
        notes_in = st.text_input(
            "Notes", value=pt.notes or "", key=f"edit_pt_notes_{pt.segment_id}"
        )

        ts_err = None
        ns, ne = pt.start_time_sec, pt.end_time_sec
        try:
            ns = timestamp_to_seconds(start_in)
        except ValueError as exc:
            ts_err = f"Start: {exc}"
        try:
            ne = timestamp_to_seconds(end_in)
        except ValueError as exc:
            ts_err = (ts_err or "") + f"  End: {exc}"
        if ts_err is None and ne <= ns:
            ts_err = "End must be after start."
        if ts_err:
            st.error(ts_err)

        c_save, c_del = st.columns(2)
        with c_save:
            if st.button(
                "Save Edit",
                key=f"save_edit_{pt.segment_id}",
                disabled=ts_err is not None,
            ):
                dur = round(ne - ns, 3)
                updated = pt.model_copy(update={
                    "start_time_sec": round(ns, 3),
                    "end_time_sec": round(ne, 3),
                    "duration_sec": dur,
                    "notes": notes_in or None,
                    "review_status": ReviewStatus.edited,
                })
                point_labels.points = [
                    updated if p.segment_id == pt.segment_id else p
                    for p in point_labels.points
                ]
                save_expert_point_labels(PROJECTS_DIR, point_labels)
                st.rerun()
        with c_del:
            if st.button(f"🗑 Delete Point {pt.point_id}", key=f"del_pt_{pt.segment_id}"):
                point_labels.points = [
                    p for p in point_labels.points if p.segment_id != pt.segment_id
                ]
                _reassign_point_ids(point_labels, game.game_id)
                save_expert_point_labels(PROJECTS_DIR, point_labels)
                st.rerun()


def _reassign_point_ids(point_labels: ExpertPointLabelFile, game_id: int):
    in_game = sorted(
        [p for p in point_labels.points if p.game_id == game_id],
        key=lambda p: p.start_time_sec,
    )
    others = [p for p in point_labels.points if p.game_id != game_id]
    for i, pt in enumerate(in_game):
        in_game[i] = pt.model_copy(update={"point_id": i + 1})
    point_labels.points = others + in_game


# ---------------------------------------------------------------------------
# Tab C: Export
# ---------------------------------------------------------------------------

def render_export_tab(meta, game_labels, point_labels, exclude_rejected):
    st.subheader("Export Labels")
    proj_exports = Path(PROJECTS_DIR) / game_labels.video_id / "exports"

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Game Labels**")
        if st.button("Export game labels CSV"):
            p = export_game_labels_csv(
                game_labels, proj_exports / "expert_game_labels.csv", exclude_rejected
            )
            st.success(f"Saved: {p}")
        if st.button("Export game labels JSON"):
            p = export_game_labels_json(
                game_labels, proj_exports / "expert_game_labels.json", exclude_rejected
            )
            st.success(f"Saved: {p}")

    with c2:
        st.markdown("**Point Labels**")
        if st.button("Export point labels CSV"):
            p = export_point_labels_csv(
                point_labels, proj_exports / "expert_point_labels.csv", exclude_rejected
            )
            st.success(f"Saved: {p}")
        if st.button("Export point labels JSON"):
            p = export_point_labels_json(
                point_labels, proj_exports / "expert_point_labels.json", exclude_rejected
            )
            st.success(f"Saved: {p}")

    st.markdown("---")
    st.markdown("**Training Manifest**")
    st.caption(
        "Combines game boundaries and point labels into a flat CSV for model training."
    )
    if st.button("Export training manifest CSV"):
        p = export_training_manifest_csv(
            game_labels,
            point_labels,
            meta.local_video_path,
            proj_exports / "training_manifest.csv",
            exclude_rejected,
        )
        total = len(point_labels.points)
        st.success(f"Saved: {p}  ({total} point(s) included)")


# ---------------------------------------------------------------------------
# Tab D: ML Predictions (Stage 2)
# ---------------------------------------------------------------------------

def _list_ml_runs() -> list[str]:
    """Return sorted list of run directory names under outputs/ml_runs/."""
    runs_dir = ROOT / "outputs" / "ml_runs"
    if not runs_dir.exists():
        return []
    return sorted(
        [d.name for d in runs_dir.iterdir() if d.is_dir()],
        reverse=True,
    )


def _run_prediction_subprocess(run_dir: str, video_id: str) -> bool:
    """Run predict_with_model.py as a subprocess. Returns True on success."""
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "predict_with_model.py"),
        "--run-dir", run_dir,
        "--project-id", video_id,
    ]
    with st.spinner("Running prediction… (this may take several minutes)"):
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))

    if result.returncode == 0:
        return True
    else:
        st.error("Prediction failed.")
        st.code(result.stderr[-2000:])
        return False


def render_ml_predictions_tab(
    video_id: str,
    meta,
    game_labels,
    point_labels: "ExpertPointLabelFile",
):
    st.subheader("ML Predictions (Stage 2)")
    st.caption(
        "Load predictions from a trained model run. "
        "Predictions are **candidates only** — expert labels are never overwritten. "
        "You can accept individual predicted point segments as new expert labels."
    )
    st.warning(
        "⚠ If only one video has been annotated, predictions reflect that single video only "
        "and do NOT generalize to new matches. Annotate 5–10 complete matches before "
        "treating predictions as reliable."
    )

    runs = _list_ml_runs()
    if not runs:
        st.info(
            "No trained runs found. Train a model first:\n\n"
            "```\npython3 scripts/train_model.py --project-id VIDEO_ID "
            "--task point_break --config configs/ml_default.yaml\n```"
        )
        return

    st.markdown("---")
    col_run, col_btn = st.columns([3, 1])
    with col_run:
        selected_run = st.selectbox("Select a trained run", runs, key="ml_run_sel")
    with col_btn:
        if st.button("▶ Run Prediction", use_container_width=True, type="primary"):
            run_dir = str(ROOT / "outputs" / "ml_runs" / selected_run)
            ok = _run_prediction_subprocess(run_dir, video_id)
            if ok:
                st.success("Prediction complete!")
                st.rerun()

    if selected_run:
        run_dir_path = ROOT / "outputs" / "ml_runs" / selected_run
        # Show run metadata if available
        meta_path = run_dir_path / "label_encoder.json"
        if meta_path.exists():
            with open(meta_path) as f:
                run_meta = json.load(f)
            col1, col2, col3 = st.columns(3)
            col1.metric("Task", run_meta.get("task", "?"))
            col2.metric("Classifier", run_meta.get("classifier", "?"))
            col3.metric("Extractor", run_meta.get("extractor", "?"))

        # Show run metrics if available
        metrics_path = run_dir_path / "metrics.json"
        if metrics_path.exists():
            with st.expander("Training Metrics", expanded=False):
                with open(metrics_path) as f:
                    run_metrics = json.load(f)
                val_m = run_metrics.get("val", {})
                c1, c2, c3 = st.columns(3)
                c1.metric("Val Accuracy", f"{val_m.get('accuracy', 'N/A'):.3f}" if isinstance(val_m.get("accuracy"), float) else "N/A")
                c2.metric("Val F1 (wtd)", f"{val_m.get('f1_weighted', 'N/A'):.3f}" if isinstance(val_m.get("f1_weighted"), float) else "N/A")
                c3.metric("Val ROC-AUC", f"{val_m.get('roc_auc', 'N/A'):.3f}" if isinstance(val_m.get("roc_auc"), float) else "N/A")

    st.markdown("---")

    # Load and display predictions
    pred_dir = Path(PROJECTS_DIR) / video_id / "ml_predictions"
    if not pred_dir.exists():
        st.info("No predictions yet. Select a run above and click 'Run Prediction'.")
        return

    task = "point_break"
    if selected_run:
        meta_path = ROOT / "outputs" / "ml_runs" / selected_run / "label_encoder.json"
        if meta_path.exists():
            with open(meta_path) as f:
                task = json.load(f).get("task", "point_break")

    _render_game_predictions(pred_dir, task)
    st.markdown("---")
    _render_point_predictions(pred_dir, video_id, point_labels, task)


def _render_game_predictions(pred_dir: Path, task: str):
    st.markdown("### Predicted Game Segments")
    seg_path = pred_dir / "predicted_game_segments.json"
    if not seg_path.exists():
        if task == "game_non_game":
            st.info("No predicted game segments yet.")
        else:
            st.caption("Run was trained for point_break task (no game segments).")
        return

    with open(seg_path) as f:
        segments = json.load(f)

    if not segments:
        st.info("No game segments predicted (try lowering the threshold in configs/ml_default.yaml).")
        return

    rows = [
        {
            "start_time": seconds_to_timestamp(s["start_time_sec"]),
            "end_time": seconds_to_timestamp(s["end_time_sec"]),
            "duration": seconds_to_timestamp(s.get("duration_sec", s["end_time_sec"] - s["start_time_sec"])),
            "confidence": f"{s.get('confidence', 0):.3f}",
        }
        for s in segments
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.caption(f"{len(segments)} predicted game segment(s). Review in Game Review tab before accepting.")


def _render_point_predictions(
    pred_dir: Path,
    video_id: str,
    point_labels: "ExpertPointLabelFile",
    task: str,
):
    st.markdown("### Predicted Point Segments")
    seg_path = pred_dir / "predicted_point_segments.json"
    if not seg_path.exists():
        if task == "point_break":
            st.info("No predicted point segments yet. Run prediction first.")
        else:
            st.caption("Run was trained for game_non_game task (no point segments).")
        return

    with open(seg_path) as f:
        segments = json.load(f)

    if not segments:
        st.info("No point segments predicted (try lowering the threshold in configs/ml_default.yaml).")
        return

    accepted_starts = {round(p.start_time_sec, 1) for p in point_labels.points}

    def _seg_accepted(seg_start: float) -> bool:
        t = round(seg_start, 1)
        return any(abs(t - a) <= 1.0 for a in accepted_starts)

    rows = [
        {
            "#": i + 1,
            "status": "✓" if _seg_accepted(s["start_time_sec"]) else "—",
            "start_time": seconds_to_timestamp(s["start_time_sec"]),
            "end_time": seconds_to_timestamp(s["end_time_sec"]),
            "duration": seconds_to_timestamp(s.get("duration_sec", s["end_time_sec"] - s["start_time_sec"])),
            "confidence": f"{s.get('confidence', 0):.3f}",
        }
        for i, s in enumerate(segments)
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    n_accepted = sum(1 for s in segments if _seg_accepted(s["start_time_sec"]))
    st.caption(
        f"{len(segments)} predicted segment(s) — **{n_accepted} accepted**, {len(segments) - n_accepted} pending.  "
        "Bulk-accept all below, then fix mistakes in the Point Labeling tab."
    )

    # --- Load active games (shared by bulk and single accept) ---
    try:
        from app.storage import load_expert_game_labels as _load_gl
        _gl = _load_gl(PROJECTS_DIR, video_id)
        active_games = [
            g for g in _gl.games
            if g.review_status.value in {"accepted", "edited", "added"}
        ]
    except Exception:
        active_games = []

    if not active_games:
        st.warning("No accepted game boundaries found. Accept a game in the Game Review tab first.")
        return

    # --- Bulk Accept All ---
    st.markdown("---")
    st.markdown("**Bulk Accept All Predictions**")

    # Preview: how many segments map to each game
    def _find_game(seg, games):
        for g in games:
            if g.start_time_sec <= seg["start_time_sec"] <= g.end_time_sec:
                return g
        return None

    game_counts = {}
    outside_count = 0
    for s in segments:
        g = _find_game(s, active_games)
        if g:
            game_counts[g.game_id] = game_counts.get(g.game_id, 0) + 1
        else:
            outside_count += 1

    preview_parts = [f"Game {gid}: {cnt}" for gid, cnt in sorted(game_counts.items())]
    if outside_count:
        preview_parts.append(f"outside any game: {outside_count} (will be skipped)")
    st.caption("  |  ".join(preview_parts))

    if st.button(f"⚡ Bulk Accept All {len(segments)} Segments", type="primary", key="bulk_accept_btn"):
        import uuid as _uuid
        from app.storage import save_expert_point_labels as _save_pl

        existing_starts = {round(p.start_time_sec, 1) for p in point_labels.points}
        accepted_count = 0
        skipped_dup = 0
        skipped_outside = 0

        # Build per-game point_id counters starting after existing points
        game_id_counters: dict[int, int] = {}
        for g in active_games:
            existing_in_game = [p.point_id for p in point_labels.points if p.game_id == g.game_id]
            game_id_counters[g.game_id] = max(existing_in_game, default=0)

        for s in sorted(segments, key=lambda x: x["start_time_sec"]):
            # Skip duplicates (same start within 0.5 s)
            if round(s["start_time_sec"], 1) in existing_starts:
                skipped_dup += 1
                continue

            matched_game = _find_game(s, active_games)
            if matched_game is None:
                skipped_outside += 1
                continue

            game_id_counters[matched_game.game_id] += 1
            pid = game_id_counters[matched_game.game_id]

            new_pt = ExpertPointSegment(
                point_id=pid,
                game_id=matched_game.game_id,
                segment_id=str(_uuid.uuid4()),
                start_time_sec=round(s["start_time_sec"], 3),
                end_time_sec=round(s["end_time_sec"], 3),
                duration_sec=round(s["end_time_sec"] - s["start_time_sec"], 3),
                label_source="ml_prediction",
                review_status=ReviewStatus.accepted,
                notes=f"Bulk-accepted from ML run: {s.get('source_model_run_id', '?')}",
            )
            point_labels.points.append(new_pt)
            existing_starts.add(round(s["start_time_sec"], 1))
            accepted_count += 1

        _save_pl(PROJECTS_DIR, point_labels)

        parts = [f"**{accepted_count} segments accepted**"]
        if skipped_dup:
            parts.append(f"{skipped_dup} skipped (already labeled)")
        if skipped_outside:
            parts.append(f"{skipped_outside} skipped (outside game boundaries)")
        st.success("  |  ".join(parts) + ".  Go to the **Point Labeling** tab to review and fix.")
        st.rerun()

    st.markdown("---")
    # Accept prediction as expert label (with editable times)
    st.markdown("**Accept a single predicted segment:**")
    seg_options = {
        f"{'✓ ' if _seg_accepted(s['start_time_sec']) else ''}"
        f"Segment {i+1}: {seconds_to_timestamp(s['start_time_sec'])} → {seconds_to_timestamp(s['end_time_sec'])} (conf={s.get('confidence', 0):.2f})": s
        for i, s in enumerate(segments)
    }
    first_pending = next(
        (i for i, s in enumerate(segments) if not _seg_accepted(s["start_time_sec"])),
        0,
    )
    chosen_label = st.selectbox("Segment to accept:", list(seg_options.keys()), key="ml_seg_sel", index=first_pending)
    chosen_seg = seg_options[chosen_label]

    game_opts = {
        f"Game {g.game_id} ({g.review_status.value})": g.game_id
        for g in active_games
    }
    chosen_game_label = st.selectbox("Assign to game:", list(game_opts.keys()), key="ml_game_sel")
    chosen_game_id = game_opts[chosen_game_label]

    col_s, col_e = st.columns(2)
    with col_s:
        start_in = st.text_input(
            "Start time (editable)",
            value=seconds_to_timestamp(chosen_seg["start_time_sec"]),
            key="ml_accept_start",
        )
    with col_e:
        end_in = st.text_input(
            "End time (editable)",
            value=seconds_to_timestamp(chosen_seg["end_time_sec"]),
            key="ml_accept_end",
        )
    notes_in = st.text_input("Notes (optional)", key="ml_accept_notes")

    if st.button("✓ Accept as Expert Label", type="primary"):
        import uuid as _uuid
        try:
            start_sec = round(timestamp_to_seconds(start_in), 3)
            end_sec = round(timestamp_to_seconds(end_in), 3)
            if end_sec <= start_sec:
                st.error("End time must be after start time.")
                st.stop()
        except Exception:
            st.error("Invalid time format. Use mm:ss.mmm (e.g. 08:13.200).")
            st.stop()

        existing_ids = [p.point_id for p in point_labels.points if p.game_id == chosen_game_id]
        next_pid = max(existing_ids, default=0) + 1

        new_pt = ExpertPointSegment(
            point_id=next_pid,
            game_id=chosen_game_id,
            segment_id=str(_uuid.uuid4()),
            start_time_sec=start_sec,
            end_time_sec=end_sec,
            duration_sec=round(end_sec - start_sec, 3),
            label_source="ml_prediction",
            review_status=ReviewStatus.accepted,
            notes=notes_in or f"Accepted from ML run: {chosen_seg.get('source_model_run_id', '?')}",
        )
        point_labels.points.append(new_pt)
        from app.storage import save_expert_point_labels as _save_pl
        _save_pl(PROJECTS_DIR, point_labels)
        st.success(
            f"Accepted as Point {next_pid} in Game {chosen_game_id}. "
            "You can edit it further in the Point Labeling tab."
        )
        st.rerun()


def game_labels_for_accept(video_id: str):
    """Helper to avoid circular import in lambda."""
    return []


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    video_id = render_sidebar()

    if not video_id or not project_exists(PROJECTS_DIR, video_id):
        render_project_entry()
        return

    meta, game_labels, point_labels, pred_map, analysis_state = load_project_data(video_id)

    st.title(f"Badminton Rally Tool — {meta.title}")

    col_title, col_back = st.columns([5, 1])
    with col_back:
        if st.button("← Close Project"):
            _ss_set("video_id", None)
            st.rerun()

    render_analysis_state(analysis_state)
    render_metadata(meta)

    st.markdown("---")

    tab_games, tab_points, tab_export, tab_ml = st.tabs(
        ["🏸 Game Review", "📝 Point Labeling", "📤 Export", "🤖 ML Predictions"]
    )

    with tab_games:
        render_game_review(meta, game_labels, pred_map)

    with tab_points:
        render_point_labeling(meta, game_labels, point_labels)

    with tab_export:
        exclude_rej = st.checkbox(
            "Exclude rejected on export", value=CFG.export.exclude_rejected
        )
        render_export_tab(meta, game_labels, point_labels, exclude_rej)

    with tab_ml:
        render_ml_predictions_tab(video_id, meta, game_labels, point_labels)


if __name__ == "__main__":
    main()
