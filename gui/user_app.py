#!/usr/bin/env python3
"""
Public-facing badminton match analysis app.

Users paste a YouTube URL; the app downloads the match, runs the ML pipeline,
and shows game segments + per-rally duration statistics with a CSV download.

Launch:
    streamlit run gui/user_app.py --server.port 8502
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.video_utils import seconds_to_timestamp, timestamp_to_seconds

st.set_page_config(
    page_title="羽球比賽分析",
    page_icon="🏸",
    layout="wide",
)

# ── Header ─────────────────────────────────────────────────────────────────
st.title("羽球比賽分析")
st.caption("輸入 YouTube 比賽網址，自動偵測各局時段與每分比賽時長。")
st.markdown("---")

# ── Input form ─────────────────────────────────────────────────────────────
col_url, col_name = st.columns([3, 2])
with col_url:
    url = st.text_input(
        "YouTube 影片網址",
        placeholder="https://www.youtube.com/watch?v=...",
    )
with col_name:
    match_name = st.text_input(
        "比賽名稱（選填）",
        placeholder="例：2024 巴黎奧運 男單決賽",
    )

st.markdown("---")
manual_segments = None
use_manual = False
with st.expander("局數設定（選填）"):
    st.caption("若系統自動偵測局數不準，可在此手動輸入各局邊界。格式：MM:SS 或 HH:MM:SS")
    use_manual = st.checkbox("手動輸入各局邊界", key="use_manual_games")
    if use_manual:
        n_games = int(st.number_input("局數", min_value=1, max_value=5, value=3, step=1, key="n_games_input"))
        _rows: list = []
        _all_valid = True
        for _i in range(n_games):
            _cs, _ce = st.columns(2)
            with _cs:
                _s_in = st.text_input(f"第 {_i + 1} 局 開始時間", placeholder="HH:MM:SS", key=f"g_s_{_i}")
            with _ce:
                _e_in = st.text_input(f"第 {_i + 1} 局 結束時間", placeholder="HH:MM:SS", key=f"g_e_{_i}")
            if _s_in and _e_in:
                try:
                    _s = timestamp_to_seconds(_s_in)
                    _e = timestamp_to_seconds(_e_in)
                    if _e > _s:
                        _rows.append({"start_time_sec": round(_s, 3), "end_time_sec": round(_e, 3)})
                    else:
                        st.error(f"第 {_i + 1} 局：結束時間必須晚於開始時間")
                        _all_valid = False
                except ValueError:
                    st.error(f"第 {_i + 1} 局：時間格式錯誤，請使用 MM:SS 或 HH:MM:SS")
                    _all_valid = False
            else:
                _all_valid = False
        if _all_valid and len(_rows) == n_games:
            manual_segments = _rows
            st.success(f"✓ 已設定 {n_games} 局邊界")

analyze_btn = st.button(
    "開始分析",
    type="primary",
    disabled=not bool(url) or (use_manual and manual_segments is None),
)

# ── Analysis ───────────────────────────────────────────────────────────────
if analyze_btn and url:
    st.session_state.pop("results", None)
    st.session_state.pop("error", None)

    progress_bar = st.progress(0.0)
    status_box = st.empty()

    def _update(msg: str, pct: float):
        progress_bar.progress(min(pct, 1.0))
        status_box.info(msg)

    try:
        from app.ml.public_pipeline import run_analysis
        results = run_analysis(url, match_name=match_name or None, progress=_update, manual_game_segments=manual_segments)
        progress_bar.progress(1.0)
        status_box.success("分析完成！")
        st.session_state["results"] = results
    except Exception as exc:
        progress_bar.empty()
        status_box.error(f"分析失敗：{exc}")
        st.session_state["error"] = str(exc)

# ── Results ────────────────────────────────────────────────────────────────
results = st.session_state.get("results")
if not results:
    st.stop()

st.markdown("---")
title = results.get("title", "")
if title:
    st.subheader(title)

games: list = results.get("game_segments", [])
rallies: list = results.get("rallies", [])

# ── Game segments table ────────────────────────────────────────────────────
st.markdown("### 比賽局數")
if games:
    game_df = pd.DataFrame([
        {
            "局次": f"第 {g['game_num']} 局",
            "開始時間": seconds_to_timestamp(g["start_sec"]),
            "結束時間": seconds_to_timestamp(g["end_sec"]),
            "時長（分鐘）": round(g["duration_sec"] / 60, 1),
            "分數筆數": g["n_rallies"],
        }
        for g in games
    ])
    st.dataframe(game_df, use_container_width=True, hide_index=True)
else:
    st.info("未偵測到比賽局數。建議確認影片為完整官方轉播。")

# ── Rally duration chart ───────────────────────────────────────────────────
st.markdown("### 每分比賽時長")
in_game_rallies = [r for r in rallies if r["game_num"] > 0]
if in_game_rallies:
    import plotly.graph_objects as go

    _all_game_nums = sorted(set(r["game_num"] for r in in_game_rallies))
    selected_games = st.multiselect(
        "顯示局次",
        options=_all_game_nums,
        default=_all_game_nums,
        format_func=lambda x: f"第 {x} 局",
        key="chart_game_filter",
    )
    in_game_rallies = [r for r in in_game_rallies if r["game_num"] in selected_games]
    game_nums = sorted(set(r["game_num"] for r in in_game_rallies))
    if not game_nums:
        st.info("請至少選擇一局以顯示圖表。")

    fig = go.Figure()
    palette = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed"]

    for idx, gn in enumerate(game_nums):
        gr = [r for r in in_game_rallies if r["game_num"] == gn]
        color = palette[idx % len(palette)]
        fig.add_trace(go.Scatter(
            x=[r["rally_num"] for r in gr],
            y=[r["duration_sec"] for r in gr],
            mode="lines+markers",
            name=f"第 {gn} 局",
            line=dict(color=color, width=2),
            marker=dict(size=5, color=color),
            hovertemplate=(
                "第 %{x} 分：%{y:.1f} 秒"
                f"<extra>第 {gn} 局</extra>"
            ),
        ))

    fig.update_layout(
        xaxis_title="分序",
        yaxis_title="時長（秒）",
        legend_title="局次",
        height=420,
        margin=dict(l=50, r=20, t=20, b=50),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # summary stats per game
    st.markdown("#### 各局統計")
    stats_rows = []
    for gn in game_nums:
        gr = [r["duration_sec"] for r in in_game_rallies if r["game_num"] == gn]
        stats_rows.append({
            "局次": f"第 {gn} 局",
            "分數": len(gr),
            "平均時長（秒）": round(sum(gr) / len(gr), 1) if gr else 0,
            "最長（秒）": max(gr) if gr else 0,
            "最短（秒）": min(gr) if gr else 0,
        })
    st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

    # CSV download
    rally_df = pd.DataFrame([
        {
            "局次": r["game_num"],
            "分序": r["rally_num"],
            "開始時間": seconds_to_timestamp(r["start_sec"]),
            "結束時間": seconds_to_timestamp(r["end_sec"]),
            "時長（秒）": r["duration_sec"],
        }
        for r in in_game_rallies
    ])
    csv_bytes = rally_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    video_id = results.get("video_id", "match")
    st.download_button(
        label="下載 CSV（每分時長）",
        data=csv_bytes,
        file_name=f"{video_id}_rallies.csv",
        mime="text/csv",
    )
else:
    st.info("未偵測到有效的比賽分數。")
