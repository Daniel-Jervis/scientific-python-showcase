'''
Uses Streamlit for a graphical user interface for the Underwater Pulse Analyser.
Read data_tool.py for usage notes and configuration details.
'''

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import soundfile as sf
import os
from datetime import datetime, timedelta

import data_tool
from data_tool import OCTAVE_FREQS, pressure_scale

EPOCH = datetime(2000, 1, 1)

METRIC_OPTS = ["pk", "pk2pk", "rms", "UWss", "P_Len", "Kurtosis", "Skew", "crestFactor"]
METRIC_LABELS = {
    "pk":          "Peak Level (dB re 1 µPa)",
    "pk2pk":       "Peak-to-Peak (dB re 1 µPa)",
    "rms":         "RMS Level (dB re 1 µPa)",
    "UWss":        "Unweighted SEL (dB re 1 µPa²s)",
    "P_Len":       "Pulse Length (s)",
    "Kurtosis":    "Kurtosis",
    "Skew":        "Skewness",
    "crestFactor": "Crest Factor",
}

def recompute_cumulative(df):
    """Recompute cumulative SEL columns from per-pulse values after filtering."""
    df = df.copy().reset_index(drop=True)
    for key in ['UW', 'LF', 'HF', 'VHF', 'SI', 'PCW', 'OCW']:
        ss_col, cum_col = f'{key}ss', f'{key}cum'
        if ss_col not in df.columns:
            continue
        linear = df[ss_col].apply(lambda v: 10 ** (v / 10) if v > -999 else 0.0)
        cum = linear.cumsum()
        df[cum_col] = cum.apply(lambda v: round(10 * np.log10(v), 2) if v > 0 else -999.0)
    return df

st.set_page_config(page_title="Underwater Pulse Analyser", layout="wide")
st.title("Underwater Pulse Analyser")

# Sidebar
with st.sidebar:
    st.header("Hydrophone Config")
    sensitivity = st.number_input("Sensitivity (dB re 1 V/µPa)", value=-195, step=1)
    adc_v = st.number_input("ADC Voltage (V)", value=2.5, step=0.1, format="%.1f")
    threshold = st.slider(
        "Detection Threshold", 5, 60, 24,
        help="Multiplier above noise floor: higher value detects fewer, stronger pulses",
    )

# File Tabs
tab_process, tab_load = st.tabs(["Process New File", "Load Existing Results"])

with tab_process:
    input_mode = st.radio("Input mode", ["Single file", "Folder"], horizontal=True)
    if input_mode == "Single file":
        wav_path_in = st.text_input(
            "WAV File Path",
            placeholder="AudioFiles/channelA_2026-03-20_22-13-34.wav",
        )
        folder_path_in = None
    else:
        folder_path_in = st.text_input(
            "Folder Path",
            placeholder="AudioFiles/",
            help="All WAV files in the folder will be processed together",
        )
        wav_path_in = None

    run_disabled = not (wav_path_in or folder_path_in)
    if st.button("Run Processing", type="primary", disabled=run_disabled):
        if wav_path_in:
            if not os.path.exists(wav_path_in):
                st.error(f"File not found: {wav_path_in}")
            else:
                prog = st.progress(0, text="Starting…")

                def on_progress(current, total):
                    prog.progress(current / total, text=f"Pulse {current} / {total}")

                df_new = data_tool.process(
                    wav_path_in,
                    sensitivity=sensitivity,
                    adc_voltage_V=adc_v,
                    threshold=threshold,
                    on_progress=on_progress,
                )
                prog.empty()
                st.success(f"Complete: {len(df_new)} pulses detected")
                for k in ("wav_folder", "selected_pulse", "waveform_pulse_select"):
                    st.session_state.pop(k, None)
                st.session_state.update(
                    df=df_new,
                    wav_path=wav_path_in,
                    scale=pressure_scale(sensitivity, adc_v),
                    outlier_indices=set(),
                )
        else:
            if not os.path.isdir(folder_path_in):
                st.error(f"Folder not found: {folder_path_in}")
            else:
                wav_files = [f for f in os.listdir(folder_path_in) if f.lower().endswith('.wav')]
                if not wav_files:
                    st.error("No WAV files found in that folder.")
                else:
                    prog = st.progress(0, text="Starting…")
                    file_caption = st.empty()

                    def on_folder_progress(file_num, file_total, pulse_cur, pulse_tot, fname):
                        file_caption.caption(f"Processing: {fname}")
                        overall = (file_num + pulse_cur / max(pulse_tot, 1)) / file_total
                        prog.progress(overall, text=f"File {file_num + 1}/{file_total} — Pulse {pulse_cur}/{pulse_tot}")

                    df_new = data_tool.process_folder(
                        folder_path_in,
                        sensitivity=sensitivity,
                        adc_voltage_V=adc_v,
                        threshold=threshold,
                        on_progress=on_folder_progress,
                    )
                    prog.empty()
                    file_caption.empty()
                    st.success(f"Complete: {len(df_new)} pulses detected across {len(wav_files)} file(s)")
                    for k in ("wav_path", "selected_pulse", "waveform_pulse_select"):
                        st.session_state.pop(k, None)
                    st.session_state.update(
                        df=df_new,
                        wav_folder=folder_path_in,
                        scale=pressure_scale(sensitivity, adc_v),
                        outlier_indices=set(),
                    )

with tab_load:
    lc1, lc2 = st.columns(2)
    csv_in = lc1.text_input("Results CSV Path")
    wav_in = lc2.text_input("WAV File/Folder Path (optional, for waveform preview)")
    if st.button("Load", disabled=not csv_in):
        if not os.path.exists(csv_in):
            st.error(f"File not found: {csv_in}")
        else:
            df_loaded = pd.read_csv(csv_in)
            update = dict(df=df_loaded, scale=pressure_scale(sensitivity, adc_v), outlier_indices=set())
            for k in ("wav_path", "wav_folder", "selected_pulse", "waveform_pulse_select"):
                st.session_state.pop(k, None)
            if wav_in:
                if os.path.isdir(wav_in):
                    update["wav_folder"] = wav_in
                elif os.path.exists(wav_in):
                    update["wav_path"] = wav_in
            st.session_state.update(**update)
            st.success(f"Loaded {len(df_loaded)} pulses from {os.path.basename(csv_in)}")

# Stop here if no data
if "df" not in st.session_state:
    st.stop()

df = st.session_state["df"].copy()
df["Time"] = df["DT"].apply(lambda s: EPOCH + timedelta(seconds=int(s)))

outlier_set = st.session_state.get("outlier_indices", set())
df_active = recompute_cumulative(df[~df["Index"].isin(outlier_set)])

st.divider()

# Summary
st.subheader("Summary")

if outlier_set:
    info_col, clear_col = st.columns([5, 1])
    info_col.caption(f"{len(outlier_set)} pulse(s) marked as outliers and excluded from all stats and output.")
    if clear_col.button("Clear outliers"):
        st.session_state["outlier_indices"] = set()
        st.rerun()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Pulses (active)", f"{len(df_active):,}")
m2.metric("Max Peak Level", f"{df_active['pk'].max():.1f} dB" if len(df_active) else "—")
m3.metric("Mean RMS Level", f"{df_active['rms'].mean():.1f} dB" if len(df_active) else "—")
m4.metric("Cumulative UW SEL", f"{df_active['UWcum'].iloc[-1]:.1f} dB" if len(df_active) else "—")

# Charts
st.subheader("Analysis")

# Pulse Timeline (full width)
hdr_col, sel_col = st.columns([5, 1])
hdr_col.markdown("**Pulse Timeline** (Click a pulse to preview its waveform; use the □ toolbar button to box-select pulses for outlier marking)")
y_metric = sel_col.selectbox("Y axis", METRIC_OPTS, key="timeline_y")
y_label = METRIC_LABELS.get(y_metric, y_metric)

previewed_pulse = st.session_state.get("selected_pulse")

fig_tl = go.Figure()

active_df = df[~df["Index"].isin(outlier_set)]
if len(active_df):
    sel_pos = next(
        (i for i, idx in enumerate(active_df["Index"]) if idx == previewed_pulse), 0
    )
    fig_tl.add_trace(go.Scatter(
        x=active_df["Time"],
        y=active_df[y_metric],
        mode="markers",
        marker=dict(size=4, color="steelblue"),
        selectedpoints=[sel_pos],
        selected=dict(marker=dict(color="orange", size=9)),
        unselected=dict(marker=dict(color="steelblue", opacity=1.0, size=4)),
        name="Active",
        customdata=active_df["Index"].tolist(),
        hovertemplate=f"Pulse %{{customdata}}<br>{y_metric} = %{{y:.2f}}<extra></extra>",
    ))

outlier_df = df[df["Index"].isin(outlier_set)]
if len(outlier_df):
    fig_tl.add_trace(go.Scatter(
        x=outlier_df["Time"],
        y=outlier_df[y_metric],
        mode="markers",
        marker=dict(size=4, color="salmon"),
        name="Outlier",
        customdata=outlier_df["Index"].tolist(),
        hovertemplate=f"Pulse %{{customdata}}<br>{y_metric} = %{{y:.2f}}<extra></extra>",
    ))

fig_tl.update_layout(
    yaxis_title=y_label,
    xaxis_title="",
    margin=dict(l=0, r=0, t=20, b=0),
    height=280,
    legend=dict(orientation="h", y=1.12, x=0),
    dragmode="zoom",
)

tl_event = st.plotly_chart(
    fig_tl,
    use_container_width=True,
    on_select="rerun",
    selection_mode=["box", "lasso", "points"],
    key="timeline",
)

selected_pts = tl_event.selection.points if (tl_event and tl_event.selection) else []
if selected_pts:
    selected_indices = {int(p["customdata"]) for p in selected_pts if "customdata" in p}

    if len(selected_pts) == 1:
        clicked_idx = int(selected_pts[0]["customdata"])
        st.session_state["waveform_pulse_select"] = clicked_idx
        if clicked_idx != st.session_state.get("selected_pulse"):
            # Selection changed: update and rerun so the orange highlight moves.
            st.session_state["selected_pulse"] = clicked_idx
            st.rerun()

    new_outliers = selected_indices - outlier_set
    msg = f"{len(selected_indices)} pulse(s) selected"
    if new_outliers:
        msg += f" ({len(new_outliers)} not yet marked)"
    sc1, sc2 = st.columns([3, 1])
    sc1.caption(msg)
    if sc2.button("Mark as outlier(s)", type="primary", disabled=not new_outliers):
        st.session_state.setdefault("outlier_indices", set()).update(new_outliers)
        st.rerun()
elif previewed_pulse is not None and previewed_pulse not in outlier_set:
    sc1, sc2 = st.columns([3, 1])
    sc1.caption("1 pulse(s) selected")
    if sc2.button("Mark as outlier(s)", type="primary"):
        st.session_state.setdefault("outlier_indices", set()).update({previewed_pulse})
        st.rerun()

# Waveform Preview (full width, directly under timeline)
st.markdown("**Waveform Preview**")

wav_path_session = st.session_state.get("wav_path")
wav_folder_session = st.session_state.get("wav_folder")

if not wav_path_session and not wav_folder_session:
    st.info("Provide a WAV file path to enable waveform preview.")
else:
    pk_lookup = dict(zip(df["Index"], df["pk"]))
    pulse_list = df["Index"].tolist()

    # Ensure the waveform selectbox key points to a valid pulse.
    if (
        "waveform_pulse_select" not in st.session_state
        or st.session_state["waveform_pulse_select"] not in pulse_list
    ):
        st.session_state["waveform_pulse_select"] = pulse_list[0]

    selected = st.selectbox(
        "Select pulse",
        pulse_list,
        key="waveform_pulse_select",
        format_func=lambda i: (
            f"Pulse {i}: pk = {pk_lookup[i]:.1f} dB"
            + ("  [outlier]" if i in outlier_set else "")
        ),
    )
    # Keep selected_pulse in sync so the chart highlight updates when the user manually changes the dropdown.
    st.session_state["selected_pulse"] = selected

    row = df[df["Index"] == selected].iloc[0]
    start = int(row["StartSample"])
    t1, t2 = int(row["T1"]), int(row["T2"])
    n = int(row["t100Len"])

    wav_file_path = (
        os.path.join(wav_folder_session, row["FName"])
        if wav_folder_session
        else wav_path_session
    )

    try:
        with sf.SoundFile(wav_file_path) as f:
            fs = f.samplerate
            f.seek(start)
            chunk = f.read(n, dtype="float64", always_2d=False)
        if chunk.ndim > 1:
            chunk = chunk[:, 0]
        pressure = chunk * pressure_scale(sensitivity, adc_v)
        time_ms = np.arange(len(chunk)) / fs * 1000

        fig_wf = go.Figure()
        fig_wf.add_vrect(
            x0=float(time_ms[t1]),
            x1=float(time_ms[min(t2, n - 1)]),
            fillcolor="lightblue",
            opacity=0.3,
            layer="below",
            line_width=0,
            annotation_text="T90",
            annotation_position="top left",
        )
        fig_wf.add_trace(go.Scatter(
            x=time_ms,
            y=pressure,
            mode="lines",
            line=dict(width=1, color="steelblue"),
            name="",
        ))
        fig_wf.update_layout(
            xaxis_title="Time (ms)",
            yaxis_title="Pressure (µPa)",
            margin=dict(l=0, r=0, t=20, b=0),
            height=300,
            showlegend=False,
        )
        st.plotly_chart(fig_wf, use_container_width=True)
    except Exception as e:
        st.error(f"Could not read waveform: {e}")

# Spectrum + Histogram (side by side)
col_l, col_r = st.columns(2)

with col_l:
    st.markdown("**Mean 1/3 Octave Spectrum**")
    oct_cols = [f"{f}_hz" for f in OCTAVE_FREQS]
    if len(df_active):
        mean_spec = df_active[oct_cols].replace(-999.0, np.nan).mean()
    else:
        mean_spec = pd.Series([np.nan] * len(oct_cols), index=oct_cols)
    fig_sp = go.Figure(go.Scatter(
        x=OCTAVE_FREQS,
        y=mean_spec.values,
        mode="lines+markers",
        line=dict(color="steelblue"),
        marker=dict(size=6, color="steelblue"),
    ))
    fig_sp.update_layout(
        xaxis_title="Centre Frequency (Hz)",
        xaxis_type="log",
        yaxis_title="Mean SEL (dB re 1 µPa²s)",
        margin=dict(l=0, r=0, t=20, b=0),
        height=280,
    )
    st.plotly_chart(fig_sp, use_container_width=True)

with col_r:
    st.markdown("**Histogram**")
    hist_col = st.selectbox("Metric", METRIC_OPTS, key="hist_metric")
    fig_hist = px.histogram(df_active, x=hist_col, nbins=40, color_discrete_sequence=["steelblue"])
    fig_hist.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=240)
    st.plotly_chart(fig_hist, use_container_width=True)

# Data Table + Download
st.subheader("Results Table")
display_cols = [c for c in df_active.columns if c != "Time"]
st.dataframe(df_active[display_cols], use_container_width=True, height=400, hide_index=True)
csv_bytes = df_active[display_cols].to_csv(index=False).encode()
st.download_button("Download CSV", csv_bytes, file_name="PileResults.csv", mime="text/csv")