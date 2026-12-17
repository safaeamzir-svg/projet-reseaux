from __future__ import annotations

from pathlib import Path
import time
import altair as alt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
import streamlit as st

from ai_service import StreamingAnomalyDetector

st.set_page_config(
    page_title="Smart Factory ML Dashboard",
    page_icon="🏭",
    layout="wide",
)


def load_csv_df(csv_path_str: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path_str)
    if "step" in df.columns:
        df = df.sort_values("step").reset_index(drop=True)
    return df


@st.cache_data
def run_stream_inference_cached(
    csv_path_str: str,
    mtime_ns: int,
    artifacts_dir_str: str,
    model_name: str,
    debounce_k: int,
    debounce_m: int,
    max_rows: int,
) -> pd.DataFrame:
    _ = mtime_ns  # Bust cache automatically when live CSV grows on disk
    df = load_csv_df(csv_path_str)
    detector = StreamingAnomalyDetector(
        artifacts_dir=Path(artifacts_dir_str),
        model_name=model_name,
        window=10,
        min_buffer=5,
        debounce_k=debounce_k,
        debounce_m=debounce_m,
    )
    records = []
    subset = df.iloc[:max_rows].to_dict(orient="records")
    for row in subset:
        pred = detector.process_reading(row)
        merged = {
            **row,
            **{
                k: v
                for k, v in pred.items()
                if k not in row or k in {"is_anomaly", "alert_level", "risk_score", "debounce_hits", "cause_hint"}
            },
            "pred_is_anomaly": pred["is_anomaly"],
            "alert_level": pred["alert_level"],
            "alarm_triggered": pred["alarm_triggered"],
            "risk_score": pred["risk_score"],
            "normality_score": pred["normality_score"],
            "debounce_hits": pred["debounce_hits"],
            "cause_hint": pred["cause_hint"],
        }
        records.append(merged)
    return pd.DataFrame(records)


def compute_performance_ratios(res_df: pd.DataFrame, risk_threshold: float) -> dict:
    active = res_df[res_df["alert_level"] != "WARMUP"].copy()
    if len(active) == 0:
        active = res_df.copy()

    y_pred = ((active["pred_is_anomaly"] == 1) | (active["risk_score"] >= risk_threshold)).astype(int).to_numpy()

    total_events = len(res_df)
    ok_count = int((res_df["alert_level"] == "OK").sum())
    warn_count = int((res_df["alert_level"] == "WARNING").sum())
    crit_count = int((res_df["alert_level"] == "CRITICAL").sum())

    anomaly_rate = float(np.mean(y_pred)) if len(y_pred) > 0 else 0.0
    critical_ratio = float(crit_count / total_events) if total_events > 0 else 0.0
    healthy_ratio = float(ok_count / total_events) if total_events > 0 else 0.0

    has_gt = "is_anomaly" in active.columns and active["is_anomaly"].notna().any()
    metrics = {
        "total_events": total_events,
        "ok_count": ok_count,
        "warn_count": warn_count,
        "crit_count": crit_count,
        "healthy_ratio": healthy_ratio,
        "anomaly_rate": anomaly_rate,
        "critical_ratio": critical_ratio,
        "has_ground_truth": bool(has_gt),
    }

    if has_gt:
        y_true = pd.to_numeric(active["is_anomaly"], errors="coerce").fillna(0).astype(int).to_numpy()
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        metrics.update(
            {
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "accuracy": float((tp + tn) / max(len(y_true), 1)),
                "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
            }
        )

    return metrics


def _prep_chart_df(res_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    df = res_df.reset_index(drop=True).copy()
    if "step" in df.columns and df["step"].notna().any():
        x_col = "step"
    else:
        x_col = "event_idx"
        df["event_idx"] = np.arange(len(df))
    return df, x_col


def render_risk_chart(res_df: pd.DataFrame, risk_threshold: float) -> None:
    """1. Dynamic ML Risk Score + Threshold + WARNING/CRITICAL markers."""
    if len(res_df) == 0 or "risk_score" not in res_df.columns:
        st.info("No risk score data available yet.")
        return

    df, x_col = _prep_chart_df(res_df)
    df["threshold_line"] = risk_threshold
    tooltip_cols = [
        c for c in [x_col, "risk_score", "alert_level", "debounce_hits", "cause_hint"] if c in df.columns
    ]

    base = alt.Chart(df).encode(x=alt.X(f"{x_col}:Q", title="Step / Event"))
    risk_line = base.mark_line(color="#e11d48", strokeWidth=2.5).encode(
        y=alt.Y("risk_score:Q", title="Risk Score", scale=alt.Scale(domain=[0, 1.05])),
        tooltip=tooltip_cols,
    )
    thresh_line = base.mark_line(color="#64748b", strokeDash=[5, 4], strokeWidth=1.5).encode(
        y=alt.Y("threshold_line:Q")
    )
    layers = [risk_line, thresh_line]

    if "alert_level" in df.columns:
        alerts = df[df["alert_level"].isin(["WARNING", "CRITICAL"])]
        if len(alerts) > 0:
            pts = (
                alt.Chart(alerts)
                .mark_circle(size=60)
                .encode(
                    x=alt.X(f"{x_col}:Q"),
                    y=alt.Y("risk_score:Q"),
                    color=alt.Color(
                        "alert_level:N",
                        scale=alt.Scale(domain=["WARNING", "CRITICAL"], range=["#f59e0b", "#dc2626"]),
                    ),
                    tooltip=tooltip_cols,
                )
            )
            layers.append(pts)

    st.altair_chart(alt.layer(*layers).properties(height=260).interactive(), width="stretch")


def render_process_chart(res_df: pd.DataFrame) -> None:
    """2. Dynamic Machine/Process chart: temperature (°C), PLC load (%), and RPM."""
    if len(res_df) == 0:
        st.info("No process telemetry available yet.")
        return

    df, x_col = _prep_chart_df(res_df)
    melt_cols = [c for c in ["temp_c", "plc_load_pct", "rotational_speed_rpm"] if c in df.columns]
    if not melt_cols:
        st.info("No temperature, load, or RPM columns in current stream.")
        return

    long_df = df.melt(id_vars=[x_col], value_vars=melt_cols, var_name="signal", value_name="value")
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    long_df = long_df.dropna(subset=["value"])

    chart = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(f"{x_col}:Q", title="Step / Event"),
            y=alt.Y("value:Q", title="Signal Value"),
            color=alt.Color("signal:N", title="Machine Signal"),
            tooltip=[x_col, "signal", "value"],
        )
        .properties(height=260)
        .interactive()
    )
    st.altair_chart(chart, width="stretch")


def render_cisco_iot_chart(res_df: pd.DataFrame) -> None:
    """3. Dynamic Cisco/IoT sensor chart: sound_db, humidity_pct, acoustic_freq_hz."""
    if len(res_df) == 0:
        st.info("No Cisco/IoT sensor data yet.")
        return

    df, x_col = _prep_chart_df(res_df)
    iot_cols = [c for c in ["sound_db", "humidity_pct", "acoustic_freq_hz"] if c in df.columns]
    if not iot_cols:
        st.info("Columns `sound_db`, `humidity_pct`, and `acoustic_freq_hz` are not present yet.")
        return

    long_df = df.melt(id_vars=[x_col], value_vars=iot_cols, var_name="sensor", value_name="reading")
    long_df["reading"] = pd.to_numeric(long_df["reading"], errors="coerce")
    long_df = long_df.dropna(subset=["reading"])
    if len(long_df) == 0:
        st.info("Cisco/IoT columns are currently empty/NaN—stream Cisco/IoT packets to populate this graph.")
        return

    chart = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(f"{x_col}:Q", title="Step / Event"),
            y=alt.Y("reading:Q", title="Sensor Reading"),
            color=alt.Color("sensor:N", title="Cisco/IoT Sensor"),
            tooltip=[x_col, "sensor", "reading"],
        )
        .properties(height=250)
        .interactive()
    )
    st.altair_chart(chart, width="stretch")


def render_breakdown_charts(res_df: pd.DataFrame) -> None:
    """4. Dynamic Alert Level & Cause Hint bar charts."""
    left, right = st.columns(2)

    with left:
        st.caption("Alert Level Distribution")
        if len(res_df) > 0 and "alert_level" in res_df.columns:
            counts = res_df["alert_level"].value_counts().reset_index()
            counts.columns = ["alert_level", "count"]
            bar = (
                alt.Chart(counts)
                .mark_bar()
                .encode(
                    x=alt.X("alert_level:N", title="Alert Level"),
                    y=alt.Y("count:Q", title="Count"),
                    color=alt.Color("alert_level:N", legend=None),
                    tooltip=["alert_level", "count"],
                )
                .properties(height=220)
            )
            st.altair_chart(bar, width="stretch")
        else:
            st.write("No alert data.")

    with right:
        st.caption("Predicted Cause Hints (Anomalies Only)")
        anom = res_df[res_df["pred_is_anomaly"] == 1] if "pred_is_anomaly" in res_df.columns else pd.DataFrame()
        if len(anom) > 0 and "cause_hint" in anom.columns:
            hints = anom["cause_hint"].value_counts().reset_index()
            hints.columns = ["cause_hint", "count"]
            bar = (
                alt.Chart(hints)
                .mark_bar(color="#ea580c")
                .encode(
                    x=alt.X("count:Q", title="Count"),
                    y=alt.Y("cause_hint:N", sort="-x", title="Cause Hint"),
                    tooltip=["cause_hint", "count"],
                )
                .properties(height=220)
            )
            st.altair_chart(bar, width="stretch")
        else:
            st.write("No anomalies flagged in current window.")


def render_dashboard(res_df: pd.DataFrame, m: dict, risk_threshold: float) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Events Processed", m["total_events"])
    c2.metric("Healthy Ratio (OK)", f"{m['healthy_ratio']:.1%}", delta=f"{m['ok_count']} OK")
    c3.metric("Predicted Anomaly Rate", f"{m['anomaly_rate']:.1%}")
    c4.metric("WARNING Windows", m["warn_count"])
    c5.metric("CRITICAL Alarms", m["crit_count"], delta=f"{m['critical_ratio']:.1%} critical", delta_color="inverse")

    st.subheader("Model Performance Ratios")
    if m["has_ground_truth"]:
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Precision", f"{m['precision']:.3f}")
        p2.metric("Recall", f"{m['recall']:.3f}")
        p3.metric("F1 Score", f"{m['f1']:.3f}")
        p4.metric("Accuracy", f"{m['accuracy']:.3f}")
        p5.metric("False Positive Rate", f"{m['fpr']:.3f}")
        st.caption(f"Confusion counts (post-warmup): TP={m['tp']}, FP={m['fp']}, TN={m['tn']}, FN={m['fn']}")
    else:
        st.info("Live stream without ground-truth labels—showing operational prediction ratios above.")

    st.subheader("1. Dynamic ML Risk Score & Alert Markers")
    render_risk_chart(res_df, risk_threshold)

    st.subheader("2. Dynamic Process Telemetry (Temp, Load, RPM)")
    render_process_chart(res_df)

    st.subheader("3. Dynamic Cisco / IoT Telemetry (Sound, Humidity, Acoustic Freq)")
    render_cisco_iot_chart(res_df)

    st.subheader("4. Live Alert & Fault Cause Breakdown")
    render_breakdown_charts(res_df)

    st.subheader("Latest Predictions & Sensor Values")
    show_cols = [
        c
        for c in [
            "step",
            "device_id",
            "temp_c",
            "plc_load_pct",
            "humidity_pct",
            "sound_db",
            "acoustic_freq_hz",
            "pred_is_anomaly",
            "risk_score",
            "alert_level",
            "debounce_hits",
            "cause_hint",
        ]
        if c in res_df.columns
    ]
    st.dataframe(res_df[show_cols].tail(20), width="stretch", hide_index=True)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    artifacts_dir = base_dir / "artifacts"

    st.title("Smart Factory ML Dashboard")
    st.caption("Dynamic streaming charts for ML predictions, process telemetry, and Cisco/IoT sensors")

    st.sidebar.header("Stream & Model Controls")
    csv_files = sorted([str(p) for p in data_dir.glob("*.csv") if not p.name.startswith("streaming_")])
    if not csv_files:
        st.error(f"No CSV files found in {data_dir}")
        return

    default_csv = str(data_dir / "eval_scenarios.csv")
    default_idx = csv_files.index(default_csv) if default_csv in csv_files else 0
    selected_csv = st.sidebar.selectbox("Telemetry Source CSV", options=csv_files, index=default_idx)

    model_name = st.sidebar.selectbox("Model", options=["isolation_forest", "one_class_svm"], index=1)
    risk_threshold = st.sidebar.slider("Risk Alert Threshold", min_value=0.10, max_value=0.95, value=0.50, step=0.05)
    debounce_k = st.sidebar.slider("Debounce Hits (k)", min_value=1, max_value=5, value=2)
    debounce_m = st.sidebar.slider("Debounce Window (m)", min_value=2, max_value=6, value=3)

    csv_path = Path(selected_csv)
    mtime_ns = csv_path.stat().st_mtime_ns if csv_path.exists() else 0
    source_df = load_csv_df(selected_csv)
    if len(source_df) == 0:
        st.warning("Selected CSV is empty. Send telemetry first or switch to `eval_scenarios.csv`.")
        return

    max_rows = len(source_df)
    min_rows = min(100, max_rows)

    if st.session_state.get("loaded_csv_file") != selected_csv:
        st.session_state["loaded_csv_file"] = selected_csv
        st.session_state["events_to_load_slider"] = min(600, max_rows) if max_rows >= min_rows else max_rows

    st.session_state["events_to_load_slider"] = int(
        np.clip(st.session_state.get("events_to_load_slider", min_rows), min_rows, max_rows)
    )

    if min_rows < max_rows:
        load_cap = st.sidebar.slider(
            "Events to Load",
            min_value=min_rows,
            max_value=max_rows,
            step=50 if (max_rows - min_rows) >= 50 else 1,
            key="events_to_load_slider",
        )
    else:
        load_cap = max_rows
        st.sidebar.caption(f"Events to Load: {load_cap} (all available rows)")

    full_res_df = run_stream_inference_cached(
        csv_path_str=selected_csv,
        mtime_ns=mtime_ns,
        artifacts_dir_str=str(artifacts_dir),
        model_name=model_name,
        debounce_k=debounce_k,
        debounce_m=debounce_m,
        max_rows=load_cap,
    )

    state_key = f"{selected_csv}_{mtime_ns}_{model_name}_{debounce_k}_{debounce_m}_{load_cap}"
    if st.session_state.get("stream_key") != state_key:
        st.session_state["stream_key"] = state_key
        st.session_state["stream_idx"] = min(25, len(full_res_df))

    follow_latest = st.sidebar.checkbox("Follow Latest Live Rows (for live CSV)", value=False)
    auto_stream = st.sidebar.checkbox("Live Auto-Stream Replay", value=False)
    batch_step = st.sidebar.slider("Rows per Tick", min_value=1, max_value=25, value=5)
    tick_interval = st.sidebar.slider("Tick Speed (sec)", min_value=0.05, max_value=1.0, value=0.20, step=0.05)

    if st.sidebar.button("Reset Stream"):
        st.session_state["stream_idx"] = min(25, len(full_res_df))

    if follow_latest:
        current_idx = len(full_res_df)
    else:
        current_idx = int(st.session_state.get("stream_idx", len(full_res_df)))
        current_idx = min(max(current_idx, 1), len(full_res_df))

    visible_df = full_res_df.iloc[:current_idx].copy()
    m = compute_performance_ratios(visible_df, risk_threshold)
    render_dashboard(visible_df, m, risk_threshold)

    if auto_stream and not follow_latest and current_idx < len(full_res_df):
        time.sleep(tick_interval)
        st.session_state["stream_idx"] = min(len(full_res_df), current_idx + batch_step)
        st.rerun()
    elif follow_latest:
        time.sleep(max(tick_interval, 0.5))
        st.rerun()


if __name__ == "__main__":
    main()