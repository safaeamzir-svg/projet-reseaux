from __future__ import annotations

import numpy as np
import pandas as pd

BASE_NUMERIC_COLS = [
    "plc_load_pct",
    "air_temp_c",
    "temp_c",
    "temp_delta_c",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

OPTIONAL_SENSOR_COLS = [
    "humidity_pct",
    "sound_db",
    "acoustic_freq_hz",
]

FEATURE_COLUMNS = [
    "plc_load_pct",
    "air_temp_c",
    "temp_c",
    "temp_delta_c",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "is_running",
    "humidity_pct",
    "sound_db",
    "acoustic_freq_hz",
    "temp_roll_mean",
    "temp_roll_std",
    "temp_diff_mean",
    "load_roll_mean",
    "load_roll_std",
    "rpm_roll_mean",
    "rpm_roll_std",
    "torque_roll_mean",
    "torque_roll_std",
    "temp_delta_roll_mean",
    "sound_roll_mean",
    "sound_roll_std",
    "humidity_roll_mean",
    "load_temp_interaction",
]

# Defaults used only if a column has never been observed yet (e.g., pure AI4I rows before Cisco data arrives)
SENSOR_DEFAULTS = {
    "humidity_pct": 48.0,
    "sound_db": 60.0,
    "acoustic_freq_hz": 120.0,
}


def build_features(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Compute time-series and interaction features using AI4I + Cisco/IoT sensor fields."""
    out = df.copy()

    for col in BASE_NUMERIC_COLS:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").ffill().bfill().fillna(0.0)

    for col, default_val in SENSOR_DEFAULTS.items():
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce").ffill().fillna(default_val)

    if "plc_state" in out.columns:
        out["is_running"] = (out["plc_state"].astype(str).str.upper() == "RUN").astype(float)
    else:
        out["is_running"] = (out["rotational_speed_rpm"] > 0).astype(float)

    if "step" in out.columns:
        out = out.sort_values("step").reset_index(drop=True)

    out["temp_roll_mean"] = out["temp_c"].rolling(window=window, min_periods=1).mean()
    out["temp_roll_std"] = out["temp_c"].rolling(window=window, min_periods=1).std().fillna(0.0)
    out["temp_diff_mean"] = out["temp_c"] - out["temp_roll_mean"]

    out["load_roll_mean"] = out["plc_load_pct"].rolling(window=window, min_periods=1).mean()
    out["load_roll_std"] = out["plc_load_pct"].rolling(window=window, min_periods=1).std().fillna(0.0)

    out["rpm_roll_mean"] = out["rotational_speed_rpm"].rolling(window=window, min_periods=1).mean()
    out["rpm_roll_std"] = out["rotational_speed_rpm"].rolling(window=window, min_periods=1).std().fillna(0.0)

    out["torque_roll_mean"] = out["torque_nm"].rolling(window=window, min_periods=1).mean()
    out["torque_roll_std"] = out["torque_nm"].rolling(window=window, min_periods=1).std().fillna(0.0)

    out["temp_delta_roll_mean"] = out["temp_delta_c"].rolling(window=window, min_periods=1).mean()

    # Cisco/IoT sensor rolling stats
    out["sound_roll_mean"] = out["sound_db"].rolling(window=window, min_periods=1).mean()
    out["sound_roll_std"] = out["sound_db"].rolling(window=window, min_periods=1).std().fillna(0.0)
    out["humidity_roll_mean"] = out["humidity_pct"].rolling(window=window, min_periods=1).mean()

    out["load_temp_interaction"] = (out["plc_load_pct"] * out["temp_delta_c"]) / 100.0

    for col in FEATURE_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return out