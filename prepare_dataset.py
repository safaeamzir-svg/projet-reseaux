from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd


def find_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    """Return the first matching column name from candidates (case-insensitive)."""
    lower_map = {col.lower(): col for col in df.columns}
    for name in candidates:
        if name in df.columns:
            return name
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    if required:
        raise KeyError(f"None of the expected columns found: {candidates}. Available columns: {list(df.columns)}")
    return None


def map_fault_type(row: pd.Series, cols: dict[str, str | None]) -> str:
    """Map failure flags into clean fault labels for evaluation."""
    mf_col = cols["machine_failure"]
    if mf_col is not None and int(row.get(mf_col, 0)) == 0:
        return "none"

    flag_map = [
        ("hdf", "heat_dissipation"),
        ("osf", "overstrain"),
        ("pwf", "power_failure"),
        ("twf", "tool_wear"),
        ("rnf", "random_failure"),
    ]
    for key, label in flag_map:
        col = cols[key]
        if col is not None and int(row.get(col, 0)) == 1:
            return label

    return "other_failure"


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    raw_path = data_dir / "ai4i2020.csv"

    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path}. Place ai4i2020.csv inside {data_dir}/ first.")

    df = pd.read_csv(raw_path)
    df.columns = [str(c).strip() for c in df.columns]

    cols = {
        "uid": find_col(df, ["UID", "uid", "id"], required=False),
        "product_id": find_col(df, ["Product ID", "Product_ID", "product_id"], required=False),
        "type": find_col(df, ["Type", "type", "Product Type"], required=False),
        "air_temp_k": find_col(df, ["Air temperature [K]", "Air temperature", "air_temperature_k"]),
        "proc_temp_k": find_col(df, ["Process temperature [K]", "Process temperature", "process_temperature_k"]),
        "rpm": find_col(df, ["Rotational speed [rpm]", "Rotational speed", "rotational_speed_rpm"]),
        "torque": find_col(df, ["Torque [Nm]", "Torque", "torque_nm"]),
        "tool_wear": find_col(df, ["Tool wear [min]", "Tool wear", "tool_wear_min"], required=False),
        "machine_failure": find_col(df, ["Machine failure", "Machine_failure", "machine_failure", "Target"]),
        "twf": find_col(df, ["TWF", "twf"], required=False),
        "hdf": find_col(df, ["HDF", "hdf"], required=False),
        "pwf": find_col(df, ["PWF", "pwf"], required=False),
        "osf": find_col(df, ["OSF", "osf"], required=False),
        "rnf": find_col(df, ["RNF", "rnf"], required=False),
    }

    if cols["uid"] is not None:
        uid_series = df[cols["uid"]].astype(int)
    else:
        uid_series = pd.Series(np.arange(1, len(df) + 1), index=df.index, dtype=int)

    if cols["product_id"] is not None:
        device_series = df[cols["product_id"]].astype(str)
    else:
        device_series = pd.Series([f"DEV-{i:05d}" for i in uid_series], index=df.index, dtype=str)

    if cols["type"] is not None:
        product_type_series = df[cols["type"]].astype(str)
    else:
        product_type_series = pd.Series(["L"] * len(df), index=df.index, dtype=str)

    if cols["tool_wear"] is not None:
        tool_wear_series = df[cols["tool_wear"]].astype(int)
    else:
        tool_wear_series = pd.Series([0] * len(df), index=df.index, dtype=int)

    # Convert temperatures from Kelvin to Celsius
    air_c = df[cols["air_temp_k"]].astype(float) - 273.15
    proc_c = df[cols["proc_temp_k"]].astype(float) - 273.15

    # Normalize rotational speed (rpm) and torque (Nm) into a 0-100 load proxy
    rpm = df[cols["rpm"]].astype(float)
    torque = df[cols["torque"]].astype(float)
    mech_power_w = torque * (2.0 * np.pi * rpm / 60.0)
    q99 = float(mech_power_w.quantile(0.99))
    load_proxy = np.clip((mech_power_w / q99) * 100.0 if q99 > 0 else 0.0, 0.0, 100.0)

    start_time = datetime(2026, 12, 16, 16, 0, 0, tzinfo=timezone.utc)
    steps = np.arange(len(df), dtype=int)
    timestamps = [(start_time + timedelta(seconds=int(s) * 5)).isoformat() for s in steps]

    is_anomaly_series = df[cols["machine_failure"]].astype(int)

    mapped = pd.DataFrame(
        {
            "timestamp": timestamps,
            "step": steps,
            "uid": uid_series,
            "device_id": device_series,
            "product_type": product_type_series,
            "zone": "PRODUCTION",
            "plc_state": np.where(rpm > 0, "RUN", "IDLE"),
            "plc_load_pct": load_proxy.round(2),
            "air_temp_c": air_c.round(2),
            "temp_c": proc_c.round(2),
            "temp_delta_c": (proc_c - air_c).round(2),
            "rotational_speed_rpm": rpm.round(1),
            "torque_nm": torque.round(2),
            "tool_wear_min": tool_wear_series,
            # Not present in AI4I 2020; kept as NaN until sensor/audio source provides them
            "humidity_pct": np.nan,
            "sound_db": np.nan,
            "acoustic_freq_hz": np.nan,
            "is_anomaly": is_anomaly_series,
            "fault_type": df.apply(lambda r: map_fault_type(r, cols), axis=1),
        }
    )

    # Split: healthy rows for unsupervised baseline training; remaining healthy + all anomalies for evaluation
    normal_df = mapped[mapped["is_anomaly"] == 0].copy()
    train_split_idx = int(len(normal_df) * 0.8)
    train_normal_df = normal_df.iloc[:train_split_idx].copy()

    eval_df = pd.concat([normal_df.iloc[train_split_idx:], mapped[mapped["is_anomaly"] == 1]], ignore_index=True)
    eval_df = eval_df.sort_values("step").reset_index(drop=True)

    train_normal_df.to_csv(data_dir / "train_normal.csv", index=False)
    eval_df.to_csv(data_dir / "eval_scenarios.csv", index=False)

    print(f"Total rows processed: {len(mapped)}")
    print(f"Saved {len(train_normal_df)} healthy rows to {data_dir / 'train_normal.csv'}")
    print(f"Saved {len(eval_df)} rows to {data_dir / 'eval_scenarios.csv'}")
    print("\nEvaluation fault_type counts:")
    print(eval_df["fault_type"].value_counts())


if __name__ == "__main__":
    main()