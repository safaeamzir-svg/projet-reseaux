from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, build_features


class StreamingAnomalyDetector:
    """Stateful streaming inference engine representing SERVER-AI externally."""

    def __init__(
        self,
        artifacts_dir: Path,
        model_name: str = "isolation_forest",
        window: int = 10,
        min_buffer: int = 5,
        debounce_k: int = 2,
        debounce_m: int = 3,
    ) -> None:
        self.window = window
        self.min_buffer = min_buffer
        self.debounce_k = debounce_k
        self.debounce_m = debounce_m

        self.scaler = joblib.load(artifacts_dir / "scaler.joblib")
        model_files = {
            "isolation_forest": "isolation_forest.joblib",
            "one_class_svm": "one_class_svm.joblib",
        }
        if model_name not in model_files:
            raise ValueError(f"Unknown model_name '{model_name}'. Choose from {list(model_files.keys())}.")

        self.model_name = model_name
        self.model = joblib.load(artifacts_dir / model_files[model_name])

        self.buffers: dict[str, deque[dict]] = defaultdict(lambda: deque(maxlen=self.window))
        self.recent_flags: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=self.debounce_m))

    def _compute_raw_score(self, X_scaled: np.ndarray) -> float:
        if hasattr(self.model, "decision_function"):
            return float(self.model.decision_function(X_scaled)[0])
        if hasattr(self.model, "score_samples"):
            return float(self.model.score_samples(X_scaled)[0])
        pred = int(self.model.predict(X_scaled)[0])
        return -1.0 if pred == -1 else 1.0

    def _suggest_cause(self, latest_row: pd.Series) -> str:
        temp_delta = float(latest_row.get("temp_delta_c", 0.0))
        load_pct = float(latest_row.get("plc_load_pct", 0.0))
        rpm = float(latest_row.get("rotational_speed_rpm", 0.0))
        torque = float(latest_row.get("torque_nm", 0.0))
        wear = float(latest_row.get("tool_wear_min", 0.0))

        if rpm <= 1.0 and load_pct <= 1.0:
            return "possible_power_or_drive_drop"
        if temp_delta > 11.5:
            return "possible_heat_dissipation_issue"
        if load_pct > 80.0 and torque > 55.0:
            return "possible_overstrain_high_torque"
        if wear > 200.0:
            return "elevated_tool_wear"
        return "multivariate_baseline_deviation"

    def process_reading(self, reading: dict) -> dict:
        # Group by stream_id/zone so continuous telemetry shares a rolling window
        stream_key = str(reading.get("stream_id") or reading.get("zone") or "PRODUCTION")
        buf = self.buffers[stream_key]
        buf.append(reading)

        hist_df = pd.DataFrame(list(buf))
        feat_df = build_features(hist_df, window=self.window)
        latest_feat = feat_df.iloc[[-1]]

        X = latest_feat[FEATURE_COLUMNS].to_numpy()
        X_scaled = self.scaler.transform(X)

        raw_pred = int(self.model.predict(X_scaled)[0])
        normality_score = self._compute_raw_score(X_scaled)
        risk_score = round(float(np.clip(0.5 - normality_score * 2.5, 0.0, 1.0)), 4)

        # Warm up window before raising anomaly alerts
        if len(buf) < self.min_buffer:
            return {
                "timestamp": reading.get("timestamp"),
                "step": reading.get("step"),
                "device_id": reading.get("device_id", stream_key),
                "stream_id": stream_key,
                "zone": reading.get("zone", "PRODUCTION"),
                "model": self.model_name,
                "buffer_len": len(buf),
                "is_anomaly": 0,
                "normality_score": round(normality_score, 4),
                "risk_score": risk_score,
                "debounce_hits": f"0/{self.debounce_m}",
                "alert_level": "WARMUP",
                "alarm_triggered": False,
                "cause_hint": "none",
            }

        is_anomaly = 1 if raw_pred == -1 else 0
        flags = self.recent_flags[stream_key]
        flags.append(is_anomaly)
        anom_count = sum(flags)

        if anom_count >= self.debounce_k:
            alert_level = "CRITICAL"
            alarm_triggered = True
        elif is_anomaly == 1:
            alert_level = "WARNING"
            alarm_triggered = False
        else:
            alert_level = "OK"
            alarm_triggered = False

        cause_hint = self._suggest_cause(latest_feat.iloc[0]) if is_anomaly == 1 else "none"

        return {
            "timestamp": reading.get("timestamp"),
            "step": reading.get("step"),
            "device_id": reading.get("device_id", stream_key),
            "stream_id": stream_key,
            "zone": reading.get("zone", "PRODUCTION"),
            "model": self.model_name,
            "buffer_len": len(buf),
            "is_anomaly": is_anomaly,
            "normality_score": round(normality_score, 4),
            "risk_score": risk_score,
            "debounce_hits": f"{anom_count}/{self.debounce_m}",
            "alert_level": alert_level,
            "alarm_triggered": alarm_triggered,
            "cause_hint": cause_hint,
        }


def replay_csv(
    csv_path: Path,
    artifacts_dir: Path,
    model_name: str,
    delay_sec: float = 0.0,
    out_csv: Path | None = None,
) -> None:
    detector = StreamingAnomalyDetector(artifacts_dir=artifacts_dir, model_name=model_name)
    df = pd.read_csv(csv_path)
    if "step" in df.columns:
        df = df.sort_values("step").reset_index(drop=True)

    results = []
    critical_count = 0
    warning_count = 0
    warmup_count = 0

    for row in df.to_dict(orient="records"):
        res = detector.process_reading(row)
        results.append(res)
        if res["alert_level"] == "CRITICAL":
            critical_count += 1
        elif res["alert_level"] == "WARNING":
            warning_count += 1
        elif res["alert_level"] == "WARMUP":
            warmup_count += 1

        if res["alert_level"] in ("WARNING", "CRITICAL"):
            print(
                f"[step={res['step']} | dev={res['device_id']}] "
                f"{res['alert_level']} ({res['debounce_hits']}) "
                f"risk={res['risk_score']:.3f} hint={res['cause_hint']} "
                f"(true_fault={row.get('fault_type', 'n/a')})"
            )

        if delay_sec > 0:
            time.sleep(delay_sec)

    res_df = pd.DataFrame(results)
    print("\n=== Streaming Replay Summary ===")
    print(f"Total events processed : {len(res_df)}")
    print(f"WARMUP windows         : {warmup_count}")
    print(f"WARNING windows        : {warning_count}")
    print(f"CRITICAL alarms        : {critical_count}")

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(out_csv, index=False)
        print(f"Saved inference log to {out_csv}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="External streaming ML inference service for Smart Factory.")
    parser.add_argument(
        "--replay",
        type=Path,
        default=base_dir / "data" / "eval_scenarios.csv",
        help="Path to telemetry CSV to replay.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="isolation_forest",
        choices=["isolation_forest", "one_class_svm"],
        help="Trained model artifact to load.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional sleep seconds between rows to simulate live stream.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=base_dir / "data" / "streaming_predictions.csv",
        help="Output CSV path for predictions.",
    )
    args = parser.parse_args()

    replay_csv(
        csv_path=args.replay,
        artifacts_dir=base_dir / "artifacts",
        model_name=args.model,
        delay_sec=args.delay,
        out_csv=args.out,
    )


if __name__ == "__main__":
    main()