from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import pandas as pd

from ai_service import StreamingAnomalyDetector


class TelemetryHandler(BaseHTTPRequestHandler):
    detector: StreamingAnomalyDetector
    out_csv: Path
    lock: threading.Lock

    def _send_json(self, status_code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "model": self.detector.model_name})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/telemetry":
            self._send_json(404, {"error": "Use POST /telemetry"})
            return

        content_len = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_len)

        try:
            reading = json.loads(body.decode("utf-8"))
            if not isinstance(reading, dict):
                raise ValueError("JSON payload must be an object.")
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        reading.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        reading.setdefault("device_id", "cisco-sbc-iot-01")
        reading.setdefault("zone", "PRODUCTION")
        reading.setdefault("plc_state", "RUN")

        pred = self.detector.process_reading(reading)
        merged = {**reading, **pred}

        with self.lock:
            self.out_csv.parent.mkdir(parents=True, exist_ok=True)
            row_df = pd.DataFrame([merged])
            write_header = not self.out_csv.exists()
            row_df.to_csv(self.out_csv, mode="a", header=write_header, index=False)

        self._send_json(200, {"received": True, "prediction": pred})

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="HTTP JSON receiver for live/bridged factory telemetry.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", type=str, default="one_class_svm", choices=["isolation_forest", "one_class_svm"])
    parser.add_argument("--out", type=Path, default=base_dir / "data" / "cisco_live_stream.csv")
    args = parser.parse_args()

    TelemetryHandler.detector = StreamingAnomalyDetector(
        artifacts_dir=base_dir / "artifacts",
        model_name=args.model,
        window=10,
        min_buffer=5,
        debounce_k=2,
        debounce_m=3,
    )
    TelemetryHandler.out_csv = args.out
    TelemetryHandler.lock = threading.Lock()

    server = ThreadingHTTPServer((args.host, args.port), TelemetryHandler)
    print(f"Listening on http://{args.host}:{args.port}/telemetry (model={args.model})")
    print(f"Appending live predictions to {args.out}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping receiver.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()