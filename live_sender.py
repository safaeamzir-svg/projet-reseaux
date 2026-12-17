from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import random
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def build_cisco_payload(step: int, rng: random.Random) -> dict:
    # Cisco/IoT variables not present in AI4I 2020: humidity_pct, sound_db, acoustic_freq_hz
    humidity_pct = round(rng.uniform(42.0, 56.0), 2)
    sound_db = round(rng.uniform(56.0, 66.0), 2)
    acoustic_freq_hz = round(rng.uniform(105.0, 145.0), 1)
    cisco_fault = "none"

    if step > 8 and (step % 30) in (20, 21, 22, 23):
        cisco_fault = "acoustic_spike"
        sound_db = round(rng.uniform(82.0, 96.0), 2)
        acoustic_freq_hz = round(rng.uniform(260.0, 380.0), 1)
    elif step > 15 and (step % 45) in (35, 36, 37, 38):
        cisco_fault = "humidity_drift"
        humidity_pct = round(rng.uniform(74.0, 88.0), 2)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "source": "cisco_packet_tracer_iot",
        "device_id": "cisco-sbc-iot-01",
        "stream_id": "PRODUCTION",
        "zone": "PRODUCTION",
        "plc_state": "RUN",
        "plc_load_pct": round(rng.uniform(52.0, 74.0), 2),
        "air_temp_c": round(rng.uniform(25.0, 27.5), 2),
        "temp_c": round(rng.uniform(34.0, 38.0), 2),
        "temp_delta_c": round(rng.uniform(8.0, 10.5), 2),
        "rotational_speed_rpm": round(rng.uniform(1460.0, 1580.0), 1),
        "torque_nm": round(rng.uniform(36.0, 48.0), 2),
        "tool_wear_min": 50 + (step % 150),
        # Variables coming from Cisco IoT sensors (not in AI4I 2020)
        "humidity_pct": humidity_pct,
        "sound_db": sound_db,
        "acoustic_freq_hz": acoustic_freq_hz,
        "cisco_fault": cisco_fault,
    }


def post_reading(url: str, payload: dict, timeout: float = 3.0) -> dict | None:
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Cisco/IoT sensor telemetry sender (humidity, sound, acoustic freq)")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8080/telemetry")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    step = 0

    print(f"Sending Cisco/IoT telemetry to {args.url} every {args.interval}s (Ctrl+C to stop)...")
    try:
        while args.count == 0 or step < args.count:
            payload = build_cisco_payload(step=step, rng=rng)
            try:
                res = post_reading(args.url, payload)
                pred = (res or {}).get("prediction", {})
                print(
                    f"[step={step}] hum={payload['humidity_pct']}% sound={payload['sound_db']}dB "
                    f"freq={payload['acoustic_freq_hz']}Hz -> alert={pred.get('alert_level')} "
                    f"risk={pred.get('risk_score')} cisco_fault={payload['cisco_fault']}"
                )
            except URLError as exc:
                print(f"[step={step}] Could not reach {args.url}: {exc}")

            step += 1
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped Cisco/IoT sender.")


if __name__ == "__main__":
    main()