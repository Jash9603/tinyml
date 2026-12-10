"""Stream webcam frames to the Lab 9 ESP32 and record scene observations."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import monotonic, sleep

import cv2
import numpy as np
import serial


BAUD = 460800
SIDE = 96
SCENES = (
    ("Person near, centered", 1),
    ("Person far, centered", 1),
    ("Partial person at crop edge", 1),
    ("Empty room", 0),
    ("Photo of person, no live person", 0),
    ("Person in low light", 1),
    ("Empty room in low light", 0),
    ("Person in profile", 1),
    ("Empty chair with a jacket", 0),
    ("Person seated", 1),
)
FIELDS = (
    "scene", "description", "expected", "detected", "score", "correct",
    "inference_us", "round_trip_ms", "model_bytes", "arena_used_bytes",
    "arena_capacity_bytes", "threshold",
)


def read_message(port, prefix):
    deadline = monotonic() + 10
    while monotonic() < deadline:
        line = port.readline().decode("ascii", errors="replace").strip()
        if line.startswith("ERR,"):
            raise RuntimeError(f"ESP32: {line}")
        if line.split(",", 1)[0] == prefix:
            return line.split(",")[1:]
    raise RuntimeError(f"Timed out waiting for {prefix} on {port.port}")


def board_info(port):
    # Let the ESP32 finish its reset and discard ROM logs sent at 115200 baud.
    sleep(1)
    port.reset_input_buffer()
    port.write(b"INFO\n")
    model, used, capacity, threshold = read_message(port, "READY")
    return {
        "model_bytes": int(model),
        "arena_used_bytes": int(used),
        "arena_capacity_bytes": int(capacity),
        "threshold": float(threshold),
    }


def prepare_frame(frame):
    height, width = frame.shape[:2]
    side = min(height, width)
    x, y = (width - side) // 2, (height - side) // 2
    gray = cv2.cvtColor(frame[y:y + side, x:x + side], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    # The upstream model uses the signed equivalent of each grayscale byte.
    payload = (small.astype(np.int16) - 128).astype(np.int8).tobytes()
    return payload, (x, y, side)


def infer(port, payload):
    start = monotonic()
    port.write(b"FRAME\n")
    read_message(port, "SEND")
    port.write(payload)
    score, detected, inference_us = read_message(port, "RESULT")
    return {
        "detected": int(detected),
        "score": float(score),
        "inference_us": int(inference_us),
        "round_trip_ms": round(1000 * (monotonic() - start), 2),
    }


def show_summary(rows):
    if not rows:
        return
    correct = sum(int(row["correct"]) for row in rows)
    avg_us = mean(int(row["inference_us"]) for row in rows)
    avg_round_trip = mean(float(row["round_trip_ms"]) for row in rows)
    print(f"Scene accuracy: {correct}/{len(rows)} ({correct / len(rows):.1%})")
    print(f"Mean ESP32 inference: {avg_us / 1000:.2f} ms")
    print(f"Mean laptop-to-board round trip: {avg_round_trip:.2f} ms")
    for row in rows:
        if int(row["correct"]) == 0:
            print(f"Mismatch in scene {row['scene']} ({row['description']}): "
                  f"expected {row['expected']}, got {row['detected']}, "
                  f"score {float(row['score']):.3f}")


def read_frame(capture):
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("Camera stopped supplying frames")
    return frame


def draw_preview(frame, crop, caption):
    x, y, side = crop
    cv2.rectangle(frame, (x, y), (x + side - 1, y + side - 1), (0, 210, 255), 2)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 38), (20, 20, 20), -1)
    cv2.putText(frame, caption, (8, 27), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (240, 240, 240), 2)
    cv2.imshow("Lab 9 | ESP32 person detection", frame)


def run_camera(port, camera, info, output):
    capture = cv2.VideoCapture(camera)
    rows = {}
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open camera {camera}. Check camera permissions.")
        with (output.open("x", newline="", encoding="utf-8") as log,
              ThreadPoolExecutor(max_workers=1) as worker):
            writer = csv.DictWriter(log, fieldnames=FIELDS)
            writer.writeheader()
            log.flush()
            print(f"Recording observations to {output}", flush=True)
            for index, (description, expected) in enumerate(SCENES, 1):
                print(f"  {index % 10}: {description} (expected {expected})")
            print("Press the scene key while its frame is visible. Q or Esc quits.",
                  flush=True)
            frame = read_frame(capture)
            payload, crop = prepare_frame(frame)
            pending = worker.submit(infer, port, payload)
            draw_preview(frame.copy(), crop, "Waiting for ESP32 inference...")
            result = None
            while True:
                key = cv2.waitKey(25) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(
                        "Lab 9 | ESP32 person detection", cv2.WND_PROP_VISIBLE) < 1:
                    break
                if result is not None and ord("0") <= key <= ord("9"):
                    scene = int(chr(key)) or 10
                    if scene in rows:
                        print(f"Scene {scene} is already recorded.", flush=True)
                        continue
                    description, expected = SCENES[scene - 1]
                    row = {
                        "scene": scene, "description": description, "expected": expected,
                        "correct": int(result["detected"] == expected), **result, **info,
                    }
                    rows[scene] = row
                    writer.writerow(row)
                    log.flush()
                    print(f"Scene {scene}: {caption}, expected {expected}", flush=True)
                if pending.done():
                    first_result = result is None
                    result = pending.result()
                    label = "Person" if result["detected"] else "No person"
                    caption = (f"{label}  {result['score']:.3f}  "
                               f"{result['inference_us'] / 1000:.1f} ms inference")
                    if first_result:
                        print(f"Live: {caption}", flush=True)
                    draw_preview(frame, crop, caption)
                    frame = read_frame(capture)
                    payload, crop = prepare_frame(frame)
                    pending = worker.submit(infer, port, payload)
    finally:
        capture.release()
        cv2.destroyAllWindows()
        show_summary(list(rows.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="ESP32 serial port, e.g. COM7")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--output", type=Path, help="New CSV path for scene observations")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--info", action="store_true", help="Read board startup metrics")
    modes.add_argument("--image", type=Path, help="Infer on one saved image using the board")
    modes.add_argument("--summary", type=Path, help="Summarize a saved observations CSV")
    args = parser.parse_args()

    try:
        if args.summary:
            with args.summary.open(newline="", encoding="utf-8") as log:
                show_summary(list(csv.DictReader(log)))
            return
        if not args.port:
            parser.error("--port is required for ESP32 communication")

        with serial.Serial(args.port, BAUD, timeout=0.5, write_timeout=3) as port:
            info = board_info(port)
            print(f"ESP32 READY: model {info['model_bytes']} B, "
                  f"arena {info['arena_used_bytes']}/{info['arena_capacity_bytes']} B, "
                  f"threshold {info['threshold']:.2f}", flush=True)
            if args.info:
                return
            if args.image:
                image = cv2.imread(str(args.image))
                if image is None:
                    raise RuntimeError(f"Cannot open image {args.image}")
                payload, _ = prepare_frame(image)
                print(infer(port, payload))
                return
            output = args.output or Path(f"observations_{datetime.now():%Y%m%d_%H%M%S}.csv")
            run_camera(port, args.camera, info, output)
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
