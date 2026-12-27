"""Measure how the car drives: speed, turning and response. Needs ~2 m of free floor all around.

Every run is short and starts only after Enter; pressing Enter again stops the car at once.
You type in the distance you measured; how much the car turned is computed from the video.

  python tools/car_drive_test.py --dry-run     # try the steps without the car
  python tools/car_drive_test.py               # the real car (join its WiFi first)
  python tools/car_drive_test.py --left        # only left turns, normal and stronger steering
  python tools/car_drive_test.py --right       # only right turns, normal and stronger steering
"""
import argparse
import csv
import json
import select
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from car.commands import CAR_ADDRESS, CarCommands  # noqa: E402
from car.video import RTSP_URL, CarVideo  # noqa: E402
from tools.car_command_test import ask  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPEEDS = (25, 30, 40, 50)   # below ~20% the car hardly moves (2026-12-24)
MAX_STRAIGHT_CM = 60        # a 1 s run this long: do not try a higher speed
TURN_PACE_CM = 15           # turn at the first speed that drove this far in 1 s
FOCAL_PX, K1 = 285.0, 0.22  # the car's camera at 640x360, measured with an A4 page


def ask_number(text):
    """Ask until the answer is a number. 12.5 also works as 12,5 or typed on a Hebrew keyboard."""
    while True:
        answer = ask(text + " ")
        cleaned = "".join(c for c in answer.replace(",", ".").replace("ץ", ".") if c in "0123456789.-")
        try:
            return float(cleaned)
        except ValueError:
            print(f"Please type a number, for example 12.5 (got {answer!r}).")


def record_run(car, video, folder, name, wheel, speed, seconds):
    """0.5 s still, drive, 1.5 s still - and save every frame. Returns the seconds driven."""
    writer = cv2.VideoWriter(str(folder / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    rows, last_t = [], None
    start = time.monotonic()
    drive_from, drive_to, end = start + 0.5, start + 0.5 + seconds, None
    while end is None or time.monotonic() < end:
        now = time.monotonic()
        ok, frame, t = video.read()
        pressed = select.select([sys.stdin], [], [], 0.005)[0]
        if pressed:
            sys.stdin.readline()
        if end is None and (now >= drive_to or pressed or not ok):
            if not ok:
                print("NO VIDEO - stopped.")
            drive_to, end = now, now + 1.5
        driving = end is None and now >= drive_from
        command = (wheel, speed) if driving else (50, 0)
        car.send(*command)
        if frame is not None and t != last_t:
            last_t = t
            writer.write(frame)
            rows.append((round(t - drive_from, 4), len(rows), *command))
    writer.release()
    with open(folder / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([("time", "frame", "wheel", "speed"), *rows])
    return round(max(drive_to - drive_from, 0.0), 2)


def turned_deg(path):
    """How far the car turned in a recorded run (+ = right), from the room above the horizon."""
    def bearing(points):
        x, y = (points[:, 0] - 320) / FOCAL_PX, (points[:, 1] - 180) / FOCAL_PX
        return np.degrees(np.arctan(x * (1 + K1 * (x ** 2 + y ** 2))))

    cap, last, total = cv2.VideoCapture(str(path)), None, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            return round(total, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if last is not None:
            mask = np.zeros_like(gray)
            mask[10:175, 60:580] = 255
            old = cv2.goodFeaturesToTrack(last, 200, 0.01, 8, mask=mask)
            if old is not None:
                new, found, _ = cv2.calcOpticalFlowPyrLK(last, gray, old, None)
                found = found[:, 0] == 1
                if found.any():
                    total += float(np.median(bearing(old[found, 0]) - bearing(new[found, 0])))
        last = gray


def add_radius(r):
    """Turning radius from the straight distance and the angle between start and end."""
    half = np.sin(np.radians(abs(r["turned_deg"]) / 2))
    r["radius_cm"] = round(float(r["distance_cm"] / (2 * half)), 1) if half > 0.02 else None
    print(f"Turned {r['turned_deg']} degrees (+ = right), radius {r['radius_cm']} cm")


def straight_runs(run):
    """1 s at each speed. Returns a speed that is fast enough for the turns (None: never moved)."""
    pace = None
    for speed in SPEEDS:
        print(f"\nSTRAIGHT at {speed}% for 1 s. Mark where the rear wheels stand.")
        r = run(f"straight_{speed}", 50, speed, 1)
        r["distance_cm"] = ask_number("How many cm from the mark to the rear wheels now?")
        add_radius(r)
        if r["distance_cm"] > 0 and (pace is None or last_cm < TURN_PACE_CM):
            pace = speed
        last_cm = r["distance_cm"]
        if last_cm >= MAX_STRAIGHT_CM:
            break
    return pace


def turn_runs(run, speed):
    """Half circles at full steering, twice to each side."""
    for number in (1, 2):
        for wheel, side in ((0, "left"), (100, "right")):
            print(f"\nHALF CIRCLE {side} at {speed}%, number {number}. Mark where the rear wheels stand.")
            print("Press Enter again when the car faces backwards (does not have to be exact).")
            r = run(f"turn_{side}_{number}", wheel, speed, 8)
            r["distance_cm"] = ask_number("How many cm from the mark to the rear wheels now?")
            add_radius(r)


def side_runs(run, car, side):
    """Half circles at full steering to one side: twice with the normal steering limit, two
    stronger ones (does a stronger steering byte turn the car tighter?), then the strongest at a
    slower and a faster speed (by hand, slowly, the car turned tighter than while driving).
    No measuring: each run drives 3 s and the turn rate comes from the video. At one speed a
    faster turn is a tighter one; the radius uses the filmed 24 cm/s at 25% (2026-12-24)."""
    wheel = 0 if side == "left" else 100
    runs = ((0x40, 25), (0x40, 25), (0x60, 25), (0x7F, 25), (0x7F, 22), (0x7F, 30))
    for number, (reach, speed) in enumerate(runs, 1):
        print(f"\n{side.upper()} {number} of {len(runs)}, steering strength {reach} (normal is 64), speed {speed}%.")
        print("The car circles for 3 s and stops by itself. Press Enter to stop it early (edge, buzzing).")
        car.steer_reach = reach
        r = run(f"{side}_{number}", wheel, speed, 3)
        r["steer_reach"] = reach
        r["deg_per_s"] = round(abs(r["turned_deg"]) / r["seconds"], 1) if r["seconds"] > 0.3 else None
        if r["deg_per_s"] and speed == 25:
            r["radius_cm"] = round(24.0 / np.radians(r["deg_per_s"]), 1)
        print(f"Turned {r['turned_deg']} deg in {r['seconds']} s = {r['deg_per_s']} deg/s"
              + (f", radius about {r['radius_cm']} cm" if r.get("radius_cm") else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="a course video and no car")
    ap.add_argument("--left", action="store_true", help="only the left turns, normal and stronger steering")
    ap.add_argument("--right", action="store_true", help="only the right turns, normal and stronger steering")
    args = ap.parse_args()
    address = ("127.0.0.1", CAR_ADDRESS[1]) if args.dry_run else CAR_ADDRESS
    source = str(ROOT / "data/videos/5.mp4") if args.dry_run else RTSP_URL

    folder = ROOT / "recordings" / time.strftime("car_drive_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    results = []
    car, video = CarCommands(address), CarVideo(source)

    def run(name, wheel, speed, seconds):
        """One recorded run; its result is kept even if we stop later."""
        ask("Press Enter to drive ")
        driven = record_run(car, video, folder, name, wheel, speed, seconds)
        results.append({"name": name, "wheel": wheel, "speed": speed, "seconds": driven,
                        "turned_deg": turned_deg(folder / f"{name}.mp4")})
        return results[-1]

    try:
        end = time.monotonic() + 10
        while not video.read()[0]:
            if time.monotonic() > end:
                print("No video from the car. Is the computer on its WiFi?")
                return
            time.sleep(0.1)
        if args.left or args.right:
            side_runs(run, car, "left" if args.left else "right")
            return
        pace = straight_runs(run)
        if pace is None:
            print("The car did not move at any speed.")
        else:
            turn_runs(run, pace)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        car.close()
        video.close()
        (folder / "result.json").write_text(json.dumps(results, indent=2))
        for r in results:
            print(r)
        print("Saved in", folder)


if __name__ == "__main__":
    main()
