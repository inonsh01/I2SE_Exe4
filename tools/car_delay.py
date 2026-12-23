"""Measure the delay of the car's video. Point the car's camera at this screen, up close.

The window flips between black and white; the delay is the time until the flip shows
up in the video. Measured twice: normal decoding, then low-delay decoding.

  python tools/car_delay.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from car.video import RTSP_URL, CarVideo  # noqa: E402

FLIP_S = 2.0            # time between flips; must be longer than the delay
MIN_CHANGE = 15         # brightness change (0-255) that counts as seeing the flip


def find_delays(flips, samples):
    """Delay of every flip. flips: times; samples: (time, brightness) of every frame."""
    t, level = np.array(samples).reshape(-1, 2).T
    delays = []
    for start in flips:
        inside = (t >= start) & (t < start + FLIP_S)
        if inside.sum() < 5:
            continue
        change = np.abs(level[inside] - level[inside][0])
        if change.max() >= MIN_CHANGE:
            first = np.argmax(change >= change.max() / 2)
            delays.append(float(t[inside][first] - start))
    return delays


def measure(source, seconds, low_delay):
    """Flip the window for a while and summarize the delays."""
    video = CarVideo(source, low_delay=low_delay)
    flips, samples, white = [], [], False
    try:
        end = time.monotonic() + 15
        while video.frames == 0 and time.monotonic() < end:      # wait for the connection
            cv2.waitKey(20)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not flips or time.monotonic() - flips[-1] >= FLIP_S:
                white = not white
                cv2.imshow("delay", np.full((800, 1200), 255 if white else 0, np.uint8))
                cv2.waitKey(1)
                flips.append(time.monotonic())
            _, frame, t = video.read()
            if frame is not None and (not samples or t != samples[-1][0]):
                samples.append((t, float(frame[90:270, 160:480].mean())))
            cv2.waitKey(5)
    finally:
        video.close()
    delays, gaps = find_delays(flips[:-1], samples), np.diff([s[0] for s in samples])
    return {
        "low_delay": low_delay,
        "frames": len(samples),
        "flips_seen": f"{len(delays)}/{len(flips) - 1}",
        "delay_median_s": round(float(np.median(delays)), 2) if delays else None,
        "delay_min_s": round(min(delays), 2) if delays else None,
        "delay_max_s": round(max(delays), 2) if delays else None,
        "longest_gap_s": round(float(gaps.max()), 2) if len(gaps) else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=RTSP_URL)
    ap.add_argument("--seconds", type=float, default=30.0, help="for each of the two runs")
    args = ap.parse_args()

    results = [measure(args.source, args.seconds, low_delay) for low_delay in (False, True)]
    cv2.destroyAllWindows()
    text = json.dumps(results, indent=2)
    out = Path(__file__).resolve().parents[1] / "recordings" / time.strftime("car_delay_%Y%m%d_%H%M%S.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(text)
    print(text)
    print("Saved in", out)


if __name__ == "__main__":
    main()
