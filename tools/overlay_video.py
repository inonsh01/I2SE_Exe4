"""Overlay on a recorded FPV video (assignment prerequisite 1, FR-O1 + FR-L1).

Runs perception + controller on every frame of a real video, exactly as in a
race, and saves to recordings/<time>_<video name>/:
  original.mp4  - the input video (copied unchanged)
  overlay.mp4   - yellow reference line + Wheel % / Speed % (+ debug line, see --no-debug)
  run.csv       - time,frame,wheel,speed (+ state,source,conf), one row per frame

The car is not driven - Wheel/Speed are what the controller WOULD send.

  python tools/overlay_video.py data/videos/5.mp4
  python tools/overlay_video.py data/videos/*.mp4 --show
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from datetime import datetime

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from control.controller import Controller  # noqa: E402
from control.overlay import draw_overlay  # noqa: E402
from control.perception import Perception  # noqa: E402

PROC_SIZE = (640, 360)   # perception works at the camera model's size


def video_writer(path, fps, size):
    """H.264 if available (plays everywhere), else MPEG-4."""
    for codec in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, size)
        if w.isOpened():
            return w
    raise RuntimeError(f"cannot write {path}")


def process(path, out_root, max_width, debug, show):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"cannot open {path}")
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, max_width / w0)
    size = (int(round(w0 * s)) // 2 * 2, int(round(h0 * s)) // 2 * 2)

    name = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(out_root, f"{datetime.now():%Y%m%d_%H%M%S}_{name}")
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(path, os.path.join(out_dir, "original" + os.path.splitext(path)[1]))
    writer = video_writer(os.path.join(out_dir, "overlay.mp4"), fps, size)

    perc, ctrl = Perception(), Controller()
    k, ms, states = 0, [], {}
    with open(os.path.join(out_dir, "run.csv"), "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["time", "frame", "wheel", "speed", "state", "source", "conf"])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            st = perc.process(cv2.resize(frame, PROC_SIZE, interpolation=cv2.INTER_AREA))
            wheel, speed = ctrl.step(st)
            ms.append(1000 * (time.perf_counter() - t0))
            states[ctrl.state] = states.get(ctrl.state, 0) + 1
            if size != (w0, h0):
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            over = draw_overlay(frame, ctrl.used_state or st, perc.cam, wheel, speed, ctrl.state, debug)
            writer.write(over)
            cw.writerow([f"{k / fps:.3f}", k, f"{wheel:.1f}", f"{speed:.1f}",
                         ctrl.state, st.line_source, f"{st.line_conf:.2f}"])
            if show:
                cv2.imshow("Overlay - Q to quit", over)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            k += 1
    writer.release()
    cap.release()
    if show:
        cv2.destroyAllWindows()
    n = max(k, 1)
    summary = ", ".join(f"{s} {v / n:.0%}" for s, v in sorted(states.items()))
    print(f"{os.path.basename(path)}: {k} frames, {sum(ms) / n:.1f} ms/frame (perception+control), "
          f"{summary} -> {out_dir}")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="recordings", help="root folder for the outputs")
    ap.add_argument("--max-width", type=int, default=1280, help="overlay video width limit (px)")
    ap.add_argument("--no-debug", action="store_true", help="only the line and Wheel/Speed")
    ap.add_argument("--show", action="store_true", help="show the overlay while processing")
    args = ap.parse_args()
    for v in args.videos:
        process(v, args.out, args.max_width, not args.no_debug, args.show)


if __name__ == "__main__":
    main()
