"""Benchmark: one command, one table (see docs/testing.md).

  python tools/benchmark.py                  # 12 sim tracks (60 s each) + real videos
  python tools/benchmark.py --quick          # 6 sim tracks, 30 s, no videos (a few minutes)
  python tools/benchmark.py --steer-deg 22   # a car that turns worse than the default
  python tools/benchmark.py --save recordings/bench_after_x.json

Simulator: the controller sees only camera frames; ground truth only scores the run
(laps, best lap, off-track events). Goal: 0 off-track on every track, then faster laps.

Real videos (no ground truth):
  - track videos: share of frames with a confident line (higher is better)
  - videos without a track: share of confident frames = false detections (must be 0%)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from control.perception import Perception  # noqa: E402
from sim.effects import EffectParams  # noqa: E402
from sim.vehicle import VehicleParams  # noqa: E402
from tools.race_sim import race  # noqa: E402

TRACKS = [("oval_s", "white_board", 0), ("snake", "dark_mat", 0)] + [("random", "random", s) for s in range(1, 11)]
QUICK_TRACKS = [("oval_s", "white_board", 0), ("snake", "dark_mat", 0)] + [("random", "random", s) for s in (1, 2, 6, 9)]

VIDEO_DIR = os.path.join(ROOT, "data", "videos")
TRACK_VIDEOS = ["4.mp4", "5.mp4", "6.mp4", "7.mp4", "8.mp4",
                "2026110811243200.mp4", "2026110811251900.mp4", "2026110811270800.mp4"]
NO_TRACK_VIDEOS = ["demo1.mp4", "demo2.mp4", "starter_20260629103348.mp4"]
CONFIDENT = 0.5


# --realism: harder camera conditions (glare, shadows, shake, worse compression).
REALISM = dict(glare_spots=25, shadows=8, shadow_depth=0.2, shake_px=2.0, shake_deg=0.7, jpeg_quality=35, noise_std=6.0)


def _race(job):
    (track, style, seed), seconds, vehicle, effects = job
    r = race(track, style, seed, seconds, headless=True, verbose=False, vehicle=VehicleParams(**vehicle),
             effects=EffectParams(**effects))
    r["name"] = f"{track}{seed}" if track == "random" else track
    return r


def _video(name):
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.exists(path):
        return {"video": name, "missing": True}
    cap, perc = cv2.VideoCapture(path), Perception()
    n = conf = 0
    ms = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        st = perc.process(small)
        ms.append(1000 * (time.perf_counter() - t0))
        n += 1
        conf += st.line_conf >= CONFIDENT
    return {"video": name, "frames": n, "confident": conf / max(n, 1), "ms": float(np.mean(ms)) if ms else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="6 tracks, 30 s, no videos")
    ap.add_argument("--seconds", type=float, default=None, help="race length (default 60, quick 30)")
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--no-videos", action="store_true")
    ap.add_argument("--steer-deg", type=float, default=None, help="car's max steering angle (default: simulator's)")
    ap.add_argument("--max-speed", type=float, default=None, help="car's speed at Speed 100%% in m/s (default: simulator's)")
    ap.add_argument("--realism", action="store_true", help="harder camera: glare, shadows, shake, compression")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--save", default=None, help="write the results to this JSON file")
    args = ap.parse_args()

    tracks = QUICK_TRACKS if args.quick else TRACKS
    seconds = args.seconds or (30.0 if args.quick else 60.0)
    vehicle = {}
    if args.steer_deg is not None:
        vehicle["max_steer_deg"] = args.steer_deg
    if args.max_speed is not None:
        vehicle["max_speed_mps"] = args.max_speed
    out = {"seconds": seconds, "vehicle": vehicle, "sim": [], "videos": []}

    with Pool(args.jobs) as pool:
        if not args.no_sim:
            print(f"Simulator: {len(tracks)} tracks x {seconds:.0f} s"
                  + (f", car {vehicle}" if vehicle else ""), flush=True)
            effects = REALISM if args.realism else {}
            out["sim"] = pool.map(_race, [(t, seconds, vehicle, effects) for t in tracks])
        if not args.no_videos and not args.quick:
            print("Real videos ...", flush=True)
            out["videos"] = pool.map(_video, TRACK_VIDEOS + NO_TRACK_VIDEOS)

    if out["sim"]:
        print(f"\n{'track':10s} {'laps':>5s} {'best lap':>9s} {'off':>4s} {'waiting':>8s} {'ms':>6s}")
        for r in out["sim"]:
            best = min(r["lap_times"]) if r["lap_times"] else float("nan")
            print(f"{r['name']:10s} {r['laps']:5d} {best:9.2f} {r['off_track']:4d} "
                  f"{r['states'].get('WAITING', 0):8.0%} {r['loop_ms']:6.1f}")
        off = sum(r["off_track"] for r in out["sim"])
        clean = sum(r["off_track"] == 0 for r in out["sim"])
        laps = sum(r["laps"] for r in out["sim"])
        print(f"{'TOTAL':10s} {laps:5d} {'':9s} {off:4d}   -> {clean}/{len(out['sim'])} tracks with 0 off-track")

    if out["videos"]:
        print(f"\n{'video':28s} {'kind':9s} {'confident':>9s} {'ms':>6s}")
        for v in out["videos"]:
            kind = "no track" if v["video"] in NO_TRACK_VIDEOS else "track"
            if v.get("missing"):
                print(f"{v['video']:28s} {kind:9s} {'missing':>9s}")
                continue
            print(f"{v['video']:28s} {kind:9s} {v['confident']:9.1%} {v['ms']:6.1f}")
        neg = [v["confident"] for v in out["videos"] if v["video"] in NO_TRACK_VIDEOS and not v.get("missing")]
        pos = [v["confident"] for v in out["videos"] if v["video"] in TRACK_VIDEOS and not v.get("missing")]
        if pos:
            print(f"track videos: mean confident {np.mean(pos):.1%} (min {min(pos):.1%})")
        if neg:
            print(f"no-track videos: worst false detections {max(neg):.1%} (must be 0%)")
        print("(ms per frame is measured while other jobs run in parallel)")

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        with open(args.save, "w") as f:
            json.dump(out, f, indent=1)
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
