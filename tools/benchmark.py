"""Benchmark: one command, one table (see docs/testing.md).

  python tools/benchmark.py                  # 12 sim tracks (60 s each) + real videos
  python tools/benchmark.py --quick          # 6 sim tracks, 30 s, no videos (a few minutes)
  python tools/benchmark.py --steer-deg 22   # a car that turns worse than the default
  python tools/benchmark.py --save recordings/bench_after_x.json
  python tools/benchmark.py --courses                # random courses (tuning set): any look, see below
  python tools/benchmark.py --courses --holdout      # the held-out random courses: check only, never tune on
  python tools/benchmark.py --no-sim --video recordings/race_car_x/raw.mp4   # also a recorded real run

Random courses (--courses): the real courses change and the last one is unknown, so the
car is judged on randomly generated courses (sim/track.py random_course_style): with or
without a dashed center line, thin drawn borders or curbs, any colors and shapes, no
start line. Tune on the tuning set; the held-out set stands in for the unknown course.
Each course also gets a border score: how far the borders the car sees (red in the
overlay) are from the true ones, in cm, and on how many frames it sees them.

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

from control.overlay import road_borders  # noqa: E402
from control.perception import Perception  # noqa: E402
from sim.camera import CameraParams  # noqa: E402
from sim.simulator import Simulator  # noqa: E402
from sim.track import make_track  # noqa: E402
from sim.effects import EffectParams  # noqa: E402
from sim.vehicle import VehicleParams  # noqa: E402
from tools.race_sim import race  # noqa: E402
from tools.sim_drive import gt_pilot  # noqa: E402

TRACKS = [("oval_s", "white_board", 0), ("snake", "dark_mat", 0)] + [("random", "random", s) for s in range(1, 11)]
QUICK_TRACKS = [("oval_s", "white_board", 0), ("snake", "dark_mat", 0)] + [("random", "random", s) for s in (1, 2, 6, 9)]

# Random courses: a tuning set and a held-out set (different seeds, never mixed).
COURSES_TUNE = [("random", "course", s) for s in range(100, 116)]
COURSES_HOLDOUT = [("random", "course", s) for s in range(500, 516)]
COURSES_QUICK = COURSES_TUNE[:8]
# The pink board as measured, both directions, in a few looks (one more test, never the only one).
BOARD = [("board", st, 0) for st in ("dark_mat", "white_board")] + \
        [("board_rev", st, 0) for st in ("dark_mat", "white_board")] + \
        [("board", "course", 7), ("board_rev", "course", 7)]

VIDEO_DIR = os.path.join(ROOT, "data", "videos")
TRACK_VIDEOS = ["4.mp4", "5.mp4", "6.mp4", "7.mp4", "8.mp4",
                "2026110811243200.mp4", "2026110811251900.mp4", "2026110811270800.mp4"]
NO_TRACK_VIDEOS = ["demo1.mp4", "demo2.mp4", "starter_20260629103348.mp4"]
CONFIDENT = 0.5


# --realism: harder camera conditions (glare, shadows, shake, worse compression).
REALISM = dict(glare_spots=25, shadows=8, shadow_depth=0.2, shake_px=2.0, shake_deg=0.7, jpeg_quality=35, noise_std=6.0)


def _race(job):
    (track, style, seed), seconds, vehicle, effects, real_car = job
    r = race(track, style, seed, seconds, headless=True, verbose=False,
             vehicle=VehicleParams(**vehicle) if (vehicle or not real_car) else None,
             effects=EffectParams(**effects), real_car=real_car)
    r["name"] = (f"course{seed}" if style == "course" else f"{track}{seed}") if track == "random" else track
    return r


def _borders(job, seconds=12.0):
    """Drive the true center line (no controller involved) and score the borders perception
    sees against the true road edges: median error (cm) and share of frames with both sides."""
    track, style, seed = job
    tr = make_track(track, style, seed=seed)
    sim = Simulator(tr, CameraParams(), seed=seed)
    perc, errs, both, n = Perception(), [], 0, 0
    frame, _ = sim.reset()
    half = tr.road_width_m / 2
    for _ in range(int(seconds / sim.dt)):
        frame, _ = sim.step(*gt_pilot(sim, speed=30))
        st = perc.process(frame)
        left, right = road_borders(st)
        car, fwd = sim.car, sim.camera.p.forward_m
        c, s_ = np.cos(car.theta), np.sin(car.theta)
        cam = np.array([car.x + fwd * c, car.y + fwd * s_])
        sides = 0
        for runs in (left, right):
            pts = [p for run in runs for p in run if p[1] <= 0.35]       # near enough to matter
            if pts:
                sides += 1
            for X, Y in pts:
                w = cam + Y * np.array([c, s_]) + X * np.array([-s_, c])
                errs.append(abs(abs(tr.project(*w)["lateral_m"]) - half))
        both += sides == 2
        n += 1
    name = f"course{seed}" if style == "course" else f"{track}{seed}" if track == "random" else track
    return {"name": name, "kind": tr.style.name, "dashes": tr.style.dashes,
            "border_cm": 100 * float(np.median(errs)) if errs else float("nan"), "both_sides": both / max(n, 1)}


def _video(name):
    path = name if os.path.isabs(name) or os.path.exists(name) else os.path.join(VIDEO_DIR, name)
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
    ap.add_argument("--steer-left-deg", type=float, default=None,
                    help="car's sharpest turn to the LEFT (deg); the real car: about half the right's curvature")
    ap.add_argument("--real-car", action="store_true",
                    help="simulate the real car (measured size, camera, weak left) with race_car's settings")
    ap.add_argument("--board", action="store_true", help="the pink board as measured (both directions)")
    ap.add_argument("--courses", action="store_true", help="random courses (tuning set) instead of the fixed tracks")
    ap.add_argument("--holdout", action="store_true", help="with --courses: the held-out set")
    ap.add_argument("--video", action="append", default=[], help="also this real track video (repeatable)")
    args = ap.parse_args()

    if args.board:
        tracks = BOARD
    elif args.courses:
        tracks = COURSES_HOLDOUT if args.holdout else (COURSES_QUICK if args.quick else COURSES_TUNE)
    else:
        tracks = QUICK_TRACKS if args.quick else TRACKS
    seconds = args.seconds or (30.0 if args.quick else 60.0)
    vehicle = {}
    if args.steer_deg is not None:
        vehicle["max_steer_deg"] = args.steer_deg
    if args.steer_left_deg is not None:
        vehicle["max_steer_left_deg"] = args.steer_left_deg
    if args.max_speed is not None:
        vehicle["max_speed_mps"] = args.max_speed
    out = {"seconds": seconds, "vehicle": vehicle, "sim": [], "videos": []}

    with Pool(args.jobs) as pool:
        if not args.no_sim:
            print(f"Simulator: {len(tracks)} tracks x {seconds:.0f} s"
                  + (f", car {vehicle}" if vehicle else ""), flush=True)
            effects = REALISM if args.realism else {}
            out["sim"] = pool.map(_race, [(t, seconds, vehicle, effects, args.real_car) for t in tracks])
            if args.courses:
                print("Borders ...", flush=True)
                out["borders"] = pool.map(_borders, tracks)
        videos = ([] if (args.no_videos or args.quick) else TRACK_VIDEOS + NO_TRACK_VIDEOS) + args.video
        if videos:
            print("Real videos ...", flush=True)
            out["videos"] = pool.map(_video, videos)

    if out["sim"]:
        borders = {b["name"]: b for b in out.get("borders", [])}
        extra = f" {'course kind':13s} {'dashes':>6s} {'border cm':>9s} {'both':>5s}" if borders else ""
        print(f"\n{'track':10s} {'laps':>5s} {'best lap':>9s} {'off':>4s} {'waiting':>8s} {'ms':>6s}{extra}")
        for r in out["sim"]:
            best = min(r["lap_times"]) if r["lap_times"] else float("nan")
            b = borders.get(r["name"])
            extra = (f" {b['kind']:13s} {'yes' if b['dashes'] else 'no':>6s} {b['border_cm']:9.1f} {b['both_sides']:5.0%}"
                     if b else "")
            print(f"{r['name']:10s} {r['laps']:5d} {best:9.2f} {r['off_track']:4d} "
                  f"{r['states'].get('WAITING', 0):8.0%} {r['loop_ms']:6.1f}{extra}")
        off = sum(r["off_track"] for r in out["sim"])
        clean = sum(r["off_track"] == 0 for r in out["sim"])
        laps = sum(r["laps"] for r in out["sim"])
        print(f"{'TOTAL':10s} {laps:5d} {'':9s} {off:4d}   -> {clean}/{len(out['sim'])} tracks with 0 off-track")
        if borders:
            e = [b["border_cm"] for b in borders.values() if np.isfinite(b["border_cm"])]
            print(f"borders: median error {np.median(e):.1f} cm (worst {max(e):.1f}), "
                  f"both sides seen on {np.mean([b['both_sides'] for b in borders.values()]):.0%} of frames")

    if out["videos"]:
        print(f"\n{'video':28s} {'kind':9s} {'confident':>9s} {'ms':>6s}")
        for v in out["videos"]:
            kind = "no track" if v["video"] in NO_TRACK_VIDEOS else "track"
            v["video"] = os.path.basename(os.path.dirname(v["video"])) + "/" + os.path.basename(v["video"]) \
                if os.sep in v["video"] else v["video"]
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
