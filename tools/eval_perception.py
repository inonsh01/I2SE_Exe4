"""Evaluate perception.

  Simulator (vs ground truth):
    python tools/eval_perception.py sim --seconds 20
  Real video (no ground truth: detection rate + overlay video for inspection):
    python tools/eval_perception.py video data/videos/5.mp4 --out recordings/perception_5

Simulator metrics, per track style:
  - detection rate: frames with a confident line (conf >= 0.5)
  - lateral error of the detected line at 10 cm and 25 cm ahead (vs true line)
  - share of frames within the SRS target (NFR-A1: 3% of image width at the
    bottom third, about 7 mm on the floor at 10 cm ahead)

Debug image (debug.mp4 / samples.jpg): camera frame with the yellow line |
bird's-eye view with: red = accepted dashes, white ring = dash not used by the
line fit, small dots = rejected candidates (grey: too small, orange: wrong
shape, cyan: too weak, green: not inside the car's road, pink: long streak
that may only extend the line), blue / magenta = left / right edge.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from control.perception import Perception, draw_line_overlay  # noqa: E402
from sim.camera import CameraParams  # noqa: E402
from sim.simulator import Simulator  # noqa: E402
from sim.track import make_track  # noqa: E402
from tools.sim_drive import gt_pilot  # noqa: E402

CONF_OK = 0.5
TARGET_M = 0.007   # NFR-A1 translated to the floor at 10 cm ahead


def debug_tile(frame, state, perc):
    """Camera frame with the yellow line + the bird's-eye view with detections."""
    vis = draw_line_overlay(frame.copy(), state, perc.cam)
    cv2.putText(vis, f"{state.line_source} conf={state.line_conf:.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    bev = state.debug.get("bev")
    if bev is None:
        return vis
    bev = bev.copy()
    if "road" in state.debug:
        bev[~state.debug["road"] & perc.valid] = (bev[~state.debug["road"] & perc.valid] * 0.5).astype(np.uint8)
        bev[state.debug["dash_mask"]] = (0, 0, 255)
    res = perc.cfg.bev_res_m

    def px(x, y):
        return int(round((x - perc.xs[0]) / res)), int(round((perc.ys[0] - y) / res))

    # Rejected marking candidates: size / shape / weak / ring (not inside the car's road).
    for x, y, why in state.debug.get("rejected", []):
        col = {"size": (128, 128, 128), "shape": (0, 160, 255), "weak": (255, 255, 0), "ring": (0, 255, 0),
               "streak": (180, 105, 255)}[why]
        cv2.circle(bev, px(x, y), 2, col, -1)
    # Accepted dashes that the line fit rejected (outliers): white rings.
    inl = state.debug.get("inliers")
    for k, (x, y) in enumerate(state.dashes):
        if inl is None or not inl[k]:
            cv2.circle(bev, px(x, y), 5, (255, 255, 255), 1)
    if state.line_poly is not None:
        ys = perc.ys
        xs = np.polyval(state.line_poly, ys)
        pts = np.stack([(xs - perc.xs[0]) / res, (perc.ys[0] - ys) / res], axis=1)
        cv2.polylines(bev, [np.round(pts).astype(np.int32)], False, (0, 230, 255), 2)
    for poly, col in ((state.left_edge_poly, (255, 0, 0)), (state.right_edge_poly, (255, 0, 255))):
        if poly is not None:
            ys = np.arange(0.08, 0.5, 0.01)
            pts = np.stack([(np.polyval(poly, ys) - perc.xs[0]) / res, (perc.ys[0] - ys) / res], axis=1)
            cv2.polylines(bev, [np.round(pts).astype(np.int32)], False, col, 1)
    bev = cv2.resize(bev, (int(bev.shape[1] * vis.shape[0] / bev.shape[0]), vis.shape[0]))
    return np.hstack([vis, bev])


def eval_sim(args):
    cams = CameraParams()
    configs = [("oval_s", "white_board", 0), ("snake", "dark_mat", 0)] + \
              [("random", "random", s) for s in range(1, args.random + 1)]
    print(f"{'track':8s} {'style':12s} {'seed':>4s} {'detect':>7s} {'err10 mm':>9s} {'p95':>6s} {'err25 mm':>9s} "
          f"{'<=7mm':>6s} {'lowconf':>8s} {'ms/frame':>8s}")
    tiles = []
    for preset, style, seed in configs:
        track = make_track(preset, style, seed=seed)
        sim = Simulator(track, cams, seed=seed)
        perc = Perception()
        frame, info = sim.reset()
        errs10, errs25, det, times = [], [], 0, []
        low_conf_errs = []
        n_frames = int(args.seconds / sim.dt)
        for k in range(n_frames):
            t0 = time.perf_counter()
            st = perc.process(frame)
            times.append(time.perf_counter() - t0)
            car = sim.car
            if 0 < st.line_conf < CONF_OK and st.line_poly is not None:
                d = cams.forward_m + 0.10
                gx = -track.project(car.x + d * np.cos(car.theta), car.y + d * np.sin(car.theta))["lateral_m"]
                low_conf_errs.append(abs(st.line_x(0.10) - gx))
            if st.line_conf >= CONF_OK and st.line_poly is not None:
                det += 1
                for y_ahead, errs in ((0.10, errs10), (0.25, errs25)):
                    d = cams.forward_m + y_ahead
                    px = car.x + d * np.cos(car.theta)
                    py = car.y + d * np.sin(car.theta)
                    gt_x = -track.project(px, py)["lateral_m"]
                    errs.append(abs(st.line_x(y_ahead) - gt_x))
            if k == n_frames // 2:
                tiles.append(cv2.resize(debug_tile(frame, st, perc), (960, 360)))
            w, s = gt_pilot(sim, speed=args.speed)
            frame, info = sim.step(w, s)
        e10, e25 = np.array(errs10), np.array(errs25)
        valid_frames = n_frames - perc.cfg.calib_frames
        print(f"{preset:8s} {style:12s} {seed:4d} {det / valid_frames:7.1%} "
              f"{1000 * np.median(e10) if len(e10) else np.nan:9.1f} "
              f"{1000 * np.percentile(e10, 95) if len(e10) else np.nan:6.1f} "
              f"{1000 * np.median(e25) if len(e25) else np.nan:9.1f} "
              f"{(e10 <= TARGET_M).mean() if len(e10) else 0:6.1%} "
              f"{1000 * np.median(low_conf_errs) if low_conf_errs else np.nan:8.1f} {1000 * np.mean(times):8.1f}")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        cv2.imwrite(os.path.join(args.out, "sim_debug.jpg"), np.vstack(tiles))


def eval_video(args):
    cap = cv2.VideoCapture(args.path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    perc = Perception()
    writer = None
    confs, sources, times, tiles = [], [], [], []
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        st = perc.process(small)
        times.append(time.perf_counter() - t0)
        confs.append(st.line_conf)
        sources.append(st.line_source)
        if args.out:
            tile = debug_tile(small, st, perc)
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(args.out, "debug.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (tile.shape[1], tile.shape[0]))
            writer.write(tile)
            if k in {int(n * f) for f in (0.1, 0.3, 0.5, 0.7, 0.9)}:
                tiles.append(cv2.resize(tile, (960, 360)))
        k += 1
    if writer:
        writer.release()
        cv2.imwrite(os.path.join(args.out, "samples.jpg"), np.vstack(tiles))
    confs = np.array(confs)
    src = {s: sources.count(s) / len(sources) for s in sorted(set(sources))}
    print(f"{os.path.basename(args.path)}: frames={len(confs)} confident(>= {CONF_OK})={np.mean(confs >= CONF_OK):.1%} "
          f"sources={ {k: f'{v:.0%}' for k, v in src.items()} } ms/frame={1000 * np.mean(times):.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--seconds", type=float, default=20)
    s.add_argument("--speed", type=float, default=45)
    s.add_argument("--random", type=int, default=3, help="number of random tracks")
    s.add_argument("--out", default=None)
    v = sub.add_parser("video")
    v.add_argument("path")
    v.add_argument("--out", default=None)
    args = ap.parse_args()
    eval_sim(args) if args.cmd == "sim" else eval_video(args)


if __name__ == "__main__":
    main()
