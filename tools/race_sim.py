"""Race in the simulator: perception + controller drive, no human in the loop.

The controller only sees camera frames (through perception) - the simulator's
ground truth is used ONLY to score the run (laps, lap times, off-track).

  python tools/race_sim.py                                   # 60 s race with a window
  python tools/race_sim.py --track snake --style dark_mat
  python tools/race_sim.py --headless --record recordings/sim_race_1
  python tools/race_sim.py --benchmark                       # all styles, headless, summary table

Recording (FR-L1): raw.mp4 (camera), overlay.mp4 (yellow line + Wheel/Speed),
run.csv with time,frame,wheel,speed - one row per frame.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from control.controller import Controller  # noqa: E402
from control.perception import Perception, TrackState, draw_line_overlay  # noqa: E402
from sim.camera import CameraParams  # noqa: E402
from sim.simulator import SimCar, Simulator  # noqa: E402
from sim.track import make_track  # noqa: E402


def oracle_state(sim) -> TrackState:
    """'Perfect perception' from the simulator's ground truth.

    Used to test the controller on its own: if a race fails with the oracle, the
    controller is at fault; if it only fails with real perception, perception is.
    """
    car, tr = sim.car, sim.track
    fwd = sim.camera.p.forward_m
    cx, cy = car.x + fwd * np.cos(car.theta), car.y + fwd * np.sin(car.theta)
    i0 = tr.project(cx, cy)["index"]
    idx = (i0 + np.arange(-6, 100)) % len(tr.centerline)         # contiguous, ~0.5 m ahead
    d = tr.centerline[idx] - (cx, cy)
    Y = d[:, 0] * np.cos(car.theta) + d[:, 1] * np.sin(car.theta)
    X = -d[:, 0] * np.sin(car.theta) + d[:, 1] * np.cos(car.theta)
    # Keep the part where the line still moves away from the car (X(Y) must be a function),
    # like a camera that only sees the road ahead.
    stop = np.nonzero(np.diff(Y) <= 0)[0]
    m = np.zeros(len(Y), bool)
    m[: (stop[0] + 1 if len(stop) else len(Y))] = True
    m &= (Y > -0.03) & (Y < 0.45)
    poly = np.polyfit(Y[m], X[m], 2) if m.sum() >= 5 else None
    on = abs(tr.project(car.x, car.y)["lateral_m"]) < tr.road_width_m / 2 + 0.03
    return TrackState(line_poly=poly, line_conf=1.0 if poly is not None else 0.0, line_source="oracle",
                      left_edge_poly=None, right_edge_poly=None, left_conf=0.0, right_conf=0.0,
                      road_visible=on, road_conf=1.0 if on else 0.0,
                      y_max_m=float(Y[m].max()) if m.any() else 0.0)


def draw_overlay(frame, state, ctrl, perc):
    """Assignment overlay: yellow line + Wheel % / Speed % (FR-O1), plus driving state."""
    out = draw_line_overlay(frame.copy(), state, perc.cam)
    green = (80, 240, 80)
    h, w = out.shape[:2]
    cv2.putText(out, f"Wheel: {ctrl.wheel:.0f}%", (w - 230, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, green, 2, cv2.LINE_AA)
    cv2.putText(out, f"Speed: {ctrl.speed:.0f}%", (w - 230, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, green, 2, cv2.LINE_AA)
    color = (255, 255, 255) if ctrl.state == Controller.NORMAL else (0, 165, 255)
    cv2.putText(out, f"{ctrl.state}  conf={state.line_conf:.2f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out


def race(track_name, style, seed, seconds, headless, record=None, verbose=True, oracle=False):
    track = make_track(track_name, style, seed=seed)
    sim = Simulator(track, CameraParams(), seed=seed)
    car = SimCar(sim, realtime=not headless)
    perc, ctrl = Perception(), Controller()
    fps = 1.0 / sim.dt

    writers, csv_file, csv_w = {}, None, None
    if record:
        os.makedirs(record, exist_ok=True)
        size = (sim.camera.p.width, sim.camera.p.height)
        for name in ("raw", "overlay"):
            writers[name] = cv2.VideoWriter(os.path.join(record, f"{name}.mp4"),
                                            cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        csv_file = open(os.path.join(record, "run.csv"), "w", newline="")
        csv_w = csv.writer(csv_file)
        csv_w.writerow(["time", "frame", "wheel", "speed"])

    frame, info = sim.reset()
    states, loop_ms = {}, []
    try:
        while info["t"] < seconds:
            t0 = time.perf_counter()
            st = oracle_state(sim) if oracle else perc.process(frame)
            wheel, speed = ctrl.step(st)
            loop_ms.append(1000 * (time.perf_counter() - t0))
            states[ctrl.state] = states.get(ctrl.state, 0) + 1
            if writers or not headless:
                over = draw_overlay(frame, st, ctrl, perc)
            if writers:
                writers["raw"].write(frame)
                writers["overlay"].write(over)
                csv_w.writerow([f"{info['t']:.3f}", info["frame"], f"{wheel:.1f}", f"{speed:.1f}"])
            if not headless:
                cv2.imshow("Race (simulator) - Q to quit", over)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            car.send(wheel, speed)
            _, frame, _ = car.read()
            info = car.info
    finally:
        for w in writers.values():
            w.release()
        if csv_file:
            csv_file.close()
        if not headless:
            cv2.destroyAllWindows()

    n = sum(states.values())
    result = {
        "track": track_name, "style": style, "seed": seed,
        "laps": info["laps"], "lap_times": [round(t, 2) for t in info["lap_times"]],
        "off_track": info["off_track_events"],
        "states": {k: round(v / n, 3) for k, v in states.items()},
        "loop_ms": float(np.mean(loop_ms)),
    }
    if verbose:
        print(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="oval_s")
    ap.add_argument("--style", default="white_board")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--record", default=None)
    ap.add_argument("--benchmark", action="store_true", help="race all styles headless and print a table")
    ap.add_argument("--random", type=int, default=3, help="random tracks in the benchmark")
    ap.add_argument("--oracle", action="store_true", help="perfect perception from ground truth (tests the controller alone)")
    args = ap.parse_args()

    if not args.benchmark:
        race(args.track, args.style, args.seed, args.seconds, args.headless, args.record, oracle=args.oracle)
        return

    configs = [("oval_s", "white_board", 0), ("snake", "dark_mat", 0)] + \
              [("random", "random", s) for s in range(1, args.random + 1)]
    print(f"{'track':8s} {'style':12s} {'seed':>4s} {'laps':>5s} {'best lap':>9s} {'off':>4s} "
          f"{'NORMAL':>7s} {'LOST':>6s} {'OFF':>6s} {'ms':>5s}")
    for tr, st, sd in configs:
        r = race(tr, st, sd, args.seconds, headless=True, verbose=False, oracle=args.oracle)
        best = min(r["lap_times"]) if r["lap_times"] else float("nan")
        s = r["states"]
        print(f"{tr:8s} {st:12s} {sd:4d} {r['laps']:5d} {best:9.2f} {r['off_track']:4d} "
              f"{s.get('NORMAL', 0):7.1%} {s.get('LOST', 0):6.1%} {s.get('OFF_TRACK', 0):6.1%} {r['loop_ms']:5.1f}")


if __name__ == "__main__":
    main()
