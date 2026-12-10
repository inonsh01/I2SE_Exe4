"""Drive the simulator.

Modes
  manual   – keyboard driving, same keys as the starter code (FR-M1)
  gt-pilot – demo autopilot that follows the TRUE center line from the
             simulator's ground truth. It only proves the simulator works;
             the real controller (perception-based) comes in the next step.

Examples
  python -m tools.sim_drive                                  # manual, white board
  python -m tools.sim_drive --track snake --style dark_mat
  python -m tools.sim_drive --mode gt-pilot --style random --seed 7
  python -m tools.sim_drive --mode gt-pilot --headless --seconds 60 --record recordings/sim_demo

Keys (manual): A/D steer, C center, W/S faster/slower, SPACE stop,
               X stop + center, R reset, Q/ESC quit
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.camera import CameraParams  # noqa: E402
from sim.effects import EffectParams  # noqa: E402
from sim.simulator import SimCar, Simulator  # noqa: E402
from sim.track import make_track  # noqa: E402


def gt_pilot(sim: Simulator, lookahead_m: float = 0.25, speed: float = 45.0):
    """Pure Pursuit on the ground-truth center line (demo only)."""
    car, tr = sim.car, sim.track
    s = tr.project(car.x, car.y)["s_m"]
    gx, gy = tr.point_at(s + lookahead_m)
    dx, dy = gx - car.x, gy - car.y
    # Goal point in the car frame: forward / right.
    fwd = dx * np.cos(car.theta) + dy * np.sin(car.theta)
    right = -dx * np.sin(car.theta) + dy * np.cos(car.theta)
    alpha = np.arctan2(right, fwd)
    delta = np.arctan(2 * car.p.wheelbase_m * np.sin(alpha) / lookahead_m)
    wheel = 50 + 50 * delta / np.radians(car.p.max_steer_deg)
    return float(np.clip(wheel, 0, 100)), speed


def draw_hud(frame, wheel, speed, info, track, car_pose):
    out = frame.copy()
    green = (80, 240, 80)
    cv2.putText(out, f"Wheel: {wheel:.0f}%", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, green, 2, cv2.LINE_AA)
    cv2.putText(out, f"Speed: {speed:.0f}%", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, green, 2, cv2.LINE_AA)
    lap_t = info["t"] - sum(info["lap_times"])
    txt = f"t={info['t']:.1f}s  laps={info['laps']}  lap={lap_t:.1f}s  off={info['off_track_events']}"
    cv2.putText(out, txt, (20, out.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if not info["on_track"]:
        cv2.putText(out, "OFF TRACK", (out.shape[1] // 2 - 80, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    # Mini-map (top-right).
    mw = 180
    scale = mw / track.image.shape[1]
    mini = cv2.resize(track.image, (mw, int(track.image.shape[0] * scale)))
    x, y, th = car_pose
    c = (int(x * track.px_per_m * scale), int(y * track.px_per_m * scale))
    cv2.circle(mini, c, 4, (255, 0, 255), -1)
    cv2.line(mini, c, (int(c[0] + 10 * np.cos(th)), int(c[1] + 10 * np.sin(th))), (255, 0, 255), 2)
    h = mini.shape[0]
    out[10:10 + h, -mw - 10:-10] = mini
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="oval_s", help="oval_s | snake | random")
    ap.add_argument("--style", default="white_board", help="white_board | dark_mat | random")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mode", default="manual", choices=["manual", "gt-pilot"])
    ap.add_argument("--speed", type=float, default=45.0, help="gt-pilot speed %%")
    ap.add_argument("--no-effects", action="store_true")
    ap.add_argument("--headless", action="store_true", help="no window (gt-pilot only)")
    ap.add_argument("--seconds", type=float, default=60.0, help="run length in headless mode")
    ap.add_argument("--record", default=None, help="folder: saves raw.mp4, hud.mp4, run.csv")
    args = ap.parse_args()
    if args.headless and args.mode == "manual":
        ap.error("--headless needs --mode gt-pilot")

    track = make_track(args.track, args.style, seed=args.seed)
    sim = Simulator(track, CameraParams(), effects=EffectParams(enabled=not args.no_effects), seed=args.seed)
    car = SimCar(sim, realtime=not args.headless)
    fps = 1.0 / sim.dt

    writers, csv_file, csv_w = {}, None, None
    if args.record:
        os.makedirs(args.record, exist_ok=True)
        size = (sim.camera.p.width, sim.camera.p.height)
        for name in ("raw", "hud"):
            writers[name] = cv2.VideoWriter(os.path.join(args.record, f"{name}.mp4"),
                                            cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        csv_file = open(os.path.join(args.record, "run.csv"), "w", newline="")
        csv_w = csv.writer(csv_file)
        csv_w.writerow(["time", "frame", "wheel", "speed"])

    wheel, speed = 50.0, 0.0
    frame, info = sim.reset()
    try:
        while True:
            if args.mode == "gt-pilot":
                wheel, speed = gt_pilot(sim, speed=args.speed)
            car.send(wheel, speed)
            _, frame, _ = car.read()
            info = car.info
            hud = draw_hud(frame, wheel, speed, info, track, sim.car.pose)
            if writers:
                writers["raw"].write(frame)
                writers["hud"].write(hud)
                csv_w.writerow([f"{info['t']:.3f}", info["frame"], f"{wheel:.1f}", f"{speed:.1f}"])
            if args.headless:
                if info["t"] >= args.seconds:
                    break
                continue
            cv2.imshow("Simulator - click here, Q to quit", hud)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if args.mode == "manual":
                if key == ord("a"):
                    wheel = max(0.0, wheel - 5)
                elif key == ord("d"):
                    wheel = min(100.0, wheel + 5)
                elif key == ord("c"):
                    wheel = 50.0
                elif key == ord("w"):
                    speed = min(100.0, speed + 10)
                elif key == ord("s"):
                    speed = max(0.0, speed - 10)
                elif key == ord(" "):
                    speed = 0.0
                elif key == ord("x"):
                    wheel, speed = 50.0, 0.0
            if key == ord("r"):
                sim.reset()
                wheel, speed = 50.0, 0.0
    finally:
        for w in writers.values():
            w.release()
        if csv_file:
            csv_file.close()
        cv2.destroyAllWindows()
    print(f"laps={info['laps']} lap_times={[round(t, 2) for t in info['lap_times']]} "
          f"off_track_events={info['off_track_events']}")


if __name__ == "__main__":
    main()
