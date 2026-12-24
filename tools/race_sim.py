"""Race in the simulator: perception + controller drive, no human in the loop.

The controller only sees camera frames (through perception) - the simulator's
ground truth is used ONLY to score the run (laps, lap times, off-track).

  python tools/race_sim.py                                   # 60 s race with a window
  python tools/race_sim.py --track snake --style dark_mat
  python tools/race_sim.py --headless --record recordings/sim_race_1
  python tools/race_sim.py --car-profile recordings/car.json  # learn the car, keep it for the next race

Benchmark over a fixed set of tracks and real videos: tools/benchmark.py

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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from control.car_model import CarProfile  # noqa: E402
from control.controller import Controller, ControllerConfig  # noqa: E402
from control.overlay import draw_overlay  # noqa: E402
from control.perception import Perception, TrackState  # noqa: E402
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


def draw_frame(frame, state, ctrl, perc):
    return draw_overlay(frame, ctrl.used_state or state, perc.cam, ctrl.wheel, ctrl.speed, ctrl.state)


def real_car_sim():
    """The simulator set up as the real car (sizes, camera and turning as measured), and the
    driving code set up exactly as tools/race_car.py sets it for the real car."""
    from sim.vehicle import VehicleParams
    import race_car as rc
    camera = CameraParams(height_m=rc.CAM_HEIGHT_M, forward_m=rc.CAMERA_FORWARD_M, **rc.REAL_CAMERA)
    vehicle = VehicleParams(wheelbase_m=rc.WHEELBASE_M, max_steer_deg=21.8, max_steer_left_deg=11.3,
                            max_speed_mps=1.0, latency_s=0.25)        # radius 10 cm right, 20 cm left
    driver = rc.Driver(100.0, rc.CAM_HEIGHT_M, None, camera=rc.REAL_CAMERA, min_move=rc.MIN_MOVE,
                       start_car=rc.MEASURED_CAR, size=dict(wheelbase_m=rc.WHEELBASE_M,
                                                            camera_forward_m=rc.CAMERA_FORWARD_M,
                                                            half_width_m=rc.HALF_WIDTH_M))
    return camera, vehicle, driver


def race(track_name, style, seed, seconds, headless, record=None, verbose=True, oracle=False, vehicle=None,
         car_profile=None, effects=None, real_car=False):
    track = make_track(track_name, style, seed=seed)
    camera, min_move = CameraParams(), 0.0
    if real_car:
        camera, real_vehicle, driver = real_car_sim()
        vehicle = vehicle or real_vehicle
        perc, ctrl, min_move = driver.perc, driver.ctrl, driver.min_move
    sim = Simulator(track, camera, vehicle=vehicle, effects=effects, seed=seed)
    car = SimCar(sim, realtime=not headless)
    if not real_car:
        cfg = ControllerConfig()
        # The car learned in earlier races (race to race), refined in this one and saved again.
        perc, ctrl = Perception(), Controller(cfg, car=CarProfile.load(car_profile) if car_profile else None)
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
            if 0 < speed < min_move:
                speed = min_move                     # the real car's slowest move
            loop_ms.append(1000 * (time.perf_counter() - t0))
            states[ctrl.state] = states.get(ctrl.state, 0) + 1
            if writers or not headless:
                over = draw_frame(frame, st, ctrl, perc)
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

    if car_profile and ctrl.learner is not None:
        ctrl.learner.profile.save(car_profile)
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
    ap.add_argument("--car-profile", default=None, help="learned car (JSON): loaded at the start, saved at the end")
    ap.add_argument("--oracle", action="store_true", help="perfect perception from ground truth (tests the controller alone)")
    args = ap.parse_args()

    race(args.track, args.style, args.seed, args.seconds, args.headless, args.record, oracle=args.oracle,
         car_profile=args.car_profile)


if __name__ == "__main__":
    main()
