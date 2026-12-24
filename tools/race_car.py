"""Autonomous driving on the real car: perception + controller drive, the human holds the switch.

  python tools/race_car.py                                     # hold G to drive, 20% speed cap
  python tools/race_car.py --max-speed 35 --car-profile recordings/car.json
  python tools/race_car.py --no-hold                           # G starts, runs on its own (the race)
  python tools/race_car.py --dry-run --source clip.mp4         # try it without the car

Keys (click the window first, English layout):
  hold G   drive (let go = stop)          --no-hold: press G once to start
  SPACE    stop (ends a --no-hold run)    Q / ESC  stop and quit

The car stops when: G is let go, SPACE, the video is older than 0.5 s, the window
loses focus, the race time is over, or this program dies (the car's own 0.5 s timeout).
It never drives backward.

Every run is recorded under recordings/race_car_<time>/: raw.mp4 (camera),
overlay.mp4 (yellow line + Wheel/Speed), run.csv (time,frame,wheel,speed,...).

Laps: the course has no start line, so the spot where the car starts driving is
remembered as one (control/start_point.py): place the car where the start should be.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from car.commands import CAR_ADDRESS, STOP, CarCommands  # noqa: E402
from car.video import RTSP_URL, CarVideo  # noqa: E402
from control.camera_model import CameraModelParams  # noqa: E402
from control.car_model import CarProfile  # noqa: E402
from control.controller import Controller, ControllerConfig  # noqa: E402
from control.overlay import draw_overlay  # noqa: E402
from control.perception import Perception, PerceptionConfig  # noqa: E402
from control.start_point import StartPoint  # noqa: E402
from tools.overlay_video import video_writer  # noqa: E402

SIZE = (640, 360)      # perception works at this size
FPS = 25               # the car's camera, for the recordings


def should_drive(hold, g_held, started, stop, focused, video_ok, elapsed, seconds):
    """May the controller's commands reach the car right now? Pure, so it can be tested."""
    if stop or not focused or not video_ok or elapsed >= seconds:
        return False
    return g_held if hold else started


class Driver:
    """Perception + controller for one frame at a time; the same code drives the sim in the tests."""

    def __init__(self, max_speed, cam_height, car_profile=None):
        self.max_speed = max_speed
        self.perc = Perception(PerceptionConfig(camera=CameraModelParams(height_m=cam_height)))
        profile = CarProfile.load(car_profile) if car_profile and os.path.exists(car_profile) else None
        self.ctrl = Controller(ControllerConfig(speed_max=max_speed), car=profile)
        self.start = StartPoint()
        self.crossings: list[float] = []   # times the car was at the start point (the first = the start)
        self.how: list[str] = []           # how each lap ended: "view" or "turn"
        self._first = False                # the start was just remembered: tell the controller next frame
        self._motion = (0.0, 0.0)          # last measured motion (distance, turn) between frames
        self.states, self.ms = {}, []

    @property
    def lap_times(self) -> list[float]:
        return [round(b - a, 2) for a, b in zip(self.crossings, self.crossings[1:])]

    def step(self, frame, drive, t):
        """New frame at time t -> (wheel, speed, track state). Not driving: the controller rests
        and learns nothing."""
        t0 = time.perf_counter()
        st = self.perc.process(frame)
        at_start, since = False, 0.0
        if drive and self._first:
            at_start, self._first = True, False
            self.crossings.append(t)
        elif drive and self.start.started and self.start.update(frame, *self._motion, t):
            at_start, since = True, self.start.since_m
            self.how.append(self.start.how)
            self.crossings.append(self.start.t_at_start)
        wheel, speed = self.ctrl.step(st, racing=drive, at_start=at_start, start_since_m=since)
        speed = min(speed, self.max_speed)
        if drive and not self.start.started and self.ctrl.state == self.ctrl.NORMAL:
            self.start.start(frame)           # driving off from here: this is the start line
            self._first = True
        learner = self.ctrl.learner
        if not drive:
            self._motion = (0.0, 0.0)
        elif learner is not None and learner.mot and learner.mot[-1].ok:
            self._motion = (learner.mot[-1].ds, learner.mot[-1].dtheta)
        self.ms.append(1000 * (time.perf_counter() - t0))
        if drive:
            self.states[self.ctrl.state] = self.states.get(self.ctrl.state, 0) + 1
        return wheel, speed, st

    def overlay(self, frame, st, wheel, speed):
        return draw_overlay(frame, self.ctrl.used_state or st, self.perc.cam, wheel, speed, self.ctrl.state)


def text(img, s, org, scale, color):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-speed", type=float, default=20.0, help="Speed %% cap (default 20)")
    ap.add_argument("--seconds", type=float, default=60.0, help="race length, from the first start")
    ap.add_argument("--no-hold", action="store_true", help="G starts the run; no need to keep holding it")
    ap.add_argument("--cam-height", type=float, default=0.03, help="camera lens above the floor, meters")
    ap.add_argument("--car-profile", default=None, help="learned car (JSON): loaded at the start, saved at the end")
    ap.add_argument("--dry-run", action="store_true", help="send to this computer, not to the car")
    ap.add_argument("--source", default=RTSP_URL, help="video URL or file")
    ap.add_argument("--out", default="recordings", help="root folder for the recordings")
    args = ap.parse_args()
    address = ("127.0.0.1", CAR_ADDRESS[1]) if args.dry_run else CAR_ADDRESS
    hold = not args.no_hold

    driver = Driver(args.max_speed, args.cam_height, args.car_profile)

    out_dir = os.path.join(args.out, time.strftime("race_car_%Y%m%d_%H%M%S"))
    os.makedirs(out_dir)
    raw_w, over_w = video_writer(os.path.join(out_dir, "raw.mp4"), FPS, SIZE), \
        video_writer(os.path.join(out_dir, "overlay.mp4"), FPS, SIZE)
    csv_file = open(os.path.join(out_dir, "run.csv"), "w", newline="")
    cw = csv.writer(csv_file)
    cw.writerow(["time", "frame", "wheel", "speed", "driving", "state", "source", "conf", "lap"])

    car = CarCommands(address)                         # no reverse: allow_reverse stays off
    video = CarVideo(args.source, size=SIZE)
    pygame.init()
    screen = pygame.display.set_mode(SIZE)
    pygame.display.set_caption("race car - click here")
    clock = pygame.time.Clock()

    started, start_t, last_t, k = False, None, None, 0
    wheel, speed, drive, view = *STOP, False, None
    print(__doc__)
    try:
        running = True
        while running:
            clock.tick(50)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_g and not started:
                        started, start_t = True, time.monotonic()
                    elif event.key == pygame.K_SPACE and not hold:
                        running = False                # a --no-hold run ends on SPACE

            held = pygame.key.get_pressed()
            ok, frame, t = video.read()
            elapsed = time.monotonic() - start_t if start_t else 0.0
            drive = should_drive(hold, held[pygame.K_g], started, held[pygame.K_SPACE],
                                 pygame.key.get_focused(), ok, elapsed, args.seconds)

            if ok and t != last_t:                     # a new frame: perceive, decide, record
                last_t = t
                wheel, speed, st = driver.step(frame, drive, elapsed)
                view = driver.overlay(frame, st, wheel, speed)
                raw_w.write(frame)
                over_w.write(view)
                cw.writerow([f"{elapsed:.3f}", k, f"{wheel:.1f}", f"{speed:.1f}", int(drive),
                             driver.ctrl.state, st.line_source, f"{st.line_conf:.2f}", len(driver.lap_times)])
                k += 1
            car.send(*((wheel, speed) if drive else STOP))   # every loop: keeps the 0.5 s timer fed

            shown = view.copy() if view is not None else np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
            if drive:
                text(shown, f"DRIVING  {elapsed:.1f}/{args.seconds:.0f}s  cap {args.max_speed:.0f}%",
                     (15, 65), 0.8, (0, 200, 0))
            else:
                why = ("TIME UP" if elapsed >= args.seconds else "NO VIDEO" if not ok
                       else "hold G to drive" if hold else "G to start, SPACE to stop" if not started else "STOPPED")
                text(shown, f"STOPPED - {why}", (15, 65), 0.8, (0, 0, 255))
            laps = driver.lap_times
            if driver.crossings:
                lap_now = elapsed - driver.crossings[-1]
                best = f"  best {min(laps):.2f}s" if laps else ""
                text(shown, f"laps {len(laps)}  this lap {lap_now:.1f}s{best}", (15, 100), 0.7, (255, 255, 0))
            if args.dry_run:
                text(shown, "DRY RUN - not sending to the car", (15, 135), 0.6, (0, 255, 255))
            rgb = cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)
            screen.blit(pygame.image.frombuffer(rgb.tobytes(), SIZE, "RGB"), (0, 0))
            pygame.display.flip()
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping the car...")
        car.close()                                    # sends a stop 10 times
        video.close()
        pygame.quit()
        raw_w.release()
        over_w.release()
        csv_file.close()

    if args.car_profile and driver.ctrl.learner is not None:
        driver.ctrl.learner.profile.save(args.car_profile)
    states, ms = driver.states, driver.ms
    n = max(sum(states.values()), 1)
    result = {"frames": k, "driving_s": round(sum(states.values()) / FPS, 1),
              "states": {s: round(v / n, 3) for s, v in states.items()},
              "ms_per_frame": round(float(np.mean(ms)), 1) if ms else None,
              "laps": len(driver.lap_times), "lap_times": driver.lap_times,
              "best_lap": min(driver.lap_times) if driver.lap_times else None, "lap_end": driver.how,
              "max_speed": args.max_speed, "cam_height_m": args.cam_height}
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print("Saved in", out_dir)


if __name__ == "__main__":
    main()
