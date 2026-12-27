"""Autonomous driving on the real car: perception + controller drive, the human holds the switch.

  python tools/race_car.py                                     # hold G to drive, 25% speed cap
  python tools/race_car.py --max-speed 35 --car-profile recordings/car.json
  python tools/race_car.py --no-hold                           # G starts, runs on its own (the race)
  python tools/race_car.py --dry-run --source clip.mp4         # try it without the car

Keys (click the window first, English layout):
  hold G   drive (let go = stop)          --no-hold: press G once to start
  SPACE    stop (ends a --no-hold run)    Q / ESC  stop and quit
  0 - 5    which course the car is on (while stopped): 1-5 = the known courses in
           courses/courses.json, 0 = an unknown course
  R        remote control on / off (the car stops at every switch):
             hold W / S  forward / backward     hold A / D  steer
             + / -       speed in 5% steps

The car stops when: G is let go, SPACE, the video is older than 0.5 s, the window
loses focus, the race time is over, or this program dies (the car's own 0.5 s timeout).
Self-driving never drives backward; only remote control can.

Steering: the car turns far wider to the left (radius ~20-24 cm vs 10 cm right,
docs/calibration.md), so left turns use the strongest steering command the car takes;
right turns keep the usual range. The controller learns each side's strength.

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
from car.commands import CAR_ADDRESS, STEER_REACH, STOP, CarCommands  # noqa: E402
from car.video import RTSP_URL, CarVideo  # noqa: E402
from control.camera_model import CameraModelParams  # noqa: E402
from control.car_model import CarProfile  # noqa: E402
from control.controller import Controller, ControllerConfig  # noqa: E402
from control.overlay import draw_overlay  # noqa: E402
from control.planner import PlannerConfig  # noqa: E402
from control.perception import Perception, PerceptionConfig  # noqa: E402
from control.start_point import StartPoint  # noqa: E402
from tools.car_remote import MAX_SPEED as REMOTE_MAX, SPEED_STEP, START_SPEED, update as remote_keys  # noqa: E402
from tools.overlay_video import video_writer  # noqa: E402

SIZE = (640, 360)      # perception works at this size
FPS = 25               # the car's camera, for the recordings


def should_drive(hold, g_held, started, stop, focused, video_ok, elapsed, seconds):
    """May the controller's commands reach the car right now? Pure, so it can be tested."""
    if stop or not focused or not video_ok or elapsed >= seconds:
        return False
    return g_held if hold else started


# The real car's camera, measured (docs/calibration.md): 3 cm high, looking 2-3 degrees up.
# This low, a degree of tilt moves the floor 30 cm ahead by several centimeters.
REAL_CAMERA = dict(hfov_deg=96.5, pitch_deg=-2.5, k1=0.22)
# The real car's size (measured): wheelbase 4.0 cm, camera 3.5 cm ahead of the back axle
# and 3.1 cm up, 3.2 cm wide -> half width 1.6 cm, kept 2.0 cm from the borders.
WHEELBASE_M, CAMERA_FORWARD_M, CAM_HEIGHT_M, HALF_WIDTH_M = 0.040, 0.035, 0.031, 0.020
BRAKE_MPS2 = 0.25      # the real car coasts when it lets off (no brake): plan slowing down
                       # earlier than the simulator's 0.5 m/s^2
MIN_MOVE = 22.0        # the real car hardly moves below ~20% (measured): slower means stopped
# A new car (no --car-profile file yet) starts from the measured car, then learns
# (docs/calibration.md; fitted to the first self-driving runs on the board): radius 10.2 cm
# right at Wheel 100%, 18 cm left at Wheel 0% (strong left command), drifts right at Wheel
# 50% (0.7 1/m: straight is ~Wheel 46.4%), 30-50% Speed ~ 0.30-0.51 m/s, command -> the
# steering acts 0.18 s + 0.05 s. samples: what one run learns is blended in, never replaces it.
_CURV_RIGHT = 1 / 0.102 / 50
MEASURED_CAR = CarProfile(mps_per_pct=0.0102, curv_per_pct=_CURV_RIGHT, curv_per_pct_left=1 / 0.18 / 50,
                          steer_trim=-0.7 / _CURV_RIGHT, latency_s=0.23, samples=150)


LEFT_REACH = 0x7F      # steering byte range to the left: the most the car takes (measured: left
                       # radius 24 cm at the usual 0x40, 20 cm here); the right keeps 0x40


def to_car_wheel(wheel: float) -> float:
    """Wheel % (0 full left, 100 full right) -> the Wheel % to send with the car's steering
    reach set to LEFT_REACH: the left gets the whole range, the right stays as before."""
    if wheel <= 50:
        return wheel
    return 50 + (wheel - 50) * STEER_REACH / LEFT_REACH


COURSES_FILE = Path(__file__).resolve().parents[1] / "courses" / "courses.json"


def load_courses(path=COURSES_FILE) -> dict:
    """The known courses: {"1": {"name": ..., "max_speed": ...}, ...} (keys "1".."9")."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {k: v for k, v in json.load(f).items() if k.isdigit()}


def course_cap(courses: dict, course: str, max_speed: float) -> float:
    """The Speed % cap on this course: the lower of the course's own cap and max_speed."""
    cap = courses.get(course, {}).get("max_speed")
    return min(max_speed, float(cap)) if cap else max_speed


def course_label(courses: dict, course: str) -> str:
    if course == "0" or course not in courses:
        return "course: unknown"
    return f"course {course}: {courses[course].get('name', '')}"


class Driver:
    """Perception + controller for one frame at a time; the same code drives the sim in the tests."""

    def __init__(self, max_speed, cam_height, car_profile=None, camera=None, min_move=0.0, start_car=None,
                 size=None):
        """size (the real car): dict(wheelbase_m, camera_forward_m, half_width_m); None = the
        simulator's car."""
        self.max_speed, self.min_move = max_speed, min_move
        size = size or {}
        half = size.get("half_width_m", PerceptionConfig.car_half_width_m)
        self.half_width_m = half
        self.perc = Perception(PerceptionConfig(camera=CameraModelParams(height_m=cam_height, **(camera or {})),
                                                car_half_width_m=half))
        profile = CarProfile.load(car_profile) if car_profile and os.path.exists(car_profile) else start_car
        cc = ControllerConfig(speed_max=max_speed)
        if size:
            cc.wheelbase_m, cc.camera_forward_m = size["wheelbase_m"], size["camera_forward_m"]
        pc = PlannerConfig(car_half_width_m=half)
        if size:
            pc.brake_mps2 = BRAKE_MPS2
        self.ctrl = Controller(cc, pc, car=profile)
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
        if 0 < speed < self.min_move:
            speed = min(self.min_move, self.max_speed)   # a crawl the car cannot do: its slowest move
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
        return draw_overlay(frame, self.ctrl.used_state or st, self.perc.cam, wheel, speed, self.ctrl.state,
                            half_width_m=self.half_width_m)


def text(img, s, org, scale, color):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-speed", type=float, default=25.0, help="Speed %% cap (default 25)")
    ap.add_argument("--course", default="0", help="known course 1-5 (courses/courses.json), 0 = unknown")
    ap.add_argument("--seconds", type=float, default=60.0, help="race length, from the first start")
    ap.add_argument("--no-hold", action="store_true", help="G starts the run; no need to keep holding it")
    ap.add_argument("--cam-height", type=float, default=CAM_HEIGHT_M, help="camera lens above the floor, meters")
    ap.add_argument("--car-profile", default=None, help="learned car (JSON): loaded at the start, saved at the end")
    ap.add_argument("--dry-run", action="store_true", help="send to this computer, not to the car")
    ap.add_argument("--source", default=RTSP_URL, help="video URL or file")
    ap.add_argument("--out", default="recordings", help="root folder for the recordings")
    args = ap.parse_args()
    address = ("127.0.0.1", CAR_ADDRESS[1]) if args.dry_run else CAR_ADDRESS
    hold = not args.no_hold

    courses, course = load_courses(), str(args.course)
    if course != "0" and course not in courses:
        raise SystemExit(f"no course {course} in {COURSES_FILE}")
    driver = Driver(args.max_speed, args.cam_height, args.car_profile, camera=REAL_CAMERA, min_move=MIN_MOVE,
                    start_car=MEASURED_CAR, size=dict(wheelbase_m=WHEELBASE_M, camera_forward_m=CAMERA_FORWARD_M,
                                                      half_width_m=HALF_WIDTH_M))

    out_dir = os.path.join(args.out, time.strftime("race_car_%Y%m%d_%H%M%S"))
    os.makedirs(out_dir)
    raw_w, over_w = video_writer(os.path.join(out_dir, "raw.mp4"), FPS, SIZE), \
        video_writer(os.path.join(out_dir, "overlay.mp4"), FPS, SIZE)
    csv_file = open(os.path.join(out_dir, "run.csv"), "w", newline="")
    cw = csv.writer(csv_file)
    cw.writerow(["time", "frame", "wheel", "speed", "driving", "state", "source", "conf", "lap", "course"])

    car = CarCommands(address)                         # reverse only in remote control (below)
    car.steer_reach = LEFT_REACH                       # see to_car_wheel
    video = CarVideo(args.source, size=SIZE)
    pygame.init()
    screen = pygame.display.set_mode(SIZE)
    pygame.display.set_caption("race car - click here")
    clock = pygame.time.Clock()

    started, start_t, last_t, k = False, None, None, 0
    wheel, speed, drive, view = *STOP, False, None
    remote, r_wheel, r_speed, r_dir, last_loop = False, STOP[0], START_SPEED, "STOP", time.monotonic()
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
                    elif pygame.K_0 <= event.key <= pygame.K_9 and not drive and not remote:
                        pick = str(event.key - pygame.K_0)
                        if pick == "0" or pick in courses:
                            course = pick
                    elif event.key == pygame.K_r:
                        remote, r_wheel, r_dir = not remote, STOP[0], "STOP"
                        car.send(*STOP)                # stop at every switch
                    elif remote and event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        r_speed = min(r_speed + SPEED_STEP, REMOTE_MAX)
                    elif remote and event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        r_speed = max(r_speed - SPEED_STEP, 0)
                    elif event.key == pygame.K_SPACE and not hold and not remote:
                        running = False                # a --no-hold run ends on SPACE

            held = pygame.key.get_pressed()
            ok, frame, t = video.read()
            elapsed = time.monotonic() - start_t if start_t else 0.0
            drive = not remote and should_drive(hold, held[pygame.K_g], started, held[pygame.K_SPACE],
                                                pygame.key.get_focused(), ok, elapsed, args.seconds)
            now = time.monotonic()
            dt, last_loop = now - last_loop, now
            if remote:
                r_dir, r_wheel = remote_keys(held[pygame.K_w], held[pygame.K_s], held[pygame.K_a], held[pygame.K_d],
                                             held[pygame.K_SPACE] or not pygame.key.get_focused(), r_wheel, dt)

            if ok and t != last_t:                     # a new frame: perceive, decide, record
                last_t = t
                wheel, speed, st = driver.step(frame, drive, elapsed)
                if remote:                             # the lines are still drawn; you drive
                    wheel, speed = r_wheel, {"FORWARD": r_speed, "BACKWARD": -r_speed}.get(r_dir, 0.0)
                view = driver.overlay(frame, st, wheel, speed)
                raw_w.write(frame)
                over_w.write(view)
                cw.writerow([f"{elapsed:.3f}", k, f"{wheel:.1f}", f"{speed:.1f}", int(drive),
                             "REMOTE" if remote else driver.ctrl.state, st.line_source, f"{st.line_conf:.2f}",
                             len(driver.lap_times), course])
                k += 1
            car.allow_reverse = remote                 # self-driving can never reverse
            if remote:
                r_cmd = {"FORWARD": r_speed, "BACKWARD": -r_speed}.get(r_dir, 0.0)
                car.send(to_car_wheel(r_wheel), r_cmd)
            else:
                car.send(*((to_car_wheel(wheel), speed) if drive else STOP))   # every loop: feeds the 0.5 s timer

            shown = view.copy() if view is not None else np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
            if remote:
                text(shown, f"REMOTE  {r_dir}  speed {r_speed}%  (W/S A/D, +/-, R = back to self-driving)",
                     (15, 65), 0.55, (255, 160, 0))
            elif drive:
                text(shown, f"DRIVING  {elapsed:.1f}/{args.seconds:.0f}s  cap {driver.max_speed:.0f}%",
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
            driver.max_speed = course_cap(courses, course, args.max_speed)
            text(shown, course_label(courses, course) + ("" if drive else "  (0-5 to change)"),
                 (15, SIZE[1] - 15), 0.55, (255, 255, 255))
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
              "max_speed": args.max_speed, "cam_height_m": args.cam_height,
              "course": course, "course_name": courses.get(course, {}).get("name", "unknown")}
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print("Saved in", out_dir)


if __name__ == "__main__":
    main()
