"""Autonomous driving on the real car: perception + controller drive, the human holds the switch.

  python tools/race_car.py                                     # everything else is set in the window
  python tools/race_car.py --dry-run --source clip.mp4         # try it without the car
  python tools/race_car.py --course 2 --map                    # mapping session: learn course 2's map

The window: the camera on the left, a settings panel on the right (tools/race_panel.py):
course, direction, speed cap, laps, how to start (the Start button, or hold G), bend hold,
turn-in, then START / STOP / NEW RUN (a new recording, same settings), Remote and Quit.
Settings change only before a run starts. The command-line options set the same things
(for scripts and tests).

Keys (click the window first, English layout):
  G        start (Start-button mode) / hold G to drive (hold mode)
  SPACE    stop the run               Q / ESC  stop and quit
  0 - 9    which course the car is on (while stopped): 1-6 = the known courses in
           courses/courses.json, 0 = an unknown course
  R        remote control on / off (the car stops at every switch):
             hold W / S  forward / backward     hold A / D  steer
             + / -       speed in 5% steps

The car stops when: G is let go, SPACE, the video is older than 0.5 s, the window
loses focus, the laps are done (--laps, default 3), the race time is over (--seconds, a
safety limit), or this program dies (the car's own 0.5 s timeout). The screen shows a race
clock: each lap's time, the lap being driven and the total.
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
from car.commands import CAR_ADDRESS, STOP, CarCommands  # noqa: E402
from car.video import RTSP_URL, CarVideo  # noqa: E402
from control.camera_model import CameraModelParams  # noqa: E402
from control.car_model import CarProfile, EgoMotion  # noqa: E402
from control.course_map import (CourseMapper, learn_from_run, load_map, oriented, photo_map_path,  # noqa: E402
                                road_width)
from control.controller import Controller, ControllerConfig  # noqa: E402
from control.overlay import draw_overlay  # noqa: E402
from control.planner import PlannerConfig  # noqa: E402
from control.perception import Perception, PerceptionConfig  # noqa: E402
from control.start_point import StartPoint  # noqa: E402
from tools.car_remote import MAX_SPEED as REMOTE_MAX, SPEED_STEP, START_SPEED, update as remote_keys  # noqa: E402
from tools.overlay_video import video_writer  # noqa: E402
from webapp.live import LiveBoard  # noqa: E402
from tools.race_panel import WIDTH as PANEL_W, Settings, Panel  # noqa: E402

SIZE = (640, 360)      # perception works at this size
FPS = 25               # the car's camera, for the recordings


def should_drive(hold, g_held, started, stop, focused, video_ok, elapsed, seconds):
    """May the controller's commands reach the car right now? Pure, so it can be tested."""
    if stop or not focused or not video_ok or elapsed >= seconds:
        return False
    return g_held if hold else started


def race_clock(lap_times, lap_start, now, goal):
    """(total s, this lap's s or None, finished): the race clock from the lap times so far.
    lap_start: when the lap being driven started (None: not on a lap yet). goal: laps to
    drive (0: no end). Once finished the total is the first `goal` laps and stops."""
    if goal and len(lap_times) >= goal:
        return round(sum(lap_times[:goal]), 2), None, True
    cur = max(now - lap_start, 0.0) if lap_start is not None else None
    return sum(lap_times) + (cur or 0.0), cur, False


def draw_race_clock(img, lap_times, cur, total, finished, goal, org=(15, 100)):
    """The race clock on screen: TOTAL, then one line per lap (the one being driven in yellow)."""
    x, y = org
    color = (0, 255, 0) if finished else (255, 255, 255)
    head = f"TOTAL {total:.2f}s" + (f"  - {goal} LAPS DONE" if finished else "")
    text(img, head, (x, y), 0.8, color)
    best = min(lap_times[:goal] if goal else lap_times, default=None)
    shown = lap_times[:goal] if goal else lap_times
    for i, lt in enumerate(shown[-6:], max(len(shown) - 6, 0) + 1):
        y += 24
        mark = "  best" if lt == best and len(shown) > 1 else ""
        text(img, f"lap {i}{'/' + str(goal) if goal else ''}  {lt:.2f}s{mark}", (x, y), 0.6, (255, 255, 0) if mark else (230, 230, 230))
    if cur is not None:
        y += 24
        n = len(lap_times) + 1
        text(img, f"lap {n}{'/' + str(goal) if goal else ''}  {cur:.1f}s ...", (x, y), 0.6, (0, 255, 255))


# The real car's camera, measured (docs/calibration.md): 3 cm high, looking 2-3 degrees up.
# This low, a degree of tilt moves the floor 30 cm ahead by several centimeters.
REAL_CAMERA = dict(hfov_deg=96.5, pitch_deg=-2.5, k1=0.22)
# The real car's size (measured): wheelbase 4.0 cm, camera 3.5 cm ahead of the back axle
# and 3.1 cm up, 3.2 cm wide -> half width 1.6 cm, kept 2.0 cm from the borders.
WHEELBASE_M, CAMERA_FORWARD_M, CAM_HEIGHT_M, HALF_WIDTH_M = 0.040, 0.035, 0.031, 0.020
BRAKE_MPS2 = 0.25      # the real car coasts when it lets off (no brake): plan slowing down
                       # earlier than the simulator's 0.5 m/s^2
MIN_MOVE = 22.0
MAP_SPEED = 23.0       # mapping session: slow and steady, just above where the car stalls        # the real car hardly moves below ~20% (measured): slower means stopped
# A new car (no --car-profile file yet) starts from the measured car, then learns
# (docs/calibration.md; fitted to the first self-driving runs on the board): radius 10.2 cm
# right at Wheel 100%, 18 cm left at Wheel 0% (strong left command), drifts right at Wheel
# 50% (0.7 1/m: straight is ~Wheel 46.4%), 30-50% Speed ~ 0.30-0.51 m/s, command -> the
# steering acts 0.18 s + 0.05 s. samples: what one run learns is blended in, never replaces it.
_CURV_RIGHT = 1 / 0.102 / 50
MEASURED_CAR = CarProfile(mps_per_pct=0.0102, curv_per_pct=_CURV_RIGHT, curv_per_pct_left=1 / 0.18 / 50,
                          steer_trim=-0.7 / _CURV_RIGHT, latency_s=0.23, samples=150)


LEFT_REACH = 0x7F      # steering byte range to the left: the most the car takes (measured: left
                       # radius 24 cm at the usual 0x40, 20 cm here)
RIGHT_REACH = 0x60     # and to the right (2026-12-27, car_drive_20261227_180246: 122 deg/s at
                       # 0x40 = radius 11.3 cm, 140 at 0x60 = 9.8 cm, 136 at 0x7F: no tighter)


def to_car_wheel(wheel: float) -> float:
    """Wheel % (0 full left, 100 full right) -> the Wheel % to send with the car's steering
    reach set to LEFT_REACH: the left gets the whole range, the right up to RIGHT_REACH."""
    if wheel <= 50:
        return wheel
    return 50 + (wheel - 50) * RIGHT_REACH / LEFT_REACH


class MapView:
    """The course as the car drew it so far: its path from its own measured motion
    (dead reckoning, so it drifts a little lap to lap), colored by what it was doing."""

    COLORS = {"NORMAL": (0, 200, 0), "ROAD": (0, 220, 255), "LOST": (0, 140, 255),
              "OFF_TRACK": (0, 0, 255), "WAITING": (160, 160, 160), "REMOTE": (255, 160, 0)}

    def __init__(self):
        self.x, self.y, self.th = 0.0, 0.0, 0.0         # m, x right / y forward of the start; + = right
        self.pts: list[tuple[float, float, str]] = []
        self.laps: list[int] = []                       # index in pts where each lap ended

    def add(self, ds: float, dth: float, state: str):
        h = self.th + dth / 2
        self.x += ds * np.sin(h)
        self.y += ds * np.cos(h)
        self.th += dth
        self.pts.append((self.x, self.y, state))

    def lap(self):
        self.laps.append(len(self.pts) - 1)

    def draw(self, img: np.ndarray, size: int = 170, margin: int = 10) -> np.ndarray:
        """Draw the map into the top-right corner of img (in place)."""
        h0, w0 = margin, img.shape[1] - size - margin
        box = img[h0:h0 + size, w0:w0 + size]
        box[:] = (box * 0.35).astype(np.uint8)          # darken the video behind it
        cv2.rectangle(img, (w0, h0), (w0 + size - 1, h0 + size - 1), (200, 200, 200), 1)
        if len(self.pts) < 2:
            cv2.putText(img, "map: drive to draw", (w0 + 8, h0 + size // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (220, 220, 220), 1, cv2.LINE_AA)
            return img
        xy = np.array([(x, y) for x, y, _ in self.pts])
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        span = max(float((hi - lo).max()), 0.3)          # at least 30 cm across
        scale = (size - 24) / span
        mid = (lo + hi) / 2

        def px(x, y):
            return (int(w0 + size / 2 + (x - mid[0]) * scale), int(h0 + size / 2 - (y - mid[1]) * scale))

        for (xa, ya, st), (xb, yb, _) in zip(self.pts, self.pts[1:]):
            cv2.line(img, px(xa, ya), px(xb, yb), self.COLORS.get(st, (255, 255, 255)), 2, cv2.LINE_AA)
        cv2.circle(img, px(0.0, 0.0), 4, (255, 255, 255), -1)                    # the start
        for i in self.laps:
            cv2.circle(img, px(*xy[i]), 3, (255, 255, 0), -1)                   # where laps ended
        tip = px(self.x + 0.04 * np.sin(self.th), self.y + 0.04 * np.cos(self.th))
        cv2.arrowedLine(img, px(self.x, self.y), tip, (255, 0, 255), 2, tipLength=0.5)   # the car now
        cv2.putText(img, f"map  {span * 100:.0f} cm across  laps {len(self.laps)}", (w0 + 5, h0 + size - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (230, 230, 230), 1, cv2.LINE_AA)
        return img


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
                 size=None, mapping=False):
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
        if min_move > 0:
            cc.tight_speed = min_move + 1.0    # into tight bends just above the slowest the car moves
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
        self._last_drive_t = None          # when the car last drove (a long pause: it was put down again)
        self._breaks: set[int] = set()     # crossings that start again after a pause (no lap before them)
        self.restart_after_s = 1.0
        self.first_lap_speed = None        # speed cap until the first lap is done (None: none)
        self._motion = (0.0, 0.0)          # last measured motion (distance, turn) between frames
        self.map = MapView()               # the course as drawn by the car so far
        # Mapping session: the car's motion is measured whoever drives (remote too), and every
        # lap goes into the course map.
        self.mapping = mapping
        self.mapper = CourseMapper() if mapping else None
        self.course_map = self.course_map_path = None   # racing on a mapped course
        self.course_dir = "cw"
        self._ego = EgoMotion() if mapping else None
        self.states, self.ms = {}, []

    @property
    def in_first_lap(self) -> bool:
        """No whole lap driven yet since the start (or since the car was put down again)."""
        last = max(self._breaks, default=0)
        return len(self.crossings) - last < 2

    @property
    def lap_times(self) -> list[float]:
        return [round(b - a, 2) for i, (a, b) in enumerate(zip(self.crossings, self.crossings[1:]))
                if i + 1 not in self._breaks]

    def step(self, frame, drive, t, manual=None):
        """New frame at time t -> (wheel, speed, track state). Not driving: the controller rests
        and learns nothing. manual: (wheel, speed) sent by remote control this frame - in a
        mapping session it still maps (and counts laps)."""
        t0 = time.perf_counter()
        st = self.perc.process(frame)
        moving = drive or (self.mapping and manual is not None and manual[1] != 0)
        if drive and self._last_drive_t is not None and t - self._last_drive_t > self.restart_after_s \
                and not self.mapping:
            self._restart()                   # stopped a while (picked up, put down): start again
        if drive:
            self._last_drive_t = t
        at_start, since = False, 0.0
        if moving and self._first:
            at_start, self._first = True, False
            self.crossings.append(t)
        elif moving and self.start.started and self.start.update(frame, *self._motion, t):
            at_start, since = True, self.start.since_m
            self.how.append(self.start.how)
            self.crossings.append(self.start.t_at_start)
            self.map.lap()
            if self.mapper is not None:
                self.mapper.lap(since)
        wheel, speed = self.ctrl.step(st, racing=drive, at_start=at_start, start_since_m=since)
        speed = min(speed, self.max_speed)
        if self.first_lap_speed and self.in_first_lap:
            speed = min(speed, self.first_lap_speed)   # the first lap: slow and sure, the later ones faster
        if 0 < speed < self.min_move and not (self.ctrl.holding or self.ctrl.map_slowing):   # (slow on purpose)
            speed = min(self.min_move, self.max_speed)   # a crawl the car cannot do: its slowest move
        if not self.start.started and ((drive and self.ctrl.state == self.ctrl.NORMAL)
                                       or (moving and not drive)):
            self.start.start(frame)           # driving off from here: this is the start line
            self._first = True
        learner = self.ctrl.learner
        if self.mapping:
            m = self._ego.update(st.debug["bev"], st.bev_valid, st.bev_grid) if st.bev_grid is not None else None
            if not moving:
                self._motion = (0.0, 0.0)
            elif m is not None and m.ok:
                self._motion = (m.ds, m.dtheta)
        elif not drive:
            self._motion = (0.0, 0.0)
        elif learner is not None and learner.mot and learner.mot[-1].ok:
            self._motion = (learner.mot[-1].ds, learner.mot[-1].dtheta)
        if moving and self.start.started:
            state = self.ctrl.state if drive else "REMOTE"
            self.map.add(*self._motion, state)   # a frame without a measurement: as the last
            if self.mapper is not None:
                self.mapper.add(*self._motion, road_width(st, self.half_width_m))
        self.ms.append(1000 * (time.perf_counter() - t0))
        if drive:
            self.states[self.ctrl.state] = self.states.get(self.ctrl.state, 0) + 1
        return wheel, speed, st

    def _restart(self):
        """The car drives again after a pause: it may stand anywhere now. The lap so far is
        dropped (never learned), the start point is where it drives off again, and the track
        memory starts as at the start of a run (the saved one is tried again)."""
        self.start = StartPoint()
        self._breaks.add(len(self.crossings))
        mem = self.ctrl.memory
        known = mem.export() if mem is not None else None      # what this run learned so far
        self.use_course_map(self.course_map_path, self.course_dir)
        if known is not None and not self.course_map_path:
            mem.reset()
            mem.load_map(known)               # checked against the bends from the new spot

    def use_course_map(self, path, direction="cw"):
        """Race with a course map from the course's photo (None: without). The car may start
        anywhere on it: it finds where it is from the bends it drives."""
        mem = self.ctrl.memory
        if mem is None:
            return
        mem.reset()
        self.course_map, self.course_map_path, self.course_dir = None, None, direction
        if path:
            self.course_map, self.course_map_path = oriented(load_map(path), direction), path
            mem.load_fixed_map(self.course_map, at_start=True)

    def overlay(self, frame, st, wheel, speed):
        return draw_overlay(frame, self.ctrl.used_state or st, self.perc.cam, wheel, speed, self.ctrl.state,
                            half_width_m=self.half_width_m)


class RunStats:
    """Numbers for the web app's statistics: time per state, off-tracks, frame time."""

    def __init__(self):
        self.state_frames: dict[str, int] = {}
        self.off_tracks = 0
        self._prev = None

    def frame(self, driver, state: str, moving: bool):
        if not moving:
            self._prev = None
            return
        self.state_frames[state] = self.state_frames.get(state, 0) + 1
        if state == "OFF_TRACK" and self._prev != "OFF_TRACK":
            self.off_tracks += 1
        self._prev = state


def web_status(driver, stats, courses, course, args, wheel, speed, drive, elapsed, run_t, out_dir) -> dict:
    """What the web app shows: the race (as for the simulator) and the statistics."""
    laps = driver.lap_times
    cur = run_t - driver.crossings[-1] if (drive and driver.crossings) else None
    mem = driver.ctrl.memory
    state = driver.ctrl.state if drive else "STOPPED"
    n = max(sum(stats.state_frames.values()), 1)
    share = "  ".join(f"{k.replace('_', ' ').lower()} {100 * v / n:.0f}%"
                      for k, v in sorted(stats.state_frames.items(), key=lambda kv: -kv[1]))
    rows = [("Course", course_label(courses, course)),
            ("Direction", driver.course_dir if driver.course_map is not None else "-"),
            ("Speed cap", f"{driver.max_speed:.0f}%"),
            ("Off-tracks", str(stats.off_tracks)),
            ("Time per state", share or "-")]
    if driver.course_map is not None and mem is not None:
        at = mem.where()
        rows.append(("Place on the map", f"{at * 100:.0f} cm of {mem.length * 100:.0f}" if at is not None else "locating"))
    learner = driver.ctrl.learner
    if learner is not None:
        p = learner.profile
        r_right = 1 / (p.curv_per_pct * 50) if p.curv_per_pct > 0 else float("inf")
        r_left = 1 / (p.curv_left * 50) if p.curv_left > 0 else float("inf")
        rows += [("Tightest turn (learned)", f"right {r_right * 100:.0f} cm, left {r_left * 100:.0f} cm"),
                 ("Straight at Wheel", f"{50 + p.steer_trim:.1f}%"),
                 ("Car delay", f"{p.latency_s * 1000:.0f} ms"),
                 ("Speed at the cap", f"{p.mps_per_pct * driver.max_speed * 100:.0f} cm/s")]
    if driver.ms:
        rows.append(("Frame time", f"{float(np.median(driver.ms[-50:])):.0f} ms"))
    return {"state": state, "wheel": round(float(wheel), 1), "speed": round(float(speed), 1),
            "line_conf": 0.0, "elapsed": round(elapsed, 1), "race_seconds": args.seconds,
            "laps": len(laps), "lap_times": [round(x, 2) for x in laps],
            "best_lap": min(laps) if laps else None, "current_lap": round(cur, 1) if cur is not None else None,
            "map_ready": bool(mem is not None and mem.length is not None),
            "racing_line": bool(mem is not None and mem.race_ready()),
            "sim_laps": None, "sim_off_track": None, "recording": out_dir,
            "stats": [[k, v] for k, v in rows]}


def start_web(port: int, tracks: dict, course: str):
    """The web app's server, showing and controlling this race (webapp/live.py)."""
    import threading
    from http.server import ThreadingHTTPServer
    from webapp.server import local_ip, make_handler
    board = LiveBoard(tracks, course)
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(board))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ip = local_ip(CAR_ADDRESS[0])                   # this computer on the car's WiFi
    print(f"Web app - open on the phone (on the car's WiFi too):  http://{ip}:{port}   "
          f"(this computer: http://localhost:{port})")
    return board


def text(img, s, org, scale, color):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-speed", type=float, default=25.0, help="Speed %% cap (default 25)")
    ap.add_argument("--turn-in", type=float, default=0.0, metavar="CM",
                    help="sharp right corners: full right when the corner is this close plus the distance "
                         "driven during the car's delay (try 7; 0 = off, control/controller.py corner_lead_m)")
    ap.add_argument("--bend-hold", type=float, default=0.0, metavar="S",
                    help="lost the line while locked into a bend: keep full lock, slowly (--bend-hold-speed), "
                         "until the line is back, for at most S seconds (try 2; 0 = off)")
    ap.add_argument("--lane-width", type=float, default=0.0, metavar="CM",
                    help="the road's real width (course 3: 11): the plan never goes past it, even where the "
                         "camera sees two lanes as one road, and of two dashed lines a lane apart the line "
                         "finder takes the one in the car's own lane. 0 = as the camera sees it (default)")
    ap.add_argument("--sideways", type=float, default=0.0, metavar="DEG",
                    help="just after a full lock into a bend, the line in front runs across the view the other "
                         "way (more than DEG): keep turning the bend's way. 0 = off (default); the window's 'on' = 60")
    ap.add_argument("--hold-lock", type=float, default=100.0, metavar="WHEEL",
                    help="Wheel %% of a bend hold (and lost-in-a-bend lock) on a RIGHT turn: 100 = full lock "
                         "(default); 85 = softer, for 90 deg corners the car would cut. Left turns: always full")
    ap.add_argument("--inside-check", type=float, default=0.0, metavar="CM",
                    help="lost the line while already this far inside it on the bend's side: no lock and no "
                         "hold, keep the steering (the car is cutting the bend). 0 = off (default); the window's on = 3.5")
    ap.add_argument("--left-outside", type=float, default=0.0, metavar="CM",
                    help="keep at least this far right of the line through tight left bends (the car's left "
                         "turn is wide; course 6's hump). 0 = the usual racing line (default); the window's outside = 4")
    ap.add_argument("--hump", action="store_true",
                    help="for a tight left bend the car can only just turn (course 6 clockwise): run up to "
                         "4.5 cm inside left bends (2 cm inside right ones), hold full left through a tight left "
                         "bend until the car has turned 110 deg, and do not follow a line that flips the steering "
                         "to the other side mid-bend")
    ap.add_argument("--keep-lost", type=float, default=0.0, metavar="SPEED",
                    help="line lost: keep the steering it had on the line, at this Speed %%, until the line is "
                         "back (no other recovery). 0 = the usual recovery (default); the window's keep steer = 18")
    ap.add_argument("--truck", action="store_true",
                    help="drive like a truck: keep 4 cm to the outside of tight LEFT bends (the car turns left wide; "
                         "right bends are taken as usual), slow to 18%% while a tight bend is in view, and never follow a road guide that runs off "
                         "against the bend")
    ap.add_argument("--bend-hold-speed", type=float, default=18.0, help="Speed %% while holding a bend (default 18)")
    ap.add_argument("--first-lap-speed", type=float, default=MIN_MOVE + 1,
                    help="Speed %% cap for the first lap (default: just above the slowest the car moves; "
                         "0 = the same as --max-speed)")
    ap.add_argument("--race-line", action="store_true",
                    help="From lap 3, cut the bends on the learned map (off: always the dotted line)")
    ap.add_argument("--open-view-edge", action="store_true",
                    help="The edge of the camera's view is not a border (try against a 'fake border')")
    ap.add_argument("--course", default="0", help="known course 1-6 (courses/courses.json), 0 = unknown")
    ap.add_argument("--dir", choices=("cw", "ccw"), default="cw",
                    help="which way round the course is driven (clockwise suits this car: it turns "
                         "tighter to the right); D switches it while stopped")
    ap.add_argument("--follow-map", action="store_true",
                    help="experiment: race with the course's photo map (courses/N_photo_map.json) - put the "
                         "car on the map's START spot, pointing the way it drives; it keeps its place on the "
                         "map by counting its distance (the camera still steers along the road)")
    ap.add_argument("--map", action="store_true",
                    help="mapping session on --course N: drive slowly (or by remote, R) a lap or more; "
                         "saves courses/N_<cw|ccw>_map.json and .png")
    ap.add_argument("--laps", type=int, default=3, help="laps to drive, then the car stops (0: no end)")
    ap.add_argument("--seconds", type=float, default=180.0,
                    help="safety limit on the race, from the first start (the laps normally end it)")
    ap.add_argument("--web", type=int, nargs="?", const=8000, default=None, metavar="PORT",
                    help="also show and control the race on the web app (phone or browser), port 8000: "
                         "live video, statistics, Start/Stop, manual, course, EMERGENCY STOP")
    ap.add_argument("--hold", action="store_true", help="drive only while G (or the Drive button) is held")
    ap.add_argument("--no-hold", action="store_true", help="(the default now) the Start button or G starts the run")
    ap.add_argument("--cam-height", type=float, default=CAM_HEIGHT_M, help="camera lens above the floor, meters")
    ap.add_argument("--car-profile", default=None, help="learned car (JSON): loaded at the start, saved at the end")
    ap.add_argument("--dry-run", action="store_true", help="send to this computer, not to the car")
    ap.add_argument("--source", default=RTSP_URL, help="video URL or file")
    ap.add_argument("--out", default="recordings", help="root folder for the recordings")
    args = ap.parse_args()
    address = ("127.0.0.1", CAR_ADDRESS[1]) if args.dry_run else CAR_ADDRESS
    hold = args.hold and not args.no_hold

    courses, course = load_courses(), str(args.course)
    if course != "0" and course not in courses:
        raise SystemExit(f"no course {course} in {COURSES_FILE}")
    if args.map and course == "0":
        raise SystemExit("a mapping session needs the course: --course 1-6")
    if args.map:
        args.max_speed = min(args.max_speed, MAP_SPEED)
    driver = Driver(args.max_speed, args.cam_height, args.car_profile, camera=REAL_CAMERA, min_move=MIN_MOVE,
                    start_car=MEASURED_CAR, size=dict(wheelbase_m=WHEELBASE_M, camera_forward_m=CAMERA_FORWARD_M,
                                                      half_width_m=HALF_WIDTH_M), mapping=args.map)
    driver.perc.cfg.view_edge_unknown = args.open_view_edge
    driver.first_lap_speed = args.first_lap_speed or None
    driver.ctrl.cfg.corner_lead_m = args.turn_in / 100
    driver.ctrl.cfg.bend_hold_s, driver.ctrl.cfg.bend_hold_speed = args.bend_hold, args.bend_hold_speed

    def set_lane_width(cm):
        pl = driver.ctrl.planner
        pl.cfg.lane_width_m = cm / 100 if cm > 0 else None
        driver.perc.cfg.lane_width_m = pl.cfg.lane_width_m      # the line finder keeps to the car's own lane
        driver.perc.cfg.path_min_radius_m = 0.05 if cm > 0 else 0.0   # and doesn't kink onto the next lane's line
        driver.ctrl.cfg.road_against_deg = 35.0  # never follow a road guide off against the bend (on for every course)
        pl.road_half = cm / 200 if cm > 0 else (pl.cfg.known_road_width_m / 2 if pl.cfg.known_road_width_m
                                                  else pl.cfg.road_half_default_m)

    set_lane_width(args.lane_width)
    driver.ctrl.cfg.sideways_deg = args.sideways
    driver.ctrl.cfg.hold_right_wheel = args.hold_lock
    driver.ctrl.cfg.inside_check_m = args.inside_check / 100
    driver.ctrl.planner.cfg.left_outside_m = args.left_outside / 100

    def set_truck(on):
        pc, cc = driver.ctrl.planner.cfg, driver.ctrl.cfg
        pc.left_outside_m = 0.04 if on else args.left_outside / 100
        pc.right_outside_m = 0.0      # not on right bends: their outside is the board edge, and the car turns right tightly (20261229_205420)
        cc.slow_bend_speed = 18.0 if on else 0.0
        cc.road_against_deg = 35.0      # always: never follow a road guide off against the bend (20261229_204759)

    set_truck(args.truck)

    def set_hump(on):
        pc, cc = driver.ctrl.planner.cfg, driver.ctrl.cfg
        pc.apex_cut_m = 0.045 if on else 0.0
        cc.flip_guard_frames = 6 if on else 0
        cc.commit_left_deg = 110.0 if on else 0.0
        if not on:
            driver.ctrl._commit = None

    set_hump(args.hump)
    if driver.ctrl.memory is not None:
        driver.ctrl.memory.cfg.race_line = args.race_line

    def pick_course_map():
        """The course's map from its photo for racing (--follow-map); otherwise every run learns
        the track itself, lap by lap, and keeps nothing for the next run."""
        path = None if (args.map or not args.follow_map or course == "0") else photo_map_path(
            str(COURSES_FILE.parent), course)
        driver.use_course_map(path, args.dir)
        if path:
            print(f"Racing with the course map {path} ({args.dir})")

    pick_course_map()
    settings = Settings(course=course, direction=args.dir, max_speed=args.max_speed, laps=args.laps, hold=hold,
                        bend_hold=args.bend_hold, turn_in=args.turn_in, lane_width=args.lane_width,
                        sideways=args.sideways, hold_lock=args.hold_lock, inside_check=args.inside_check,
                        left_outside=args.left_outside, truck=1.0 if args.truck else 0.0, keep_lost=args.keep_lost, hump=1.0 if args.hump else 0.0)

    def apply_setting(key):
        """A setting changed in the panel (or by a key): make the run use it."""
        nonlocal course, hold
        if key == "course":
            course = settings.course
            pick_course_map()
        elif key == "direction":
            args.dir = settings.direction
            pick_course_map()
        elif key == "max_speed":
            args.max_speed = settings.max_speed
        elif key == "laps":
            args.laps = settings.laps
        elif key == "hold":
            hold = settings.hold
        elif key == "bend_hold":
            args.bend_hold = driver.ctrl.cfg.bend_hold_s = settings.bend_hold
        elif key == "turn_in":
            args.turn_in = settings.turn_in
            driver.ctrl.cfg.corner_lead_m = settings.turn_in / 100
        elif key == "lane_width":
            args.lane_width = settings.lane_width
            set_lane_width(settings.lane_width)
        elif key == "sideways":
            args.sideways = driver.ctrl.cfg.sideways_deg = settings.sideways
        elif key == "hold_lock":
            args.hold_lock = driver.ctrl.cfg.hold_right_wheel = settings.hold_lock
        elif key == "inside_check":
            args.inside_check = settings.inside_check
            driver.ctrl.cfg.inside_check_m = settings.inside_check / 100
        elif key == "hump":
            args.hump = bool(settings.hump)
            set_hump(args.hump)
        elif key == "keep_lost":
            args.keep_lost = driver.ctrl.cfg.keep_lost_speed = settings.keep_lost
        elif key == "truck":
            args.truck = bool(settings.truck)
            set_truck(args.truck)
    driver.ctrl.cfg.keep_lost_speed = args.keep_lost

    out_dir = os.path.join(args.out, time.strftime("race_car_%Y%m%d_%H%M%S"))
    os.makedirs(out_dir)
    raw_w, over_w = video_writer(os.path.join(out_dir, "raw.mp4"), FPS, SIZE), \
        video_writer(os.path.join(out_dir, "overlay.mp4"), FPS, SIZE)
    csv_file = open(os.path.join(out_dir, "run.csv"), "w", newline="")
    cw = csv.writer(csv_file)
    cw.writerow(["time", "frame", "wheel", "speed", "driving", "state", "source", "conf", "lap", "course"])

    board = None
    if args.web:
        board = start_web(args.web, {k: course_label(courses, k) for k in ["0"] + [c for c in courses]}, course)
    stats = RunStats()
    pub_k, last_ok = -1, time.monotonic()

    car = CarCommands(address)                         # reverse only in remote control (below)
    car.steer_reach = LEFT_REACH                       # see to_car_wheel
    video = CarVideo(args.source, size=SIZE)
    pygame.init()
    win_h = max(SIZE[1], 645)
    screen = pygame.display.set_mode((SIZE[0] + PANEL_W, win_h))
    pygame.display.set_caption("race car - click here")
    clock = pygame.time.Clock()
    panel = Panel(SIZE[0], win_h, {"0": "unknown course", **{c: courses[c].get("name", c) for c in courses}},
                  settings)

    started, start_t, last_t, k = False, None, None, 0
    run_over, want_new = False, False                  # STOP pressed / NEW RUN pressed
    t_open = time.monotonic()                          # the recording's clock (runs in remote too)
    wheel, speed, drive, view = *STOP, False, None
    remote, r_wheel, r_speed, r_dir, last_loop = False, STOP[0], START_SPEED, "STOP", time.monotonic()
    print(__doc__)
    try:
        running = True
        while running:
            clock.tick(50)
            for event in pygame.event.get():
                for action in panel.handle(event, locked=started or remote or args.map):
                    if action[0] == "set":
                        apply_setting(action[1])
                    elif action[0] == "start" and not started:
                        started, start_t = True, time.monotonic()
                    elif action[0] == "drive" and action[1] and not started:
                        started, start_t = True, time.monotonic()      # hold mode: the race clock starts
                    elif action[0] == "stop":
                        run_over = True
                    elif action[0] == "new":
                        want_new, running = True, False
                    elif action[0] == "quit":
                        running = False
                    elif action[0] == "remote":
                        remote, r_wheel, r_dir = not remote, STOP[0], "STOP"
                        car.send(*STOP)
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_g and not started:
                        started, start_t = True, time.monotonic()
                    elif pygame.K_0 <= event.key <= pygame.K_9 and not drive and not remote and not args.map:
                        pick = str(event.key - pygame.K_0)
                        if (pick == "0" or pick in courses) and pick != course and not started:
                            settings.course = pick
                            apply_setting("course")
                    elif event.key == pygame.K_d and not drive and not remote and not started:
                        settings.direction = "ccw" if args.dir == "cw" else "cw"
                        apply_setting("direction")
                    elif event.key == pygame.K_r:
                        remote, r_wheel, r_dir = not remote, STOP[0], "STOP"
                        car.send(*STOP)                # stop at every switch
                    elif remote and event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        r_speed = min(r_speed + SPEED_STEP, REMOTE_MAX)
                    elif remote and event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        r_speed = max(r_speed - SPEED_STEP, 0)
                    elif event.key == pygame.K_SPACE and started and not remote:
                        run_over = True                # the run ends; the window stays (NEW RUN / Quit)

            held = pygame.key.get_pressed()
            web_auto = board is not None and board.wants_auto()
            web_manual = board.manual_command() if board is not None else None
            if board is not None:
                pick = board.take_track()
                if pick is not None and pick != course and not started and not args.map:
                    settings.course = pick
                    apply_setting("course")
                if web_auto and not started:
                    started, start_t = True, time.monotonic()
                if board.estop:
                    remote = False                     # the emergency stop beats every other control
            ok, frame, t = video.read()
            elapsed = time.monotonic() - start_t if start_t else 0.0      # race time, from G
            run_t = time.monotonic() - t_open
            drive = not remote and should_drive(hold, held[pygame.K_g] or panel.drive_held, started,
                                                held[pygame.K_SPACE] or run_over,
                                                pygame.key.get_focused(), ok, elapsed, args.seconds)
            if ok:
                last_ok = time.monotonic()
            if web_auto and not remote:                # Start on the page: drives without holding G
                drive = ok and elapsed < args.seconds and not run_over   # (a frame missing now and then: just this loop)
                if elapsed >= args.seconds:
                    board.end("race over")
                elif time.monotonic() - last_ok > 1.0:
                    board.end("video lost")
            goal = 0 if args.map else args.laps
            finished = race_clock(driver.lap_times, None, 0.0, goal)[2]
            if finished:                               # the laps are done: the car stops
                drive = False
                if web_auto and board is not None:
                    board.end(f"{goal} laps done")
            if web_manual is not None and not remote:  # Manual on the page: the phone drives
                drive = False
            if board is not None and board.estop:
                drive = False
            now = time.monotonic()
            dt, last_loop = now - last_loop, now
            if remote:
                r_dir, r_wheel = remote_keys(held[pygame.K_w], held[pygame.K_s], held[pygame.K_a], held[pygame.K_d],
                                             held[pygame.K_SPACE] or not pygame.key.get_focused(), r_wheel, dt)

            if ok and t != last_t:                     # a new frame: perceive, decide, record
                last_t = t
                manual = (r_wheel, {"FORWARD": r_speed, "BACKWARD": -r_speed}.get(r_dir, 0.0)) if remote else None
                if web_manual is not None and not remote:
                    manual = (web_manual[0], min(web_manual[1], REMOTE_MAX))
                wheel, speed, st = driver.step(frame, drive, run_t, manual=manual)
                if manual is not None:                 # the lines are still drawn; you drive
                    wheel, speed = manual
                if not finished and race_clock(driver.lap_times, None, 0.0, goal)[2]:
                    finished, drive = True, False      # this frame finished the last lap: stop now
                stats.frame(driver, "REMOTE" if manual is not None else driver.ctrl.state, drive or bool(manual and manual[1]))
                view = driver.overlay(frame, st, wheel, speed)
                raw_w.write(frame)
                over_w.write(view)
                cw.writerow([f"{run_t:.3f}", k, f"{wheel:.1f}", f"{speed:.1f}", int(drive),
                             "REMOTE" if manual is not None else driver.ctrl.state + ("+SIDEWAYS" if driver.ctrl.sideways else ""),
                             st.line_source, f"{st.line_conf:.2f}",
                             len(driver.lap_times), course])
                k += 1
            car.allow_reverse = remote                 # self-driving can never reverse
            if remote:
                r_cmd = {"FORWARD": r_speed, "BACKWARD": -r_speed}.get(r_dir, 0.0)
                car.send(to_car_wheel(r_wheel), r_cmd)
            else:
                web_cmd = web_manual if (web_manual is not None and not (board and board.estop)) else None
                if web_cmd is not None:
                    car.send(to_car_wheel(web_cmd[0]), min(web_cmd[1], REMOTE_MAX))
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
                why = (f"{goal} LAPS DONE (Q to quit)" if finished else "TIME UP" if elapsed >= args.seconds
                       else "NO VIDEO" if not ok
                       else "hold G or DRIVE to drive" if hold and not run_over
                       else "press START (or G)" if not started else "STOPPED")
                text(shown, f"STOPPED - {why}", (15, 65), 0.8, (0, 0, 255))
            laps = driver.lap_times
            if driver.crossings:
                total, cur, done = race_clock(laps, driver.crossings[-1], run_t, goal)
                draw_race_clock(shown, laps, cur, total, done, goal)
            driver.max_speed = course_cap(courses, course, args.max_speed)
            if driver.course_map is not None and not args.map:
                driver.max_speed = min(driver.max_speed, driver.course_map.get("speed_cap", driver.max_speed))
            label = course_label(courses, course)
            if driver.course_map is not None:
                mem = driver.ctrl.memory
                at = mem.where()
                label += (f"  [map {driver.course_dir}: at {at * 100:.0f} cm]" if at is not None
                          else f"  [map {driver.course_dir}: locating]")
            elif course != "0" and not args.map:
                label += "  [no map]"
            if args.map:
                label = f"MAPPING {label}  laps mapped {len(driver.mapper.laps)}  (Q to save and quit)"
            text(shown, label, (15, SIZE[1] - 15), 0.55, (255, 255, 255))
            driver.map.draw(shown)
            if args.dry_run:
                text(shown, "DRY RUN - not sending to the car", (15, 135), 0.6, (0, 255, 255))
            if board is not None and view is not None and k != pub_k:      # each new frame once
                pub_k = k
                board.publish(shown, web_status(driver, stats, courses, course, args, wheel, speed, drive,
                                                elapsed, run_t, out_dir))
            rgb = cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)
            screen.fill((0, 0, 0))
            screen.blit(pygame.image.frombuffer(rgb.tobytes(), SIZE, "RGB"), (0, 0))
            over = run_over or finished or elapsed >= args.seconds
            phase = "done" if over else "driving" if (drive or (started and not hold)) else "ready"
            panel.draw(screen, locked=started or remote or args.map, phase=phase, remote=remote)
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
              "settings": {k: v for k, v in vars(settings).items() if k != "extra"},
              "laps_goal": args.laps, "finished": bool(args.laps and len(driver.lap_times) >= args.laps),
              "total_s": race_clock(driver.lap_times, None, 0.0, args.laps)[0],
              "max_speed": args.max_speed, "cam_height_m": args.cam_height,
              "course": course, "course_name": courses.get(course, {}).get("name", "unknown")}
    if driver.course_map_path and driver.states:
        mem = driver.ctrl.memory
        run = learn_from_run(driver.course_map_path, mem.learned().get("grip"), len(driver.lap_times),
                             driver.lap_times, driver.states.get("OFF_TRACK", 0), sum(driver.states.values()) / FPS,
                             min_cap=MIN_MOVE, max_cap=args.max_speed,
                             start_cap=course_cap(courses, course, args.max_speed), direction=driver.course_dir)
        result["course_map"] = driver.course_map_path
        result["learned"] = run
        print(f"Course map updated from this run: speed cap now {run['cap_after']}%")
    if driver.mapper is not None:
        saved = driver.mapper.save(str(COURSES_FILE.parent), course)
        print(f"Course map saved: {saved}" if saved else "No lap finished: no course map saved.")
    big = np.zeros((520, 520, 3), np.uint8)              # the course as the car drew it
    cv2.imwrite(os.path.join(out_dir, "map.png"), driver.map.draw(big, size=500))
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print("Saved in", out_dir)
    if want_new:                                       # NEW RUN: the same program, same settings, new recording
        keep = ["--first-lap-speed", f"{args.first_lap_speed:g}", "--bend-hold-speed", f"{args.bend_hold_speed:g}",
                "--seconds", f"{args.seconds:g}", "--cam-height", f"{args.cam_height:g}", "--source", args.source,
                "--out", args.out]
        keep += [f for f, on in (("--dry-run", args.dry_run), ("--follow-map", args.follow_map),
                                 ("--race-line", args.race_line), ("--open-view-edge", args.open_view_edge)) if on]
        keep += ["--car-profile", args.car_profile] if args.car_profile else []
        keep += ["--web", str(args.web)] if args.web else []
        print("New run with the same settings...")
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *settings.args(), *keep])


if __name__ == "__main__":
    main()
