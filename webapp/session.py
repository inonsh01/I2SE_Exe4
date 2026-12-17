"""One race session behind the web app: the driving loop and what the page sees.

The loop runs in its own thread, at the camera's frame rate:
    frame -> perception -> controller (or the manual command) -> car
and after every frame it publishes the overlay picture (JPEG) and a small status
dict for the page. The page only starts, stops and switches modes: in AUTO mode
every command comes from the controller (FR-A1, no human in the loop).

Safety (SRS 3.6):
  - emergency stop works from any phone, in any state, and needs a new Start;
  - manual driving stops by itself if the phone stops sending (dead-man, 0.5 s);
  - one phone controls at a time; others watch (the emergency stop still works).

The car is anything with send(wheel, speed) and read() -> (ok, frame, t) and an
`info` dict - the simulator's SimCar today, the real car later.
"""

from __future__ import annotations

import csv
import os
import threading
import time
from dataclasses import dataclass

import cv2

from control.car_model import CarProfile
from control.controller import Controller
from control.overlay import draw_overlay
from control.perception import Perception

AUTO, MANUAL = "auto", "manual"


@dataclass
class SessionConfig:
    race_seconds: float = 60.0      # a race stops by itself after this long (0 = no limit)
    record_dir: str | None = "recordings"   # every run saved here (FR-L1); None = no recording
    car_profile: str | None = None  # learned car (JSON), kept race to race
    manual_timeout_s: float = 0.5   # manual mode: no command for this long -> stop
    owner_timeout_s: float = 5.0    # the controlling phone is gone after this long without a word
    jpeg_quality: int = 70
    min_lap_s: float = 3.0          # start line seen again sooner than this: the same crossing


class RaceSession:
    def __init__(self, make_car, config: SessionConfig | None = None, source: str = "sim",
                 tracks: dict | None = None, track: str = ""):
        """make_car(): returns a fresh car (for the simulator: a new race on the same track).
        tracks (simulator only): {id: (label, make_car)} the page can choose from."""
        self.cfg = config or SessionConfig()
        self.make_car = make_car
        self.source = source
        self.tracks = tracks or {}
        self.track = track
        self._lock = threading.Lock()
        self._frame_ready = threading.Condition()
        self.jpeg: bytes | None = None
        self.frame_id = 0
        self._quit = threading.Event()
        self.owner: str | None = None
        self._owner_seen = 0.0
        profile = CarProfile.load(self.cfg.car_profile) if self.cfg.car_profile else None
        self._new_race(profile)
        self._thread = threading.Thread(target=self._loop, daemon=True)

    # Setup -------------------------------------------------------------------
    def _new_race(self, profile: CarProfile | None):
        self.car = self.make_car()
        self.perc = Perception()
        self.ctrl = Controller(car=profile)
        self.mode = AUTO
        self.running = False
        self.estop = False
        self.end_reason = ""
        self.manual = (50.0, 0.0)
        self._manual_t = 0.0
        self.wheel, self.speed = 50.0, 0.0
        self.t_start = None
        self.t_now = 0.0
        self._crossings: list[float] = []
        self._last_lap_count = 0
        self._rec = None

    def start_thread(self):
        self._thread.start()

    def close(self):
        self._quit.set()
        self._thread.join(timeout=2)
        with self._lock:
            self._end_run("closed")
        self.car.send(50.0, 0.0)

    # Commands from the page ----------------------------------------------------
    def claim(self, client: str) -> bool:
        """Can this phone give commands? The first one to ask controls; another one
        only takes over after the controlling phone has gone quiet."""
        with self._lock:
            if self._may_control(client):
                self.owner, self._owner_seen = client, time.monotonic()
                return True
            return False

    def _may_control(self, client: str) -> bool:
        return (self.owner in (None, client)
                or time.monotonic() - self._owner_seen > self.cfg.owner_timeout_s)

    def seen(self, client: str):
        if client and client == self.owner:
            self._owner_seen = time.monotonic()

    def start(self):
        with self._lock:
            self.estop, self.end_reason = False, ""
            if not self.running:
                self.running = True
                self.t_start = None                  # set on the next frame (car time)
                self._crossings, self._last_lap_count = [], self._laps_seen()
                self._begin_recording()

    def stop(self, reason: str = "stopped"):
        with self._lock:
            self._end_run(reason)

    def emergency_stop(self):
        with self._lock:
            self.estop = True
            self._end_run("emergency stop")
            self.end_reason = "emergency stop"
        self.car.send(50.0, 0.0)                     # right now, not at the next frame

    def set_mode(self, mode: str):
        with self._lock:
            if mode in (AUTO, MANUAL) and mode != self.mode:
                self._end_run("mode changed")
                self.mode = mode
                self.manual = (50.0, 0.0)

    def drive(self, wheel: float, speed: float):
        with self._lock:
            self.manual = (min(max(float(wheel), 0.0), 100.0), min(max(float(speed), 0.0), 100.0))
            self._manual_t = time.monotonic()

    def set_track(self, track: str) -> bool:
        """Simulator: a new race on another track (the car learned so far is kept)."""
        if track not in self.tracks:
            return False
        self.make_car, self.track = self.tracks[track][1], track
        self.new_race()
        return True

    def new_race(self):
        with self._lock:
            self._end_run("new race")
            profile = self.ctrl.learner.profile if self.ctrl.learner is not None else None
            self._new_race(profile)                  # the car learned so far is kept

    # Status for the page ---------------------------------------------------------
    def status(self, client: str = "") -> dict:
        with self._lock:
            lap_times = [round(b - a, 2) for a, b in zip(self._crossings, self._crossings[1:])]
            cur = self.t_now - self._crossings[-1] if (self.running and self._crossings) else None
            elapsed = (self.t_now - self.t_start) if (self.running and self.t_start is not None) else 0.0
            info = getattr(self.car, "info", {}) or {}
            mem = self.ctrl.memory
            return {
                "source": self.source, "track": self.track, "mode": self.mode, "running": self.running, "estop": self.estop,
                "end_reason": self.end_reason,
                "state": self.ctrl.state if self.mode == AUTO else ("MANUAL" if self.running else "STOPPED"),
                "wheel": round(self.wheel, 1), "speed": round(self.speed, 1),
                "line_conf": round(float(getattr(self.ctrl.used_state, "line_conf", 0.0) or 0.0), 2),
                "elapsed": round(elapsed, 1), "race_seconds": self.cfg.race_seconds,
                "laps": len(lap_times), "lap_times": lap_times,
                "best_lap": min(lap_times) if lap_times else None,
                "current_lap": round(cur, 1) if cur is not None else None,
                "map_ready": bool(mem is not None and mem.length is not None),
                "racing_line": bool(mem is not None and mem.race_ready()),
                "sim_laps": info.get("laps"), "sim_off_track": info.get("off_track_events"),
                "recording": self._rec["dir"] if self._rec else None,
                "control": self._may_control(client),
            }

    # The driving loop ----------------------------------------------------------------
    def _loop(self):
        ok, frame, _ = self.car.read()
        while not self._quit.is_set():
            if not ok or frame is None:              # lost video: stop and center (FR-R2)
                with self._lock:
                    self._end_run("video lost")
                self.car.send(50.0, 0.0)
                time.sleep(0.2)
                ok, frame, _ = self.car.read()
                continue
            st = self.perc.process(frame)
            with self._lock:
                car = self.car
                t = float((getattr(car, "info", {}) or {}).get("t", time.monotonic()))
                self.t_now = t
                if self.running and self.t_start is None:
                    self.t_start = t
                    self._crossings = [t]       # a race starts at the start line: lap 1 starts now
                if self.mode == AUTO:
                    wheel, speed = self.ctrl.step(st, racing=self.running)
                else:
                    self.ctrl.step(st, racing=False)          # keeps the overlay line up to date
                    fresh = time.monotonic() - self._manual_t < self.cfg.manual_timeout_s
                    wheel, speed = self.manual if (self.running and fresh) else (50.0, 0.0)
                self.wheel, self.speed = wheel, speed
                self._count_laps(t)
                if self.running and self.cfg.race_seconds and t - self.t_start >= self.cfg.race_seconds:
                    self._end_run("race over")
                    wheel, speed = self.wheel, self.speed = 50.0, 0.0
                plan = self.ctrl.plan if (self.mode == AUTO and self.running
                                          and self.ctrl.state in (self.ctrl.NORMAL, self.ctrl.ROAD)) else None
                over = draw_overlay(frame, self.ctrl.used_state or st, self.perc.cam, wheel, speed,
                                    self.ctrl.state if self.mode == AUTO else "MANUAL", debug=False,
                                    racing_line=plan.line if plan is not None else None)
                if self._rec:
                    self._record(frame, over, t, wheel, speed)
            car.send(wheel, speed)
            ok_j, buf = cv2.imencode(".jpg", over, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
            if ok_j:
                with self._frame_ready:
                    self.jpeg, self.frame_id = buf.tobytes(), self.frame_id + 1
                    self._frame_ready.notify_all()
            ok, frame, _ = self.car.read()           # self.car: "new race" may have replaced it

    def wait_frame(self, last_id: int, timeout: float = 1.0):
        with self._frame_ready:
            self._frame_ready.wait_for(lambda: self.frame_id != last_id, timeout=timeout)
            return self.frame_id, self.jpeg

    # Laps: the start line seen by perception (track memory) ------------------------
    def _laps_seen(self) -> int:
        mem = self.ctrl.memory
        return mem.lap if mem is not None else 0

    def _count_laps(self, t: float):
        n = self._laps_seen()
        if self.running and n > self._last_lap_count and (
                not self._crossings or t - self._crossings[-1] >= self.cfg.min_lap_s):
            self._crossings.append(t)
        self._last_lap_count = n

    # Run end + recording (FR-L1) ------------------------------------------------------
    def _end_run(self, reason: str):
        if self.running:
            self.end_reason = reason
        self.running = False
        self.wheel, self.speed = 50.0, 0.0
        if self._rec:
            for w in self._rec["writers"].values():
                w.release()
            self._rec["csv_file"].close()
            self._rec = None
        if self.cfg.car_profile and self.ctrl.learner is not None:
            self.ctrl.learner.profile.save(self.cfg.car_profile)

    def _begin_recording(self):
        if not self.cfg.record_dir:
            return
        d = os.path.join(self.cfg.record_dir, time.strftime(f"web_{self.source}_{self.mode}_%Y%m%d_%H%M%S"))
        os.makedirs(d, exist_ok=True)
        f = open(os.path.join(d, "run.csv"), "w", newline="")
        w = csv.writer(f)
        w.writerow(["time", "frame", "wheel", "speed"])
        self._rec = {"dir": d, "writers": {}, "csv_file": f, "csv": w, "n": 0, "t0": None}

    def _record(self, frame, over, t, wheel, speed):
        r = self._rec
        if not r["writers"]:
            h, w = frame.shape[:2]
            fps = 1.0 / getattr(getattr(self.car, "sim", None), "dt", 1 / 25)
            for name in ("raw", "overlay"):
                r["writers"][name] = cv2.VideoWriter(os.path.join(r["dir"], f"{name}.mp4"),
                                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            r["t0"] = t
        r["writers"]["raw"].write(frame)
        r["writers"]["overlay"].write(over)
        r["csv"].writerow([f"{t - r['t0']:.3f}", r["n"], f"{wheel:.1f}", f"{speed:.1f}"])
        r["n"] += 1
