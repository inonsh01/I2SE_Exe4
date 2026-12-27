"""The real car on the web app: tools/race_car.py drives, the page watches and controls.

race_car keeps its own driving loop (the real-car driver: measured camera, slowest speed,
courses, start point, learning) and after every frame hands this board the picture it
shows and its numbers. The page talks to the board through the same server as the
simulator (webapp/server.py make_handler), so it looks and works the same:

  Start / Stop        an autonomous race (as holding G in the race_car window)
  Manual              remote control: the page's steering slider and hold-to-drive
  Track picker        the course the car is on (stopped only)
  EMERGENCY STOP      any phone, any time: the car stops and needs a new Start

Safety: the page must keep asking for the status; if it goes quiet for more than
page_timeout_s while it is driving, the car stops (the phone left, the Wi-Fi dropped).
"""

from __future__ import annotations

import threading
import time

import cv2

AUTO, MANUAL = "auto", "manual"


class LiveBoard:
    page_timeout_s = 1.0      # driving from the page stops when it has not been heard for this long
    manual_timeout_s = 0.5    # manual: no command for this long -> stop
    owner_timeout_s = 5.0

    def __init__(self, tracks: dict, track: str, jpeg_quality: int = 70):
        """tracks: {course id: label} the page can choose from."""
        self.tracks = {k: (v, None) for k, v in tracks.items()}
        self.track = track
        self.jpeg_quality = jpeg_quality
        self._lock = threading.Lock()
        self._frame_ready = threading.Condition()
        self.jpeg: bytes | None = None
        self.frame_id = 0
        self._status: dict = {}
        self.owner: str | None = None
        self._owner_seen = 0.0
        self._heard = 0.0
        self.mode = AUTO
        self.running = False
        self.estop = False
        self.end_reason = ""
        self.manual = (50.0, 0.0)
        self._manual_t = 0.0
        self._want_track: str | None = None

    # What race_car asks every frame ---------------------------------------------------
    def wants_auto(self) -> bool:
        """Should the car race by itself because the page said Start?"""
        with self._lock:
            if self.running and self.mode == AUTO and time.monotonic() - self._heard > self.page_timeout_s:
                self._end("page lost")
            return self.running and self.mode == AUTO

    def manual_command(self):
        """(wheel, speed) from the page in manual mode, or None (stopped: (50, 0))."""
        with self._lock:
            if self.mode != MANUAL:
                return None
            fresh = time.monotonic() - self._manual_t < self.manual_timeout_s
            return self.manual if (self.running and fresh) else (50.0, 0.0)

    def take_track(self) -> str | None:
        with self._lock:
            t, self._want_track = self._want_track, None
            return t

    def end(self, reason: str):
        """race_car ended the race (time up, video lost, ...)."""
        with self._lock:
            self._end(reason)

    def publish(self, frame_bgr, status: dict):
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        with self._lock:
            self._status = dict(status)
        if ok:
            with self._frame_ready:
                self.jpeg, self.frame_id = buf.tobytes(), self.frame_id + 1
                self._frame_ready.notify_all()

    # What the server asks (same as webapp.session.RaceSession) --------------------------
    def claim(self, client: str) -> bool:
        with self._lock:
            if self._may_control(client):
                self.owner, self._owner_seen = client, time.monotonic()
                return True
            return False

    def _may_control(self, client: str) -> bool:
        return (self.owner in (None, client)
                or time.monotonic() - self._owner_seen > self.owner_timeout_s)

    def seen(self, client: str):
        now = time.monotonic()
        if client and client == self.owner:
            self._owner_seen = now
            self._heard = now
        elif self.owner is None:
            self._heard = now

    def status(self, client: str = "") -> dict:
        with self._lock:
            s = dict(self._status)
            s.update(source="car", track=self.track, mode=self.mode, running=self.running, estop=self.estop,
                     end_reason=self.end_reason, control=self._may_control(client))
            if self.mode == MANUAL:
                s["state"] = "MANUAL" if self.running else "STOPPED"
            return s

    def wait_frame(self, last_id: int, timeout: float = 1.0):
        with self._frame_ready:
            self._frame_ready.wait_for(lambda: self.frame_id != last_id, timeout=timeout)
            return self.frame_id, self.jpeg

    def start(self):
        with self._lock:
            self.estop, self.end_reason = False, ""
            self.running, self._heard = True, time.monotonic()

    def stop(self, reason: str = "stopped"):
        with self._lock:
            self._end(reason)

    def emergency_stop(self):
        with self._lock:
            self.estop = True
            self._end("emergency stop")
            self.end_reason = "emergency stop"

    def set_mode(self, mode: str):
        with self._lock:
            if mode in (AUTO, MANUAL) and mode != self.mode:
                self._end("mode changed")
                self.mode = mode
                self.manual = (50.0, 0.0)

    def drive(self, wheel: float, speed: float):
        with self._lock:
            self.manual = (min(max(float(wheel), 0.0), 100.0), min(max(float(speed), 0.0), 100.0))
            self._manual_t = self._heard = time.monotonic()

    def set_track(self, track: str) -> bool:
        with self._lock:
            if track not in self.tracks or self.running:
                return False
            self.track = self._want_track = track
            return True

    def new_race(self):
        with self._lock:
            self._end("new race")

    def _end(self, reason: str):
        if self.running:
            self.end_reason = reason
        self.running = False
        self.manual = (50.0, 0.0)
