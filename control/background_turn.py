"""How much the car turned between two frames, seen from the room above the horizon.

Far things only move sideways in the picture when the car turns, so the room works like a
gyroscope. The floor alone shows ~20% less turning than there was on the real board (lamp
reflections and motion blur), and the driver's map then turns away from the real road.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import real_car as car

WIDTH, HEIGHT = 640, 360


class BackgroundTurn:
    min_points = 10
    same_rad = 0.012            # points that agree on the turn this closely ...
    min_agree = 0.35            # ... must be at least this part of all points (people may walk by)

    def __init__(self):
        self.f = WIDTH / 2 / np.tan(np.radians(car.CAMERA_HFOV_DEG / 2))
        self.tilt = np.radians(car.CAMERA_PITCH_DEG)
        self.rows = int(HEIGHT / 2 - self.f * np.tan(self.tilt)) - 8    # above the horizon
        self._last = None

    def _bearing(self, points):
        """Pixels -> direction to the side (rad, + = right), without the lens distortion."""
        x, y = (points[:, 0] - WIDTH / 2) / self.f, (points[:, 1] - HEIGHT / 2) / self.f
        k = 1 + car.CAMERA_K1 * (x ** 2 + y ** 2)
        return np.arctan2(x * k, np.cos(self.tilt) - y * k * np.sin(self.tilt))

    def update(self, frame: np.ndarray) -> float | None:
        """Turn since the last frame (rad, + = right), or None when the room does not tell."""
        gray = cv2.cvtColor(frame[:self.rows], cv2.COLOR_BGR2GRAY)
        last, self._last = self._last, gray
        if last is None:
            return None
        old = cv2.goodFeaturesToTrack(last, 120, 0.01, 10)
        if old is None or len(old) < self.min_points:
            return None
        new, found, error = cv2.calcOpticalFlowPyrLK(last, gray, old, None, winSize=(31, 31), maxLevel=4)
        good = (found[:, 0] == 1) & (error[:, 0] < 25)
        if good.sum() < self.min_points:
            return None
        turn = self._bearing(old[good, 0]) - self._bearing(new[good, 0])
        agree = np.abs(turn - np.median(turn)) < self.same_rad
        if agree.sum() < self.min_points or agree.mean() < self.min_agree:
            return None
        return float(turn[agree].mean())
