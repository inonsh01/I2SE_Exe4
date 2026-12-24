"""Car motion: a kinematic bicycle model (car-like steering).

Input is exactly what the real car gets: Wheel % (0-100, 50 = straight,
>50 = right) and Speed % (0-100, forward only). The model adds what makes a
real car feel "late": command latency, a steering servo that takes time to
turn, and a motor that takes time to speed up.

The defaults are the first guesses, kept for the older tracks. real_vehicle() is the measured car.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from control import real_car


@dataclass
class VehicleParams:
    wheelbase_m: float = 0.065     # distance between front and rear axles
    max_steer_deg: float = 30.0    # front wheel angle at Wheel 0% / 100%
    max_speed_mps: float = 1.2     # speed at Speed 100%
    speed_tau_s: float = 0.25      # motor response time constant
    steer_tau_s: float = 0.08      # steering servo response time constant
    latency_s: float = 0.10        # command -> car reacts (WiFi + car electronics)
    steer_trim: float = 0.0        # Wheel % offset if the real car does not drive straight at 50%
    # A car that turns differently to each side: front wheel angle at Wheel 0 / 50 / 100% (right = +).
    steer_deg: tuple | None = None           # None = symmetric, max_steer_deg
    # Speed % -> m/s as measured points; None = proportional up to max_speed_mps.
    speed_points: tuple | None = None        # ((Speed %, ...), (m/s, ...))


def real_vehicle() -> VehicleParams:
    """The measured car. Its delay includes the video delay: the simulator's frames have none."""
    def angle(curvature):
        return float(np.degrees(np.arctan(real_car.WHEELBASE_M * curvature)))

    return VehicleParams(
        wheelbase_m=real_car.WHEELBASE_M, latency_s=real_car.DELAY_S, steer_tau_s=real_car.STEER_LAG_S,
        steer_deg=(angle(-1 / real_car.RADIUS_LEFT_M), angle(real_car.STRAIGHT_CURVATURE),
                   angle(1 / real_car.RADIUS_RIGHT_M)),
        speed_points=(real_car.SPEED_PCT, real_car.SPEED_MPS))


class Vehicle:
    def __init__(self, params: VehicleParams | None = None, pose=(0.0, 0.0, 0.0)):
        self.p = params or VehicleParams()
        self.reset(pose)

    def reset(self, pose):
        self.x, self.y, self.theta = map(float, pose)
        self.v = 0.0        # m/s
        self.delta = 0.0    # front wheel angle, rad (positive = right)
        self.t = 0.0
        self._queue: deque = deque()
        self._active = (50.0, 0.0)

    @property
    def pose(self):
        return self.x, self.y, self.theta

    def command(self, wheel: float, speed: float):
        """Queue a command; it takes effect after the latency."""
        wheel = float(np.clip(wheel, 0, 100))
        speed = float(np.clip(speed, 0, 100))
        self._queue.append((self.t + self.p.latency_s, wheel, speed))

    def _targets(self, wheel: float, speed: float) -> tuple[float, float]:
        """Front wheel angle (rad) and speed (m/s) that a command leads to."""
        p = self.p
        if p.steer_deg is None:
            delta = np.radians(p.max_steer_deg) * ((wheel + p.steer_trim) - 50) / 50
        else:
            delta = np.radians(np.interp(wheel, (0, 50, 100), p.steer_deg))
        if p.speed_points is None:
            return delta, p.max_speed_mps * speed / 100
        return delta, float(np.interp(speed, *p.speed_points))

    def step(self, dt: float, substeps: int = 4):
        h = dt / substeps
        for _ in range(substeps):
            while self._queue and self._queue[0][0] <= self.t:
                _, w, s = self._queue.popleft()
                self._active = (w, s)
            delta_target, v_target = self._targets(*self._active)
            self.delta += (delta_target - self.delta) * min(1.0, h / self.p.steer_tau_s)
            self.v += (v_target - self.v) * min(1.0, h / self.p.speed_tau_s)
            self.x += self.v * np.cos(self.theta) * h
            self.y += self.v * np.sin(self.theta) * h
            self.theta += self.v / self.p.wheelbase_m * np.tan(self.delta) * h
            self.t += h
