"""Controller: track state -> Wheel % and Speed %.

Per frame (SRS 3.7):
  1. Target path = reference line + a sideways offset toward the inside of the
     upcoming corner (racing line), limited so the car stays well inside the edges.
  2. Steering: Pure Pursuit - aim at a point on the target path a lookahead
     distance ahead. Shorter lookahead in sharp corners, longer on straights.
  3. Speed: fast on straights, slower before/in corners and when perception is
     unsure.
  4. Driving states: NORMAL -> LOST (line missing: slow down, keep the last
     steering) -> OFF_TRACK (no road: crawl forward, turn toward where the road
     was last seen). STOPPED when not racing.

Ground coordinates match perception: X = right, Y = forward, meters, relative
to the camera on the floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .line_filter import LineFilter, LineFilterConfig
from .perception import TrackState


@dataclass
class ControllerConfig:
    # Car geometry (estimates, see docs/calibration.md).
    wheelbase_m: float = 0.065
    max_steer_deg: float = 30.0
    camera_forward_m: float = 0.03   # camera ahead of the rear axle
    steer_trim: float = 0.0          # Wheel % added so that 50% really drives straight
    # Pure Pursuit lookahead.
    lookahead_min_m: float = 0.18
    lookahead_max_m: float = 0.35
    lookahead_curv_gain: float = 0.08   # shorter lookahead as |curvature| grows
    # Racing line.
    racing_gain_m2: float = 0.004       # offset (m) per unit curvature (1/m)
    racing_max_m: float = 0.03          # never move more than this from the reference line
    # Speed profile (Speed %).
    speed_max: float = 60.0
    speed_min: float = 30.0
    speed_curv_gain: float = 4.0        # Speed % removed per unit curvature (1/m)
    speed_preview_m: float = 0.40       # look this far ahead to brake before corners
    speed_rate_up: float = 3.0          # max Speed % increase per frame (smooth acceleration)
    conf_full: float = 0.6              # at/above this confidence: full speed allowed
    # Driving states.
    lost_conf: float = 0.15
    lost_speed: float = 25.0
    offtrack_frames: int = 5
    offtrack_speed: float = 18.0
    offtrack_wheel_delta: float = 40.0  # how hard to turn back toward the road
    # Smooth the line over time before using it (control/line_filter.py).
    use_line_filter: bool = False   # off until it beats the unfiltered line in the benchmark


class Controller:
    NORMAL, LOST, OFF_TRACK, STOPPED = "NORMAL", "LOST", "OFF_TRACK", "STOPPED"

    def __init__(self, config: ControllerConfig | None = None):
        self.cfg = config or ControllerConfig()
        self.reset()

    def reset(self):
        self.state = self.STOPPED
        self.wheel, self.speed = 50.0, 0.0
        self._no_road = 0
        self._last_side = 0.0      # where the line was last seen: +1 right, -1 left
        self.debug: dict = {}
        self.filter = LineFilter(LineFilterConfig(camera_forward_m=self.cfg.camera_forward_m,
                                                  wheelbase_m=self.cfg.wheelbase_m,
                                                  max_steer_deg=self.cfg.max_steer_deg))
        self.used_state: TrackState | None = None   # the (filtered) state the last command was based on

    def _wheel_for_point(self, x: float, y: float) -> float:
        """Pure Pursuit: Wheel % that drives the rear axle on an arc through (x, y)."""
        c = self.cfg
        yr = y + c.camera_forward_m              # point relative to the rear axle
        ld = float(np.hypot(x, yr))
        alpha = np.arctan2(x, yr)
        delta = np.arctan(2 * c.wheelbase_m * np.sin(alpha) / max(ld, 1e-3))
        return float(np.clip(50 + 50 * delta / np.radians(c.max_steer_deg) + c.steer_trim, 0, 100))

    def step(self, st: TrackState, racing: bool = True, dt: float = 1 / 25) -> tuple[float, float]:
        c = self.cfg
        if not racing:
            self.state = self.STOPPED
            self.wheel, self.speed = 50.0, 0.0
            self.filter.reset()
            self.used_state = st
            return self.wheel, self.speed
        if c.use_line_filter:
            st = self.filter.step(st, self.wheel, self.speed, dt)   # last command = motion since last frame
        self.used_state = st

        # Off-track: no road under / ahead of the car for a few frames.
        self._no_road = 0 if st.road_visible else self._no_road + 1
        if self._no_road >= c.offtrack_frames:
            self.state = self.OFF_TRACK
            side = self._last_side or 1.0
            self.wheel = 50 + side * c.offtrack_wheel_delta
            self.speed = c.offtrack_speed
            return self.wheel, self.speed

        # Lost: no usable line. Slow down, keep the last steering.
        if st.line_poly is None or st.line_conf < c.lost_conf:
            self.state = self.LOST
            self.speed = min(self.speed, c.lost_speed)
            return self.wheel, self.speed

        self.state = self.NORMAL
        # Never evaluate the line beyond where perception actually saw it
        # (extrapolating a curve fit goes wild quickly).
        y_seen = float(np.clip(st.y_max_m, 0.08, 0.8))
        kappa_near = st.curvature(min(0.20, y_seen))
        kappa_far = st.curvature(min(c.speed_preview_m, y_seen))
        kappa = max(abs(kappa_near), abs(kappa_far))

        # 1-2. Lookahead point on the racing line: the first line point at distance
        # >= lookahead from the rear axle, within the seen range.
        ld = float(np.clip(c.lookahead_max_m / (1 + c.lookahead_curv_gain * kappa),
                           c.lookahead_min_m, c.lookahead_max_m))
        ys = np.linspace(0.06, y_seen, 40)
        xs = np.polyval(st.line_poly, ys)
        dist = np.hypot(xs, ys + c.camera_forward_m)
        j = int(np.argmax(dist >= ld)) if (dist >= ld).any() else len(ys) - 1
        offset = float(np.clip(c.racing_gain_m2 * kappa_far, -c.racing_max_m, c.racing_max_m))
        x_goal, y_goal = float(xs[j]) + offset, float(ys[j])
        new_wheel = self._wheel_for_point(x_goal, y_goal)
        # Trust a weak measurement less: move only part of the way toward its steering.
        trust = float(np.clip(st.line_conf / c.conf_full, 0.3, 1.0))
        self.wheel += trust * (new_wheel - self.wheel)
        x_now = st.line_x(0.1)
        if abs(x_now) > 0.005:
            self._last_side = float(np.sign(x_now))

        # 3. Speed: slow for corners ahead and for low confidence; accelerate smoothly.
        target = c.speed_max - c.speed_curv_gain * kappa
        target *= float(np.clip(st.line_conf / c.conf_full, 0.4, 1.0))
        target = float(np.clip(target, c.speed_min, c.speed_max))
        self.speed = min(target, self.speed + c.speed_rate_up)

        self.debug = {"lookahead": ld, "offset": offset, "kappa": kappa, "goal": (x_goal, y_goal)}
        return self.wheel, self.speed
