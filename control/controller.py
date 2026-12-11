"""Controller: track state -> Wheel % and Speed %.

Per frame (SRS 3.7):
  1. Target path = reference line + a sideways offset toward the inside of the
     upcoming corner (racing line), limited so the car stays well inside the edges.
  2. Steering: Pure Pursuit - aim at a point on the target path a lookahead
     distance ahead. Shorter lookahead in sharp corners, longer on straights.
  3. Speed: fast on straights, slower before/in corners and when perception is
     unsure.
  4. Driving states: WAITING (at the start: stand still until perception has
     locked on the line) -> NORMAL -> LOST (line missing or only held from the
     past: slow to a crawl, keep the last steering) -> OFF_TRACK (no road: crawl
     forward, turn toward where the road was last seen). STOPPED when not racing.

Safety first: leaving the track disqualifies, driving slowly does not. Whenever
perception is unsure, the car slows down instead of guessing at speed.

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
    speed_curv_gain: float = 4.0        # (old curvature rule, used when speed_plan=False)
    speed_preview_m: float = 0.40       # curvature preview for lookahead / racing offset
    # Speed plan: look along the whole visible line; at every point the car must be
    # able to brake down to the speed that point allows (and to an unknown sharp
    # bend just past the end of what it can see).
    speed_plan: bool = True
    speed_pct_per_mps: float = 100 / 1.2   # Speed % per m/s (estimate, see docs/calibration.md)
    lat_accel_mps2: float = 1.0         # allowed sideways acceleration in bends: v = sqrt(a / curvature)
    brake_mps2: float = 0.5             # assumed braking
    lag_s: float = 0.4                  # command latency + motor lag: distance covered before braking starts
    unseen_curv: float = 13.0           # assume a bend this sharp (1/m) right after the visible line ends
    plan_min_speed: float = 18.0        # never plan slower than this (Speed %)
    speed_rate_up: float = 3.0          # max Speed % increase per frame (smooth acceleration)
    conf_full: float = 0.6              # at/above this confidence: full speed allowed
    # Driving states.
    lock_conf: float = 0.5              # WAITING -> NORMAL: a line this confident...
    lock_frames: int = 3                # ...in this many frames in a row
    wait_creep_frames: int = 50         # still not locked after this long: creep forward for a better view
    lost_conf: float = 0.15
    lost_speed: float = 25.0            # first frames of LOST
    crawl_speed: float = 14.0           # after lost_crawl_frames of LOST
    lost_crawl_frames: int = 10
    slow_conf: float = 0.4              # below this confidence: at most slow_speed
    slow_speed: float = 30.0
    short_view_m: float = 0.30          # line seen less far ahead than this (sharp bend, crest): slow down
    offtrack_frames: int = 5
    offtrack_road_frac: float = 0.3     # OFF_TRACK only if this little road is near the car (a sharp
                                        # bend also hides road, but the car is still on it)
    offtrack_speed: float = 18.0
    offtrack_wheel_delta: float = 40.0  # how hard to turn back toward the road
    # Smooth the line over time before using it (control/line_filter.py).
    use_line_filter: bool = False   # off until it beats the unfiltered line in the benchmark


class Controller:
    WAITING, NORMAL, LOST, OFF_TRACK, STOPPED = "WAITING", "NORMAL", "LOST", "OFF_TRACK", "STOPPED"

    def __init__(self, config: ControllerConfig | None = None):
        self.cfg = config or ControllerConfig()
        self.reset()

    def reset(self):
        self.state = self.STOPPED
        self.wheel, self.speed = 50.0, 0.0
        self._no_road = 0
        self._locked = False       # perception has locked on the line at least once
        self._lock_count = 0
        self._wait = 0
        self._lost = 0             # frames in LOST
        self._last_side = 0.0      # where the line was last seen: +1 right, -1 left
        self._track_head = 0.0     # direction the track was going, relative to the car (rad, + = right)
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

    def _planned_speed(self, k_s, sarc) -> float:
        """Fastest Speed % from which the car can still slow down in time for every
        bend it can see, and for a sharp bend just beyond the end of its view."""
        c = self.cfg
        v_max = c.speed_max / c.speed_pct_per_mps
        k = np.append(np.minimum(np.abs(k_s), 20.0), c.unseen_curv)       # last: just past the view
        s = np.append(sarc, sarc[-1] + 0.01)
        v_here = np.minimum(np.sqrt(c.lat_accel_mps2 / np.maximum(k, 1e-3)), v_max)
        v_now = self.speed / c.speed_pct_per_mps
        d = np.maximum(s - v_now * c.lag_s, 0.0)                          # braking starts after the lag
        v_ok = np.sqrt(v_here ** 2 + 2 * c.brake_mps2 * d)
        return float(v_ok.min() * c.speed_pct_per_mps)

    @staticmethod
    def _line_points(st: TrackState):
        """The line as points near -> far (X right, Y forward) and how far it was seen."""
        if st.path is not None and len(st.path) >= 2:
            return st.path, max(st.path_len_m, float(np.ptp(st.path[:, 1])))
        y_seen = float(np.clip(st.y_max_m, 0.08, 0.8))   # never extrapolate the fit beyond the data
        ys = np.linspace(0.06, y_seen, 40)
        return np.stack([np.polyval(st.line_poly, ys), ys], axis=1), st.y_max_m

    @staticmethod
    def _curvature_along(pts, sarc, window=0.06):
        """Signed curvature (1/m, + = bends right) along the points, over ~window meters."""
        d = np.diff(pts, axis=0)
        head = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))      # angle from straight ahead, + = right
        head = np.append(head, head[-1])
        k = np.zeros(len(pts))
        for i in range(len(pts)):
            jj = np.searchsorted(sarc, sarc[i] + window)
            if jj < len(pts) and sarc[jj] > sarc[i]:
                k[i] = (head[jj] - head[i]) / (sarc[jj] - sarc[i])
        return k

    def step(self, st: TrackState, racing: bool = True, dt: float = 1 / 25) -> tuple[float, float]:
        c = self.cfg
        if not racing:
            self.state = self.STOPPED
            self.wheel, self.speed = 50.0, 0.0
            self.filter.reset()
            self.used_state = st
            self._locked, self._lock_count, self._wait = False, 0, 0
            return self.wheel, self.speed
        if c.use_line_filter:
            st = self.filter.step(st, self.wheel, self.speed, dt)   # last command = motion since last frame
        self.used_state = st

        # Waiting: do not move before perception has a confident line.
        if not self._locked:
            good = st.has_line() and st.line_conf >= c.lock_conf and st.line_source != "hold"
            self._lock_count = self._lock_count + 1 if good else 0
            if self._lock_count < c.lock_frames:
                self.state = self.WAITING
                self._wait += 1
                # Standing still gives the same view forever (e.g. started inside a bend):
                # after a while creep forward, following a weak line if there is one.
                # Never creep blind: only along a (weak) line that perception does see.
                creep = (self._wait >= c.wait_creep_frames and st.has_line()
                         and st.line_conf > 0.05 and st.line_source != "hold")
                if creep:
                    lp, _ = self._line_points(st)
                    q = lp[int(np.argmin(np.abs(np.hypot(lp[:, 0], lp[:, 1]) - 0.15)))]
                    self.wheel = self._wheel_for_point(float(q[0]), float(q[1]))
                self.speed = c.crawl_speed if creep else 0.0
                if not creep:
                    self.wheel = 50.0
                return self.wheel, self.speed
            self._locked = True

        # Off-track: no road under / ahead of the car for a few frames.
        off = (not st.road_visible) and st.road_conf < c.offtrack_road_frac
        self._no_road = self._no_road + 1 if off else 0
        if self._no_road >= c.offtrack_frames:
            self.state = self.OFF_TRACK
            # Turn toward the direction the track was GOING when it was lost (not just
            # the side the line was on): that keeps the car driving the same way round
            # instead of finding the track again facing backwards.
            if abs(self._track_head) > np.radians(10):
                side = float(np.sign(self._track_head))
            else:
                side = self._last_side or 1.0
            self.wheel = 50 + side * c.offtrack_wheel_delta
            self.speed = c.offtrack_speed
            return self.wheel, self.speed

        # Lost: no usable line, or only one held from earlier frames. Slow down to a
        # crawl, keep the last steering.
        if not st.has_line() or st.line_conf < c.lost_conf or st.line_source == "hold":
            self.state = self.LOST
            self._lost += 1
            cap = c.lost_speed if self._lost < c.lost_crawl_frames else c.crawl_speed
            self.speed = min(self.speed, cap) if self.speed > 0 else cap
            return self.wheel, self.speed
        self._lost = 0

        self.state = self.NORMAL
        pts, view_len = self._line_points(st)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        sarc = np.concatenate([[0.0], np.cumsum(seg)])
        k_s = self._curvature_along(pts, sarc)
        near, far = sarc <= 0.20, sarc <= c.speed_preview_m
        kappa_near = float(k_s[near][np.argmax(np.abs(k_s[near]))]) if near.any() else 0.0
        kappa_far = float(k_s[far][np.argmax(np.abs(k_s[far]))]) if far.any() else 0.0
        kappa = max(abs(kappa_near), abs(kappa_far))

        # 1-2. Lookahead point on the racing line: the first line point at distance
        # >= lookahead from the rear axle, within the seen range.
        ld = float(np.clip(c.lookahead_max_m / (1 + c.lookahead_curv_gain * kappa),
                           c.lookahead_min_m, c.lookahead_max_m))
        dist = np.hypot(pts[:, 0], pts[:, 1] + c.camera_forward_m)
        j = int(np.argmax(dist >= ld)) if (dist >= ld).any() else len(pts) - 1
        offset = float(np.clip(c.racing_gain_m2 * kappa_far, -c.racing_max_m, c.racing_max_m))
        t = pts[min(j + 1, len(pts) - 1)] - pts[max(j - 1, 0)]
        t = t / max(np.hypot(*t), 1e-9)
        normal_right = np.array([t[1], -t[0]])          # offset toward the inside of the bend
        x_goal, y_goal = pts[j] + offset * normal_right
        new_wheel = self._wheel_for_point(float(x_goal), float(y_goal))
        # Trust a weak measurement less: move only part of the way toward its steering.
        trust = float(np.clip(st.line_conf / c.conf_full, 0.3, 1.0))
        self.wheel += trust * (new_wheel - self.wheel)
        rng = np.hypot(pts[:, 0], pts[:, 1])
        i_now = int(np.argmin(np.abs(rng - 0.1)))
        if abs(pts[i_now, 0]) > 0.005:
            self._last_side = float(np.sign(pts[i_now, 0]))
        i_far = int(np.argmin(np.abs(rng - 0.3)))
        if i_far > i_now and st.line_conf >= c.slow_conf:
            dx, dy = pts[i_far] - pts[i_now]
            self._track_head = float(np.arctan2(dx, dy))

        # 3. Speed: slow for corners ahead and for low confidence; accelerate smoothly.
        if c.speed_plan:
            target = self._planned_speed(k_s, sarc)
            target *= float(np.clip(st.line_conf / c.conf_full, 0.4, 1.0))
            target = float(np.clip(target, c.plan_min_speed, c.speed_max))
        else:
            target = c.speed_max - c.speed_curv_gain * kappa
            target *= float(np.clip(st.line_conf / c.conf_full, 0.4, 1.0))
            target *= float(np.clip(view_len / c.short_view_m, 0.5, 1.0))     # short view: sharp bend ahead
            target = float(np.clip(target, c.speed_min, c.speed_max))
        if st.line_conf < c.slow_conf or st.line_source not in ("dashes", "filter"):
            # Weak line, or one guessed from the road edges (typical inside a sharp
            # bend, where the dashes leave the view): slow.
            target = min(target, c.slow_speed)
        self.speed = min(target, self.speed + c.speed_rate_up)            # brake at once, accelerate smoothly

        self.debug = {"lookahead": ld, "offset": offset, "kappa": kappa, "goal": (float(x_goal), float(y_goal))}
        return self.wheel, self.speed
