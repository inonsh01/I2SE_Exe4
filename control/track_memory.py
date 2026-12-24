"""Track memory: learning the track lap to lap (SRS 3.7, FR-C6).

  1. Lap 1 (driven carefully, as without memory): record the track as the car
     drives it - distance from the start line and how much it turned there
     (from the camera's ego-motion, control/car_model.py).
  2. Where are we: the checkered start line starts every lap (distance 0); between
     crossings, the distance driven says where on the map the car is.
  3. Check: the bend the car is driving now must match the map at that distance.
     If it does not for a while, the car is "not sure" and drives without the map
     until the next start line.
  4. Use: the planner knows the bends beyond what the camera sees, and every
     stretch of the track keeps a "grip" factor: raised a little after a clean
     pass, lowered after a pass with trouble (line lost, road only, off-track).

Distances in meters along the driven path; curvature 1/m, + = bends right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrackMemoryConfig:
    bin_m: float = 0.02                 # map resolution
    curv_window_m: float = 0.10         # curvature from the turn over this much distance
    min_lap_m: float = 1.0              # a start line closer than this to the last one: same crossing
    lap_tol: float = 0.15               # two laps this close in length: the map is trusted
    cross_dist_m: float = 0.10          # the start line counts as crossed when it is this close ahead
    seg_m: float = 0.20                 # stretches with their own grip factor
    grip_up: float = 1.10               # after a clean pass
    grip_down: float = 0.80             # after a pass with trouble
    grip_off: float = 0.60              # after leaving the track there
    grip_min: float = 0.5
    grip_max: float = 1.6
    check_window_m: float = 0.30        # compare the last this-much of driving with the map
    check_tol: float = 4.0              # mean curvature difference (1/m) that means "not where we think"
    curv_margin: float = 1.3            # bends ahead from the map: plan for a bit sharper
    # Racing line for the whole lap, once the map is known (lap 3 on):
    race_step_m: float = 0.05           # resolution of the racing line
    race_smooth: float = 1e-4           # keeps the line from wiggling where it is free


class TrackMemory:
    def __init__(self, config: TrackMemoryConfig | None = None):
        self.cfg = config or TrackMemoryConfig()
        self.reset()

    def reset(self):
        self.lap = 0                    # completed start-line crossings (0 = before the first)
        self.s = 0.0                    # distance since the last start line
        self.length = None              # lap length, known after lap 1
        self.curv = None                # map: curvature per bin
        self.grip = None                # grip factor per segment
        self.sure = False
        self._rec_s: list[float] = []   # this lap: distance, turn
        self._rec_th: list[float] = []
        self._th = 0.0
        self._trouble: set[int] = set()
        self._off: set[int] = set()
        self._near_line = False
        self._cand = None               # length of the last lap, until two laps agree
        self.race_off = None            # racing line: offset from the road middle per bin (m, + = right)
        self.race_curv = None           # its curvature per bin (1/m)

    # Recording ------------------------------------------------------------------
    def update(self, ds: float, dtheta: float, start_line: bool, start_dist: float,
               trouble: bool = False, off_track: bool = False, start_since: float = 0.0):
        """Call every frame: the motion since the last frame and what perception sees.
        start_since: the start line was crossed this far back (a start point known late)."""
        c = self.cfg
        self.s += max(ds, 0.0)
        self._th += dtheta
        self._rec_s.append(self.s)
        self._rec_th.append(self._th)
        if self.length is not None:
            seg = int(self.s / c.seg_m)
            if trouble:
                self._trouble.add(seg)
            if off_track:
                self._off.add(seg)
        close = start_line and start_dist < c.cross_dist_m
        if close and not self._near_line and self._plausible_lap(start_since):
            self._new_lap(start_since)
        self._near_line = close or (self._near_line and start_line)
        self._check()

    def _plausible_lap(self, since: float = 0.0) -> bool:
        """A start line now ends a lap only if the lap is long enough - and, once the lap
        length is known, about that long (a false start line mid-lap is ignored)."""
        c = self.cfg
        if self.lap == 0:
            return True
        s = self.s - since
        if s < c.min_lap_m:
            return False
        if self.length is not None:
            return abs(s / self.length - 1) <= c.lap_tol
        return True

    def _new_lap(self, since: float = 0.0):
        c = self.cfg
        # What was driven after the start line belongs to the next lap.
        cut = self.s - since
        i = int(np.searchsorted(self._rec_s, cut, side="right"))
        carry_s, carry_th = self._rec_s[i:], self._rec_th[i:]
        th_cut = self._rec_th[i - 1] if i > 0 else 0.0
        self._rec_s, self._rec_th = self._rec_s[:i], self._rec_th[:i]
        if self.lap >= 1 and len(self._rec_s) > 20:
            s, th = np.array(self._rec_s), np.array(self._rec_th)
            if self.length is None and self._cand is not None and abs(s[-1] / self._cand[0] - 1) <= c.lap_tol:
                self._cand = None                   # two laps agree: build the map from this one
                self.length = float(s[-1])
                n = int(np.ceil(self.length / c.bin_m)) + 1
                grid = np.arange(n) * c.bin_m
                th_g = np.interp(grid, s, th)
                w = max(1, int(round(c.curv_window_m / c.bin_m)))
                k = np.zeros(n)
                k[w:-w] = (th_g[2 * w:] - th_g[:-2 * w]) / (2 * w * c.bin_m)
                k[:w], k[-w:] = k[w], k[-w - 1]
                self.curv = k
                self.grip = np.ones(int(np.ceil(self.length / c.seg_m)) + 1)
            elif self.length is None:               # first full lap: remember, wait for a second
                self._cand = (float(s[-1]),)
            else:                                   # a later lap: update the grip per stretch
                for i in range(len(self.grip)):
                    if i in self._off:
                        self.grip[i] *= c.grip_off
                    elif i in self._trouble:
                        self.grip[i] *= c.grip_down
                    else:
                        self.grip[i] *= c.grip_up
                np.clip(self.grip, c.grip_min, c.grip_max, out=self.grip)
        self.lap += 1
        self.s, self._th = self.s - cut, self._th - th_cut
        self._rec_s, self._rec_th = [x - cut for x in carry_s], [x - th_cut for x in carry_th]
        self._trouble, self._off = set(), set()
        self.sure = self.length is not None

    def _check(self):
        """Does the bend we are driving match the map here? If not, we are lost on it."""
        c = self.cfg
        if not self.sure:
            return
        if self.s > 1.3 * self.length:              # missed the start line
            self.sure = False
            return
        s = np.array(self._rec_s)
        if len(s) < 5 or s[-1] < c.check_window_m:
            return
        i0 = int(np.searchsorted(s, s[-1] - c.check_window_m))
        ds = s[-1] - s[i0]
        if ds <= 0.05:
            return
        k_now = (self._rec_th[-1] - self._rec_th[i0]) / ds
        k_map = float(np.mean(self.curv_at(np.linspace(s[i0], s[-1], 10))))
        if abs(k_now - k_map) > c.check_tol:
            self.sure = False

    # Queries --------------------------------------------------------------------
    def known(self) -> bool:
        return self.sure and self.curv is not None

    def curv_at(self, s: np.ndarray) -> np.ndarray:
        idx = np.clip(np.round(np.asarray(s) / self.cfg.bin_m).astype(int) % len(self.curv), 0, len(self.curv) - 1)
        return self.curv[idx]

    def max_curv_ahead(self, d0: float, d1: float) -> float:
        """Sharpest bend (|1/m|, with a margin) between d0 and d1 meters ahead of the car
        - on the racing line once there is one (it is straighter than the road)."""
        ss = self.s + np.arange(d0, d1 + 1e-9, self.cfg.bin_m)
        if not len(ss):
            return 0.0
        k = self.race_curv if self.race_curv is not None else self.curv
        idx = np.clip(np.round(ss / self.cfg.bin_m).astype(int) % len(k), 0, len(k) - 1)
        return float(np.abs(k[idx]).max() * self.cfg.curv_margin)

    # Racing line ------------------------------------------------------------------
    def plan_race_line(self, half_width_m: float):
        """The straightest line around the whole lap that stays within +-half_width_m of
        the road middle: outside before a bend, inside at its apex, outside after it.

        In track coordinates (distance s, offset d to the right), the line's curvature
        is about k(s) + d''(s); minimize the sum of its squares with |d| <= half width
        (a small box-constrained least-squares problem, solved by fixing the points
        that hit the road edge and solving again)."""
        c = self.cfg
        if self.curv is None or half_width_m <= 0.005:
            return
        h = c.race_step_m
        n = max(8, int(round(self.length / h)))
        h = self.length / n
        s = np.arange(n) * h
        k = np.interp(s, np.arange(len(self.curv)) * c.bin_m, self.curv)
        D2 = (np.roll(np.eye(n), 1, 1) - 2 * np.eye(n) + np.roll(np.eye(n), -1, 1)) / h ** 2
        A = D2.T @ D2 + c.race_smooth / h ** 4 * np.eye(n)
        b = -D2.T @ k
        d = np.zeros(n)
        fixed = np.zeros(n, bool)
        for _ in range(50):
            free = ~fixed
            if not free.any():
                break
            rhs = b[free] - A[np.ix_(free, fixed)] @ d[fixed]
            d[free] = np.linalg.solve(A[np.ix_(free, free)], rhs)
            out = free & (np.abs(d) > half_width_m)
            # let go of edge points that the line would pull back inside
            grad = A @ d - b
            back = fixed & (np.sign(d) * grad > 0)
            if not out.any() and not back.any():
                break
            d[out] = np.sign(d[out]) * half_width_m
            fixed = (fixed | out) & ~back
        d = np.clip(d, -half_width_m, half_width_m)
        bins = np.arange(len(self.curv)) * c.bin_m
        self.race_off = np.interp(bins, np.append(s, self.length), np.append(d, d[0]))
        kr = k + D2 @ d
        self.race_curv = np.interp(bins, np.append(s, self.length), np.append(kr, kr[0]))

    def race_ready(self) -> bool:
        return self.known() and self.race_off is not None

    def race_offset_ahead(self, d: np.ndarray) -> np.ndarray:
        """Racing-line offset (m, + = right of the road middle) at these distances ahead."""
        idx = np.round((self.s + np.asarray(d)) / self.cfg.bin_m).astype(int) % len(self.race_off)
        return self.race_off[idx]

    def grip_at(self, d: np.ndarray) -> np.ndarray:
        """Grip factor at these distances ahead of the car."""
        idx = (np.round((self.s + np.asarray(d)) / self.cfg.seg_m).astype(int)) % len(self.grip)
        return self.grip[idx]
