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
    race_line: bool = True              # False: never cut bends from the map (drive the guide line)
    # A photo map, from its start point: the car's turn seen in the room (accurate) pulls the
    # place on the map to where the map has turned as much - the distance from the floor reads
    # ~20% short (20261229_203906: the map put the car in the hump 2.5 s late). Only in bends
    # (only while the car is turning, and only to a bend that turns the same way: a straight's turn
    # says nothing), within heading_lock_m of the place, by this share a frame. It replaces the
    # check of the last bends against the map.
    heading_lock: bool = False
    # The racing line's left bends cost this many times more than its right ones (the car turns
    # left at 20 cm, right at 10): it keeps right before a tight left bend and lets the right
    # bends be tighter. 1 = the same. (Course 6 clockwise, an ideal driver in the simulator: 100,
    # +-4.5 cm: 5 laps a minute, 0 off-tracks; on the middle of the road 4.)
    race_left_weight: float = 1.0
    heading_lock_m: float = 0.35
    heading_lock_gain: float = 0.3


class TrackMemory:
    def __init__(self, config: TrackMemoryConfig | None = None):
        self.cfg = config or TrackMemoryConfig()
        self.reset()

    def reset(self):
        self.lap = 0                    # completed start-line crossings (0 = before the first)
        self.s = 0.0                    # distance since the last start line
        self._head = 0.0                # the car's turn since the start, seen in the room (heading_lock)
        self._recent = []               # ...and in the last frames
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
        self._loaded = False            # the map came from a saved course map
        self._dropped = False           # the map did not match the bends during this lap
        self.race_off = None            # racing line: offset from the road middle per bin (m, + = right)
        self.race_curv = None           # its curvature per bin (1/m)
        # A course map from a photo: the lap does not start where the car does - the car finds
        # where it is on the map from the bends it drove (locate), and s is the map position.
        self.fixed = False
        self.scale = 1.0                # map meters per driven meter
        self._map_th = None             # the map's heading along the lap (rad)
        self._dr_s: list[float] = []    # driving since the car was last lost: distance, turn
        self._dr_th: list[float] = []
        self._locate_n = 0
        self._lap_i = 0

    # Recording ------------------------------------------------------------------
    def update(self, ds: float, dtheta: float, start_line: bool, start_dist: float,
               trouble: bool = False, off_track: bool = False, start_since: float = 0.0,
               room_turn: float | None = None):
        """Call every frame: the motion since the last frame and what perception sees.
        start_since: the start line was crossed this far back (a start point known late)."""
        c = self.cfg
        if self.fixed:
            self._update_fixed(max(ds, 0.0), dtheta, trouble, off_track)
            if c.heading_lock and self.sure:
                self._lock_heading(room_turn)
            return
        self.s += max(ds, 0.0)
        self._th += dtheta
        self._rec_s.append(self.s)
        self._rec_th.append(self._th)
        if self.lap >= 1:                   # lap 1 too: its trouble spots count from lap 2 on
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
        if self.length is not None and not self._loaded:   # a saved length is checked by the lap itself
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
            saved_wrong = self._loaded and (self._dropped or abs(s[-1] / self.length - 1) > c.lap_tol)
            if saved_wrong:
                # The saved map does not fit this run (the car started at another spot, or the
                # track changed): learn the track again from this lap.
                self._loaded, self._cand = False, None
                self.grip = None
                self._build(s, th)
            elif self.length is None or (self._cand is not None and abs(s[-1] / self._cand[0] - 1) > c.lap_tol):
                # First full lap: the map from it, used from lap 2 on (the stretches where it had
                # trouble are slower). Lap 2 checks it: a lap of another length rebuilds it.
                self._cand = (float(s[-1]),) if self.length is None else None
                self._build(s, th)
            else:                                   # a later lap: update the grip per stretch
                self._cand = None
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
        self._dropped = False
        self.sure = self.length is not None

    def _build(self, s: np.ndarray, th: np.ndarray):
        """The lap map from one lap's distance and turn, with its trouble spots slower."""
        c = self.cfg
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
        for i in range(len(self.grip)):
            if i in self._off:
                self.grip[i] *= c.grip_off
            elif i in self._trouble:
                self.grip[i] *= c.grip_down
        self.race_off = self.race_curv = None       # a new map: plan its racing line again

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
            self._dropped = True

    # A saved course map (control/course_map.py) -----------------------------------
    def load_map(self, course_map: dict):
        """Know the track before driving: its length and bends from a mapping session, and the
        grip per stretch that earlier runs learned. The lap starts at the start point - the
        car must start where the mapping session started. Driving checks the map as always:
        if the bends do not match, the car drives without it."""
        c = self.cfg
        self.length = float(course_map["length_m"])
        k = np.asarray(course_map["curvature"], float)
        src = np.arange(len(k)) * self.length / len(k)
        n = int(np.ceil(self.length / c.bin_m)) + 1
        self.curv = np.interp(np.arange(n) * c.bin_m, src, k, period=self.length)
        n_seg = int(np.ceil(self.length / c.seg_m)) + 1
        grip = course_map.get("grip")
        if grip is not None and abs(len(grip) - n_seg) <= 1:     # rounding of the length: +-1 stretch
            g = np.asarray(grip, float)
            g = np.concatenate([g, np.ones(max(0, n_seg - len(g)))])[:n_seg]   # stretch i stays at i
            self.grip = np.clip(g, c.grip_min, c.grip_max)
        else:
            self.grip = np.ones(n_seg)
        self._cand = None
        self.race_off = self.race_curv = None
        self.lap, self.sure = 0, False          # known from the first pass of the start point
        self._loaded = True

    def load_fixed_map(self, course_map: dict, at_start: bool = True):
        """A course map from a photo. at_start: the car starts at the map's start point
        (marked on the map's picture), so it knows where it is from the first meter; else it
        locates itself while driving. Either way the position is corrected as it drives, and
        when the bends stop matching it locates again."""
        self.load_map(course_map)
        self.fixed = True
        self._misfit = 0
        if at_start:
            self.s, self.sure, self.lap, self._head = 0.0, True, 1, 0.0
        k = self.curv
        self._map_th = np.concatenate([[0.0], np.cumsum(k[:-1]) * self.cfg.bin_m])

    # Locating on a photo map ------------------------------------------------------
    loc_window_m = 1.6                  # compare this much of the last driving with the map
    loc_scales = np.linspace(0.70, 1.40, 15)
    loc_every = 5                       # frames between searches
    track_every = 10                    # once located: re-check nearby this often
    track_near_m = 0.30

    def _update_fixed(self, ds, dth, trouble, off_track):
        c = self.cfg
        if off_track:                               # the bends around an off-track say nothing
            self._dr_s, self._dr_th = [], []
        else:
            self._dr_s.append((self._dr_s[-1] if self._dr_s else 0.0) + ds)
            self._dr_th.append((self._dr_th[-1] if self._dr_th else 0.0) + dth)
            if len(self._dr_s) > 3000:
                del self._dr_s[:1000], self._dr_th[:1000]
        self._locate_n += 1
        if self.sure:
            self.s += ds * self.scale
            seg = int((self.s % self.length) / c.seg_m)
            if trouble:
                self._trouble.add(seg)
            if off_track:
                self._off.add(seg)
            lap_i = int(self.s // self.length)
            if lap_i > self._lap_i:                 # a whole lap on the map: learn the grip
                self._lap_i = lap_i
                for i in range(len(self.grip)):
                    f = c.grip_off if i in self._off else c.grip_down if i in self._trouble else c.grip_up
                    self.grip[i] *= f
                np.clip(self.grip, c.grip_min, c.grip_max, out=self.grip)
                self._trouble, self._off = set(), set()
            if self._locate_n % self.track_every == 0 and not c.heading_lock:
                self._locate(near=True)
        elif self._locate_n % self.loc_every == 0:
            self._locate(near=False)

    def _lock_heading(self, room_turn):
        """See TrackMemoryConfig.heading_lock."""
        c = self.cfg
        if room_turn is None:
            return
        self._head += float(room_turn)
        self._recent = (getattr(self, "_recent", []) + [float(room_turn)])[-8:]
        b, nb = c.bin_m, len(self.curv)
        total = float(self._map_th[-1] + self.curv[-1] * b)           # one lap's turn
        span = np.arange(self.s - c.heading_lock_m, self.s + c.heading_lock_m, b / 2)
        idx = np.round(span / b).astype(int)
        th = self._map_th[idx % nb] + np.floor_divide(idx, nb) * total  # the map's turn there, laps included
        k = self.curv[idx % nb]
        turning = sum(self._recent)
        if abs(turning) < np.radians(15):                              # not turning now: nothing to say
            return
        err = np.abs(th - self._head) + 0.2 * np.abs(span - self.s)    # as turned as the car, near
        err[(np.abs(k) < 3.0) | (np.sign(k) != np.sign(turning))] = np.inf   # ...in a bend that turns
                                                                       # the car's way now
        j = int(np.argmin(err))
        if np.isfinite(err[j]) and abs(th[j] - self._head) < np.radians(25):
            self.s += c.heading_lock_gain * (span[j] - self.s)

    def _fit(self, scales):
        """For each map place and scale: how well the last driving's turn fits the map's.
        Returns (err (places, scales), window driven) or None."""
        s, th = np.array(self._dr_s), np.array(self._dr_th)
        w = self.loc_window_m
        if len(s) < 20 or s[-1] - s[0] < w:
            return None
        u = np.linspace(s[-1] - w, s[-1], 48)
        t = np.interp(u, s, th)
        t = t - t[0]
        if np.abs(np.diff(t)).sum() < np.radians(60):   # a straight says nothing about where we are
            return None
        b = self.cfg.bin_m
        nb = len(self.curv)
        ext = np.concatenate([self._map_th, self._map_th + self._map_th[-1] + self.curv[-1] * b,
                              self._map_th + 2 * (self._map_th[-1] + self.curv[-1] * b)])
        errs = np.empty((nb, len(scales)))
        for j, sc in enumerate(scales):
            pos = (u - u[0]) * sc / b
            idx = np.arange(nb)[:, None] + pos[None, :]
            m = np.interp(idx.ravel(), np.arange(len(ext)), ext).reshape(idx.shape)
            m = m - m[:, :1]
            gain = np.clip((m @ t) / np.maximum((m * m).sum(1), 1e-9), 0.8, 1.25)
            errs[:, j] = np.sqrt(np.mean((m * gain[:, None] - t[None]) ** 2, axis=1))
        return errs, w

    def _locate(self, near: bool):
        """Where on the map is the car: the turn of the last stretch driven against the map's
        at every place and scale. Not located: the place that fits clearly best (better than
        anywhere 40 cm or more away). Located: the best place near where we think, which
        corrects the position bit by bit."""
        f = self._fit(self.loc_scales)
        if f is None:
            return
        err, w = f
        b, L = self.cfg.bin_m, self.length
        nb = len(self.curv)
        e_pl = err.min(1)
        i0 = int(np.argmin(e_pl))
        if near:
            start_now = (self.s - w * self.scale) % L / b            # where the window starts on the map
            dist = np.abs((np.arange(nb) - start_now + nb / 2) % nb - nb / 2) * b
            e_near = np.where(dist <= self.track_near_m, e_pl, np.inf)
            j = int(np.argmin(e_near))
            if e_near[j] < 0.3:
                sc = float(self.loc_scales[int(np.argmin(err[j]))])
                target = j * b + w * sc
                d = (target - self.s % L + L / 2) % L - L / 2
                self.s += 0.5 * d                                     # halfway: smooth
                self.scale = 0.8 * self.scale + 0.2 * sc
                self._misfit = 0
            else:
                self._misfit += 1
                if self._misfit >= 6:                                 # ~2 s nothing fits here: lost
                    self.sure = False
            return
        e0 = e_pl[i0]
        dist = np.abs((np.arange(nb) - i0 + nb / 2) % nb - nb / 2) * b
        far = e_pl[dist > 0.4]
        if e0 > 0.25 or not len(far) or e0 > 0.55 * far.min():
            return
        sc0 = float(self.loc_scales[int(np.argmin(err[i0]))])
        self.scale = sc0
        self.s = i0 * b + w * sc0
        self._lap_i = int(self.s // L)
        self.sure = True
        self.lap = max(self.lap, 1)

    def export(self) -> dict | None:
        """The lap map and grip so far (None: no lap map yet) - kept when the car is put down
        again during a run (tools/race_car.py), never between runs."""
        if self.length is None or self.curv is None or self.fixed:
            return None
        return {"length_m": round(self.length, 3), "curvature": np.round(self.curv, 3).tolist(),
                "grip": None if self.grip is None else np.round(self.grip, 3).tolist()}

    def learned(self) -> dict:
        """What this run learned, to save with the course map: the grip per stretch."""
        return {} if self.grip is None else {"grip": np.round(self.grip, 3).tolist()}

    # Queries --------------------------------------------------------------------
    def known(self) -> bool:
        return self.sure and self.curv is not None

    def where(self) -> float | None:
        """The car's place on a located map (m from the map's start), or None."""
        return float(self.s % self.length) if self.known() else None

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
        w = np.ones(n)
        d = np.zeros(n)
        for _ in range(1 if c.race_left_weight == 1.0 else 20):   # re-weighted where it bends left
            A = D2.T @ (w[:, None] * D2) + c.race_smooth / h ** 4 * np.eye(n)
            b = -D2.T @ (w * k)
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
            w = np.where(k + D2 @ d < 0, c.race_left_weight, 1.0)
        bins = np.arange(len(self.curv)) * c.bin_m
        self.race_off = np.interp(bins, np.append(s, self.length), np.append(d, d[0]))
        kr = k + D2 @ d
        self.race_curv = np.interp(bins, np.append(s, self.length), np.append(kr, kr[0]))

    def race_ready(self) -> bool:
        # The racing line cuts the bends: only on a map two laps agree on (lap 3 on), or a saved one.
        return (self.cfg.race_line and self.known() and self.race_off is not None
                and (self.fixed or self._loaded or self.lap >= 3))

    def race_offset_ahead(self, d: np.ndarray) -> np.ndarray:
        """Racing-line offset (m, + = right of the road middle) at these distances ahead."""
        idx = np.round((self.s + np.asarray(d)) / self.cfg.bin_m).astype(int) % len(self.race_off)
        return self.race_off[idx]

    def grip_at(self, d: np.ndarray) -> np.ndarray:
        """Grip factor at these distances ahead of the car."""
        idx = (np.round((self.s + np.asarray(d)) / self.cfg.seg_m).astype(int)) % len(self.grip)
        return self.grip[idx]
