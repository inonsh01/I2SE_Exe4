"""Start point: a start line for a course that has none (a loop without a checkered line).

The car remembers what its camera saw where it started. A lap ends when both:
  1. It has turned once around: on a loop the heading changes by 360 degrees a lap
     (measured from the camera, control/car_model.py), within a tolerance. From lap 2
     the window is the turn measured on the last lap instead: on a plain floor the
     camera under-measures turning (~14% on the simulator's white board), and the
     same error every lap cancels out.
  2. The view matches the remembered one best: inside that window, the frame most
     like the start frame (small, blurred, gray; a few pixels of sideways shift allowed).
     On a plain straight more than a meter looks the same, so a frame counts a little less
     the farther it is from a whole lap's turn (from lap 2: and length).
     From lap 2 the window is also limited by distance: about one lap length.
Turning alone cannot say where on a straight the car is (the heading does not change
there); the view alone could match a similar spot elsewhere. Together they are reliable.
If no frame in the window looks like the start, the lap ends where the turn was closest
to 360 degrees ("turn"), so laps keep being counted. If the two never agree (the measured
turn ran ahead of the distance: lap 3 of recordings/race_car_20261227_203616 had turned 444
degrees by 2.9 m of a 3.4 m lap, and no lap was ever counted again), the lap ends on the
distance alone: at the frame most like the start within it ("view"), else at one last lap's
length ("length"). Such a lap does not change the turn expected next.

The lap ends when the window does (the best frame is only known then); since_m says
how far the car has already driven past the start point, and that distance and turn
carry over to the next lap (the track memory is told too, so its map stays aligned).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class StartPointConfig:
    turn_tol_deg: float = 60.0     # lap 1 window: total turn within 360 +- this
    turn_tol_next_deg: float = 35.0  # later laps: within the last lap's measured turn +- this
    min_lap_m: float = 1.0         # and at least this far driven
    len_tol: float = 0.15          # from lap 2: and within this fraction of the last lap's length
                                   # (as the track memory: both must agree on every lap end)
    thumb_size: tuple = (64, 36)   # the remembered view, in pixels
    blur_px: float = 1.5
    max_shift_px: int = 3          # allowed sideways shift of the view (car a bit off the start pose)
    min_match: float = 0.6         # below this, a frame does not look like the start
    lap_weight: float = 0.1        # taken off the match at the edge of the turn / distance window (19 recorded
                                   # simulator drives: lap ends 23 cm off on average, 66 without it)


def thumb(frame: np.ndarray, cfg: StartPointConfig) -> np.ndarray:
    """Small blurred gray view, zero mean and unit spread (lighting changes cancel out)."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    t = cv2.GaussianBlur(cv2.resize(g, cfg.thumb_size, interpolation=cv2.INTER_AREA).astype(np.float32),
                         (0, 0), cfg.blur_px)
    return (t - t.mean()) / (t.std() + 1e-6)


def match(a: np.ndarray, b: np.ndarray, max_shift: int) -> float:
    """Best normalized correlation (-1..1) of two thumbs over small sideways shifts."""
    best = -1.0
    for dx in range(-max_shift, max_shift + 1):
        x, y = (a[:, dx:], b[:, :b.shape[1] - dx]) if dx >= 0 else (a[:, :dx], b[:, -dx:])
        x, y = x - x.mean(), y - y.mean()
        best = max(best, float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9)))
    return best


class StartPoint:
    def __init__(self, config: StartPointConfig | None = None):
        self.cfg = config or StartPointConfig()
        self.ref = None              # the remembered start view
        self.s = 0.0                 # distance since the start point (m)
        self.th = 0.0                # turn since the start point (rad)
        self.how = None              # how the last lap ended: "view" or "turn"
        self.since_m = 0.0           # at the last lap end: distance already driven past the start
        self.t_at_start = None       # at the last lap end: when the car was at the start point
        self.lap_m = None            # the last lap's length (odometry)
        self.lap_turn = None         # the last lap's turn (odometry, rad, unsigned)
        self.last_match = 0.0
        self._best = None            # best frame in the window so far: (score, s, th, t)
        self._closest = None         # frame closest to the expected turn: (difference, s, th, t)

    @property
    def started(self) -> bool:
        return self.ref is not None

    def start(self, frame: np.ndarray):
        """Remember this spot as the start line."""
        self.ref = thumb(frame, self.cfg)
        self.s = self.th = 0.0
        self.lap_m = self.lap_turn = None
        self._reset_window()

    def update(self, frame: np.ndarray, ds: float, dtheta: float, t: float = 0.0) -> bool:
        """Call every driving frame (time t) with the motion since the last one. True = a lap
        ended (the car was at the start point at t_at_start, since_m ago)."""
        if self.ref is None:
            return False
        c = self.cfg
        self.s += max(ds, 0.0)
        self.th += dtheta
        turn = self.lap_turn if self.lap_turn is not None else 2 * np.pi
        tol = c.turn_tol_next_deg if self.lap_turn is not None else c.turn_tol_deg
        off = abs(abs(self.th) - turn)
        in_turn = off <= np.radians(tol)
        in_len = self.s >= c.min_lap_m and (self.lap_m is None or abs(self.s / self.lap_m - 1) <= c.len_tol)
        if not (in_turn and in_len):
            past = abs(self.th) > turn or (self.lap_m is not None and self.s > self.lap_m)
            if self._closest is not None and past:                       # left the window: end the lap
                return self._end_lap()
            if self.lap_m is not None:                                   # turn and distance disagree
                if in_len:
                    self._len_candidate(frame, t)
                elif self._closest is None and self._alt_closest is not None and self.s > self.lap_m:
                    return self._end_lap(by_length=True)                 # past the distance window
            return False
        if self._closest is None or off < self._closest[0]:
            self._closest = (off, self.s, self.th, t)
        m = match(thumb(frame, c), self.ref, c.max_shift_px)
        self.last_match = m
        far = off / np.radians(tol) + (abs(self.s / self.lap_m - 1) / c.len_tol if self.lap_m is not None else 0.0)
        score = m - c.lap_weight * far
        if m >= c.min_match and (self._best is None or score > self._best[0]):
            self._best = (score, self.s, self.th, t)
        return False

    def _len_candidate(self, frame, t):
        """Inside the distance window only: remember the best view and the frame closest to
        one lap's length, in case the turn window never comes."""
        c = self.cfg
        off = abs(self.s / self.lap_m - 1)
        if self._alt_closest is None or off < self._alt_closest[0]:
            self._alt_closest = (off, self.s, self.th, t)
        m = match(thumb(frame, c), self.ref, c.max_shift_px)
        self.last_match = m
        score = m - c.lap_weight * off / c.len_tol
        if m >= c.min_match and (self._alt_best is None or score > self._alt_best[0]):
            self._alt_best = (score, self.s, self.th, t)

    def _end_lap(self, by_length: bool = False) -> bool:
        best, closest = (self._alt_best, self._alt_closest) if by_length else (self._best, self._closest)
        if best is not None:
            _, s, th, self.t_at_start = best
            self.how = "view"
        else:
            _, s, th, self.t_at_start = closest
            self.how = "length" if by_length else "turn"
        self.lap_m = s
        if not by_length:
            self.lap_turn = abs(th)
        self.since_m = self.s - s    # what was driven after the start point counts for the next lap
        self.s -= s
        self.th -= th
        self._reset_window()
        return True

    def _reset_window(self):
        self._best, self._closest = None, None
        self._alt_best, self._alt_closest = None, None
