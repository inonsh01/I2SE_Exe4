"""Learning the car from the camera (SRS 3.7, FR-C7).

The car's real numbers are unknown until measured: how fast it goes at each
Speed %, how sharp it turns at each Wheel %, and how long a command takes to act.
Everything here is measured from the camera only (no speed sensor, no IMU):

  1. Ego-motion: track floor points from one bird's-eye view to the next; the
     rigid motion between them is how far the camera moved and how much it turned.
  2. Learning: pair the measured motion with the commands sent a little earlier:
       speed per Speed %     = measured speed / commanded Speed %
       curvature per Wheel % = measured turn / distance, vs (Wheel % - 50)
       latency               = the delay that best matches commands to motion
  3. The learned car is saved to a file and refined every race.

Coordinates as in perception: X right, Y forward (m), camera on the floor at 0.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class Motion:
    ds: float        # forward distance of the camera since the last frame (m)
    dtheta: float    # turn since the last frame (rad, + = right)
    ok: bool         # enough floor points agreed


class EgoMotion:
    """Floor motion between consecutive bird's-eye views -> camera motion."""

    def __init__(self, max_y_m: float = 0.40, min_points: int = 6, corner_min: float = 0.002):
        """Only real corners are tracked (corner strength >= corner_min): on a plain floor
        the strongest points are image noise, which does not move with the floor, and a
        point on a line cannot show motion along it - both would read as "standing still".
        Real floors and dash ends give plenty (20-30 per frame on the real car's videos)."""
        self.max_y_m = max_y_m
        self.min_points = min_points
        self.corner_min = corner_min
        self._prev = None

    def reset(self):
        self._prev = None

    def update(self, bev: np.ndarray, valid: np.ndarray, grid: tuple) -> Motion:
        x0, y0, res = grid
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        mask = valid.copy()
        mask[: max(0, int((y0 - self.max_y_m) / res)), :] = False      # far rows are smeared
        mask = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
        prev, self._prev = self._prev, (gray, mask)
        if prev is None:
            return Motion(0.0, 0.0, False)
        g0, m0 = prev
        p0 = cv2.goodFeaturesToTrack(g0, maxCorners=200, qualityLevel=0.01, minDistance=6, mask=m0)
        if p0 is None:
            return Motion(0.0, 0.0, False)
        eig = cv2.cornerMinEigenVal(g0, 3)
        xy = p0.reshape(-1, 2).astype(int)
        p0 = p0[eig[xy[:, 1], xy[:, 0]] >= self.corner_min]
        if len(p0) < self.min_points:
            return Motion(0.0, 0.0, False)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, gray, p0, None, winSize=(21, 21), maxLevel=3)
        good = st.ravel() == 1
        if good.sum() < self.min_points:
            return Motion(0.0, 0.0, False)
        a, b = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)

        def meters(p):
            return np.stack([x0 + p[:, 0] * res, y0 - p[:, 1] * res], axis=1)

        A, inl = cv2.estimateAffinePartial2D(meters(a), meters(b), method=cv2.RANSAC,
                                             ransacReprojThreshold=0.004)
        if A is None or inl is None or inl.sum() < self.min_points:
            return Motion(0.0, 0.0, False)
        R, t = A[:, :2], A[:, 2]
        scale = np.sqrt(abs(np.linalg.det(R)))
        if not 0.9 < scale < 1.1:
            return Motion(0.0, 0.0, False)
        R = R / scale
        # A floor point p (old view) is seen at R p + t now. The camera's new position,
        # in the old view, is where the new origin was: c = -R^T t.
        c = -R.T @ t
        turn = float(np.arctan2(R[1, 0], R[0, 0]))       # floor turns left when the car turns right
        return Motion(ds=float(c[1]), dtheta=turn, ok=True)


class RoomTurn:
    """How much the car turned between frames, from the room above the horizon.

    Far things shift only sideways in the picture when the car turns (driving forward
    hardly moves them), so their bearing change is the turn: a gyroscope from the camera.
    On the real board the floor alone showed ~20% too little turning (lamp reflections and
    blur on the floor), so the car would be learned turning weaker than it does."""

    def __init__(self, camera, min_points: int = 10, agree_rad: float = 0.012, min_agree: float = 0.35,
                 margin_px: int = 8):
        self.cam = camera                                   # control.camera_model.CameraModel
        p = camera.p
        horizon = camera.cy + camera.fx * np.tan(np.radians(-p.pitch_deg))   # row of the horizon
        self.rows = int(horizon) - margin_px
        self.min_points, self.agree_rad, self.min_agree = min_points, agree_rad, min_agree
        self._prev = None

    def reset(self):
        self._prev = None

    def bearing(self, pts: np.ndarray) -> np.ndarray:
        """Pixels -> horizontal direction from the camera (rad, + = right), lens corrected."""
        cam, p = self.cam, self.cam.p
        xd, yd = (pts[:, 0] - cam.cx) / cam.fx, (pts[:, 1] - cam.cy) / cam.fx
        k = 1 + p.k1 * (xd ** 2 + yd ** 2)                  # distorted -> undistorted
        xu, yu = xd * k, yd * k
        pitch = np.radians(p.pitch_deg)
        return np.arctan2(xu, np.cos(pitch) - yu * np.sin(pitch))

    def update(self, frame: np.ndarray) -> float | None:
        """Turn since the last frame (rad, + = right), or None when the room does not say."""
        if self.rows < 40:
            return None
        gray = cv2.cvtColor(frame[: self.rows], cv2.COLOR_BGR2GRAY)
        prev, self._prev = self._prev, gray
        if prev is None:
            return None
        p0 = cv2.goodFeaturesToTrack(prev, maxCorners=120, qualityLevel=0.01, minDistance=10)
        if p0 is None or len(p0) < self.min_points:
            return None
        p1, ok, err = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, winSize=(31, 31), maxLevel=4)
        good = (ok.ravel() == 1) & (err.ravel() < 25)
        if good.sum() < self.min_points:
            return None
        turn = self.bearing(p0[good].reshape(-1, 2)) - self.bearing(p1[good].reshape(-1, 2))
        agree = np.abs(turn - np.median(turn)) < self.agree_rad      # people walking by disagree
        if agree.sum() < self.min_points or agree.mean() < self.min_agree:
            return None
        return float(turn[agree].mean())


@dataclass
class CarProfile:
    """What we know about the car. Starts from estimates, then learned."""
    mps_per_pct: float = 1.2 / 100     # m/s per Speed %
    curv_per_pct: float = float(np.tan(np.radians(30.0)) / 0.065 / 50)   # 1/m per Wheel % from 50 (right)
    steer_trim: float = 0.0            # Wheel % that really drives straight is 50 + trim
    latency_s: float = 0.40            # command -> motion response (WiFi + motor lag), until measured
    samples: int = 0                   # how many measurements the numbers rest on
    curv_per_pct_left: float | None = None   # the same to the left; None = as the right
    # Measured steering: how tight the car really turns at each Wheel % (the straight-line
    # numbers above are only a first guess - a real car has a dead zone near straight and
    # turns less than a line says). {"x": Wheel % - 50, "k": curvature 1/m (+ = right),
    # "n": measurements per point}; None until measured.
    steer_table: dict | None = None

    def has_table(self) -> bool:
        t = self.steer_table
        return bool(t) and len(t.get("x", [])) >= 5

    def curv_for_wheel(self, wheel: float) -> float:
        """How tight the car turns at this Wheel % (1/m, + = right)."""
        if self.has_table():
            return float(np.interp(wheel - 50, self.steer_table["x"], self.steer_table["k"]))
        x = wheel - 50 - self.steer_trim
        return x * (self.curv_per_pct if x >= 0 else self.curv_left)

    def wheel_for_curv(self, k: float) -> float:
        """The Wheel % that makes the car turn this tight (1/m, + = right); full lock if the
        car cannot turn that tight."""
        if self.has_table():
            t = self.steer_table
            kk = np.asarray(t["k"], float)
            return float(np.clip(50 + np.interp(k, kk, np.asarray(t["x"], float)), 0, 100))
        a = self.curv_per_pct if k >= 0 else self.curv_left
        return float(np.clip(50 + self.steer_trim + k / max(a, 1e-6), 0, 100))

    @property
    def curv_left(self) -> float:
        return self.curv_per_pct if self.curv_per_pct_left is None else self.curv_per_pct_left

    @property
    def max_curv(self) -> float:
        if self.has_table():
            return max(float(self.steer_table["k"][-1]), 0.5)
        return self.curv_per_pct * 50

    def max_steer_left_deg(self, wheelbase_m: float) -> float:
        k = max(-float(self.steer_table["k"][0]), 0.5) if self.has_table() else self.curv_left * 50
        return float(np.degrees(np.arctan(k * wheelbase_m)))

    @property
    def speed_pct_per_mps(self) -> float:
        return 1.0 / max(self.mps_per_pct, 1e-6)

    def max_steer_deg(self, wheelbase_m: float) -> float:
        return float(np.degrees(np.arctan(self.max_curv * wheelbase_m)))

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path: str) -> "CarProfile":
        if not os.path.exists(path):
            return cls()
        with open(path) as f:
            return cls(**json.load(f))


TABLE_X = np.arange(-50, 51, 5).astype(float)     # Wheel % - 50 at the table's points
TABLE_MIN = 8                                     # measurements for a point of its own


def steer_table(x, k, prior: CarProfile | None = None, bin_w: float = 5.0,
                line: CarProfile | None = None) -> dict | None:
    """The steering table from measurements (x = Wheel % - 50, k = measured curvature):
    the median turn near each point, blended with what the prior knew there (by how many
    measurements each rests on). Points without enough measurements come from the prior
    (its table, else its straight-line numbers); the result never turns less for more Wheel.
    None if nothing was measured off straight."""
    x, k = np.asarray(x, float), np.asarray(k, float)
    ok = np.isfinite(x) & np.isfinite(k) & (np.abs(k) < 30)
    x, k = x[ok], k[ok]
    prior = prior or CarProfile()
    prior_n = (np.asarray(prior.steer_table.get("n", [0] * len(TABLE_X)), float)
               if prior.has_table() and len(prior.steer_table["x"]) == len(TABLE_X) else np.zeros(len(TABLE_X)))
    # A point no run measured yet: from the straight-line numbers just learned (line),
    # not from the old guess.
    plain = CarProfile(**{**asdict(line or prior), "steer_table": None})
    prior_k = np.array([prior.curv_for_wheel(50 + xi) if prior_n[i] > 0 else plain.curv_for_wheel(50 + xi)
                        for i, xi in enumerate(TABLE_X)])
    out_k, out_n, measured = prior_k.copy(), prior_n.copy(), 0
    for i, xi in enumerate(TABLE_X):
        sel = np.abs(x - xi) <= bin_w / 2
        n = int(sel.sum())
        if n >= TABLE_MIN:
            med = float(np.median(k[sel]))
            w = n / (n + prior_n[i])
            out_k[i] = (1 - w) * prior_k[i] + w * med
            out_n[i] = prior_n[i] + n
            if abs(xi) >= 10:
                measured += 1
    if not measured:
        return None
    # more Wheel never turns less (pool neighbours that disagree), and stays strictly
    # increasing so it can be read backwards (Wheel for a wanted turn)
    out_k = _increasing(out_k, out_n + 1)
    out_k = out_k + np.arange(len(out_k)) * 1e-3
    return {"x": TABLE_X.tolist(), "k": np.round(out_k, 3).tolist(), "n": out_n.astype(int).tolist()}


def _increasing(y, w):
    """Weighted pool-adjacent-violators: the closest non-decreasing sequence."""
    blocks = [[float(v), float(wi), 1] for v, wi in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            wsum = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / wsum, wsum, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[b[0]] * b[2] for b in blocks])


class CarLearner:
    """Pairs measured motion with the commands sent earlier and learns the car.

    Call update() every frame with the bird's-eye view and the command just sent.
    `profile` always holds the current best numbers (the starting profile until
    enough has been measured)."""

    def __init__(self, profile: CarProfile | None = None, fps: float = 25.0,
                 history_s: float = 20.0, min_samples: int = 40, wheelbase_m: float = 0.065):
        self.profile = profile or CarProfile()
        self.prior = CarProfile(**asdict(self.profile))
        self.fps = fps
        self.n_hist = int(history_s * fps)
        self.min_samples = min_samples
        self.wheelbase_m = wheelbase_m
        self.ego = EgoMotion()
        self.cmd: list[tuple[float, float]] = []      # (wheel, speed) per frame
        self.mot: list[Motion] = []
        self._k = 0
        self._turns: list[tuple[float, float]] = []   # recent (room, floor) turn sizes
        self.version = 0                              # +1 every time the profile changes

    def update(self, bev, valid, grid, wheel: float, speed: float, room_turn: float | None = None):
        """room_turn: the turn seen in the room (RoomTurn). Used instead of the floor's while
        the two agree plausibly over the last turns: the room the same or up to 2x more (the
        floor reads too little on a shiny board). A room that does not turn with the car (a
        flat backdrop, a wall right ahead) sees far less: then the floor is used."""
        m = self.ego.update(bev, valid, grid)
        if room_turn is not None and m.ok and abs(m.dtheta) > 0.01:
            self._turns = (self._turns + [(abs(room_turn), abs(m.dtheta))])[-50:]
        if room_turn is not None and m.ok and len(self._turns) >= 10:
            r = np.array(self._turns)
            if 0.9 <= r[:, 0].sum() / max(r[:, 1].sum(), 1e-9) <= 2.0:
                m = Motion(m.ds, room_turn, True)
        self.mot.append(m)
        self.cmd.append((float(wheel), float(speed)))
        self.cmd, self.mot = self.cmd[-self.n_hist:], self.mot[-self.n_hist:]
        self._k += 1
        if self._k % int(self.fps) == 0:          # re-estimate once a second
            self._estimate()

    def _series(self, lag: int):
        """Commands shifted by `lag` frames, aligned with the motion they caused."""
        n = len(self.mot)
        if n <= lag + 5:
            return None
        cmd = np.array(self.cmd[: n - lag])
        mot = self.mot[lag:]
        ok = np.array([m.ok for m in mot])
        ds = np.array([m.ds for m in mot])
        dth = np.array([m.dtheta for m in mot])
        return cmd[:, 0], cmd[:, 1], ds, dth, ok

    def _estimate(self):
        p, f = self.profile, self.fps
        # 1. Latency: the lag at which commanded speed best matches measured speed.
        best, best_lag = -1.0, None
        for lag in range(0, int(0.8 * f) + 1):
            s = self._series(lag)
            if s is None:
                break
            _, spd, ds, _, ok = s
            if ok.sum() < self.min_samples or np.std(spd[ok]) < 3:
                continue
            r = np.corrcoef(spd[ok], ds[ok])[0, 1]
            if r > best:
                best, best_lag = r, lag
        lag_found = best_lag is not None and best >= 0.5
        if not lag_found:                     # speed hardly changed: keep the latency we have
            best_lag = int(round(p.latency_s * f))
        s = self._series(best_lag)
        if s is None:
            return
        wheel, spd, ds, dth, ok = s
        # Steady stretches only: the command has not changed for a while, so the motor
        # and the steering have settled.
        def steady(x, frames, tol):
            out = np.zeros(len(x), bool)
            for i in range(frames, len(x)):
                out[i] = np.ptp(x[i - frames:i + 1]) <= tol
            return out

        v = ds * f
        m_spd = ok & steady(spd, int(0.2 * f), 5.0) & (spd > 10) & (v > 0.02)
        m_whl = ok & steady(wheel, int(0.2 * f), 3.0) & (ds > 0.004)
        def blend(old, new, n):
            """Weight the new measurement by how much it rests on vs the saved profile."""
            w = n / (n + self.prior.samples) if self.prior.samples else 1.0
            return (1 - w) * old + w * new

        n_spd, n_whl = int(m_spd.sum()), int(m_whl.sum())
        learned = 0
        if n_spd >= self.min_samples:
            p.mps_per_pct = blend(self.prior.mps_per_pct, float(np.median(v[m_spd] / spd[m_spd])), n_spd)
            if lag_found:
                p.latency_s = blend(self.prior.latency_s, best_lag / f, n_spd)
            learned = n_spd
        # Curvature vs Wheel %: kappa = a * (wheel - 50) + b, robust (drop the worst 20%).
        # Needs real steering variety (a gentle track does not show how sharp the car turns).
        x, y = wheel[m_whl] - 50, dth[m_whl] / np.maximum(ds[m_whl], 1e-6)
        if n_whl >= self.min_samples and np.ptp(x) > 25:
            a, b = np.polyfit(x, y, 1)
            r = np.abs(y - (a * x + b))
            keep = r <= np.percentile(r, 80)
            if keep.sum() >= 10:
                a, b = np.polyfit(x[keep], y[keep], 1)
            if a > 0:
                trim = float(-b / a)
                a_r = a_l = None
                # Each side on its own (the real car turns far wider to the left): a line
                # through the straight-ahead point, one per side, when both were driven.
                xs = x - trim
                for sign in (1, -1):
                    m = sign * xs > 5
                    if m.sum() >= 15 and np.ptp(xs[m]) > 12:
                        xm, ym = xs[m], y[m]
                        a_s = float(xm @ ym / (xm @ xm))
                        r = np.abs(ym - a_s * xm)
                        k = r <= np.percentile(r, 80)
                        a_s = float(xm[k] @ ym[k] / (xm[k] @ xm[k]))
                        if a_s > 0:
                            a_r, a_l = (a_s, a_l) if sign > 0 else (a_r, a_s)
                # A side not driven enough to measure keeps what was known of it (another side's
                # number would be wrong for this car); neither side: one line for both.
                if a_r is None and a_l is None:
                    a_r = a_l = float(a)
                a_r = self.prior.curv_per_pct if a_r is None else a_r
                a_l = self.prior.curv_left if a_l is None else a_l
                p.curv_per_pct = blend(self.prior.curv_per_pct, a_r, n_whl)
                p.curv_per_pct_left = blend(self.prior.curv_left, a_l, n_whl)
                p.steer_trim = blend(self.prior.steer_trim, trim, n_whl)
                learned = max(learned, n_whl)
        # The measured steering table, per 5 % of Wheel (needs no straight-line shape).
        # (Self-driving never holds the Wheel still for long: a looser "steady" than for the line.)
        m_tab = ok & steady(wheel, max(2, int(0.12 * f)), 6.0) & (ds > 0.003)
        if m_tab.sum() >= self.min_samples:
            table = steer_table(wheel[m_tab] - 50, dth[m_tab] / np.maximum(ds[m_tab], 1e-6),
                                prior=self.prior, line=p)
            if table is not None:
                p.steer_table = table
                learned = max(learned, n_whl)
        if learned:
            p.samples = self.prior.samples + learned
            self.version += 1

    def learned(self) -> bool:
        return self.profile.samples > self.prior.samples
