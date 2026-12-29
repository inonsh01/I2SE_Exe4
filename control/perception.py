"""Perception: translate a camera frame into track data (the "track state").

Pipeline (per frame):
  1. Bird's-eye view (BEV): un-warp the floor in front of the car into a
     top-down grid in meters, using the camera model. Dashes get a constant
     size and the road edges become parallel - much easier to reason about.
  2. Road model (FR-P14, no hard-coded colors): the road color and whether
     the markings are brighter or darker than the road. A candidate model is
     taken from the floor right in front of the car, but it is accepted only
     after it produced a confident dashed line in a few frames in a row - so
     frames where the car is held by hand or is off the track are ignored.
     If the dashed line is lost for a while, new candidates are tried again.
  3. Road mask: pixels that look like the road.
  4. Dashes: local-contrast blobs (top-hat / black-hat, so uneven lighting
     does not matter) that are elongated, dash-sized, about as strong as the
     dashes seen before, and surrounded by the car's own road. Edge lines and
     curbs fail this test (too long / touch the outside), and so does
     everything off the track. Works for bright-on-dark and dark-on-bright
     lines alike (FR-P1, FR-P6).
  5. Reference line: a robust (RANSAC) curve through the dash centers. A dash
     supports a curve only if it also points along it, so arrow / chevron
     markings next to the line cannot pull it away. Smoothed over time
     (FR-P2, FR-P7).
  6. Edges: scan sideways from the line to the first non-road, non-dash pixel
     (FR-P3). If the dashes are not reliable, the line falls back to the
     middle between the edges (FR-P13).
  7. Every output carries a confidence 0-1 (FR-P9).

Ground coordinates (meters, relative to the camera, on the floor):
  X = right, Y = forward.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera_model import CameraModel, CameraModelParams


@dataclass
class PerceptionConfig:
    camera: CameraModelParams = field(default_factory=CameraModelParams)
    # Bird's-eye view window and resolution.
    bev_x_m: tuple = (-0.35, 0.35)
    bev_y_m: tuple = (0.06, 0.80)
    bev_res_m: float = 0.002
    # Road model (self-calibration).
    calib_frames: int = 4           # frames (out of the last calib_window) with a clear dash line:
    calib_window: int = 8
    calib_min_conf: float = 0.6     # confident,
    calib_min_conf_strong: float = 0.45  # (less needed for very clear paint: contrast >= 2x the minimum)
    calib_min_contrast: float = 60.0  # high contrast (track paint; floor grain/specks are ~20-40),
    calib_min_dashes: int = 4       # dashes needed to decide that a dashed line exists ...
    calib_min_dashes_clear: int = 3  # ... or this many when the line is very clear (long dashes and
    calib_clear_conf: float = 0.75  #     gaps leave only 3 in view): contrast >= 2x the minimum and
                                    #     a line shape at least this good
    # Off by default (finds tracks where there are none). For a car that a person puts on the road: a long row
    # of dashes counts at a lower contrast too, as when lamps shine on the paint.
    calib_many_dashes: int | None = None
    calib_many_contrast: float = 42.0
    calib_many_conf: float = 0.5
    calib_max_jump_m: float = 0.03  # and not jumping between frames
    calib_max_spread: float = 15.0  # the floor sample must be this uniform (Lab units)
    road_tol_min: float = 18.0      # Lab color distance
    road_tol_max: float = 45.0
    road_l_weight: float = 0.5      # brightness counts less than color (shadows, vignetting)
    view_edge_unknown: bool = False  # True: the edge of the camera's view is not a road edge
                                     # (real car: a "fake border"; worse in the simulator)
    road_adapt_rate: float = 0.02
    recalib_after: int = 40         # frames without a dash line before new road models are tried
    # Markings: local contrast against the surroundings (0-255 brightness units).
    mark_kernel_m: float = 0.03     # wider than any dash, so the dash stands out of its background
    contrast_min: float = 18.0
    color_contrast_gain: float = 1.0  # also detect markings that differ in COLOR, not brightness (0 = off)
    contrast_rel: float = 0.5       # a dash must be at least this fraction as strong as recent dashes
    # Dash shape (meters) and "surrounded by road" test.
    dash_len_m: tuple = (0.008, 0.10)
    dash_width_max_m: float = 0.02
    dash_min_elong: float = 1.6     # length / width
    dash_ring_m: float = 0.008
    dash_ring_road_frac: float = 0.6
    dash_max_y_m: float = 0.55      # farther dashes are too blurry to trust
    # Line fit.
    ransac_iters: int = 80
    inlier_m: float = 0.02
    max_curv: float = 8.0           # 1/m: sharper than any real bend (radius 12 cm)
    max_angle_deg: float = 30.0     # dash direction vs line direction
    orient_max_y_m: float = 0.25    # ... checked only this close (farther dashes are smeared)
    min_dashes: int = 3
    # Path mode: the line as a chain of dashes that may turn any way (sharp bends),
    # instead of one X(Y) curve.
    path_mode: bool = True
    path_step_m: tuple = (0.015, 0.13)   # distance between consecutive dashes in a chain
    path_max_turn_deg: float = 50.0      # direction change allowed from one dash to the next
    # No bend in the chain tighter than this (0 = no limit): turning X deg needs a step of at
    # least X rad x this. Course 3: where the inner road's dashed line curves next to the
    # car's own, the chain kinked across onto it in a 2-3 cm step (a ~2.5 cm radius - no road
    # bends like that) and the car followed it into the inner lane (20261229_141836).
    path_min_radius_m: float = 0.0
    path_seed_max_y_m: float = 0.35      # a chain starts at a dash this close to the car
    path_back_max_m: float = 0.30        # extend the chain back toward the car at most this much
    # A regular dash pattern (equal spacing) is strong evidence of a real dashed
    # line even at low contrast; floor specks are not regular.
    pattern_min: float = 0.7
    pattern_min_dashes: int = 4
    streak_bin_m: float = 0.02      # sampling step along a long streak that extends the line
    # Weak dash evidence, usable only inside a dash chain (path mode): round blobs
    # (small square dashes blurred) and pieces of streaks (close dashes blurred
    # together) that have road on both sides.
    weak_min_elong: float = 1.0
    weak_weight: float = 0.5        # a weak point counts this much toward the chain's confidence
    # Walls: long thin markings (border lines). On a drawn course the floor outside the
    # border is the same color as the road, so only the line itself separates them.
    wall_min_len_m: float = 0.12    # longer than any dash
    wall_line_gap_m: float = 0.025  # a long marking this close to the followed line is the line (blurred dashes)
    hole_max_m: float = 0.05        # holes in the road smaller than this are filled (specks, missed dashes)
    # Border mode: a course without a dashed center line. If no dashed line calibrates for
    # border_after frames, a road model is also accepted when the floor in front of the car
    # is road and a border is seen beside it (on both sides: at a plausible, steady road
    # width), in calib_frames of the last calib_window frames.
    border_after: int = 12
    border_half_m: tuple = (0.04, 0.25)
    border_min_conf: float = 0.6     # edge fit confidence, each side
    border_max_taper: float = 0.35   # half width at 10 vs 20 cm ahead: at most this different (relative)
    border_near_m: float = 0.22      # look for borders only this close (farther, a bend crosses straight ahead)
    border_exit_frames: int = 8      # a dashed line seen this many frames in a row ends border mode
    # A center line has the car's road on both sides; a border (or pieces of one) does not.
    inside_side_m: float = 0.025     # look this far to each side of the line
    inside_min: float = 0.6          # share of the line's near part with road on both sides
    # Drivable map for the planner.
    car_half_width_m: float = 0.025
    room_turn: bool = True           # measure turning from the room above the horizon (car_model.RoomTurn)
    # Checkered start line: squares of plain black / white (no color), side 1-5 cm,
    # at least 3 of them close together. Counts as road.
    start_chroma_max: float = 25.0      # |a, b| distance from grey (Lab, 0-255 scale)
    start_bright_L: float = 150.0
    start_dark_L: float = 80.0
    start_sq_min_m: float = 0.01
    start_sq_max_m: float = 0.05
    start_min_squares: int = 4
    start_max_y_m: float = 0.35         # farther rows are smeared in the bird's-eye view
    solid_duty: float = 0.85        # painted fraction above which a "dash chain" is a solid line
    solid_check_max_y_m: float = 0.30
    solid_check_min_m: float = 0.08
    prior_gate_m: float = 0.04      # a new line far from the previous one needs strong evidence
    # Two dashed lines in view, a lane apart (course 3: the road coming back runs alongside).
    # With the road's width known, a line in the car's own lane (near part within
    # own_lane_frac x width of straight ahead) wins over one off to the side (more than
    # other_lane_frac x width), unless that one is much stronger (own_lane_min_share of its
    # score). Coming out of a corner, the previous line (which the choice favours) can sit
    # nearer the other lane's line: the car then followed it into the other lane
    # (20261229_134903). None = off.
    lane_width_m: float | None = None
    own_lane_frac: float = 0.4
    other_lane_frac: float = 0.75
    own_lane_min_share: float = 0.3
    own_lane_y_m: float = 0.12      # where across-the-view offsets are compared
    smooth_alpha: float = 0.5       # weight of the new measurement
    hold_frames: int = 8            # keep the last line this long when it disappears
    lookahead_m: float = 0.30       # where curvature is reported


@dataclass
class RoadModel:
    lab: np.ndarray                 # road color (OpenCV 8-bit Lab)
    tol: float                      # max color distance to count as road
    bright_marks: bool              # markings brighter than the road?


@dataclass
class TrackState:
    line_poly: np.ndarray | None     # X(Y) polynomial (np.polyval order), None if unknown
    line_conf: float
    line_source: str                 # "dashes" | "edges" | "hold" | "none"
    left_edge_poly: np.ndarray | None
    right_edge_poly: np.ndarray | None
    left_conf: float
    right_conf: float
    road_visible: bool
    road_conf: float
    center_line: bool = True         # the course has a dashed center line (False: border mode)
    room_turn: float | None = None   # the car's turn since the last frame, seen in the room (rad, + = right)
    start_line: bool = False         # a checkered start line is seen ahead
    start_conf: float = 0.0
    start_dist_m: float = float("nan")   # how far ahead (Y) its nearest part is
    dashes: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    y_max_m: float = 0.0             # how far ahead the line is supported by data
    path: np.ndarray | None = None   # (N, 2) X,Y points along the line, near -> far, 1 cm apart (path mode)
    path_len_m: float = 0.0          # length of the path supported by dashes
    # Drivable road in the bird's-eye view (True = road with a margin for the car's
    # half width; dashes count as road). bev_grid = (x0, y0, res): col = (X - x0) / res,
    # row = (y0 - Y) / res. valid = pixels the camera actually sees.
    drivable: np.ndarray | None = None
    bev_valid: np.ndarray | None = None
    bev_grid: tuple | None = None
    debug: dict = field(default_factory=dict)

    def has_line(self) -> bool:
        return self.line_poly is not None or (self.path is not None and len(self.path) >= 2)

    def line_x(self, y_m: float) -> float:
        return float(np.polyval(self.line_poly, y_m)) if self.line_poly is not None else float("nan")

    def offset_m(self, y_m: float = 0.0) -> float:
        """Car lateral position relative to the line at distance y (+ = car is right of the line)."""
        return -self.line_x(y_m)

    def heading_err_rad(self, y_m: float = 0.0) -> float:
        """Car heading relative to the line direction (+ = car points to the right of the line)."""
        if self.line_poly is None:
            return float("nan")
        return -float(np.arctan(np.polyval(np.polyder(self.line_poly), y_m)))

    def curvature(self, y_m: float) -> float:
        """Line curvature 1/m at distance y (+ = bends right)."""
        if self.line_poly is None:
            return float("nan")
        d1 = np.polyval(np.polyder(self.line_poly), y_m)
        d2 = np.polyval(np.polyder(self.line_poly, 2), y_m) if len(self.line_poly) > 2 else 0.0
        return float(d2 / (1 + d1 ** 2) ** 1.5)


def _fit_poly(Y, X):
    """Least-squares X(Y), degree by how much data there is: a line, a bend (2),
    or an S-bend (3, needs many points over a long stretch). Always returned as
    4 coefficients. Also returns the rms distance across the line."""
    n, span = len(Y), float(np.ptp(Y))
    deg = 3 if (n >= 6 and span > 0.30) else 2 if (n >= 4 and span > 0.15) else 1
    poly = np.polyfit(Y, X, deg)
    t = np.polyval(np.polyder(poly), Y)
    rms = float(np.sqrt(np.mean(((np.polyval(poly, Y) - X) / np.sqrt(1 + t * t)) ** 2)))
    return np.pad(poly, (4 - len(poly), 0)), rms


def _poly_from_path(path):
    """X(Y) for the part of the path that moves away from the car (where X(Y) can
    describe it), or None if the path turns sideways right away."""
    dy = np.diff(path[:, 1])
    stop = np.nonzero(dy <= 0.002)[0]
    end = (stop[0] + 1) if len(stop) else len(path)
    seg = path[:end]
    if len(seg) < 4 or np.ptp(seg[:, 1]) < 0.05:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit_poly(seg[:, 1], seg[:, 0])[0]


def _anchor(det):
    """A point on the detected line ~15 cm ahead (to check it stays put between frames)."""
    if det.get("path") is not None:
        path = det["path"]["path"]
        i = int(np.argmin(np.abs(np.hypot(path[:, 0], path[:, 1]) - 0.15)))
        return path[i]
    return np.array([np.polyval(det["poly"], 0.15), 0.15])


class Perception:
    def __init__(self, config: PerceptionConfig | None = None):
        self.cfg = c = config or PerceptionConfig()
        self.cam = CameraModel(c.camera)
        from .car_model import RoomTurn
        self.room = RoomTurn(self.cam) if c.room_turn else None
        # BEV grid: row 0 = farthest, last row = nearest; column 0 = leftmost.
        self.xs = np.arange(c.bev_x_m[0], c.bev_x_m[1], c.bev_res_m)
        self.ys = np.arange(c.bev_y_m[1], c.bev_y_m[0], -c.bev_res_m)
        X, Y = np.meshgrid(self.xs, self.ys)
        u, v, vis = self.cam.ground_to_image(X, Y)
        self.map_u, self.map_v = u.astype(np.float32), v.astype(np.float32)
        self.valid = vis
        k = int(round(c.mark_kernel_m / c.bev_res_m)) | 1
        self._mark_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        # Away from the BEV border, where the contrast filter sees only real image.
        self._valid_inner = cv2.erode(vis.astype(np.uint8), self._mark_kernel).astype(bool)
        self._ring_px = max(2, int(round(c.dash_ring_m / c.bev_res_m)))
        r = 2 * self._ring_px + 1
        self._ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
        # Floor sample for a road-model candidate (right in front of the car).
        self._calib_patch = vis & (Y > 0.07) & (Y < 0.20) & (np.abs(X) < 0.06)
        # Where to look for the markings' polarity (wider: the car may be off-center).
        self._polarity_win = self._valid_inner & (Y < 0.35) & (np.abs(X) < 0.15)
        self._near = vis & (Y < 0.25) & (np.abs(X) < 0.10)
        self._front_patch = vis & (Y > 0.07) & (Y < 0.15) & (np.abs(X) < 0.03)   # right in front of the car
        # Depth blur: one image row covers this many meters of floor at distance Y.
        self._fx = self.cam.fx
        self.reset()

    def reset(self):
        if getattr(self, "room", None) is not None:
            self.room.reset()
        self.model: RoadModel | None = None
        self._calib_hits: list = []
        self._poly = None            # smoothed line, always 4 coefficients (degree <= 3)
        self._path = None            # last path (path mode)
        self._missing = 0
        self._no_dash = 0            # frames since the last confident dash line
        self._half_width = None      # learned road half-width (m)
        self._dash_peak = None       # typical contrast of real dashes
        self.border_mode = False     # calibrated from the borders: the course has no center line
        self._uncal = 0              # frames without a road model
        self._border_hits: list = []
        self._dash_run = 0           # frames in a row with a confident dashed line

    # -- helpers -------------------------------------------------------------

    def _col(self, x_m):
        return np.clip(np.round((x_m - self.xs[0]) / self.cfg.bev_res_m).astype(int), 0, len(self.xs) - 1)

    def _row(self, y_m):
        return np.clip(np.round((self.ys[0] - y_m) / self.cfg.bev_res_m).astype(int), 0, len(self.ys) - 1)

    def _road_dist(self, labf, road_lab):
        d = labf - road_lab
        d[..., 0] *= self.cfg.road_l_weight
        return np.sqrt((d * d).sum(axis=-1))

    def _color_contrast(self, cache):
        """How much each pixel's color (a, b in Lab) differs from its surroundings,
        for markings as bright as the road but of another color (e.g. green on pink)."""
        if "color" not in cache:
            acc = np.zeros(cache["ab"].shape[:2], np.float32)
            for ch in range(2):
                x = np.ascontiguousarray(cache["ab"][..., ch])
                dev = (cv2.morphologyEx(x, cv2.MORPH_TOPHAT, self._mark_kernel).astype(np.float32)
                       + cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, self._mark_kernel))
                acc += dev * dev
            col = np.sqrt(acc) * self.cfg.color_contrast_gain
            cache["color"] = np.clip(col, 0, 255).astype(np.uint8)
        return cache["color"]

    def _contrast(self, L, bright, cache):
        if bright not in cache:
            op = cv2.MORPH_TOPHAT if bright else cv2.MORPH_BLACKHAT
            con = cv2.morphologyEx(L, op, self._mark_kernel)
            if self.cfg.color_contrast_gain > 0 and "ab" in cache:
                con = np.maximum(con, self._color_contrast(cache))
            con[~self._valid_inner] = 0
            cache[bright] = con
        return cache[bright]

    def _candidate_model(self, labf, L, cache):
        """A road model guessed from the floor right in front of the car (or None)."""
        c = self.cfg
        s = labf[self._calib_patch]
        if len(s) < 50:
            return None
        med = np.median(s, axis=0)
        d = s - med
        d[:, 0] *= c.road_l_weight
        spread = float(np.median(np.sqrt((d * d).sum(axis=1))))
        if spread > c.calib_max_spread:
            return None
        bright = (np.percentile(self._contrast(L, True, cache)[self._polarity_win], 99.5)
                  > np.percentile(self._contrast(L, False, cache)[self._polarity_win], 99.5))
        return RoadModel(med, float(np.clip(4.0 * spread, c.road_tol_min, c.road_tol_max)), bool(bright))

    def _fit_line(self, pts, dirs, elong, prior):
        """Robust fit X(Y) through dash centers. Returns (poly, inlier_mask, rms).

        A dash supports a curve when it is close to it AND (if clearly
        elongated) points along it. Near dashes count more (sharper, more
        important). Candidates far from the previous line are penalized, so a
        few stray blobs cannot make the line jump."""
        c = self.cfg
        n = len(pts)
        if n < c.min_dashes:
            return None, None, None
        rng = np.random.default_rng(0)
        X, Y = pts[:, 0], pts[:, 1]
        weight = 1.0 / (1.0 + Y / 0.2)
        sin_max = np.sin(np.radians(c.max_angle_deg))
        # Direction is trusted only for clearly elongated, near dashes (far ones are
        # smeared along the viewing direction, which says nothing about the line).
        oriented = (elong >= 2.0) & (Y < c.orient_max_y_m)

        def support(poly):
            t = np.polyval(np.polyder(poly), Y)
            norm = np.sqrt(1 + t * t)
            res = np.abs(np.polyval(poly, Y) - X) / norm      # ~distance across the line
            sin = np.abs(t * dirs[:, 1] - dirs[:, 0]) / norm
            return (res < c.inlier_m) & (~oriented | (sin < sin_max)), res

        best, best_key = None, None
        own, own_key, best_x = None, None, 0.0
        for it in range(c.ransac_iters):
            # Alternate straight lines (2 dashes) and curves (3 dashes). Three points
            # always fit some curve exactly, so on a tie the straight line wins.
            k = 2 if it % 2 == 0 else 3
            idx = rng.choice(n, k, replace=False)
            if np.ptp(Y[idx]) < 0.01 or np.hypot(np.ptp(X[idx]), np.ptp(Y[idx])) < 0.02 * k:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                poly = np.polyfit(Y[idx], X[idx], k - 1)
            if k == 3 and abs(2 * poly[0]) > c.max_curv:
                continue
            inl, res = support(poly)
            score = float(weight[inl].sum()) * (1.0 if k == 2 else 0.9)
            if prior is not None:
                dev = abs(np.polyval(poly, 0.15) - np.polyval(prior, 0.15))
                if dev > c.prior_gate_m:
                    score *= 0.5
            key = (score, -res[inl].mean() if inl.any() else 0)
            x_near = float(np.polyval(poly, c.own_lane_y_m))
            if best_key is None or key > best_key:
                best, best_key, best_x = inl, key, x_near
            if c.lane_width_m and abs(x_near) < c.own_lane_frac * c.lane_width_m and inl.sum() >= c.min_dashes \
                    and (own_key is None or key > own_key):
                own, own_key = inl, key
        if self._prefer_own_lane(best_x, best_key, own_key):
            best = own
        if best is None or best.sum() < c.min_dashes:
            return None, None, None
        poly, rms = _fit_poly(Y[best], X[best])
        return poly, best, rms

    def _prefer_own_lane(self, best_x, best_key, own_key) -> bool:
        """Take the best line in the car's own lane instead of the best line overall?"""
        c = self.cfg
        return bool(c.lane_width_m and own_key is not None and best_key is not None
                    and abs(best_x) > c.other_lane_frac * c.lane_width_m
                    and own_key[0] >= c.own_lane_min_share * best_key[0])

    @staticmethod
    def _x_at(P: np.ndarray, y: float) -> float:
        """A chain's offset across the view (X) where it is y ahead: at its nearest point
        if it starts farther ahead, extended straight back along its first step."""
        if len(P) == 1 or P[0, 1] <= y:
            i = int(np.argmin(np.abs(P[:, 1] - y)))
            return float(P[i, 0])
        d = P[1] - P[0]
        if abs(d[1]) < 1e-6:
            return float(P[0, 0])
        return float(P[0, 0] + (y - P[0, 1]) * d[0] / d[1])

    def _fit_path(self, pts, dirs, elongs, prior_path, strong=None):
        """Chain dashes into a path: start at a dash near the car, repeatedly step to
        the next dash ahead (close, small turn, dash pointing along the step).
        Returns dict(path, idx, conf, pattern, length) or None."""
        c = self.cfg
        n = len(pts)
        if n < c.min_dashes:
            return None
        if strong is None:
            strong = np.ones(n, bool)
        oriented = (elongs >= 2.0) & (pts[:, 1] < c.orient_max_y_m)
        cos_turn = np.cos(np.radians(c.path_max_turn_deg))
        sin_axis = np.sin(np.radians(c.max_angle_deg))
        order = np.argsort(np.hypot(pts[:, 0], pts[:, 1]))
        seeds = [int(i) for i in order if pts[i, 1] < c.path_seed_max_y_m][:5]
        if prior_path is not None and len(prior_path):
            seeds.sort(key=lambda i: float(np.min(np.hypot(*(prior_path - pts[i]).T))))
        best, best_score = None, -1.0
        own, own_score, best_x = None, None, 0.0
        for sd in seeds:
            p = pts[sd]
            d = dirs[sd].copy() if oriented[sd] else p / max(np.hypot(*p), 1e-6)
            if d @ p < 0:
                d = -d                                    # point away from the car
            chain, used = [sd], np.zeros(n, bool)
            used[sd] = True
            while True:
                v = pts - p
                L = np.hypot(v[:, 0], v[:, 1])
                u = v / np.maximum(L, 1e-9)[:, None]
                cosang = u @ d
                axis_sin = np.abs(u[:, 0] * dirs[:, 1] - u[:, 1] * dirs[:, 0])
                turn_ok = cosang > cos_turn
                if c.path_min_radius_m > 0:
                    turn_ok &= cosang > np.cos(np.minimum(L / c.path_min_radius_m, np.pi))
                ok = ((L > c.path_step_m[0]) & (L < c.path_step_m[1]) & turn_ok
                      & (~oriented | (axis_sin < sin_axis)) & ~used)
                if not ok.any():
                    break
                cost = np.where(ok, L * (1 + 3 * (1 - cosang)), np.inf)
                j = int(np.argmin(cost))
                dn = u[j]
                if oriented[j]:
                    dj = dirs[j] if dirs[j] @ dn >= 0 else -dirs[j]
                    dn = (dn + dj) / max(np.hypot(*(dn + dj)), 1e-9)
                d, p = dn, pts[j]
                chain.append(j)
                used[j] = True
            if len(chain) < c.min_dashes or not strong[chain].any():
                continue
            wts = np.where(strong[chain], 1.0, c.weak_weight)
            score = float((wts / (1.0 + pts[chain, 1] / 0.2)).sum())
            if prior_path is not None and len(prior_path):
                if np.min(np.hypot(*(prior_path - pts[chain[0]]).T)) > c.prior_gate_m:
                    score *= 0.5
            x_near = self._x_at(pts[chain], c.own_lane_y_m)
            if score > best_score:
                best, best_score, best_x = chain, score, x_near
            if c.lane_width_m and abs(x_near) < c.own_lane_frac * c.lane_width_m and (own_score is None or score > own_score):
                own, own_score = chain, score
        if self._prefer_own_lane(best_x, (best_score,), None if own_score is None else (own_score,)):
            best = own
        if best is None:
            return None

        P = pts[best]
        seg = np.hypot(*np.diff(P, axis=0).T)
        sarc = np.concatenate([[0.0], np.cumsum(seg)])
        total, k = float(sarc[-1]), len(P)
        deg = 1 if k <= 2 else 2 if (k < 5 or total < 0.15) else 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            px, py = np.polyfit(sarc, P[:, 0], deg), np.polyfit(sarc, P[:, 1], deg)
        rms = float(np.sqrt(np.mean((np.polyval(px, sarc) - P[:, 0]) ** 2 + (np.polyval(py, sarc) - P[:, 1]) ** 2)))
        ss = np.arange(0.0, total + 1e-9, 0.01)
        smooth = np.stack([np.polyval(px, ss), np.polyval(py, ss)], axis=1)
        # Extend back toward the car along the starting direction.
        t0 = np.array([np.polyval(np.polyder(px), 0.0), np.polyval(np.polyder(py), 0.0)])
        t0 /= max(np.hypot(*t0), 1e-9)
        back = []
        for b in np.arange(0.01, c.path_back_max_m + 1e-9, 0.01):
            q = smooth[0] - b * t0
            if q[1] < 0.0:
                break
            back.append(q)
        path = np.vstack([np.array(back[::-1]).reshape(-1, 2), smooth])

        # Dash pattern: equal spacing between the real dashes (a missed dash doubles one step).
        st = strong[np.array(best)]
        pattern = 0.0
        if st.sum() >= c.pattern_min_dashes:
            sg = np.diff(sarc[st])
            med = float(np.median(sg))
            mult = np.clip(np.round(sg / med), 1, 3)
            resid = sg / (mult * med) - 1
            pattern = float(np.exp(-(np.std(resid) / 0.15) ** 2))
        k_eff = float(st.sum() + c.weak_weight * (~st).sum())
        conf = min(1.0, k_eff / 4) * float(np.exp(-rms / 0.015)) * min(1.0, total / 0.20)
        return dict(path=path, idx=np.array(best), conf=conf, pattern=pattern, length=total, rms=rms)

    def _is_solid(self, poly, pts, mask):
        """Is the marking along the fitted line (near part, where dashes are sharp)
        continuous? A dashed line is painted only about half of its length."""
        c = self.cfg
        y0, y1 = max(pts[:, 1].min(), self.ys[-1]), min(pts[:, 1].max(), c.solid_check_max_y_m)
        if y1 - y0 < c.solid_check_min_m:
            return False
        ys = np.arange(y0, y1, c.bev_res_m)
        cols, rows = self._col(np.polyval(poly, ys)), self._row(ys)
        on = mask[rows, cols] | mask[rows, np.maximum(cols - 1, 0)] | mask[rows, np.minimum(cols + 1, mask.shape[1] - 1)]
        return float(on.mean()) > c.solid_duty

    def _path_is_solid(self, path, con, idx, all_pts, all_peaks) -> bool:
        """Is the marking under the path's near part (where dashes are sharp) continuous?"""
        c = self.cfg
        if path is None or len(path) < 2 or idx is None or not len(idx):
            return False
        pk = float(np.median(all_peaks[idx]))
        mask = con >= 0.5 * pk
        seg = np.hypot(*np.diff(path, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        u = np.arange(0.0, s[-1], c.bev_res_m)
        xs, ys = np.interp(u, s, path[:, 0]), np.interp(u, s, path[:, 1])
        near = (ys <= c.solid_check_max_y_m) & (ys >= self.ys[-1])
        if near.sum() * c.bev_res_m < c.solid_check_min_m:
            return False
        cols, rows = self._col(xs[near]), self._row(ys[near])
        Wd = mask.shape[1]
        on = mask[rows, cols] | mask[rows, np.maximum(cols - 1, 0)] | mask[rows, np.minimum(cols + 1, Wd - 1)]
        return float(on.mean()) > c.solid_duty

    def _line_conf(self, n_in, p, rms, poly, steep_penalty=True):
        """n_in dashes support the line; p = all supporting points (dashes + streak pieces)."""
        span = float(np.hypot(np.ptp(p[:, 0]), np.ptp(p[:, 1])))   # length of line covered by data
        # A line crossing in front of the car (> 45 deg) must be extrapolated a lot
        # to reach the car, and a sharp bend there is not captured by X(Y): trust it less.
        t = abs(float(np.polyval(np.polyder(poly), p[:, 1].mean())))
        steep = 1.0 if (t < 1 or not steep_penalty) else 1.0 / t
        return min(1.0, n_in / 4) * float(np.exp(-rms / 0.015)) * min(1.0, span / 0.20) * steep

    def _start_line(self, lab8, road):
        """Checkered start line in the bird's-eye view: plain (no color) bright or dark
        squares that are not road, about square, 1-5 cm, at least 3 close together.
        Returns (mask of the checkered area, number of squares, nearest Y in m,
        strict: both tones alternating side by side)."""
        if not hasattr(self, "_start_near"):
            self._start_near = (self.ys <= self.cfg.start_max_y_m)[:, None] & np.ones((1, len(self.xs)), bool)
        c = self.cfg
        res = c.bev_res_m
        a = lab8[..., 1].astype(np.int16) - 128
        b = lab8[..., 2].astype(np.int16) - 128
        grey = (np.abs(a) + np.abs(b)) < c.start_chroma_max
        L = lab8[..., 0]
        lo, hi = (c.start_sq_min_m / res) ** 2 * 0.5, (c.start_sq_max_m / res) ** 2 * 1.2
        squares = []
        for t_id, tone in enumerate(((L > c.start_bright_L), (L < c.start_dark_L))):
            m = (tone & grey & self.valid & ~road & self._start_near).astype(np.uint8)
            n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=4)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if not (lo <= area <= hi):
                    continue
                pts = cv2.findNonZero((lab[y:y + h, x:x + w] == i).astype(np.uint8))
                (_, _), (rw, rh), _ = cv2.minAreaRect(pts)        # squares may be turned
                if min(rw, rh) < 1 or max(rw, rh) > 2.5 * min(rw, rh) or area < 0.6 * rw * rh:
                    continue
                squares.append((cent[i], np.sqrt(area), i, lab, t_id))
        mask = np.zeros(road.shape, bool)
        if len(squares) < c.start_min_squares:
            return mask, 0, float("nan"), False
        cs = np.array([q[0] for q in squares])
        size = np.array([q[1] for q in squares])
        tone = np.array([q[4] for q in squares])
        d = np.hypot(*(cs[:, None, :] - cs[None, :, :]).transpose(2, 0, 1))
        sz = np.maximum(size[:, None], size[None, :])
        other = (tone[:, None] != tone[None, :])
        # A checker: every square has a square of its own tone right across a corner
        # (diagonal, ~1.4 sides away). Stripes (curbs) and dashes have their same-tone
        # neighbours side by side, 2 or more sides away. One tone is enough: on a
        # white road the white squares are road, only the black ones stand out.
        corner_same = ((d > 1.1 * sz) & (d < 1.75 * sz) & ~other).any(1)
        keep = [q for q, k in zip(squares, corner_same) if k]
        if len(keep) < c.start_min_squares:
            return mask, 0, float("nan"), False
        # Stricter: both tones, each next to the other tone side by side. Only such a
        # line may be added to the drivable map (a false one would turn floor into road).
        side_other = ((d < 1.6 * sz) & other).any(1)
        both = sum(1 for q, k in zip(squares, corner_same & side_other) if k) >= c.start_min_squares \
            and len({q[4] for q, k in zip(squares, corner_same & side_other) if k}) == 2
        for _, _, i, lab, _ in keep:
            mask |= lab == i
        pts = cv2.findNonZero(mask.astype(np.uint8))
        hull = cv2.convexHull(pts)
        filled = np.zeros(road.shape, np.uint8)
        cv2.fillConvexPoly(filled, hull, 1)
        k = int(np.median([q[1] for q in keep]) / 2) | 1
        filled = cv2.dilate(filled, np.ones((k, k), np.uint8)).astype(bool) & self.valid
        y_near = float(self.ys[np.nonzero(filled.any(1))[0].max()])
        return filled, len(keep), y_near, both

    def _walls(self, marks, prior):
        """Long markings that are not the followed line: border lines (a wall mask)."""
        c = self.cfg
        res = c.bev_res_m
        n, lab, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
        diag = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * res
        long_ = np.nonzero(diag >= c.wall_min_len_m)[0]
        long_ = long_[long_ > 0]
        if not len(long_):
            return np.zeros(marks.shape, bool)
        near_line = np.zeros(marks.shape, np.uint8)
        lines = []
        if prior is not None:
            ys = np.arange(c.bev_y_m[0], c.bev_y_m[1], 0.01)
            lines.append(np.stack([np.polyval(prior, ys), ys], axis=1))
        if self._path is not None and len(self._path) >= 2:
            lines.append(self._path)
        for ln in lines:
            pts = np.stack([(ln[:, 0] - self.xs[0]) / res, (self.ys[0] - ln[:, 1]) / res], axis=1)
            cv2.polylines(near_line, [np.round(pts).astype(np.int32)], False, 1,
                          2 * int(round(c.wall_line_gap_m / res)) + 1)
        walls = np.zeros(marks.shape, bool)
        for i in long_:
            comp = lab == i
            if lines and near_line[comp].mean() > 0.5:
                continue                     # the followed (dashed) line, blurred together far ahead
            walls |= comp
        return cv2.dilate(walls.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    def _detect(self, model, labf, L, cache, prior, use_walls=True):
        """Road mask + dashes + dash line for one road model."""
        c = self.cfg
        res = c.bev_res_m
        road = (self._road_dist(labf, model.lab) < model.tol) & self.valid
        road = cv2.morphologyEx(road.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)

        # The car's road: road regions on both sides of the line we are tracking (or,
        # with no line yet, right in front of the car). Dashes must sit inside THIS
        # road. Seeding from the line, not the car, matters on the white board: past
        # an edge line the floor is just as white, and must not count as the road.
        # Marking candidates: local contrast in the markings' polarity.
        con = self._contrast(L, model.bright_marks, cache)
        peak_min = c.contrast_min if self._dash_peak is None else max(c.contrast_min, c.contrast_rel * self._dash_peak)
        walls = (self._walls((con >= max(c.contrast_min, 0.5 * peak_min)) & self.valid, prior)
                 if use_walls else np.zeros(con.shape, bool))
        nr, rlab = cv2.connectedComponents((road & ~walls).astype(np.uint8), connectivity=4)
        # Seeded from the floor right in front of the car: the car is on its road. (Seeding
        # from the followed line would also take in the far side of a border mistaken for it.)
        seed = rlab[self._front_patch]
        ids, counts = np.unique(seed[seed > 0], return_counts=True)
        keep = ids[counts >= 20]
        if not len(keep) and prior is not None:
            ys_s = np.arange(0.08, 0.22, 0.01)
            rows, cols = self._row(ys_s), self._col(np.polyval(prior, ys_s))
            off = int(round(0.012 / res))
            seed = np.concatenate([rlab[rows, np.clip(cols + o, 0, rlab.shape[1] - 1)] for o in (-off, off)])
            ids, counts = np.unique(seed[seed > 0], return_counts=True)
            keep = ids[counts >= 3]
        car_road = np.isin(rlab, keep) if len(keep) else road & ~walls

        mask = (con >= max(c.contrast_min, 0.5 * peak_min)).astype(np.uint8)
        mask[: self._row(c.dash_max_y_m + 0.05)] = 0
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)

        min_area = (c.dash_len_m[0] * 0.002) / res ** 2
        H, W = mask.shape
        pad = self._ring_px + 1
        pts, dirs, elongs, peaks, ids_ok, rejected, streak, weak = [], [], [], [], [], [], [], []
        for i in range(1, n):
            x0, y0, w, h, area = stats[i]
            cx, cy = cents[i]
            xm, ym = self.xs[0] + cx * res, self.ys[0] - cy * res
            if area < min_area:
                rejected.append((xm, ym, "size"))
                continue
            # One image row covers ~Y^2/(h*f) meters of floor: far dashes look longer.
            smear = 2 * ym ** 2 / (c.camera.height_m * self._fx)
            len_max = c.dash_len_m[1] + smear
            xa, ya, xb, yb = max(0, x0 - pad), max(0, y0 - pad), min(W, x0 + w + pad), min(H, y0 + h + pad)
            comp = (labels[ya:yb, xa:xb] == i)
            m = cv2.moments(comp.astype(np.uint8), binaryImage=True)
            cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / max(m["m00"], 1)
            ev, evec = np.linalg.eigh(cov)
            width_m = np.sqrt(12 * max(ev[0], 0)) * res
            length_m = max(np.sqrt(12 * max(ev[1], 0)) * res, res)
            elong = length_m / max(width_m, res)
            d = evec[:, 1]                       # major axis, BEV pixels (col, row)
            d = np.array([d[0], -d[1]])          # -> ground (X, Y)
            if length_m > len_max and width_m <= c.dash_width_max_m and abs(d[1]) > 0.7:
                # A long thin streak, e.g. far dashes blurred together. Never a dash by
                # itself, but it may extend a line found from the near dashes (below).
                yy, xx = np.nonzero(comp)
                gx, gy = self.xs[0] + (xa + xx) * res, self.ys[0] - (ya + yy) * res
                ok = gy <= c.dash_max_y_m
                b = np.floor(gy[ok] / c.streak_bin_m)
                nrm = np.array([d[1], -d[0]]) if d[1] >= 0 else np.array([-d[1], d[0]])
                side = width_m / 2 + c.dash_ring_m
                for bb in np.unique(b):
                    q = np.array([gx[ok][b == bb].mean(), gy[ok][b == bb].mean()])
                    streak.append(tuple(q))
                    l, r = q - side * nrm, q + side * nrm
                    if (car_road[self._row(l[1]), self._col(np.array(l[0]))]
                            and car_road[self._row(r[1]), self._col(np.array(r[0]))]):
                        weak.append((q[0], q[1], d[0] if d[1] >= 0 else -d[0], abs(d[1]),
                                     3.0, float(con[ya:yb, xa:xb][comp].max())))
                rejected.append((xm, ym, "streak"))
                continue
            size_ok = (ym <= c.dash_max_y_m and c.dash_len_m[0] <= length_m <= len_max
                       and width_m <= c.dash_width_max_m)
            is_weak = size_ok and c.weak_min_elong <= elong < c.dash_min_elong
            if not size_ok or (elong < c.dash_min_elong and not is_weak):
                rejected.append((xm, ym, "shape"))
                continue
            peak = float(con[ya:yb, xa:xb][comp].max())
            if peak < peak_min:
                rejected.append((xm, ym, "weak"))
                continue
            ring = cv2.dilate(comp.astype(np.uint8), self._ring_kernel).astype(bool) & ~comp
            if ring.sum() == 0 or car_road[ya:yb, xa:xb][ring].mean() < c.dash_ring_road_frac:
                rejected.append((xm, ym, "ring"))
                continue
            if is_weak:
                dd = d if d[1] >= 0 else -d
                weak.append((xm, ym, dd[0], dd[1], elong, peak))
                rejected.append((xm, ym, "round"))
                continue
            pts.append((xm, ym))
            dirs.append(d if d[1] >= 0 else -d)
            elongs.append(elong)
            peaks.append(peak)
            ids_ok.append(i)
        pts = np.array(pts).reshape(-1, 2)
        dirs = np.array(dirs).reshape(-1, 2)
        elongs, peaks = np.array(elongs), np.array(peaks)
        poly, inliers, rms = self._fit_line(pts, dirs, elongs, prior)
        if poly is not None and self._is_solid(poly, pts[inliers], con >= 0.5 * np.median(peaks[inliers])):
            # A solid line (edge line broken up by blur), not the dashed one: try without it.
            keep = ~inliers
            poly, inl2, rms = self._fit_line(pts[keep], dirs[keep], elongs[keep], prior)
            if poly is not None:
                inliers = np.zeros(len(pts), bool)
                inliers[np.nonzero(keep)[0][inl2]] = True
        conf, support = 0.0, np.zeros((0, 2))
        if poly is not None:
            support = pts[inliers]
            streak = np.array(streak).reshape(-1, 2)
            if len(streak):
                # Extend the line with streak pieces that continue it farther ahead.
                t = np.polyval(np.polyder(poly), streak[:, 1])
                dist = np.abs(np.polyval(poly, streak[:, 1]) - streak[:, 0]) / np.sqrt(1 + t * t)
                ext = streak[(dist < c.inlier_m) & (streak[:, 1] > support[:, 1].max() - 0.02)]
                if len(ext) >= 2:
                    support = np.vstack([support, ext])
                    poly, rms = _fit_poly(support[:, 1], support[:, 0])
            conf = self._line_conf(int(inliers.sum()), support, rms, poly)
            # "Is this a real dashed line?" (for self-calibration) does not depend on
            # its angle: starting inside a bend, the line crosses in front of the car.
            conf_shape = self._line_conf(int(inliers.sum()), support, rms, poly, steep_penalty=False)
        else:
            conf_shape = 0.0
        path_res = None
        if c.path_mode:
            W = np.array(weak).reshape(-1, 6)
            all_pts = np.vstack([pts, W[:, :2]])
            all_dirs = np.vstack([dirs, W[:, 2:4]])
            all_el = np.concatenate([elongs, W[:, 4]])
            strong = np.arange(len(all_pts)) < len(pts)
            path_res = self._fit_path(all_pts, all_dirs, all_el, self._path if prior is not None else None, strong)
            if path_res is not None and self._path_is_solid(path_res["path"], con, path_res.get("idx"), all_pts,
                                                             np.concatenate([peaks, W[:, 5]])):
                # The path runs along one unbroken marking: a border (blurred far dashes may
                # extend a dashed line, but near the car a dashed line has gaps).
                path_res = None
            if path_res is not None and path_res["conf"] >= conf_shape:
                idx = path_res["idx"]
                inliers = np.zeros(len(pts), bool)
                inliers[idx[idx < len(pts)]] = True
                support, conf = all_pts[idx], path_res["conf"]
                path_res["peaks"] = np.concatenate([peaks, W[:, 5]])[idx]
                conf_shape = conf
                poly = _poly_from_path(path_res["path"])
            else:
                path_res = None
        # A center line has the car's road on both sides; pieces of a border do not.
        line_pts = path_res["path"] if path_res is not None else (
            np.stack([np.polyval(poly, ys), ys], axis=1) if poly is not None and (ys := np.arange(
                0.08, max(0.09, min(float(support[:, 1].max()) if len(support) else 0.3, 0.35)), 0.01)).size else None)
        if line_pts is not None and not self._inside(car_road, line_pts):
            poly, path_res, conf, conf_shape = None, None, 0.0, 0.0
            inliers = np.zeros(len(pts), bool)
            support = np.zeros((0, 2))
        return dict(conf_shape=conf_shape, road=road, car_road=car_road, walls=walls, labels=labels, ids=ids_ok, pts=pts, peaks=peaks,
                    poly=poly, inliers=inliers, conf=conf, rejected=rejected, support=support, path=path_res)

    def _inside(self, car_road, line_pts):
        """Is the car's road on both sides of the line (its near part)?"""
        c = self.cfg
        P = line_pts[(line_pts[:, 1] > 0.07) & (line_pts[:, 1] < 0.35)]
        if len(P) < 4:
            return True                                  # too little to tell
        t = np.gradient(P, axis=0)
        t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
        n = np.stack([t[:, 1], -t[:, 0]], axis=1) * c.inside_side_m
        L, R = P - n, P + n
        rl, cl, rr, cr = self._row(L[:, 1]), self._col(L[:, 0]), self._row(R[:, 1]), self._col(R[:, 0])
        seen = self.valid[rl, cl] & self.valid[rr, cr]
        if seen.sum() < 4:
            return True
        both = car_road[rl, cl] & car_road[rr, cr]
        return float(both[seen].mean()) >= c.inside_min

    def _region(self, det, lab8):
        """The car's road: its own road area (walls cut it off from the floor beyond the
        borders), plus dashes and a strict start line, with small holes filled.
        Returns (region, dash_mask, start line info)."""
        c = self.cfg
        road, car_road = det["road"], det["car_road"]
        dash_mask = np.isin(det["labels"], det["ids"]) if det["ids"] else np.zeros_like(road)
        start_mask, n_sq, start_y, start_strict = self._start_line(lab8, road)
        drv_start = start_mask if start_strict else np.zeros_like(start_mask)
        region = car_road | dash_mask | drv_start
        holes = (self.valid & ~region).astype(np.uint8)
        nh, hlab, hstats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
        small = np.hypot(hstats[:, cv2.CC_STAT_WIDTH], hstats[:, cv2.CC_STAT_HEIGHT]) * c.bev_res_m < c.hole_max_m
        small[0] = False
        return region | small[hlab], dash_mask, (start_mask, n_sq, start_y)

    def _border_ok(self, det, lab8):
        """Border-mode test for one frame: the floor right in front of the car is the car's
        road, and a border is seen on at least one side (a start inside a bend sees only
        one). If both are seen, the road width must be plausible and steady. Returns a
        point to check that the result stays put between frames, or None."""
        c = self.cfg
        region, _, _ = self._region(det, lab8)
        if region[self._front_patch].mean() < 0.9:
            return None
        lp, lc, rp, rc = self._scan_edges(self.valid & ~region, None, y_max=c.border_near_m)
        sides = [(p, k) for p, k in ((lp, lc), (rp, rc)) if p is not None and k >= c.border_min_conf]
        if not sides:
            return None
        if len(sides) == 2:
            h1, h3 = (float(np.polyval(rp - lp, y)) / 2 for y in (0.10, 0.20))
            if not (c.border_half_m[0] < h1 < c.border_half_m[1] and c.border_half_m[0] < h3 < c.border_half_m[1]):
                return None
            if abs(h3 - h1) > c.border_max_taper * h1:
                return None
            return np.array([float(np.polyval((lp + rp) / 2, 0.15)), 0.15])
        return np.array([float(np.polyval(sides[0][0], 0.15)), 0.15])

    def _scan_edges(self, boundary, center_poly, y_max=0.50):
        """For several rows, walk left/right from the center to the first boundary pixel."""
        ys_m = np.arange(0.08, y_max, 0.02)
        left, right = [], []
        for y in ys_m:
            r = int(self._row(y))
            xc = float(np.polyval(center_poly, y)) if center_poly is not None else 0.0
            cc = int(self._col(np.array(xc)))
            row_b, row_v = boundary[r], self.valid[r]
            stop = row_b | ~row_v
            lft = np.nonzero(stop[:cc][::-1])[0]
            if len(lft):
                ci = cc - 1 - lft[0]
                if row_v[ci]:
                    left.append((self.xs[ci], y))
            rgt = np.nonzero(stop[cc + 1:])[0]
            if len(rgt):
                ci = cc + 1 + rgt[0]
                if row_v[ci]:
                    right.append((self.xs[ci], y))

        def fit(pts):
            if len(pts) < 4:
                return None, 0.0
            p = np.array(pts)
            poly = np.polyfit(p[:, 1], p[:, 0], 1)
            res = np.abs(np.polyval(poly, p[:, 1]) - p[:, 0])
            inl = res < 0.02
            if inl.sum() < 4:
                return None, 0.0
            poly = np.polyfit(p[inl, 1], p[inl, 0], 2 if inl.sum() >= 6 else 1)
            return np.pad(poly, (4 - len(poly), 0)), float(min(1.0, inl.sum() / 10))

        lp, lc = fit(left)
        rp, rc = fit(right)
        return lp, lc, rp, rc

    # -- main ----------------------------------------------------------------

    def process(self, frame: np.ndarray) -> TrackState:
        c = self.cfg
        if frame.shape[1] != c.camera.width or frame.shape[0] != c.camera.height:
            frame = cv2.resize(frame, (c.camera.width, c.camera.height), interpolation=cv2.INTER_AREA)
        room_turn = self.room.update(frame) if self.room is not None else None
        bev = cv2.remap(frame, self.map_u, self.map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        lab8 = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)
        L = np.ascontiguousarray(lab8[..., 0])
        labf = cv2.GaussianBlur(lab8, (3, 3), 0).astype(np.float32)
        cache: dict = {"ab": lab8[..., 1:]}

        # 2. Road model: (re)calibrate when there is none or the dashes were lost for a while.
        det = self._detect(self.model, labf, L, cache, self._poly) if self.model is not None else None
        recal = self._no_dash >= c.recalib_after and det is not None and det["conf"] < 0.5
        if recal and self.border_mode:
            recal = self._no_dash >= c.recalib_after and self._border_ok(det, lab8) is None
        if det is None or recal:
            cand = self._candidate_model(labf, L, cache)
            cand_det = self._detect(cand, labf, L, cache, None) if cand is not None else None
            n_dashes = lambda d: int(d["inliers"].sum()) if d["inliers"] is not None else 0
            if cand_det is not None and (n_dashes(cand_det) < c.calib_min_dashes
                                         or cand_det["conf_shape"] < c.calib_min_conf):
                # Not clear yet. (1) With no line known, dashes far ahead blur into one long
                # line that looks like a border: try without border walls. (2) Markings about
                # as bright as the road (differing in color): try the other polarity.
                # Keep the clearest dashed line.
                key = lambda d: (n_dashes(d) >= c.calib_min_dashes, d["conf_shape"])
                flip = RoadModel(cand.lab, cand.tol, not cand.bright_marks)
                for m, w in ((cand, False), (flip, True), (flip, False)):
                    d = self._detect(m, labf, L, cache, None, use_walls=w)
                    if key(d) > key(cand_det):
                        cand, cand_det = m, d
                    if key(cand_det)[0] and cand_det["conf_shape"] >= c.calib_min_conf:
                        break
            # Accept only a clear dashed line that stays put over several frames
            # (random floor specks can line up once, not frame after frame).
            ok = False
            n_in = int(cand_det["inliers"].sum()) if cand_det is not None and cand_det["poly"] is not None else 0
            if n_in >= c.calib_min_dashes_clear:
                contrast = float(np.median(cand_det["peaks"][cand_det["inliers"]]))
                if n_in >= c.calib_min_dashes:
                    need = c.calib_min_conf_strong if contrast >= 2 * c.calib_min_contrast else c.calib_min_conf
                    ok = contrast >= c.calib_min_contrast and cand_det["conf_shape"] >= need
                    ok = ok or (c.calib_many_dashes is not None and n_in >= c.calib_many_dashes and contrast >= c.calib_many_contrast
                                and cand_det["conf_shape"] >= c.calib_many_conf)
                else:
                    ok = contrast >= 2 * c.calib_min_contrast and cand_det["conf_shape"] >= c.calib_clear_conf
            pr = cand_det["path"] if cand_det is not None else None
            if not ok and pr is not None:
                n_strong = int(cand_det["inliers"].sum())
                # Weak points help to drive, not to decide that a dashed line exists at all
                # (floor specks + blobs can line up): calibration needs 4 real dashes.
                enough = n_strong >= c.calib_min_dashes
            if not ok and pr is not None and enough:
                pc = float(np.median(pr["peaks"]))
                need = c.calib_min_conf_strong if pc >= 2 * c.calib_min_contrast else c.calib_min_conf
                ok = pc >= c.calib_min_contrast and pr["conf"] >= need
                # A regular dash pattern counts even at low contrast (floor specks are not regular).
                ok = ok or (pr["pattern"] >= c.pattern_min and pr["conf"] >= c.calib_min_conf_strong
                            and pc >= c.contrast_min)
            hits = [h for h in self._calib_hits if h is not None]
            if ok and hits:
                ok = float(np.hypot(*(_anchor(cand_det) - hits[-1][1]))) < c.calib_max_jump_m
            self._calib_hits = (self._calib_hits + [(cand, _anchor(cand_det)) if ok else None])[-c.calib_window:]
            hits = [h for h, _ in filter(None, self._calib_hits)]
            if len(hits) >= c.calib_frames:
                self.model = RoadModel(np.median([h.lab for h in hits], axis=0),
                                       float(np.median([h.tol for h in hits])),
                                       bool(np.median([h.bright_marks for h in hits]) > 0.5))
                self._calib_hits, self._no_dash, self._border_hits = [], 0, []
                self._dash_peak = float(np.median(cand_det["peaks"][cand_det["inliers"]]))
                self.border_mode = False
                det = cand_det
            elif self.model is None:
                # No dashed line: maybe a course marked by its borders only.
                self._uncal += 1
                mid = (self._border_ok(cand_det, lab8)
                       if (cand_det is not None and self._uncal >= c.border_after) else None)
                bh = [h for h in self._border_hits if h is not None]
                if mid is not None and bh and float(np.hypot(*(mid - bh[-1][1]))) >= c.calib_max_jump_m:
                    mid = None
                self._border_hits = (self._border_hits + [(cand, mid) if mid is not None else None])[-c.calib_window:]
                bh = [h for h, _ in filter(None, self._border_hits)]
                if len(bh) >= c.calib_frames:
                    self.model = RoadModel(np.median([h.lab for h in bh], axis=0),
                                           float(np.median([h.tol for h in bh])),
                                           bool(np.median([h.bright_marks for h in bh]) > 0.5))
                    self._calib_hits, self._border_hits, self._no_dash = [], [], 0
                    self.border_mode = True
                    det = self._detect(self.model, labf, L, cache, None)
        if det is None:
            return TrackState(None, 0.0, "none", None, None, 0.0, 0.0, False, 0.0,
                              debug={"bev": bev, "calibrating": True})

        road, car_road = det["road"], det["car_road"]
        dash_pts, inliers = det["pts"], det["inliers"]
        road_frac = float(road[self._near].mean())

        # 5. Line from dashes.
        poly, conf = det["poly"], det["conf"]
        path_res = det.get("path")
        source = "dashes" if (poly is not None or path_res is not None) else "none"
        self._dash_run = self._dash_run + 1 if conf >= 0.5 else 0
        if self._dash_run >= c.border_exit_frames:
            self.border_mode = False          # a dashed line after all
        if conf >= 0.5 and self.border_mode:
            # Not yet trusted: in border mode a few dash-like pieces (a far border broken up
            # by blur) must not take over the steering.
            poly, conf, path_res, source = None, 0.0, None, "none"
        if conf >= 0.5:
            self._no_dash = 0
            pk = float(np.median(det["peaks"][inliers]))
            self._dash_peak = pk if self._dash_peak is None else 0.9 * self._dash_peak + 0.1 * pk
        else:
            self._no_dash += 1

        region, dash_mask, (start_mask, n_sq, start_y) = self._region(det, lab8)

        # 6. Edges (scan around the dash line, or the previous line, or straight ahead).
        boundary = self.valid & ~region
        scan_center = poly if poly is not None else self._poly
        lp, lc, rp, rc = self._scan_edges(boundary, scan_center)
        if lp is not None and rp is not None:
            hw = float(np.polyval(rp, 0.15) - np.polyval(lp, 0.15)) / 2
            if 0.03 < hw < 0.3:
                self._half_width = hw if self._half_width is None else 0.9 * self._half_width + 0.1 * hw
        if (conf < 0.3 or self.border_mode) and road_frac > 0.3:
            e_poly, e_conf = None, 0.0
            hw = None if lp is None or rp is None else float(np.polyval(rp - lp, 0.15)) / 2
            hw_ok = hw is not None and (0.5 * self._half_width < hw < 1.5 * self._half_width
                                        if self._half_width is not None else 0.03 < hw < 0.3)
            if hw_ok:
                e_poly, e_conf = (lp + rp) / 2, 0.6 * min(lc, rc)
            elif self._half_width is not None and (lp is not None or rp is not None):
                e_poly = lp + [0, 0, 0, self._half_width] if lp is not None else rp - [0, 0, 0, self._half_width]
                e_conf = 0.4 * (lc if lp is not None else rc)
            if e_poly is not None and e_conf > conf:   # only if the edges are more trustworthy
                poly, conf, source, path_res = e_poly, e_conf, "edges", None

        # Temporal smoothing / hold.
        if path_res is not None and poly is None and conf > 0.05:
            # The line turns sideways right ahead: only the path describes it.
            self._poly, self._missing = None, 0
        elif poly is not None and conf > 0.05:
            a = c.smooth_alpha if self._poly is not None else 1.0
            jump = abs(np.polyval(poly, 0.15) - np.polyval(self._poly, 0.15)) if self._poly is not None else 0
            if jump > 0.06 and conf < 0.6:
                a *= 0.3                       # suspicious jump with weak evidence: trust it less
            self._poly = poly if self._poly is None else a * poly + (1 - a) * self._poly
            self._missing = 0
        else:
            self._missing += 1
            if self._poly is not None and self._missing <= c.hold_frames:
                source, conf = "hold", 0.5 * (1 - self._missing / (c.hold_frames + 1))
            else:
                self._poly, source, conf = None, "none", 0.0

        # Slowly follow lighting changes using confident road pixels near the car.
        if road_frac > 0.5:
            sample = labf[road & self._near]
            if len(sample) > 50:
                m = self.model
                m.lab = (1 - c.road_adapt_rate) * m.lab + c.road_adapt_rate * sample.mean(axis=0)

        y_max = float(det["support"][:, 1].max()) if (source == "dashes" and len(det["support"])) else 0.4
        self._path = path_res["path"] if path_res is not None else None
        # The checkered start line is road (its squares would look like a hole). Its
        # detection is strict (alternating black/white squares, near the car only),
        # because a false one would turn floor into road.
        k_m = 2 * int(round(c.car_half_width_m / c.bev_res_m)) + 1
        # Out of view is unknown, not an edge: the edge of the camera's view must not shrink
        # the road like a border does ("fake border" when no real border is in sight).
        drv = cv2.erode((region | (~self.valid if c.view_edge_unknown else False)).astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_m, k_m))).astype(bool) & self.valid
        return TrackState(
            drivable=drv, bev_valid=self.valid, bev_grid=(float(self.xs[0]), float(self.ys[0]), c.bev_res_m),
            path=None if path_res is None else path_res["path"].copy(),
            path_len_m=0.0 if path_res is None else float(path_res["length"]),
            line_poly=None if self._poly is None else self._poly.copy(),
            line_conf=float(conf), line_source=source,
            left_edge_poly=lp, right_edge_poly=rp, left_conf=lc, right_conf=rc,
            road_visible=road_frac > 0.3 and (self._no_dash < c.recalib_after or self.border_mode),
            road_conf=road_frac, center_line=not self.border_mode, room_turn=room_turn,
            dashes=dash_pts, y_max_m=y_max,
            start_line=n_sq >= c.start_min_squares, start_conf=float(min(1.0, n_sq / 6)), start_dist_m=start_y,
            debug={"bev": bev, "road": road, "dash_mask": dash_mask, "boundary": boundary, "start_mask": start_mask,
                   "walls": det["walls"], "region": region,
                   "rejected": det["rejected"], "inliers": inliers},
        )


def draw_line_overlay(frame: np.ndarray, state: TrackState, cam: CameraModel,
                      color=(0, 230, 255), thickness=5) -> np.ndarray:
    """Draw the detected reference line (yellow) on the camera frame (FR-O1)."""
    out = frame
    sx, sy = frame.shape[1] / cam.p.width, frame.shape[0] / cam.p.height
    if state.path is not None and len(state.path) >= 2:
        xs, ys = state.path[:, 0], state.path[:, 1]
    elif state.line_poly is not None:
        ys = np.linspace(0.06, max(0.2, min(state.y_max_m, 0.8)), 40)
        xs = np.polyval(state.line_poly, ys)
    else:
        return out
    u, v, vis = cam.ground_to_image(xs, ys)
    pts = np.stack([u[vis] * sx, v[vis] * sy], axis=1)
    if len(pts) >= 2:
        cv2.polylines(out, [np.round(pts).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
    return out
