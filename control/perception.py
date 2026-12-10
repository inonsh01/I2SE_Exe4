"""Perception: translate a camera frame into track data (the "track state").

Pipeline (per frame):
  1. Bird's-eye view (BEV): un-warp the floor in front of the car into a
     top-down grid in meters, using the camera model. Dashes get a constant
     size and the road edges become parallel – much easier to reason about.
  2. Road appearance: learned automatically from the first frames (the car
     starts on the road), then slowly adapted. No hard-coded colors, so it
     works on any track style (FR-P14).
  3. Road mask: pixels that look like the road. Everything else is a marking
     or the outside world.
  4. Dashes: small non-road blobs of dash size that are surrounded by road on
     all sides. Edge lines and curbs fail this test (they touch the outside),
     and so does everything off the track. Works for bright-on-dark and
     dark-on-bright lines alike (FR-P1, FR-P6).
  5. Reference line: a robust (RANSAC) curve fit through the dash centers,
     smoothed over time (FR-P2, FR-P7).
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
    bev_res_m: float = 0.0025
    # Self-calibration of the road appearance.
    calib_frames: int = 8
    road_tol_min: float = 18.0      # Lab color distance
    road_tol_max: float = 45.0
    road_adapt_rate: float = 0.02
    # Dash shape (meters) and "surrounded by road" test.
    dash_len_m: tuple = (0.008, 0.075)
    dash_width_m: tuple = (0.003, 0.03)
    dash_ring_m: float = 0.008
    dash_ring_road_frac: float = 0.6
    dash_max_y_m: float = 0.55       # farther dashes are too blurry to trust
    # Line fit.
    ransac_iters: int = 60
    inlier_m: float = 0.02
    min_dashes: int = 3
    prior_gate_m: float = 0.04       # a new line far from the previous one needs strong evidence
    smooth_alpha: float = 0.5        # weight of the new measurement
    hold_frames: int = 8             # keep the last line this long when it disappears
    lookahead_m: float = 0.30        # where curvature is reported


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
    start_line: bool = False         # P1: not implemented yet
    start_conf: float = 0.0
    dashes: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    y_max_m: float = 0.0             # how far ahead the line is supported by data
    debug: dict = field(default_factory=dict)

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


class Perception:
    def __init__(self, config: PerceptionConfig | None = None):
        self.cfg = c = config or PerceptionConfig()
        self.cam = CameraModel(c.camera)
        # BEV grid: row 0 = farthest, last row = nearest; column 0 = leftmost.
        self.xs = np.arange(c.bev_x_m[0], c.bev_x_m[1], c.bev_res_m)
        self.ys = np.arange(c.bev_y_m[1], c.bev_y_m[0], -c.bev_res_m)
        X, Y = np.meshgrid(self.xs, self.ys)
        u, v, vis = self.cam.ground_to_image(X, Y)
        self.map_u, self.map_v = u.astype(np.float32), v.astype(np.float32)
        self.valid = vis
        self._ring_px = max(2, int(round(c.dash_ring_m / c.bev_res_m)))
        self.reset()

    def reset(self):
        self.road_lab = None
        self.road_tol = self.cfg.road_tol_min
        self._calib_samples: list = []
        self._poly = None            # smoothed line, always degree 2
        self._missing = 0
        self._half_width = None      # learned road half-width (m)

    # -- helpers -------------------------------------------------------------

    def _col(self, x_m):
        return np.clip(np.round((x_m - self.xs[0]) / self.cfg.bev_res_m).astype(int), 0, len(self.xs) - 1)

    def _row(self, y_m):
        return np.clip(np.round((self.ys[0] - y_m) / self.cfg.bev_res_m).astype(int), 0, len(self.ys) - 1)

    def _calibrate(self, lab):
        """Sample the road next to the center line, close to the car."""
        X, Y = np.meshgrid(self.xs, self.ys)
        patch = self.valid & (Y > 0.08) & (Y < 0.16) & (np.abs(X) > 0.02) & (np.abs(X) < 0.05)
        self._calib_samples.append(lab[patch])
        if len(self._calib_samples) >= self.cfg.calib_frames:
            s = np.vstack(self._calib_samples)
            self.road_lab = np.median(s, axis=0)
            spread = np.median(np.linalg.norm(s - self.road_lab, axis=1))
            self.road_tol = float(np.clip(4.0 * spread, self.cfg.road_tol_min, self.cfg.road_tol_max))
            self._calib_samples = []

    def _fit_line(self, pts):
        """Robust fit X(Y) through dash centers. Returns (poly, inlier_mask, rms).

        Near dashes count more (sharper, more important). If a previous line
        exists, candidates far from it are penalized, so a few stray blobs
        cannot make the line jump."""
        c = self.cfg
        n = len(pts)
        if n < c.min_dashes:
            return None, None, None
        rng = np.random.default_rng(0)
        X, Y = pts[:, 0], pts[:, 1]
        weight = 1.0 / (1.0 + Y / 0.2)
        best, best_key = None, None
        for _ in range(c.ransac_iters):
            idx = rng.choice(n, 3, replace=False)
            if np.ptp(Y[idx]) < 0.05:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                poly = np.polyfit(Y[idx], X[idx], 2)
            res = np.abs(np.polyval(poly, Y) - X)
            inl = res < c.inlier_m
            score = float(weight[inl].sum())
            if self._poly is not None:
                dev = abs(np.polyval(poly, 0.15) - np.polyval(self._poly, 0.15))
                if dev > c.prior_gate_m:
                    score *= 0.5
            key = (score, -res[inl].mean() if inl.any() else 0)
            if best_key is None or key > best_key:
                best, best_key = inl, key
        if best is None or best.sum() < c.min_dashes:
            return None, None, None
        Yi, Xi = Y[best], X[best]
        deg = 2 if (best.sum() >= 4 and np.ptp(Yi) > 0.15) else 1
        poly = np.polyfit(Yi, Xi, deg)
        rms = float(np.sqrt(np.mean((np.polyval(poly, Yi) - Xi) ** 2)))
        return np.pad(poly, (3 - len(poly), 0)), best, rms

    def _scan_edges(self, boundary, center_poly):
        """For several rows, walk left/right from the center to the first boundary pixel."""
        ys_m = np.arange(0.08, 0.50, 0.02)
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
            return np.pad(poly, (3 - len(poly), 0)), float(min(1.0, inl.sum() / 10))

        lp, lc = fit(left)
        rp, rc = fit(right)
        return lp, lc, rp, rc

    # -- main ----------------------------------------------------------------

    def process(self, frame: np.ndarray) -> TrackState:
        c = self.cfg
        if frame.shape[1] != c.camera.width or frame.shape[0] != c.camera.height:
            frame = cv2.resize(frame, (c.camera.width, c.camera.height), interpolation=cv2.INTER_AREA)
        bev = cv2.remap(frame, self.map_u, self.map_v, cv2.INTER_LINEAR)
        lab = cv2.cvtColor(cv2.GaussianBlur(bev, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

        if self.road_lab is None:
            self._calibrate(lab)
            if self.road_lab is None:
                return TrackState(None, 0.0, "none", None, None, 0.0, 0.0, True, 0.0,
                                  debug={"bev": bev, "calibrating": True})

        # 3. Road mask.
        dist = np.linalg.norm(lab - self.road_lab, axis=2)
        road = (dist < self.road_tol) & self.valid
        road = cv2.morphologyEx(road.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        nonroad = (self.valid & ~road).astype(np.uint8)

        # The road the car is on: road regions touching the area right in front of it.
        # Dashes must sit inside THIS road, not on another part of the track.
        nr, rlab = cv2.connectedComponents(road.astype(np.uint8), connectivity=4)
        seed = rlab[self._row(0.12):, self._col(np.array(-0.06)):self._col(np.array(0.06)) + 1]
        ids, counts = np.unique(seed[seed > 0], return_counts=True)
        keep = ids[counts > 20]
        car_road = np.isin(rlab, keep) if len(keep) else road

        # Road visibility near the car.
        near = self.valid.copy()
        near[: self._row(0.25)] = False
        near &= np.abs(self.xs)[None, :] < 0.10
        road_frac = float(road[near].mean()) if near.any() else 0.0

        # 4. Dashes.
        n, labels, stats, cents = cv2.connectedComponentsWithStats(nonroad, connectivity=8)
        res = c.bev_res_m
        max_px = c.dash_len_m[1] / res
        min_area = (c.dash_len_m[0] * c.dash_width_m[0]) / res ** 2
        max_area = (c.dash_len_m[1] * c.dash_width_m[1]) / res ** 2
        dash_ids, dash_pts = [], []
        k = 2 * self._ring_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        H, W = nonroad.shape
        for i in range(1, n):
            x0, y0, w, h, area = stats[i]
            if area < min_area or area > max_area or max(w, h) > max_px * 1.2:
                continue
            pad = self._ring_px + 1
            xa, ya, xb, yb = max(0, x0 - pad), max(0, y0 - pad), min(W, x0 + w + pad), min(H, y0 + h + pad)
            comp = (labels[ya:yb, xa:xb] == i)
            yy, xx = np.nonzero(comp)
            if len(xx) >= 3:
                cov = np.cov(np.stack([xx, yy]).astype(float))
                ev = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0)) * 4 * res  # ~full extent
                width_m, length_m = ev[0], ev[1]
            else:
                width_m = length_m = 0.0
            if not (c.dash_len_m[0] <= max(length_m, res) <= c.dash_len_m[1]
                    and width_m <= c.dash_width_m[1]):
                continue
            ring = cv2.dilate(comp.astype(np.uint8), kernel).astype(bool) & ~comp
            if ring.sum() == 0 or car_road[ya:yb, xa:xb][ring].mean() < c.dash_ring_road_frac:
                continue
            cx, cy = cents[i]
            if self.ys[0] - cy * res > c.dash_max_y_m:
                continue
            dash_ids.append(i)
            dash_pts.append((self.xs[0] + cx * res, self.ys[0] - cy * res))
        dash_pts = np.array(dash_pts).reshape(-1, 2)
        dash_mask = np.isin(labels, dash_ids) if dash_ids else np.zeros_like(road)

        # 5. Line from dashes.
        poly, inliers, rms = self._fit_line(dash_pts)
        source, conf = "none", 0.0
        if poly is not None:
            n_in = int(inliers.sum())
            span = float(np.ptp(dash_pts[inliers, 1]))
            conf = min(1.0, n_in / 5) * float(np.exp(-rms / 0.015)) * min(1.0, span / 0.20)
            source = "dashes"

        # 6. Edges (scan around the dash line, or the previous line, or straight ahead).
        boundary = (nonroad.astype(bool) & ~dash_mask)
        scan_center = poly if poly is not None else self._poly
        lp, lc, rp, rc = self._scan_edges(boundary, scan_center)
        if lp is not None and rp is not None:
            hw = float(np.polyval(rp, 0.15) - np.polyval(lp, 0.15)) / 2
            if 0.03 < hw < 0.3:
                self._half_width = hw if self._half_width is None else 0.9 * self._half_width + 0.1 * hw
        if conf < 0.3:
            e_poly, e_conf = None, 0.0
            if lp is not None and rp is not None:
                e_poly, e_conf = (lp + rp) / 2, 0.6 * min(lc, rc)
            elif self._half_width is not None and (lp is not None or rp is not None):
                e_poly = lp + [0, 0, self._half_width] if lp is not None else rp - [0, 0, self._half_width]
                e_conf = 0.4 * (lc if lp is not None else rc)
            if e_poly is not None and e_conf > conf:   # only if the edges are more trustworthy
                poly, conf, source = e_poly, e_conf, "edges"

        # Temporal smoothing / hold.
        if poly is not None and conf > 0.05:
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
            sample = lab[road & near]
            if len(sample) > 50:
                self.road_lab = (1 - c.road_adapt_rate) * self.road_lab + c.road_adapt_rate * sample.mean(axis=0)

        y_max = float(dash_pts[inliers, 1].max()) if (source == "dashes" and inliers is not None) else 0.4
        return TrackState(
            line_poly=None if self._poly is None else self._poly.copy(),
            line_conf=float(conf), line_source=source,
            left_edge_poly=lp, right_edge_poly=rp, left_conf=lc, right_conf=rc,
            road_visible=road_frac > 0.3, road_conf=road_frac,
            dashes=dash_pts, y_max_m=y_max,
            debug={"bev": bev, "road": road, "dash_mask": dash_mask, "boundary": boundary},
        )


def draw_line_overlay(frame: np.ndarray, state: TrackState, cam: CameraModel,
                      color=(0, 230, 255), thickness=5) -> np.ndarray:
    """Draw the detected reference line (yellow) on the camera frame (FR-O1)."""
    out = frame
    if state.line_poly is None:
        return out
    sx, sy = frame.shape[1] / cam.p.width, frame.shape[0] / cam.p.height
    ys = np.linspace(0.06, max(0.2, min(state.y_max_m, 0.8)), 40)
    xs = np.polyval(state.line_poly, ys)
    u, v, vis = cam.ground_to_image(xs, ys)
    pts = np.stack([u[vis] * sx, v[vis] * sy], axis=1)
    if len(pts) >= 2:
        cv2.polylines(out, [np.round(pts).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
    return out
