"""Planner: where to drive, and how fast (SRS 3.7).

Input: the guide line (the dashed center line, from perception) and the
drivable-road map. Output: a racing line inside the road and a target speed.

  1. Corridor: along the guide line, how far the car may move left and right and
     still be on the road (minus a margin). A side where no road edge is seen, or a
     road that looks impossibly wide (the map cannot tell road from floor), gets a
     narrow corridor: stay close to the guide line.
  2. Racing line: an "elastic band". Start on the guide line, then repeatedly pull
     every point toward the middle of its neighbours (that straightens the line),
     never leaving the corridor. Bends come out as outside -> apex -> outside.
     The band starts where the car is and ends on the guide line at the end of view.
  3. Speed: at every point of the racing line, the speed its curvature allows; the
     car must be able to brake to it in time (after the command/motor lag), and to
     an unknown sharp bend just past the end of the view. Points sharper than the
     car can turn get the minimum speed.

Coordinates as in perception: X right, Y forward (m), camera on the floor at 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .perception import TrackState


@dataclass
class PlannerConfig:
    # Car (estimates until measured, see docs/calibration.md).
    wheelbase_m: float = 0.065
    max_steer_deg: float = 30.0         # sharpest turn to the right
    max_steer_left_deg: float | None = None   # to the left; None = as the right
    camera_forward_m: float = 0.03      # camera ahead of the rear axle
    turn_safety: float = 0.9            # plan with this share of the car's sharpest turn
    # Corridor.
    step_m: float = 0.02                # spacing of the plan's points
    margin_m: float = 0.01              # extra distance from the edge (the map already allows for the car's half width)
    corridor_default_m: float = 0.015   # a side with no edge seen: stay this close to the guide line
    corridor_max_m: float = 0.10        # never plan further than this from the guide line
    max_road_width_m: float = 0.26      # a wider "road" means the map cannot tell road from floor
    car_half_width_m: float = 0.025     # as in perception's drivable map
    # Guide line from the road itself (when the dashed line is lost).
    road_step_m: float = 0.02
    road_max_len_m: float = 0.45
    road_max_turn_deg: float = 30.0     # per step
    road_min_len_m: float = 0.08        # shorter than this: no road guide
    road_half_default_m: float = 0.09   # half road width until one has been seen
    road_gap_m: float = 0.06            # bridge a gap this long if the road goes on after it
                                        # (the checkered start line looks like a hole)
    # Racing line (elastic band).
    band_iters: int = 150
    band_gain: float = 0.5
    # Speed (Speed %).
    speed_max: float = 60.0
    speed_pct_per_mps: float = 100 / 1.2   # Speed % per m/s (estimate)
    lat_accel_mps2: float = 1.0         # allowed sideways acceleration: v = sqrt(a / curvature)
    brake_mps2: float = 0.5
    lag_s: float = 0.4                  # command latency + motor lag
    min_speed: float = 18.0
    map_preview_m: float = 0.60         # with a track map: look this far past the view for bends
    curv_window_m: float = 0.06


@dataclass
class Plan:
    guide: np.ndarray        # (N, 2) guide line points, near -> far, step_m apart
    line: np.ndarray         # (N, 2) racing line points
    left: np.ndarray         # (N,) corridor: how far left of the guide line the car may go (m)
    right: np.ndarray        # (N,) ... and right
    curvature: np.ndarray    # (N,) racing line curvature, 1/m, + = bends right
    speed: float             # target Speed % now
    too_sharp: bool          # some of the racing line is sharper than the car can turn
    edges_trusted: bool      # the corridor comes from seen road edges


def _resample(pts: np.ndarray, step: float) -> np.ndarray:
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < step:
        return pts[[0, -1]]
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def _normals(pts: np.ndarray) -> np.ndarray:
    """Unit normals pointing to the right of the direction of travel."""
    t = np.gradient(pts, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    return np.stack([t[:, 1], -t[:, 0]], axis=1)


def curvature_along(pts: np.ndarray, window: float) -> np.ndarray:
    """Signed curvature (1/m, + = bends right) along the points, over ~window meters."""
    if len(pts) < 3:
        return np.zeros(len(pts))
    d = np.diff(pts, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    s = np.concatenate([[0.0], np.cumsum(seg)])
    head = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    head = np.append(head, head[-1])
    j = np.searchsorted(s, s + window)
    k = np.zeros(len(pts))
    ok = (j < len(pts))
    jj = np.minimum(j, len(pts) - 1)
    ds = s[jj] - s
    ok &= ds > 0
    k[ok] = (head[jj[ok]] - head[ok]) / ds[ok]
    return k


class Planner:
    def __init__(self, config: PlannerConfig | None = None):
        self.cfg = config or PlannerConfig()
        c = self.cfg
        self.set_car(c.max_steer_deg, c.max_steer_left_deg)
        self.road_half = c.road_half_default_m      # learned from trusted corridors

    def set_car(self, right_deg, left_deg=None):
        """The sharpest turns the car can make, each side (+ curvature = right)."""
        c = self.cfg
        k = lambda deg: np.tan(np.radians(c.turn_safety * deg)) / c.wheelbase_m
        self.k_right = k(right_deg)
        self.k_left = k(right_deg if left_deg is None else left_deg)
        self.k_car = max(self.k_right, self.k_left)    # the sharpest bend this car can turn

    def k_limit(self, k):
        """The car's limit for each bend, by the bend's side."""
        return np.where(np.asarray(k) >= 0, self.k_right, self.k_left)

    # 1. Corridor -------------------------------------------------------------
    def corridor(self, st: TrackState, guide: np.ndarray, normals: np.ndarray):
        c = self.cfg
        n = len(guide)
        default = np.full(n, c.corridor_default_m)
        if st.drivable is None or st.bev_grid is None:
            return default, default.copy(), False
        x0, y0, res = st.bev_grid
        H, W = st.drivable.shape
        d = np.arange(0.0, c.corridor_max_m + c.margin_m + res, res)

        def side(sign):
            P = guide[:, None, :] + sign * d[None, :, None] * normals[:, None, :]   # (n, len(d), 2)
            col = np.round((P[..., 0] - x0) / res).astype(int)
            row = np.round((y0 - P[..., 1]) / res).astype(int)
            inside = (col >= 0) & (col < W) & (row >= 0) & (row < H)
            seen = np.zeros_like(inside)
            seen[inside] = st.bev_valid[row[inside], col[inside]]
            drv = np.zeros_like(inside)
            drv[seen] = st.drivable[row[seen], col[seen]]
            bad = seen & ~drv                           # seen, and not road: an edge
            unknown = ~seen
            first_bad = np.where(bad.any(1), bad.argmax(1), len(d))
            first_unk = np.where(unknown.any(1), unknown.argmax(1), len(d))
            found = (first_bad < len(d)) & (first_bad <= first_unk)
            width = np.where(first_bad > 0, d[np.maximum(first_bad - 1, 0)], 0.0)
            return np.where(found, width, np.nan)

        left, right = side(-1.0), side(1.0)
        # The first points (right in front of the car) are below the camera's view:
        # the road does not change width there, so use the nearest seen width.
        for w in (left, right):
            seen_i = np.nonzero(np.isfinite(w))[0]
            if len(seen_i) and guide[seen_i[0], 1] < 0.15:
                w[: seen_i[0]] = w[seen_i[0]]
        total = left + right + 2 * c.car_half_width_m
        trusted = np.isfinite(total) & (total <= c.max_road_width_m)
        # A side with no edge (or an implausible road) falls back to the narrow default;
        # a seen edge always counts, even if closer than the default.
        left = np.where(trusted, left - c.margin_m, np.minimum(np.nan_to_num(left, nan=c.corridor_default_m),
                                                                c.corridor_default_m))
        right = np.where(trusted, right - c.margin_m, np.minimum(np.nan_to_num(right, nan=c.corridor_default_m),
                                                                  c.corridor_default_m))
        left = np.clip(left, 0.0, c.corridor_max_m)
        right = np.clip(right, 0.0, c.corridor_max_m)
        if trusted.mean() > 0.5:   # remember how wide the road is (for the road guide)
            half = float(np.median((left + right)[trusted])) / 2 + c.margin_m + c.car_half_width_m
            self.road_half += 0.2 * (half - self.road_half)
        return left, right, bool(trusted.mean() > 0.5)

    # Guide line from the road (no dashed line) ----------------------------------
    def road_guide(self, st: TrackState, heading: float = 0.0) -> np.ndarray | None:
        """Walk forward along the middle of the drivable road, starting in front of the
        car. Each step looks across the road at the next point: the middle of the road
        there (or, if only one edge is seen, that edge + half the road width) is the
        next point. Stops where the road cannot be seen. None if too short."""
        c = self.cfg
        if st.drivable is None or st.bev_grid is None:
            return None
        x0, y0, res = st.bev_grid
        H, W = st.drivable.shape
        half_in = self.road_half - c.car_half_width_m           # half width of the drivable (eroded) map
        span = np.arange(-c.max_road_width_m, c.max_road_width_m + res, res)

        def cells(P):
            col = np.round((P[..., 0] - x0) / res).astype(int)
            row = np.round((y0 - P[..., 1]) / res).astype(int)
            inside = (col >= 0) & (col < W) & (row >= 0) & (row < H)
            seen = np.zeros(inside.shape, bool)
            seen[inside] = st.bev_valid[row[inside], col[inside]]
            drv = np.zeros(inside.shape, bool)
            drv[seen] = st.drivable[row[seen], col[seen]]
            return seen, drv

        y_start = y0 - (H - 1) * res + 0.01                     # first row the map covers
        p, h = np.array([0.0, y_start]), heading
        pts, n_found = [], 0
        gap, max_gap = 0, int(round(c.road_gap_m / c.road_step_m))
        turn = np.radians(c.road_max_turn_deg)
        for _ in range(int(c.road_max_len_m / c.road_step_m) + 1):
            q = p + (c.road_step_m if pts else 0.0) * np.array([np.sin(h), np.cos(h)])
            n = np.array([np.cos(h), -np.sin(h)])               # right of the heading
            seen, drv = cells(q[None, :] + span[:, None] * n[None, :])
            mid = len(span) // 2
            idx = np.nonzero(drv)[0]
            k = idx[np.argmin(np.abs(idx - mid))] if len(idx) else None    # drivable run nearest to q
            if k is None or abs(span[k]) > 0.04:
                # No road here. A short gap (start line) is bridged straight ahead if the
                # road goes on after it; otherwise the guide ends.
                if gap < max_gap:
                    gap += 1
                    pts.append(q)
                    p = q
                    continue
                break
            lo = k
            while lo > 0 and drv[lo - 1]:
                lo -= 1
            hi = k
            while hi < len(span) - 1 and drv[hi + 1]:
                hi += 1
            left_edge = lo > 0 and seen[lo - 1]                 # the run ends at a seen non-road cell
            right_edge = hi < len(span) - 1 and seen[hi + 1]
            if left_edge and right_edge:
                if span[hi] - span[lo] + 2 * c.car_half_width_m > c.max_road_width_m:
                    break                                       # implausibly wide: map unreliable
                off = 0.5 * (span[lo] + span[hi])
            elif left_edge:
                off = span[lo] + half_in
            elif right_edge:
                off = span[hi] - half_in
            else:
                break
            c_pt = q + off * n
            if pts:
                d = c_pt - p
                h_new = float(np.arctan2(d[0], d[1]))
                h = h + float(np.clip(np.angle(np.exp(1j * (h_new - h))), -turn, turn))
                c_pt = p + c.road_step_m * np.array([np.sin(h), np.cos(h)])
            pts.append(c_pt)
            p = c_pt
            gap, n_found = 0, len(pts)
        pts = pts[:n_found]                                     # never end on a bridged gap
        if len(pts) < 2 or (len(pts) - 1) * c.road_step_m < c.road_min_len_m:
            return None
        return np.array(pts)

    # 2. Racing line ----------------------------------------------------------
    def racing_line(self, guide, normals, left, right, end_off: float = 0.0):
        c = self.cfg
        n = len(guide)
        off = np.zeros(n)
        if n < 3:
            return guide.copy(), off
        # Start where the car is (the camera's forward axis, X = 0), inside the corridor.
        off[0] = float(np.clip(-guide[0, 0] * normals[0, 0], -left[0], right[0]))
        for _ in range(c.band_iters):
            p = guide + off[:, None] * normals
            mid = 0.5 * (p[:-2] + p[2:])
            step = np.einsum("ij,ij->i", mid - p[1:-1], normals[1:-1])
            off[1:-1] = np.clip(off[1:-1] + c.band_gain * step, -left[1:-1], right[1:-1])
            off[-1] = np.clip(end_off, -left[-1], right[-1])   # end of view: on the guide line, or
                                                               # where the lap's racing line is there
        return guide + off[:, None] * normals, off

    # 3. Speed ----------------------------------------------------------------
    def speed(self, line, k, speed_now, memory=None):
        """memory (control/track_memory.py), once it knows the track: the bends beyond the
        view come from the map instead of an assumed sharp bend, and every stretch has
        its own grip factor learned lap to lap."""
        c = self.cfg
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        v_max = c.speed_max / c.speed_pct_per_mps
        v_min = c.min_speed / c.speed_pct_per_mps
        ka = np.abs(k)
        known = memory is not None and memory.known()
        grip = memory.grip_at(s) if known else np.ones(len(s))
        a_lat = c.lat_accel_mps2 * grip
        v_here = np.minimum(np.sqrt(a_lat / np.maximum(ka, 1e-3)), v_max)
        v_here[ka > self.k_limit(k)] = v_min                    # sharper than the car can turn that way
        # Past the view: always assume the sharpest bend this car can turn (camera-only
        # rule: the car must be able to slow down for it within what it sees). The map
        # (position error ~10-20 cm) may only make this slower, never faster. So the top
        # speed follows from the view length, the response time and the braking - a slow
        # car may reach 100%, a fast one is held back.
        k_next = self.k_car / c.turn_safety
        if known:
            k_next = max(k_next, memory.max_curv_ahead(s[-1], s[-1] + c.map_preview_m))
        v_here = np.append(v_here, np.sqrt(c.lat_accel_mps2 / k_next))
        s = np.append(s, s[-1] + 0.01)
        v_now = speed_now / c.speed_pct_per_mps
        dist = np.maximum(s - v_now * c.lag_s, 0.0)             # braking starts after the lag
        v_ok = np.sqrt(v_here ** 2 + 2 * c.brake_mps2 * dist)
        return float(np.clip(v_ok.min() * c.speed_pct_per_mps, c.min_speed, c.speed_max))

    def plan(self, st: TrackState, guide_pts: np.ndarray, speed_now: float, memory=None) -> Plan:
        c = self.cfg
        guide = _resample(guide_pts, c.step_m)
        normals = _normals(guide)
        left, right, trusted = self.corridor(st, guide, normals)
        end_off = 0.0
        if memory is not None and memory.race_ready():
            # Lap 3 on: the lap's racing line (outside - apex - outside) says where the line
            # should be at the end of the view; in between it is straightened on what the
            # camera sees (so a small error in where we are on the map cannot bend it).
            s_end = np.hypot(*guide[0]) + float(np.hypot(*np.diff(guide, axis=0).T).sum())
            end_off = float(memory.race_offset_ahead(np.array([s_end]))[0])
        line, _ = self.racing_line(guide, normals, left, right, end_off)
        k = curvature_along(line, c.curv_window_m)
        return Plan(guide=guide, line=line, left=left, right=right, curvature=k,
                    speed=self.speed(line, k, speed_now, memory), too_sharp=bool((np.abs(k) > self.k_limit(k)).any()),
                    edges_trusted=trusted)
