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
    # The road's width when it is known (the course photos: 11.4 cm on every board). The guide
    # line is the road's middle, so a side with no edge seen still has (width/2 - the car's half
    # width - margin) of room - a sharp corner is taken wide even with one border out of view.
    # (The dotted line's own corners are tighter than the car can turn: 5-6 cm against 11.)
    known_road_width_m: float | None = None
    # A cap on the road's width (course 3: the road coming back runs right alongside, with only
    # a thin solid line between them, and the camera sees one wide road - the racing line then
    # cut a corner into the other lane, 20261229_133844). The plan stays within
    # (width/2 - the car's half width - margin) of the guide line, whatever the map says, and
    # the road guess keeps to the car's own lane of a stretch twice as wide. None = off.
    lane_width_m: float | None = None
    # Keep to the OUTSIDE of tight left bends: in view of a left bend sharper than
    # left_outside_k (1/m), the racing line stays at least left_outside_m right of the
    # guide, from a few cm ahead through the bend. The car turns left only at a ~20 cm
    # radius; course 6's hump is a 14 cm left bend - only the outside of it is wide enough.
    # Cutting to the inside (the usual racing line) makes it tighter still. 0 = off.
    left_outside_m: float = 0.0
    left_outside_k: float = 4.0
    # Cut the inside of bends: the line runs apex_cut_gain m per 1/m of the guide's curvature
    # (averaged over +-10 cm) to the inside, at most apex_cut_m. Through an S of tight bends
    # this is the straightest line; on course 6 the car's left turn (20 cm) makes the hump
    # only this way (an ideal driver in the simulator: 0 off-tracks at 4.5 cm, 3 at 3 cm, 4 on
    # the middle; 4.5 cm on left bends with 2 cm on right ones keeps it 4.9 cm from the middle at
    # most). 0 = off.
    apex_cut_m: float = 0.0
    # Drive the course map's racing line (control/track_memory.py): along the line the camera
    # sees, each point moved by the map's offset that far ahead (outside before a bend, its
    # apex, outside after). Needs a located map with a racing line; else the usual line.
    map_line: bool = False
    map_line_inside: float = 1.0        # at most this much (m) of the map line's cut to the inside of a bend
    map_line_inside_right: float = 0.02  # ...of a right bend (the steering cuts them already; more ran
                                         # over the inside of course 6's 2nd bend in the simulator)
    apex_cut_right_m: float = 0.02      # ...and at most this on right bends (the car turns right tightly)
    apex_cut_gain: float = 0.01
    right_outside_m: float = 0.0       # the same for tight right bends (keep left of the line)
    # A sharp bend at the end of the view: the corner goes on past it (the boards' sharp corners
    # turn ~90 deg). The guide is extended along the rest of the corner and a straight after it,
    # so the racing line can take the whole corner wide - not only its first few cm. The camera
    # corrects it as the real corner comes into view. corner_extend_k <= 0: off.
    corner_extend_k: float = 0.0        # bend sharper than this (1/m) in the last part of the view
    corner_turn_deg: float = 90.0       # the corner turns this much in all
    corner_after_m: float = 0.15        # straight after it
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
    # Racing line: within the corridor, the line that asks least of the car - each point's
    # curvature against the car's limit on that side (a weak left counts more), starting
    # along the car's heading. Outside - apex - outside follows from that by itself.
    racing_line: bool = True            # False: drive on the guide line itself (no cutting bends)
    line_iters: int = 8                 # re-solves (sides of the bends, the corridor's edges)
    line_ridge: float = 1e-3            # pull toward the guide where the line is free
    line_peak: float = 0.0              # reweighting toward the sharpest point (0 = least squares;
                                        # reweighting made the peaks worse in the checks)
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
        self.road_half = (c.known_road_width_m / 2 if c.known_road_width_m   # learned from trusted corridors
                          else c.road_half_default_m)
        if c.lane_width_m:
            self.road_half = c.lane_width_m / 2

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

    def _extend_corner(self, guide: np.ndarray) -> np.ndarray:
        """Continue a corner that runs out of the view: with its curvature at the end of the
        view until it has turned corner_turn_deg from the guide's start, then straight."""
        c = self.cfg
        if len(guide) < 6:
            return guide
        d = np.diff(guide, axis=0)
        h = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))             # heading, + = to the right
        n_end = max(2, int(round(0.05 / c.step_m)))
        k_end = (h[-1] - h[-1 - n_end]) / (n_end * c.step_m)
        if abs(k_end) < c.corner_extend_k:
            return guide
        side = float(np.sign(k_end))
        left = np.radians(c.corner_turn_deg) - side * (h[-1] - h[0])  # turn still to come
        if left <= np.radians(5):
            return guide
        k = side * min(abs(k_end), self.k_limit(np.array([k_end]))[0] * 2)
        pts, p, hd = [], guide[-1].copy(), float(h[-1])
        turned = 0.0
        while turned < left:
            hd += k * c.step_m
            turned += abs(k) * c.step_m
            p = p + c.step_m * np.array([np.sin(hd), np.cos(hd)])
            pts.append(p.copy())
        for _ in range(int(round(c.corner_after_m / c.step_m))):
            p = p + c.step_m * np.array([np.sin(hd), np.cos(hd)])
            pts.append(p.copy())
        return np.vstack([guide, np.array(pts)])

    # 1. Corridor -------------------------------------------------------------
    def corridor(self, st: TrackState, guide: np.ndarray, normals: np.ndarray):
        c = self.cfg
        n = len(guide)
        side_free = c.corridor_default_m
        if c.known_road_width_m:
            side_free = max(side_free, c.known_road_width_m / 2 - c.car_half_width_m - c.margin_m)
        if c.lane_width_m:
            side_free = min(side_free, self._lane_room())
        default = np.full(n, side_free)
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
        left = np.where(trusted, left - c.margin_m, np.minimum(np.nan_to_num(left, nan=side_free), side_free))
        right = np.where(trusted, right - c.margin_m, np.minimum(np.nan_to_num(right, nan=side_free), side_free))
        top = min(c.corridor_max_m, self._lane_room()) if c.lane_width_m else c.corridor_max_m
        left = np.clip(left, 0.0, top)
        right = np.clip(right, 0.0, top)
        if trusted.mean() > 0.5 and not c.lane_width_m:   # remember how wide the road is (for the road guide)
            half = float(np.median((left + right)[trusted])) / 2 + c.margin_m + c.car_half_width_m
            self.road_half += 0.2 * (half - self.road_half)
        return left, right, bool(trusted.mean() > 0.5)

    def _lane_room(self) -> float:
        """How far the plan may go either side of the guide line in a road lane_width_m wide."""
        c = self.cfg
        return max(0.0, c.lane_width_m / 2 - c.car_half_width_m - c.margin_m)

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
                if c.lane_width_m and span[hi] - span[lo] + 2 * c.car_half_width_m > 1.5 * c.lane_width_m:
                    # Two lanes side by side seen as one road: keep to the lane nearer to
                    # the car's own path (q), along that lane's outer edge.
                    off = span[lo] + half_in if abs(span[lo]) <= abs(span[hi]) else span[hi] - half_in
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
    def apex_cut(self, guide: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """The guide moved to the inside of its bends (apex_cut_m, apex_cut_gain)."""
        c = self.cfg
        k = curvature_along(guide, c.step_m * 2)
        w = max(1, int(round(0.10 / c.step_m)))
        pad = np.r_[np.full(w, k[0]), k, np.full(w, k[-1])]
        k = np.convolve(pad, np.ones(2 * w + 1) / (2 * w + 1), "same")[w:-w]
        off = np.clip(c.apex_cut_gain * k, -c.apex_cut_m, min(c.apex_cut_right_m, c.apex_cut_m))   # + = right
        return guide + normals * off[:, None]

    def racing_line(self, guide, normals, left, right, end_off: float | None = None):
        """end_off: where the line must be at the end of the view (the lap's racing line,
        from the track memory); None = free (it may run out wide after a bend).

        Solved directly: with each bend's side known, the cost is quadratic in the offsets
        (least squares); re-solved a few times for the sides and to stay inside the corridor."""
        c = self.cfg
        n = len(guide)
        if n < 3:
            return guide.copy(), np.zeros(n)
        lo, hi = -left, right
        x0 = float(np.clip(-guide[0, 0] * normals[0, 0], lo[0], hi[0]))   # the car is here
        h = float(np.mean(np.hypot(*np.diff(guide, axis=0).T)))
        behind = guide[0] + x0 * normals[0] - np.array([0.0, h])       # ...pointing straight ahead
        # Points q = [behind, guide + off * normals]; second differences d_i = q_i - 2 q_i+1 + q_i+2
        # are linear in off: d = base + A @ off.
        Q0 = np.vstack([behind, guide])
        base = (Q0[:-2] - 2 * Q0[1:-1] + Q0[2:]).reshape(-1)
        A = np.zeros((2 * (n - 1), n))
        for i in range(n - 1):
            for col, coef in ((i - 1, 1.0), (i, -2.0), (i + 1, 1.0)):    # q index i+? -> off index
                if 0 <= col < n:
                    A[2 * i:2 * i + 2, col] = coef * normals[col]
        fixed = {0: x0}
        if end_off is not None:
            fixed[n - 1] = float(np.clip(end_off, lo[-1], hi[-1]))
        off = np.zeros(n)
        off[0] = x0
        for _ in range(c.line_iters):
            d = (base + A @ off).reshape(-1, 2)
            t = np.vstack([behind, guide + off[:, None] * normals])
            t = t[2:] - t[:-2]
            right_bend = (t[:, 1] * d[:, 0] - t[:, 0] * d[:, 1]) >= 0
            lim = np.where(right_bend, self.k_right, self.k_left)
            w = 1.0 / lim
            if c.line_peak > 0 and _ > 0:
                # sharpest points weigh more: toward the smallest PEAK, not the average
                ratio = np.hypot(d[:, 0], d[:, 1]) / h ** 2 / lim
                w = w * (ratio / max(ratio.max(), 1e-9) + 0.05) ** c.line_peak
            w = np.repeat(w, 2)
            free = np.array([k not in fixed for k in range(n)])
            fx = np.array([fixed.get(k, 0.0) for k in range(n)])
            Aw, bw = A * w[:, None], (base + A[:, ~free] @ fx[~free]) * w
            # a tiny pull to the guide keeps an otherwise free point where it is
            M = np.vstack([Aw[:, free], c.line_ridge * np.eye(free.sum())])
            rhs = np.concatenate([-bw, np.zeros(free.sum())])
            sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
            new = fx.copy()
            new[free] = sol
            out = free & ((new < lo - 1e-9) | (new > hi + 1e-9))
            off = np.clip(new, lo, hi)
            if c.line_peak <= 0 and not out.any() and np.array_equal(right_bend, getattr(self, "_rb", None)):
                break
            for k in np.nonzero(out)[0]:
                fixed[int(k)] = float(off[k])                          # rests on the edge
            self._rb = right_bend
        # Keep it only if it asks less of the car at its sharpest point than the middle of the
        # road does (a U-turn on a narrow road can come out sharper): never worse than that.
        middle = np.clip(np.zeros(n), lo, hi)                          # (0 unless kept to one side)
        middle[0] = x0
        if end_off is not None:
            middle[-1] = fixed[n - 1]
        if self._peak_need(guide + middle[:, None] * normals) < self._peak_need(guide + off[:, None] * normals):
            off = middle
        return guide + off[:, None] * normals, off

    def _peak_need(self, line) -> float:
        """The sharpest curve along the line, as a share of the car's limit on that side."""
        k = curvature_along(line, self.cfg.curv_window_m)
        return float(np.max(np.abs(k) / self.k_limit(k))) if len(k) else 0.0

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

    def _left_outside(self, guide, left, right, keep: float | None = None):
        """The corridor's left side moved right of the guide (keep to the outside) through a
        tight left bend in view; ramped in from 3 to 13 cm ahead, so the line eases over."""
        c = self.cfg
        k = curvature_along(guide, c.curv_window_m)
        tight = np.nonzero(k < -c.left_outside_k)[0]
        if not len(tight):
            return left
        s = np.hypot(*guide[0]) + np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(guide, axis=0).T))])
        end = int(tight[-1]) + 1
        ramp = np.clip((s - 0.03) / 0.10, 0.0, 1.0)
        keep = c.left_outside_m if keep is None else keep
        floor = np.minimum(keep * ramp, right)                          # never past the right side
        left = left.copy()
        left[1:end] = np.minimum(left[1:end], -floor[1:end])            # lo = -left >= floor
        return left

    def plan(self, st: TrackState, guide_pts: np.ndarray, speed_now: float, memory=None) -> Plan:
        c = self.cfg
        guide = _resample(guide_pts, c.step_m)
        if c.corner_extend_k > 0:
            guide = self._extend_corner(guide)
        normals = _normals(guide)
        left, right, trusted = self.corridor(st, guide, normals)
        if c.left_outside_m > 0 and len(guide) >= 3:
            left = self._left_outside(guide, left, right)
        if c.right_outside_m > 0 and len(guide) >= 3:
            right = self._left_outside(guide * np.array([-1.0, 1.0]), right, left, c.right_outside_m)
        end_off = None
        if memory is not None and memory.race_ready():
            # Lap 3 on: the lap's racing line (outside - apex - outside) says where the line
            # should be at the end of the view; in between it is straightened on what the
            # camera sees (so a small error in where we are on the map cannot bend it).
            s_end = np.hypot(*guide[0]) + float(np.hypot(*np.diff(guide, axis=0).T).sum())
            end_off = float(memory.race_offset_ahead(np.array([s_end]))[0])
        if c.map_line and memory is not None and memory.race_ready() and len(guide) >= 2:
            along = np.hypot(*guide[0]) + np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(guide, axis=0).T))])
            off = memory.race_offset_ahead(along)
            k_road = memory.curv[np.round((memory.s + along) / memory.cfg.bin_m).astype(int) % len(memory.curv)]
            inside = (np.sign(off) == np.sign(k_road)) & (np.abs(k_road) > 3.0)   # + = right, both
            off = np.where(inside, np.clip(off, -c.map_line_inside, c.map_line_inside), off)
            off = np.where(inside & (k_road > 0), np.minimum(off, c.map_line_inside_right), off)
            line = guide + normals * off[:, None]
        elif c.apex_cut_m > 0 and len(guide) >= 3:
            line = self.apex_cut(guide, normals)
        elif c.racing_line:
            line, _ = self.racing_line(guide, normals, left, right, end_off)
        else:
            line = guide
        k = curvature_along(line, c.curv_window_m)
        return Plan(guide=guide, line=line, left=left, right=right, curvature=k,
                    speed=self.speed(line, k, speed_now, memory), too_sharp=bool((np.abs(k) > self.k_limit(k)).any()),
                    edges_trusted=trusted)
