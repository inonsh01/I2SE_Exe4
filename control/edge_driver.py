"""Driver for the real car, which turns twice as sharp to the right as to the left.

Per frame:
  1. Find the road edges and the dashed line, and add them to a small map around the car.
     They are still known after they leave the camera's view.
  2. Work out where the car will be when a command sent now takes effect (~0.2 s later).
  3. Try many paths this car can really drive, and steer along the best one: far from the
     edges, near the dashed line, and never farther from every edge than a road allows.

Map coordinates: x right, y forward of the car's first pose, meters; heading + = right.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import real_car as car
from .background_turn import BackgroundTurn
from .car_model import EgoMotion
from .perception import TrackState

WHEEL_PCT = (0.0, 50.0, 100.0)
CURVATURE = (-1 / car.RADIUS_LEFT_M, car.STRAIGHT_CURVATURE, 1 / car.RADIUS_RIGHT_M)


@dataclass
class EdgeDriverConfig:
    speed: float = 28.0                 # Speed % while a safe path exists
    slow_speed: float = 25.0            # when none does: the slowest speed that surely moves the car
    start_frames: int = 5               # frames with a known road before moving
    lost_frames: int = 40               # frames without any road in view before stopping
    # Edges.
    edge_min_len_m: float = 0.06        # shorter marks are dashes or dirt
    thin_m: float = 0.024               # lines narrower than this are also found by brightness alone
    thin_contrast: float = 12.0         # (0-255): far away they are too pale for the road's colour test
    # Dashed line: seen farther than the edges, so it shows where they must be.
    line_max_y_m: float = 0.42
    line_min_conf: float = 0.3
    line_cost: float = 5.0
    line_slack_m: float = 0.010         # cost starts this long before the body reaches the unseen edge
    line_near_dash_m: float = 0.035     # the line counts only this close to a dash that was really seen
    view_m: tuple = (0.28, 0.45)        # use what is seen this far to the side / ahead
    # Map.
    cell_m: float = 0.005
    map_cells: int = 480                # wraps around; must be more than twice reach_cells
    reach_cells: int = 110              # what is farther from the car is forgotten
    # Path search: a chain of short arcs; after each one only the best different chains go on.
    arcs: int = 10
    arc_steps: int = 3
    step_m: float = 0.015
    arc_choices: int = 7                # steering choices per arc (the first arc has twice as many)
    keep: int = 2500
    same_m: float = 0.008               # chains that end this close together, in the same direction, are one
    same_rad: float = 0.08
    bend_change_cost: float = 0.0005    # prefers smooth paths
    clear_m: float = 0.05               # closer to an edge than this costs
    clear_cost: float = 3.0
    steer_change_cost: float = 0.0004
    motor_lag_s: float = 0.25           # how slowly speed and steering follow a command
    steer_lag_s: float = car.STEER_LAG_S


class EdgeDriver:
    WAITING, DRIVING, TIGHT, STOPPED = "WAITING", "DRIVING", "TIGHT", "STOPPED"

    def __init__(self, config: EdgeDriverConfig | None = None):
        c = self.cfg = config or EdgeDriverConfig()
        self.state, self.wheel, self.speed = self.WAITING, 50.0, 0.0
        self.used_state: TrackState | None = None
        self.path = None                                    # chosen path in camera coordinates (for the overlay)
        self.half_width = 0.06                              # of the road, learned while driving
        self._map = np.full((c.map_cells, c.map_cells), -1.0, np.float32)   # -1 unknown, 0 road ... 1 edge
        self._line = np.zeros_like(self._map)               # how surely the dashed line passes here
        self._x = self._y = self._h = self._v = self._k = 0.0
        self._sent: list = []                               # (time, wheel, speed), newest last
        self._t = None
        self._widths: list = []
        self._ready = self._lost = 0
        self._dark_lines = True                             # darker than the road, like the dashes
        self._ego = EgoMotion()
        self._room = BackgroundTurn()

    @property
    def laps(self) -> float:
        """Laps so far, from the car's total turning (a loop is one full turn)."""
        return abs(self._h) / (2 * np.pi)

    def step(self, st: TrackState, t: float, frame: np.ndarray | None = None) -> tuple[float, float]:
        """One frame, seen at time t (s) -> Wheel %, Speed %. The picture itself shows how much the car turned."""
        turn = None if frame is None else self._room.update(frame)
        dt = 0.04 if self._t is None else float(np.clip(t - self._t, 0.01, 0.2))
        self._t, self.used_state = t, st
        if st.bev_grid is None or "road" not in st.debug:   # perception does not know the road yet
            moving = self.state in (self.DRIVING, self.TIGHT)
            self._lost += 1
            if moving and self._lost < self.cfg.lost_frames:
                return self._send(t, self.wheel, self.cfg.slow_speed)
            self.state = self.STOPPED if moving or self.state == self.STOPPED else self.WAITING
            return self._send(t, 50.0, 0.0)
        self._move(st, t, dt, turn)
        self._remember(st)
        self._lost = self._lost + 1 if self._road_in_view(st) < 0.03 else 0
        if self._lost >= self.cfg.lost_frames or self.state == self.STOPPED:
            self.state = self.STOPPED                       # off the road: a person has to put it back
            return self._send(t, 50.0, 0.0)
        wheel, free = self._best_path(t)
        self._ready += 1
        if self._ready <= self.cfg.start_frames:
            return self._send(t, wheel, 0.0)
        self.state = self.DRIVING if free else self.TIGHT
        return self._send(t, wheel, self.cfg.speed if free else self.cfg.slow_speed)

    def _send(self, t, wheel, speed):
        self.wheel, self.speed = wheel, speed
        self._sent = [s for s in self._sent if s[0] > t - 1.0] + [(t, wheel, speed)]
        return wheel, speed

    def _command_at(self, t):
        """The command that was the newest one at time t."""
        old = [s for s in self._sent if s[0] <= t + 1e-6]
        return old[-1][1:] if old else (50.0, 0.0)

    def _follow_command(self, v, k, command, dt):
        """Speed and curvature after dt seconds under this command."""
        c = self.cfg
        v += (np.interp(command[1], car.SPEED_PCT, car.SPEED_MPS) - v) * (1 - np.exp(-dt / c.motor_lag_s))
        k += (np.interp(command[0], WHEEL_PCT, CURVATURE) - k) * (1 - np.exp(-dt / c.steer_lag_s))
        return float(v), float(k)

    # 1. Map ------------------------------------------------------------------
    def _move(self, st, t, dt, room_turn=None):
        """Where the car is now: turning from the room, distance from the floor, or else from the commands."""
        self._v, self._k = self._follow_command(self._v, self._k, self._command_at(t - dt - car.DELAY_S), dt)
        ds, turn = self._v * dt, self._v * dt * self._k
        seen = self._ego.update(st.debug["bev"], st.bev_valid, st.bev_grid)
        if seen.ok and abs(seen.ds) < 0.04 and abs(seen.dtheta) < 0.25:
            ds, turn = seen.ds, seen.dtheta
        if room_turn is not None:
            turn = room_turn
        self._h += turn / 2
        self._x += ds * np.sin(self._h)
        self._y += ds * np.cos(self._h)
        self._h += turn / 2

    def _road_in_view(self, st) -> float:
        return float(st.debug["road"][st.bev_valid].mean())

    def edges(self, st) -> np.ndarray:
        """Bird's-eye mask of the road edges: long lines and everything that is not road."""
        c, res = self.cfg, st.bev_grid[2]
        off = (st.bev_valid & ~st.debug["road"]).astype(np.uint8)
        _, label, stats, _ = cv2.connectedComponentsWithStats(off)
        length = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * res
        small = (length < c.edge_min_len_m) & (stats[:, cv2.CC_STAT_AREA] * res * res < 0.0005)
        small[0] = True
        return ~small[label] | self._thin_lines(st)

    def _thin_lines(self, st) -> np.ndarray:
        """Long thin lines that stand out from their surroundings, except the dashed one."""
        c, (x0, y0, res) = self.cfg, st.bev_grid
        light = cv2.GaussianBlur(cv2.cvtColor(st.debug["bev"], cv2.COLOR_BGR2LAB)[..., 0], (3, 3), 0)
        size = int(c.thin_m / res) | 1
        shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        dashes = np.zeros((0, 2)) if st.dashes is None else np.asarray(st.dashes)[:, :2]
        col, row = ((dashes[:, 0] - x0) / res).astype(int), ((y0 - dashes[:, 1]) / res).astype(int)
        inside = (row >= 0) & (row < light.shape[0]) & (col >= 0) & (col < light.shape[1])
        hats = [cv2.morphologyEx(light, kind, shape) for kind in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT)]
        if inside.sum() >= 3:
            dark, bright = (np.median(cv2.dilate(h, np.ones((5, 5), np.uint8))[row[inside], col[inside]]) for h in hats)
            self._dark_lines = bool(dark >= bright)
        line = ((hats[0 if self._dark_lines else 1] > c.thin_contrast) & st.bev_valid).astype(np.uint8)
        path = st.path if st.path is not None else dashes[np.argsort(dashes[:, 1])]
        if st.line_source == "dashes" and len(path) >= 2:   # far dashes run into one long line
            points = np.stack([(path[:, 0] - x0) / res, (y0 - path[:, 1]) / res], 1).round().astype(np.int32)
            cv2.polylines(line, [points[:, None]], False, 0, int(0.024 / res))
        _, label, stats, _ = cv2.connectedComponentsWithStats(line)
        long = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * res >= c.edge_min_len_m
        long[0] = False
        return long[label]

    def _match(self, st, edge):
        """Correct the position: shift and turn a little so the edges seen now fall on those in the map."""
        c = self.cfg
        x0, y0, res = st.bev_grid
        line = edge & (cv2.erode(edge.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)   # lines, not areas
        row, col = np.nonzero(line)
        X, Y = x0 + col * res, y0 - row * res
        use = (np.abs(X) < c.view_m[0]) & (Y < 0.25)
        X, Y = X[use], Y[use] + car.CAMERA_FORWARD_M
        if len(X) < 60:
            return
        pick = np.linspace(0, len(X) - 1, min(len(X), 300)).astype(int)
        X, Y = X[pick], Y[pick]
        near = self._map[np.ix_(*self._around())]
        if (near >= 0.5).sum() < 40:
            return
        far = 0.015
        dist = np.minimum(cv2.distanceTransform((near < 0.5).astype(np.uint8), cv2.DIST_L2, 5) * c.cell_m, far)
        side, ahead, turn = (q.ravel() for q in np.meshgrid(np.arange(-3, 4) * 0.002, np.arange(-2, 3) * 0.002,
                                                          np.radians(np.arange(-3, 4) * 0.4), indexing="ij"))
        sin, cos = np.sin(self._h + turn), np.cos(self._h + turn)
        x, y = self._x + side * cos + ahead * sin, self._y - side * sin + ahead * cos
        d = dist[self._cell(x[:, None] + X * cos[:, None] + Y * sin[:, None],
                            y[:, None] - X * sin[:, None] + Y * cos[:, None])].mean(axis=1)
        if d.min() > 0.006:                                 # they do not look like the same edges
            return
        d = d + 0.0004 * ((side / 0.004) ** 2 + (ahead / 0.004) ** 2 + (turn / np.radians(0.8)) ** 2)
        weight = np.exp(-(d - d.min()) / 0.0002)            # average of the best, finer than the steps
        weight /= weight.sum()
        self._x += float((x - self._x) @ weight)
        self._y += float((y - self._y) @ weight)
        self._h += float(turn @ weight)

    def _remember(self, st):
        c, n = self.cfg, self.cfg.map_cells
        edge = self.edges(st)
        self._match(st, edge)
        x0, y0, res = st.bev_grid
        row, col = np.nonzero(st.bev_valid[::2, ::2])
        row, col = 2 * row, 2 * col
        X, Y = x0 + col * res, y0 - row * res
        use = (np.abs(X) < c.view_m[0]) & (Y < c.view_m[1])
        row, col, X, Y = row[use], col[use], X[use], Y[use]
        ahead = Y + car.CAMERA_FORWARD_M
        sin, cos = np.sin(self._h), np.cos(self._h)
        gx = np.round((self._x + X * cos + ahead * sin) / c.cell_m).astype(int) % n
        gy = np.round((self._y - X * sin + ahead * cos) / c.cell_m).astype(int) % n
        now = np.full((n, n), -1.0, np.float32)
        now[gy, gx] = 0.0
        e = edge[row, col]
        now[gy[e], gx[e]] = 1.0
        blend = np.where(self._map < 0, now, 0.7 * self._map + 0.3 * now)
        self._map = np.where(now >= 0, blend, self._map).astype(np.float32)
        self._remember_line(st, now >= 0)
        around = np.ix_(*self._around())
        for grid, unknown in ((self._map, -1.0), (self._line, 0.0)):   # forget the rest: the map wraps around
            near = grid[around].copy()
            grid[:] = unknown
            grid[around] = near

    def _remember_line(self, st, seen):
        c, n = self.cfg, self.cfg.map_cells
        now = np.zeros((n, n), np.float32)
        if st.line_source == "dashes" and st.line_conf >= c.line_min_conf:
            p = st.path
            if p is None:
                y = np.arange(0.06, min(st.y_max_m, c.line_max_y_m), 0.01)
                p = np.stack([np.polyval(st.line_poly, y), y], 1)
            if len(p) >= 2:
                s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
                at = np.arange(0, s[-1], c.cell_m / 2)
                X, Y = np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])
                ok = Y < c.line_max_y_m
                if st.dashes is not None and len(st.dashes):
                    gap = np.hypot(X[:, None] - st.dashes[:, 0], Y[:, None] - st.dashes[:, 1])
                    ok &= gap.min(axis=1) < c.line_near_dash_m
                X, Y = X[ok], Y[ok] + car.CAMERA_FORWARD_M
                sin, cos = np.sin(self._h), np.cos(self._h)
                gx = np.round((self._x + X * cos + Y * sin) / c.cell_m).astype(int)
                gy = np.round((self._y - X * sin + Y * cos) / c.cell_m).astype(int)
                for i in (-1, 0, 1):
                    for j in (-1, 0, 1):
                        now[(gy + i) % n, (gx + j) % n] = 1.0
        update = seen | (now > 0)
        self._line = np.where(update, 0.8 * self._line + 0.2 * now, self._line).astype(np.float32)

    def _around(self):
        """Map rows and columns around the car."""
        c, m = self.cfg, self.cfg.reach_cells
        r = np.arange(-m, m + 1)
        return ((r + int(round(self._y / c.cell_m))) % c.map_cells,
                (r + int(round(self._x / c.cell_m))) % c.map_cells)

    def _cell(self, x, y):
        """Index into the area around the car."""
        c, m = self.cfg, self.cfg.reach_cells
        col = np.round(x / c.cell_m).astype(int) - int(round(self._x / c.cell_m)) + m
        row = np.round(y / c.cell_m).astype(int) - int(round(self._y / c.cell_m)) + m
        return np.clip(row, 0, 2 * m), np.clip(col, 0, 2 * m)

    def _learn_width(self, near):
        """Road width where the car is: first edge to the left + first edge to the right."""
        d, sides = np.arange(0, 0.16, 0.002), []
        for sign in (-1, 1):
            hit = near[self._cell(self._x + sign * d * np.cos(self._h), self._y - sign * d * np.sin(self._h))] >= 0.5
            sides.append(d[hit.argmax()] if hit.any() else np.nan)
        if 0.08 < sum(sides) < 0.20:
            self._widths = (self._widths + [sum(sides)])[-150:]
        if len(self._widths) > 10:
            self.half_width = float(np.percentile(self._widths, 35)) / 2 + 0.001

    # 2 + 3. Paths ---------------------------------------------------------------
    def _best_path(self, t) -> tuple[float, bool]:
        """Wheel % for the best path, and whether that path stays on the road."""
        c = self.cfg
        near = self._map[np.ix_(*self._around())]
        self._learn_width(near)
        dist = cv2.distanceTransform((near < 0.5).astype(np.uint8), cv2.DIST_L2, 5) * c.cell_m
        line = self._line[np.ix_(*self._around())] > 0.15
        to_line = (cv2.distanceTransform((~line).astype(np.uint8), cv2.DIST_L2, 5) * c.cell_m
                   if line.any() else np.zeros_like(dist))

        # The price of being at each place, and where the car's body would be over an edge.
        room = car.WIDTH_M / 2 + 0.001
        price = c.clear_cost * np.clip((c.clear_m - dist) / c.clear_m, 0, 1) ** 2
        price += c.line_cost * np.clip((to_line - self.half_width + room + c.line_slack_m) / 0.03, 0, 1) ** 2
        # Farther from every edge than a road allows: there is an edge not seen yet.
        price += 4 * np.clip((dist - self.half_width - 0.005) / 0.05, 0, 1) ** 2
        blocked = (dist < room) | (dist > 2 * self.half_width - room)

        x, y, h, v, k = self._x, self._y, self._h, self._v, self._k
        steps = 5
        sub = car.DELAY_S / steps
        for i in range(steps):                               # until a command sent now takes effect
            v, k = self._follow_command(v, k, self._command_at(t - car.DELAY_S + i * sub), sub)
            h += v * sub * k
            x, y = x + v * sub * np.sin(h), y + v * sub * np.cos(h)

        f32 = np.float32                                    # twice as fast as the default, and exact enough
        price = price.astype(f32)
        X, Y, H, K = (np.array([q], f32) for q in (x, y, h, k))
        follow = 1 - np.exp(-c.step_m / max(v, 0.12) / c.steer_lag_s)
        cost, hits = np.zeros(1, f32), np.zeros(1, bool)
        arc = np.array([np.interp(self.wheel, WHEEL_PCT, CURVATURE)], f32)
        steps_back = []                                     # per arc: end points and which chain each came from
        first = arc
        for i in range(c.arcs):
            count = c.arc_choices * (2 if i == 0 else 1)
            choices = np.linspace(CURVATURE[0] * 0.97, CURVATURE[2] * 0.97, count, dtype=f32)
            parent, new = np.repeat(np.arange(len(X)), len(choices)), np.tile(choices, len(X))
            change = c.steer_change_cost if i == 0 else c.bend_change_cost
            cost = cost[parent] + change * (new - arc[parent]) ** 2
            X, Y, H, K, hits, arc = X[parent], Y[parent], H[parent], K[parent], hits[parent], new
            first = new if i == 0 else first[parent]
            for _ in range(c.arc_steps):
                K = K + (arc - K) * follow
                H = H + K * c.step_m
                X, Y = X + c.step_m * np.sin(H), Y + c.step_m * np.cos(H)
                for ahead, weight in ((0.0, 1.0), (0.05, 0.5)):  # rear axle, front of the car
                    cell = self._cell(X + ahead * np.sin(H), Y + ahead * np.cos(H))
                    cost += weight * price[cell]
                    if ahead == 0.0:
                        hits = hits | blocked[cell]
                cost += 6 * hits
            order = np.argsort(cost)
            free = order[~hits[order]]
            if len(free) > 300:                             # enough chains stay on the road: drop the others
                order = free
            place = np.round(np.stack([X / c.same_m, Y / c.same_m, H / c.same_rad], 1)[order]).astype(np.int64)
            key = place @ np.array([1, 10 ** 4, 10 ** 8])
            use = order[np.sort(np.unique(key, return_index=True)[1])[: c.keep]]
            X, Y, H, K, cost, hits, arc, first = (q[use] for q in (X, Y, H, K, cost, hits, arc, first))
            steps_back.append((X, Y, parent[use]))
        best = int(np.argmin(cost))
        points, at = [], best
        for px, py, came_from in reversed(steps_back):
            points.append((px[at], py[at]))
            at = came_from[at]
        dx, dy = (np.array(points[::-1]) - (self._x, self._y)).T
        sin, cos = np.sin(self._h), np.cos(self._h)
        self.path = np.stack([dx * cos - dy * sin, dx * sin + dy * cos - car.CAMERA_FORWARD_M], 1)
        return float(np.interp(first[best], CURVATURE, WHEEL_PCT)), not hits[best]
