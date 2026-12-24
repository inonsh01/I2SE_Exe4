"""Overlay (FR-O1/FR-O2): yellow reference line + Wheel % / Speed % on a camera frame.

One function used everywhere: simulator races, recorded videos and (later) the
live car, so all of them look the same. Works at any frame size.
"""

from __future__ import annotations

import cv2
import numpy as np

from .camera_model import CameraModel
from .perception import TrackState, draw_line_overlay

GREEN = (80, 240, 80)


def _text(img, s, org, scale, color, thick):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


RACING = (255, 80, 255)                               # magenta: the line the car actually aims for
EDGE = (40, 40, 255)                                  # red: the road borders, as the car sees them


def _center_x(state: TrackState, y: float) -> float:
    """X of the found line at distance y (0 = straight ahead of the car if there is none)."""
    if state.path is not None and len(state.path) >= 2 and np.all(np.diff(state.path[:, 1]) > 0):
        if state.path[0, 1] <= y <= state.path[-1, 1]:
            return float(np.interp(y, state.path[:, 1], state.path[:, 0]))
    x = state.line_x(y)
    return x if np.isfinite(x) else 0.0


def road_borders(state: TrackState, half_width_m: float = 0.025, y_range=(0.07, 0.5), step_m: float = 0.01):
    """Left and right road borders (lists of (N, 2) X,Y runs, meters) from perception's drivable map.

    On each row ahead: from the line outward to where the road ends, in the part the camera
    sees. The map is shrunk by the car's half width (perception), so that is added back to
    get the painted border. These are the walls the planner keeps the car inside.
    """
    out = {-1: [], 1: []}
    if state.drivable is None or state.bev_grid is None or state.bev_valid is None:
        return out[-1], out[1]
    x0, y0, res = state.bev_grid
    drv, valid = state.drivable, state.bev_valid
    H, W = drv.shape
    runs = {-1: [], 1: []}
    for y in np.arange(y_range[0], y_range[1], step_m):
        row = int(round((y0 - y) / res))
        col = int(round((_center_x(state, y) - x0) / res))
        found = {-1: None, 1: None}
        if 0 <= row < H and 0 <= col < W and drv[row, col]:
            for sign in (-1, 1):
                cols = np.arange(col, -1, -1) if sign < 0 else np.arange(col, W)
                off = np.nonzero(~drv[row, cols])[0]
                if len(off) and valid[row, cols[off[0]]]:            # the road ends where the camera sees
                    found[sign] = (x0 + cols[off[0]] * res + sign * half_width_m, y)
        for sign in (-1, 1):
            if found[sign] is not None:
                runs[sign].append(found[sign])
            elif runs[sign]:
                out[sign].append(np.array(runs[sign]))
                runs[sign] = []
    for sign in (-1, 1):
        if runs[sign]:
            out[sign].append(np.array(runs[sign]))
    return out[-1], out[1]


def draw_borders(out: np.ndarray, state: TrackState, cam: CameraModel, thickness: int,
                 half_width_m: float = 0.025) -> np.ndarray:
    sx, sy = out.shape[1] / cam.p.width, out.shape[0] / cam.p.height
    for side in road_borders(state, half_width_m):
        for run in side:
            if len(run) < 3:                                     # a single row is not a border
                continue
            u, v, vis = cam.ground_to_image(run[:, 0], run[:, 1])
            pts = np.stack([u[vis] * sx, v[vis] * sy], axis=1)
            if len(pts) >= 2:
                cv2.polylines(out, [np.round(pts).astype(np.int32)], False, EDGE, thickness, cv2.LINE_AA)
    return out


def draw_overlay(frame: np.ndarray, state: TrackState, cam: CameraModel, wheel: float, speed: float,
                 drive_state: str | None = None, debug: bool = True,
                 racing_line: np.ndarray | None = None, borders: bool = True,
                 half_width_m: float = 0.025) -> np.ndarray:
    """Return a copy of `frame` with the overlay drawn on it.
    racing_line (optional, FR-O2): the planned line (X, Y in m), drawn thin in magenta.
    borders: the road borders the car sees, in red."""
    h, w = frame.shape[:2]
    k = h / 360.0                                     # scale everything with the frame height
    out = frame.copy()
    if borders:
        out = draw_borders(out, state, cam, max(2, int(round(3 * k))), half_width_m)
    out = draw_line_overlay(out, state, cam, thickness=max(2, int(round(5 * k))))
    if racing_line is not None and len(racing_line) >= 2:
        u, v, vis = cam.ground_to_image(racing_line[:, 0], racing_line[:, 1])
        sx, sy = w / cam.p.width, h / cam.p.height
        pts = np.stack([u[vis] * sx, v[vis] * sy], axis=1)
        if len(pts) >= 2:
            cv2.polylines(out, [np.round(pts).astype(np.int32)], False, RACING, max(2, int(round(3 * k))), cv2.LINE_AA)
    scale, thick = 0.9 * k, max(2, int(round(2 * k)))
    x0 = w - int(230 * k)
    _text(out, f"Wheel: {wheel:.0f}%", (x0, h - int(70 * k)), scale, GREEN, thick)
    _text(out, f"Speed: {speed:.0f}%", (x0, h - int(35 * k)), scale, GREEN, thick)
    if debug:
        color = (255, 255, 255) if drive_state in (None, "NORMAL") else (0, 165, 255)
        label = f"{drive_state or ''}  {state.line_source}  conf={state.line_conf:.2f}".strip()
        _text(out, label, (int(15 * k), int(30 * k)), 0.6 * k, color, max(1, int(round(1.5 * k))))
    return out
