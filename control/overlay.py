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


def draw_overlay(frame: np.ndarray, state: TrackState, cam: CameraModel, wheel: float, speed: float,
                 drive_state: str | None = None, debug: bool = True) -> np.ndarray:
    """Return a copy of `frame` with the overlay drawn on it."""
    h, w = frame.shape[:2]
    k = h / 360.0                                     # scale everything with the frame height
    out = draw_line_overlay(frame.copy(), state, cam, thickness=max(2, int(round(5 * k))))
    scale, thick = 0.9 * k, max(2, int(round(2 * k)))
    x0 = w - int(230 * k)
    _text(out, f"Wheel: {wheel:.0f}%", (x0, h - int(70 * k)), scale, GREEN, thick)
    _text(out, f"Speed: {speed:.0f}%", (x0, h - int(35 * k)), scale, GREEN, thick)
    if debug:
        color = (255, 255, 255) if drive_state in (None, "NORMAL") else (0, 165, 255)
        label = f"{drive_state or ''}  {state.line_source}  conf={state.line_conf:.2f}".strip()
        _text(out, label, (int(15 * k), int(30 * k)), 0.6 * k, color, max(1, int(round(1.5 * k))))
    return out
