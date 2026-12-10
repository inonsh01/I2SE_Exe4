"""Camera geometry used by perception: ground point <-> image pixel.

Same pinhole + radial-distortion model as the simulator's camera, so a point
on the floor maps to the same pixel in both. Values come from calibration
(docs/calibration.md) and must match the real car's camera.

Ground coordinates are relative to the camera, on the floor:
  X = meters to the right, Y = meters forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CameraModelParams:
    width: int = 640
    height: int = 360
    hfov_deg: float = 100.0
    height_m: float = 0.045
    pitch_deg: float = 0.0     # positive = looking down
    k1: float = 0.12           # radial (barrel) distortion


class CameraModel:
    def __init__(self, params: CameraModelParams | None = None):
        self.p = p = params or CameraModelParams()
        self.fx = (p.width / 2) / np.tan(np.radians(p.hfov_deg) / 2)
        self.cx, self.cy = p.width / 2, p.height / 2

    def ground_to_image(self, X, Y):
        """Floor points (meters) -> distorted pixel (u, v) and a 'visible' mask."""
        p = self.p
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        pitch = np.radians(p.pitch_deg)
        x = X
        y = -Y * np.sin(pitch) + p.height_m * np.cos(pitch)
        z = Y * np.cos(pitch) + p.height_m * np.sin(pitch)
        in_front = z > 1e-6
        z = np.where(in_front, z, 1.0)
        xu, yu = x / z, y / z
        # Apply distortion: find r_d with r_d * (1 + k1 r_d^2) = r_u (Newton).
        ru = np.hypot(xu, yu)
        rd = ru.copy()
        for _ in range(6):
            rd -= (rd + p.k1 * rd ** 3 - ru) / (1 + 3 * p.k1 * rd ** 2)
        scale = np.where(ru > 1e-9, rd / np.maximum(ru, 1e-9), 1.0)
        u = self.fx * xu * scale + self.cx
        v = self.fx * yu * scale + self.cy
        visible = in_front & (u >= 0) & (u <= p.width - 1) & (v >= 0) & (v <= p.height - 1)
        return u, v, visible
