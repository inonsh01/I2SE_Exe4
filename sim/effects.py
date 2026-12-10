"""Cheap realism effects: make simulated frames look like the real WiFi camera.

They also act as "domain randomization": if perception works on frames with
random blur, brightness and noise, it is less likely to fail on the real car.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class EffectParams:
    enabled: bool = True
    motion_blur_px_per_mps: float = 10.0  # blur length (px) per m/s of speed
    brightness_jitter: float = 0.15       # +- fraction, changes slowly over time
    noise_std: float = 4.0                # pixel noise (0-255 scale)
    jpeg_quality: int = 60                # compression artifacts; 0 = off


class Effects:
    def __init__(self, params: EffectParams | None = None, seed: int | None = None):
        self.p = params or EffectParams()
        self.rng = np.random.default_rng(seed)
        self._gain = 1.0

    def apply(self, frame: np.ndarray, speed_mps: float = 0.0) -> np.ndarray:
        p = self.p
        if not p.enabled:
            return frame
        out = frame
        k = int(p.motion_blur_px_per_mps * speed_mps)
        if k >= 2:
            # Forward motion mostly smears the near ground vertically.
            kernel = np.full((k, 1), 1.0 / k, np.float32)
            h = out.shape[0]
            out = out.copy()
            out[h // 2:] = cv2.filter2D(out[h // 2:], -1, kernel)
        if p.brightness_jitter > 0:
            target = 1 + self.rng.uniform(-p.brightness_jitter, p.brightness_jitter)
            self._gain += (target - self._gain) * 0.05
            out = cv2.convertScaleAbs(out, alpha=self._gain, beta=0)
        if p.noise_std > 0:
            noise = self.rng.normal(0, p.noise_std, out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if p.jpeg_quality > 0:
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, p.jpeg_quality])
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return out
