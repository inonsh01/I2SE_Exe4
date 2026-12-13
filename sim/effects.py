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
    # Harder conditions (off by default; tools/benchmark.py --realism turns them on).
    glare_spots: int = 0                  # ceiling-light reflections on the floor (fixed to the world)
    shadows: int = 0                      # darker areas on the floor (fixed to the world)
    shadow_depth: float = 0.3             # how much darker a shadow is at its middle (0.3 = 30%)
    shake_px: float = 0.0                 # camera vibration: random shift per frame (px)
    shake_deg: float = 0.0                # ... and rotation (degrees)


class Effects:
    def __init__(self, params: EffectParams | None = None, seed: int | None = None):
        self.p = params or EffectParams()
        self.rng = np.random.default_rng(seed)
        self._gain = 1.0

    def world(self, image: np.ndarray, px_per_m: float) -> np.ndarray:
        """Glare and shadows drawn on the top-down track image, so they move with the floor."""
        p = self.p
        if not p.enabled or (p.glare_spots <= 0 and p.shadows <= 0):
            return image
        h, w = image.shape[:2]
        light = np.zeros((h, w), np.float32)
        for sign, n, r_m, amp in ((+1, p.glare_spots, (0.04, 0.12), 0.9), (-1, p.shadows, (0.10, 0.35), p.shadow_depth)):
            for _ in range(n):
                spot = np.zeros((h, w), np.float32)
                cx, cy = self.rng.uniform(0, w), self.rng.uniform(0, h)
                ax = self.rng.uniform(*r_m) * px_per_m
                ay = ax * self.rng.uniform(0.4, 1.0)
                cv2.ellipse(spot, (int(cx), int(cy)), (int(ax), int(ay)), self.rng.uniform(0, 180), 0, 360, 1.0, -1)
                spot = cv2.GaussianBlur(spot, (0, 0), ax / 3)
                light += sign * amp * self.rng.uniform(0.5, 1.0) * spot
        img = image.astype(np.float32)
        glare = np.clip(light, 0, None)[..., None]
        shade = np.clip(-light, 0, 0.6)[..., None]
        img = img * (1 - shade)                         # shadow: darker
        img = img + (255 - img) * np.clip(glare, 0, 1)  # glare: toward white
        return np.clip(img, 0, 255).astype(np.uint8)

    def apply(self, frame: np.ndarray, speed_mps: float = 0.0) -> np.ndarray:
        p = self.p
        if not p.enabled:
            return frame
        out = frame
        if p.shake_px > 0 or p.shake_deg > 0:
            h, w = out.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2, h / 2), self.rng.normal(0, p.shake_deg), 1.0)
            m[:, 2] += self.rng.normal(0, p.shake_px, 2)
            out = cv2.warpAffine(out, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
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
