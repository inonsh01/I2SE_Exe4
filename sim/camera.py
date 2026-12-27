"""Virtual FPV camera.

The track is flat, so what a camera sees of it is exactly a perspective warp
(a homography) of the top-down track image. We build that homography from the
camera's height, pitch and field of view, warp the track image, and paint the
"room" above the horizon.

Camera frame (OpenCV convention): x right, y down, z forward.
World frame: x right, y down (like the track image), z INTO the floor,
so a camera at height h sits at z = -h.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from control import real_car


@dataclass
class CameraParams:
    width: int = 640
    height: int = 360
    hfov_deg: float = 100.0      # horizontal field of view (estimate, see docs/calibration.md)
    height_m: float = 0.045      # camera height above the track (estimate)
    pitch_deg: float = 0.0       # tilt down (positive = looking down). Real videos show the
                                 # horizon at ~50% of frame height => camera roughly level
    forward_m: float = 0.03      # camera position ahead of the car's rear axle
    k1: float = 0.12             # radial (barrel) lens distortion; 0 = none
    max_dist_m: float = 4.0      # ground farther than this is not drawn
    supersample: int = 2         # render bigger, then shrink (less aliasing)
    room: bool = False           # things around the track that move when the car turns (else: plain)


def real_camera() -> CameraParams:
    """The real car's camera, as measured (docs/calibration.md)."""
    return CameraParams(hfov_deg=real_car.CAMERA_HFOV_DEG, height_m=real_car.CAMERA_HEIGHT_M,
                        pitch_deg=real_car.CAMERA_PITCH_DEG, forward_m=real_car.CAMERA_FORWARD_M,
                        k1=real_car.CAMERA_K1, room=True)


def _room_picture(width=2048, height=512) -> np.ndarray:
    """All-around picture of a made-up room: doors, windows, furniture. Always the same."""
    rng = np.random.default_rng(1)
    room = np.full((height, width, 3), 190, np.uint8)
    for _ in range(140):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        w, h = (int(q) for q in rng.integers(12, 130, 2))
        color = tuple(int(q) for q in rng.integers(40, 235, 3))
        cv2.rectangle(room, (x, y), (min(x + w, width - 1), y + h), color, -1)
    return room


class Camera:
    def __init__(self, params: CameraParams | None = None, sky: np.ndarray | None = None):
        self.p = p = params or CameraParams()
        self.fx = (p.width / 2) / np.tan(np.radians(p.hfov_deg) / 2)
        self.cx, self.cy = p.width / 2, p.height / 2
        ss = p.supersample

        # Distortion: final (distorted) pixel -> where to sample in an undistorted canvas.
        u, v = np.meshgrid(np.arange(p.width * ss) / ss, np.arange(p.height * ss) / ss)
        xn, yn = (u - self.cx) / self.fx, (v - self.cy) / self.fx
        f = 1 + p.k1 * (xn ** 2 + yn ** 2)
        xu, yu = xn * f, yn * f
        pad_x = int(np.ceil(max(0.0, np.abs(xu).max() * self.fx - self.cx))) + 2
        pad_y = int(np.ceil(max(0.0, np.abs(yu).max() * self.fx - self.cy))) + 2
        self.canvas_size = ((p.width + 2 * pad_x) * ss, (p.height + 2 * pad_y) * ss)
        self.map_x = ((xu * self.fx + self.cx + pad_x) * ss).astype(np.float32)
        self.map_y = ((yu * self.fx + self.cy + pad_y) * ss).astype(np.float32)

        # Intrinsics of the undistorted, supersampled canvas.
        self.K = np.array([[self.fx * ss, 0, (self.cx + pad_x) * ss],
                           [0, self.fx * ss, (self.cy + pad_y) * ss],
                           [0, 0, 1]])

        # Which canvas pixels see the ground (independent of the car's pose).
        pitch = np.radians(p.pitch_deg)
        cw, ch = self.canvas_size
        xs, ys = np.meshgrid(np.arange(cw), np.arange(ch))
        dx = (xs - self.K[0, 2]) / self.K[0, 0]
        dy = (ys - self.K[1, 2]) / self.K[1, 1]
        dz_world = dy * np.cos(pitch) + np.sin(pitch)          # downward part of the ray
        fwd = -dy * np.sin(pitch) + np.cos(pitch)              # forward part of the ray
        with np.errstate(divide="ignore", invalid="ignore"):
            dist = np.where(dz_world > 1e-6, p.height_m / dz_world * np.hypot(dx, fwd), np.inf)
        self.ground_mask = (dist < p.max_dist_m).astype(np.float32)[..., None]
        self.horizon_row = self.cy - self.fx * np.tan(pitch)   # in final image pixels

        self._room = None
        if p.room:                                             # direction of every canvas pixel
            self._room = _room_picture()
            rh, rw = self._room.shape[:2]
            up = np.arctan2(-dz_world, np.hypot(dx, fwd))
            self._side_px = (np.arctan2(dx, fwd) * rw / (2 * np.pi)).astype(np.float32)
            self._up_px = np.clip((1 - up / (np.pi / 3)) * rh, 0, rh - 1).astype(np.float32)
        self.sky = None
        if sky is not None:
            self.sky = cv2.resize(sky, (cw, ch))

    def _rotation(self, theta: float) -> np.ndarray:
        """World -> camera rotation for car heading theta."""
        pitch = np.radians(self.p.pitch_deg)
        f = np.array([np.cos(theta), np.sin(theta), 0.0])
        down = np.array([0.0, 0.0, 1.0])
        x_c = np.array([-np.sin(theta), np.cos(theta), 0.0])
        z_c = np.cos(pitch) * f + np.sin(pitch) * down
        y_c = -np.sin(pitch) * f + np.cos(pitch) * down
        return np.stack([x_c, y_c, z_c])

    def homography(self, x: float, y: float, theta: float, px_per_m: float) -> np.ndarray:
        """Matrix mapping top-down track pixels -> canvas pixels."""
        R = self._rotation(theta)
        cam = np.array([x + self.p.forward_m * np.cos(theta),
                        y + self.p.forward_m * np.sin(theta),
                        -self.p.height_m])
        t = -R @ cam
        H = self.K @ np.column_stack([R[:, 0], R[:, 1], t])
        S = np.diag([1 / px_per_m, 1 / px_per_m, 1.0])
        return H @ S

    def _sky_canvas(self, floor_color, theta) -> np.ndarray:
        if self.sky is not None:
            return self.sky
        if self._room is not None:
            width = self._room.shape[1]
            column = (self._side_px + np.float32(theta * width / (2 * np.pi))) % width
            return cv2.remap(self._room, column, self._up_px, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        cw, ch = self.canvas_size
        top = np.array([200, 200, 205], np.float32)
        bottom = np.array(floor_color, np.float32) * 0.9
        a = np.linspace(0, 1, ch, dtype=np.float32)[:, None, None]
        return np.broadcast_to(top * (1 - a) + bottom * a, (ch, cw, 3)).astype(np.uint8)

    def render(self, track_image: np.ndarray, px_per_m: float, pose: tuple[float, float, float],
               floor_color=(120, 130, 140)) -> np.ndarray:
        """Render the FPV frame for a car at pose (x, y, theta) in meters/radians."""
        x, y, theta = pose
        M = self.homography(x, y, theta, px_per_m)
        ground = cv2.warpPerspective(track_image, M, self.canvas_size, flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=tuple(int(c) for c in floor_color))
        canvas = (ground * self.ground_mask
                  + self._sky_canvas(floor_color, theta) * (1 - self.ground_mask)).astype(np.uint8)
        frame = cv2.remap(canvas, self.map_x, self.map_y, cv2.INTER_LINEAR)
        if self.p.supersample > 1:
            frame = cv2.resize(frame, (self.p.width, self.p.height), interpolation=cv2.INTER_AREA)
        return frame
