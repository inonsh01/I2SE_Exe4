"""The simulator: track + camera + car + effects, stepped at a fixed frame rate.

    sim = Simulator(make_track("oval_s", "white_board"))
    frame, info = sim.reset()
    while ...:
        frame, info = sim.step(wheel, speed)

`info` is the ground truth the real car can never give us: true pose,
distance from the center line, on/off track, laps and lap times. We use it for
the benchmark and for tests, never inside the controller.

`SimCar` wraps the simulator in the same FrameSource / CommandSink interfaces
as the real car, so the controller cannot tell the difference.
"""

from __future__ import annotations

import time

import numpy as np

from .camera import Camera, CameraParams
from .effects import EffectParams, Effects
from .track import Track
from .vehicle import Vehicle, VehicleParams


class Simulator:
    def __init__(self, track: Track, camera: CameraParams | None = None,
                 vehicle: VehicleParams | None = None, effects: EffectParams | None = None,
                 fps: float = 25.0, seed: int | None = None):
        self.track = track
        self.camera = Camera(camera)
        self.car = Vehicle(vehicle, track.start_pose)
        self.effects = Effects(effects, seed)
        self._image = self.effects.world(track.image, track.px_per_m)
        self.dt = 1.0 / fps
        self.reset()

    def reset(self, pose=None):
        self.car.reset(pose or self.track.start_pose)
        self.frame_idx = 0
        self._last_s = self.track.project(self.car.x, self.car.y)["s_m"]
        self._progress = 0.0          # meters driven along the track (forward)
        self._lap_start_t = 0.0
        self.lap_times: list[float] = []
        self.off_track_events = 0
        self._was_on_track = True
        return self._observe()

    def step(self, wheel: float, speed: float):
        self.car.command(wheel, speed)
        self.car.step(self.dt)
        self.frame_idx += 1
        return self._observe()

    def _observe(self):
        tr, car = self.track, self.car
        proj = tr.project(car.x, car.y)

        # Lap counting from progress along the centerline (handles wrap-around).
        ds = proj["s_m"] - self._last_s
        if ds < -tr.length_m / 2:
            ds += tr.length_m
        elif ds > tr.length_m / 2:
            ds -= tr.length_m
        self._progress += ds
        self._last_s = proj["s_m"]
        while self._progress >= (len(self.lap_times) + 1) * tr.length_m:
            self.lap_times.append(car.t - self._lap_start_t)
            self._lap_start_t = car.t

        on_track = abs(proj["lateral_m"]) <= tr.road_width_m / 2
        if self._was_on_track and not on_track:
            self.off_track_events += 1
        self._was_on_track = on_track

        frame = self.camera.render(self._image, tr.px_per_m, car.pose, tr.style.floor)
        frame = self.effects.apply(frame, car.v)
        info = {
            "t": car.t, "frame": self.frame_idx,
            "x": car.x, "y": car.y, "theta": car.theta, "speed_mps": car.v,
            "lateral_m": proj["lateral_m"],
            "heading_err": float(np.angle(np.exp(1j * (car.theta - proj["heading"])))),
            "s_m": proj["s_m"], "on_track": on_track,
            "laps": len(self.lap_times), "lap_times": list(self.lap_times),
            "off_track_events": self.off_track_events,
        }
        return frame, info


class SimCar:
    """The simulator behind the same interfaces as the real car.

    Each read() advances the simulation by one frame using the last command
    received with send(). With realtime=True it also waits, so it runs at the
    same speed as the real world (useful for manual driving).
    """

    def __init__(self, sim: Simulator, realtime: bool = False):
        self.sim = sim
        self.realtime = realtime
        self._cmd = (50.0, 0.0)
        self._next_wall = None
        self.info: dict = {}

    def send(self, wheel: float, speed: float) -> None:
        self._cmd = (wheel, speed)

    def read(self):
        if self.realtime:
            now = time.perf_counter()
            if self._next_wall is None:
                self._next_wall = now
            wait = self._next_wall - now
            if wait > 0:
                time.sleep(wait)
            self._next_wall += self.sim.dt
        frame, self.info = self.sim.step(*self._cmd)
        return True, frame, self.info["t"]
