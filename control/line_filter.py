"""Line filter: smooths the reference line over time (between perception and control).

Perception measures the line from scratch every frame, so it jitters by a few
millimetres and sometimes jumps. The filter keeps its own estimate of the line
and, every frame:
  1. Predict - moves last frame's line by how the car moved (ego-motion from the
     last Wheel/Speed command), since the line is fixed on the floor.
  2. Gate    - rejects a measurement that jumps far from the prediction, unless
     several frames in a row agree on it (then it is real: reset to it).
  3. Update  - Kalman update per point: trust the measurement more when its
     confidence is high and the prediction is old/uncertain.
Without a measurement it keeps predicting (with decaying confidence), so a few
lost frames do not make the car steer blindly.

The line is kept as X values at fixed distances Y ahead (camera frame:
X right, Y forward, meters).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from .perception import TrackState


@dataclass
class LineFilterConfig:
    y_grid: tuple = (0.06, 0.60, 0.02)   # start, stop, step (m)
    meas_std_m: float = 0.004            # measurement noise at confidence 1
    process_std_m: float = 0.005         # how much the line may "move" per frame beyond ego-motion
    gate_m: float = 0.05                 # reject a measurement this far from the prediction (at Y=0.15)
    gate_frames: int = 4                 # ...unless this many frames in a row agree on it
    conf_decay: float = 0.85             # confidence per frame without an accepted measurement
    # Motion model (estimates, see docs/calibration.md).
    camera_forward_m: float = 0.03
    wheelbase_m: float = 0.065
    max_steer_deg: float = 30.0
    max_speed_mps: float = 1.2
    speed_tau_s: float = 0.25
    latency_s: float = 0.10              # a command reaches the car this much later...
    steer_tau_s: float = 0.08            # ...and the wheels turn with this lag


class LineFilter:
    def __init__(self, config: LineFilterConfig | None = None):
        self.cfg = config or LineFilterConfig()
        a, b, s = self.cfg.y_grid
        self.Y = np.arange(a, b + 1e-9, s)
        self.reset()

    def reset(self):
        self.X = None                    # filtered X at self.Y
        self.P = None                    # variance per point
        self.y_valid = 0.0               # filtered line is supported up to this Y
        self.conf = 0.0
        self.v_est = 0.0
        self.delta_est = 0.0
        self._cmds = []                  # recent (wheel, speed) commands, to model the latency
        self._rejected = 0

    # --- 1. predict -------------------------------------------------------------------------
    def _ego_motion(self, wheel: float, speed: float, dt: float):
        c = self.cfg
        # The car is still executing the command sent `latency` ago, with steering/motor lag.
        self._cmds.append((wheel, speed))
        n = int(round(c.latency_s / dt))
        self._cmds = self._cmds[-(n + 1):]
        wheel, speed = self._cmds[0]
        self.v_est += (speed / 100 * c.max_speed_mps - self.v_est) * min(1.0, dt / c.speed_tau_s)
        target = np.radians((wheel - 50) / 50 * c.max_steer_deg)
        self.delta_est += (target - self.delta_est) * min(1.0, dt / c.steer_tau_s)
        d = self.v_est * dt
        yaw = d * np.tan(self.delta_est) / c.wheelbase_m     # + = turned right
        return d, yaw

    def _predict(self, d: float, yaw: float):
        c = self.cfg
        # New camera position in the old camera frame (rear axle moved d along an arc).
        rx, ry = d * np.sin(yaw / 2), -c.camera_forward_m + d * np.cos(yaw / 2)
        cx, cy = rx + c.camera_forward_m * np.sin(yaw), ry + c.camera_forward_m * np.cos(yaw)
        m = self.Y <= self.y_valid
        px, py = self.X[m] - cx, self.Y[m] - cy
        Xn = px * np.cos(yaw) - py * np.sin(yaw)
        Yn = px * np.sin(yaw) + py * np.cos(yaw)
        order = np.argsort(Yn)
        Xn, Yn, Pn = Xn[order], Yn[order], self.P[m][order]
        if len(Yn) < 2 or np.any(np.diff(Yn) <= 0):
            self.reset()
            return
        self.X = np.interp(self.Y, Yn, Xn)                   # holds the end values outside
        self.P = np.interp(self.Y, Yn, Pn) + c.process_std_m ** 2
        self.y_valid = float(Yn[-1])
        self.P[self.Y > self.y_valid] = 1.0                  # beyond the known part: unknown

    # --- main -------------------------------------------------------------------------------
    def step(self, st: TrackState, wheel: float, speed: float, dt: float = 1 / 25) -> TrackState:
        """Return a copy of `st` with the filtered line (wheel/speed: the LAST command sent)."""
        c = self.cfg
        d, yaw = self._ego_motion(wheel, speed, dt)
        if self.X is not None:
            self._predict(d, yaw)

        has_meas = st.line_poly is not None and st.line_conf > 0.05 and st.line_source != "hold"
        accepted = False
        if has_meas:
            Xm = np.polyval(st.line_poly, self.Y)
            ym = max(st.y_max_m, self.Y[0] + 0.05)
            R = (c.meas_std_m / max(st.line_conf, 0.1)) ** 2
            if self.X is None:
                self.X, self.P, self.y_valid = Xm.copy(), np.full_like(Xm, R), ym
                accepted = True
            else:
                innov = float(np.interp(0.15, self.Y, Xm - self.X))
                if abs(innov) <= c.gate_m or self._rejected + 1 >= c.gate_frames:
                    if abs(innov) > c.gate_m:                 # persistent jump: it is real, restart
                        self.X, self.P = Xm.copy(), np.full_like(Xm, R)
                    else:
                        m = self.Y <= ym
                        K = self.P[m] / (self.P[m] + R)
                        self.X[m] += K * (Xm[m] - self.X[m])
                        self.P[m] *= (1 - K)
                    self.y_valid = max(min(self.y_valid, self.Y[-1]), ym) if abs(innov) <= c.gate_m else ym
                    accepted = True
            self._rejected = 0 if accepted else self._rejected + 1

        if self.X is None:
            return st
        self.conf = max(st.line_conf, self.conf * c.conf_decay) if accepted else self.conf * c.conf_decay

        m = self.Y <= self.y_valid + 1e-9
        Ys, Xs = self.Y[m], self.X[m]
        if len(Ys) < 3:
            return dataclasses.replace(st, line_poly=None, line_conf=0.0, line_source="none")
        span = Ys[-1] - Ys[0]
        deg = 3 if span >= 0.30 else 2 if span >= 0.12 else 1
        w = 1 / np.sqrt(self.P[m])
        poly = np.polyfit(Ys, Xs, deg, w=w)
        poly = np.concatenate([np.zeros(4 - len(poly)), poly])  # same 4-coefficient form as perception
        source = st.line_source if accepted else "filter"
        return dataclasses.replace(st, line_poly=poly, line_conf=float(self.conf), line_source=source,
                                   y_max_m=float(Ys[-1]))
