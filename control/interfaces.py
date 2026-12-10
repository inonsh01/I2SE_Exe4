"""The two interfaces shared by the real car, the simulator and video files.

Perception and control only ever talk to these, so they never know (or care)
whether frames come from the car, a recording or the simulator.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class FrameSource(Protocol):
    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Return (ok, frame BGR, timestamp in seconds) for the newest frame."""
        ...


class CommandSink(Protocol):
    def send(self, wheel: float, speed: float) -> None:
        """Wheel % 0-100 (50 = straight, >50 right), Speed % 0-100 (forward)."""
        ...
