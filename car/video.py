"""Live video from the real car: always the newest frame, never a queue of old ones."""

from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np

RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"   # from the course starter code


class CarVideo:
    """A FrameSource (control/interfaces.py) for the car. Also accepts a video file path."""

    def __init__(self, url: str = RTSP_URL, size: tuple[int, int] = (640, 360),
                 max_age_s: float = 0.5, low_delay: bool = True):
        self.url, self.size, self.max_age_s = url, size, max_age_s
        self.low_delay = low_delay             # hold no frames back: 0.16 s delay instead of 0.46 s
        self.frames = 0                        # frames received so far
        self.source_size: tuple[int, int] | None = None   # what the car sends, before the resize
        self._latest: tuple[np.ndarray, float] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Newest frame and its arrival time. ok is False if there is none or it is too old."""
        latest = self._latest
        if latest is None:
            return False, None, 0.0
        frame, t = latest
        return time.monotonic() - t <= self.max_age_s, frame, t

    def close(self):
        """Stop reading and release the connection."""
        self._stop.set()
        self._thread.join(timeout=6)

    def _run(self):
        """Keep reading; when the stream breaks, connect again."""
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000]
        if self.low_delay:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer"
            params += [cv2.CAP_PROP_N_THREADS, 1]
        else:
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                self.source_size = (frame.shape[1], frame.shape[0])
                self._latest = (cv2.resize(frame, self.size), time.monotonic())
                self.frames += 1
            cap.release()
            self._stop.wait(0.5)
