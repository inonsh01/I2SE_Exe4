"""Car video reader, checked on a video file instead of the car."""
import time

import cv2
import numpy as np
import pytest

from car.video import CarVideo
from tools.car_delay import find_delays


@pytest.fixture
def video_file(tmp_path):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 180))
    assert out.isOpened()
    for i in range(30):
        out.write(np.full((180, 320, 3), i * 8, np.uint8))
    out.release()
    return path


def wait_for_frame(video, timeout=5.0):
    end = time.monotonic() + timeout
    while video.frames == 0 and time.monotonic() < end:
        time.sleep(0.01)


def test_gives_a_fresh_frame_in_our_size(video_file):
    video = CarVideo(video_file)
    try:
        wait_for_frame(video)
        ok, frame, t = video.read()
        assert ok and frame.shape == (360, 640, 3) and t > 0
    finally:
        video.close()


def test_old_frame_is_not_ok(video_file):
    video = CarVideo(video_file, max_age_s=0.1)
    wait_for_frame(video)
    video.close()                      # no new frames from here on
    time.sleep(0.2)
    ok, frame, _ = video.read()
    assert not ok and frame is not None


def test_no_connection_is_not_ok(tmp_path):
    video = CarVideo(str(tmp_path / "missing.avi"))
    try:
        time.sleep(0.2)
        assert video.read() == (False, None, 0.0)
    finally:
        video.close()


def test_normal_decoding_also_reads(video_file):
    video = CarVideo(video_file, low_delay=False)
    try:
        wait_for_frame(video)
        assert video.read()[0]
    finally:
        video.close()


def test_delay_is_measured_from_the_brightness_flip():
    t = np.arange(0, 8, 0.04)
    seen_white = ((t - 0.6) // 2) % 2 == 0          # flips every 2 s, seen 0.6 s late
    samples = list(zip(t, np.where(seen_white, 200.0, 30.0)))
    delays = find_delays([0.0, 2.0, 4.0], samples)
    assert len(delays) == 3 and np.allclose(delays, 0.6, atol=0.05)
