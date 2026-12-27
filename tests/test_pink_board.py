"""The pink board in the simulator, compared with the real board."""
import numpy as np

from sim.track import make_track


def test_size_matches_the_real_board():
    track = make_track("pink_board", "pink_board")
    assert abs(track.length_m - 3.10) < 0.12                # measured lap: 310 cm
    width, height = np.ptp(track.centerline, axis=0) + track.road_width_m
    assert 0.90 < width < 1.00 and 0.62 < height < 0.70     # the board is 100 x 70 cm


def test_drives_clockwise():
    """So both U-turns are to the right, the side the car can turn sharply to."""
    x, y = make_track("pink_board", "pink_board").centerline.T
    assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0        # y points down
