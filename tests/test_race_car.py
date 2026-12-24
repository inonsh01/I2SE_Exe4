"""When race_car.py lets the controller drive the real car (no window, no car)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from race_car import should_drive  # noqa: E402

OK = dict(stop=False, focused=True, video_ok=True, elapsed=5.0, seconds=60.0)


def test_hold_mode_drives_only_while_g_is_held():
    assert should_drive(True, True, True, **OK)
    assert not should_drive(True, False, True, **OK)                  # let go


def test_no_hold_mode_drives_once_started():
    assert should_drive(False, False, True, **OK)
    assert not should_drive(False, True, False, **OK)                 # not started yet


def test_every_safety_stop_wins():
    for key, value in (("stop", True), ("focused", False), ("video_ok", False), ("elapsed", 60.0)):
        assert not should_drive(True, True, True, **{**OK, key: value}), key
        assert not should_drive(False, True, True, **{**OK, key: value}), key


def test_driver_laps_the_simulator_and_rests_when_not_driving():
    """The real car's per-frame code (Driver) closes the loop around the simulator."""
    from race_car import Driver
    from sim.camera import CameraParams
    from sim.simulator import SimCar, Simulator
    from sim.track import make_track

    sim = Simulator(make_track("oval_s", "white_board", seed=0), CameraParams(), seed=0)
    car, driver = SimCar(sim), Driver(max_speed=40, cam_height=sim.camera.p.height_m)
    _, frame, _ = car.read()
    for k in range(25 * 25):                                          # 25 s
        drive = k >= 25                                               # 1 s resting first
        wheel, speed, _ = driver.step(frame, drive)
        assert speed <= 40
        if not drive:
            assert (wheel, speed) == (50.0, 0.0)
        car.send(wheel, speed)
        _, frame, _ = car.read()
    assert car.info["laps"] >= 1 and car.info["off_track_events"] == 0
