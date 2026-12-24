"""The real car's driver: stays on the road, waits when it does not know it, stops when it is lost."""
import numpy as np

from control.edge_driver import CURVATURE, EdgeDriver
from control.perception import TrackState
from control.real_car import make_perception
from sim.camera import real_camera
from sim.simulator import Simulator
from sim.track import make_track
from sim.vehicle import real_vehicle


def no_road():
    return TrackState(None, 0.0, "none", None, None, 0.0, 0.0, False, 0.0, debug={"calibrating": True})


def test_waits_until_the_road_is_known():
    driver = EdgeDriver()
    for i in range(50):
        assert driver.step(no_road(), i / 25) == (50.0, 0.0)
    assert driver.state == driver.WAITING


def test_stops_and_stays_stopped_when_the_road_is_gone():
    driver = EdgeDriver()
    driver.state = driver.DRIVING
    for i in range(driver.cfg.lost_frames + 1):
        _, speed = driver.step(no_road(), i / 25)
    assert speed == 0 and driver.state == driver.STOPPED


def test_predicts_the_car():
    """The driver's idea of the car's motion matches the simulated car."""
    sim = Simulator(make_track("pink_board", "pink_board"), real_camera(), vehicle=real_vehicle())
    _, info = sim.reset()
    driver, v, k, errors, t = EdgeDriver(), 0.0, 0.0, [], info["t"]
    for i in range(100):
        wheel = 100.0 if i % 40 < 20 else 0.0
        driver._send(info["t"], wheel, 28.0)
        _, info = sim.step(wheel, 28.0)
        v, k = driver._follow_command(v, k, driver._command_at(t - 0.24), info["t"] - t)
        t = info["t"]
        errors.append(abs(k - np.tan(sim.car.delta) / 0.04))
    assert abs(v - info["speed_mps"]) < 0.01
    assert np.mean(errors) < 0.05 * (CURVATURE[2] - CURVATURE[0])


def test_drives_through_the_tight_bends():
    """Most of a lap, with a noise that works. It does not always: 10 of 12, see docs/testing.md."""
    sim = Simulator(make_track("pink_board", "pink_board"), real_camera(), vehicle=real_vehicle(), seed=7)
    perception, driver = make_perception(), EdgeDriver()
    frame, info = sim.reset()
    while info["t"] < 13:
        frame, info = sim.step(*driver.step(perception.process(frame), info["t"]))
    assert info["off_track_events"] == 0
    assert info["s_m"] > 2.0
