"""The real car's driver: stays on the road, waits when it does not know it, stops when it is lost."""
import numpy as np

from control import edge_driver, real_car
from control.background_turn import BackgroundTurn
from control.edge_driver import CURVATURE, EdgeDriver
from control.perception import TrackState
from control.real_car import DELAY_S, make_perception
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
        v, k = driver._follow_command(v, k, driver._command_at(t - DELAY_S), info["t"] - t)
        t = info["t"]
        errors.append(abs(k - np.tan(sim.car.delta) / 0.04))
    assert abs(v - info["speed_mps"]) < 0.01
    assert np.mean(errors) < 0.05 * (CURVATURE[-1] - CURVATURE[0])


def test_sees_its_turning_in_the_room():
    sim = Simulator(make_track("pink_board", "pink_board"), real_camera(), vehicle=real_vehicle(), seed=1)
    frame, info = sim.reset()
    room, start, turned = BackgroundTurn(), info["theta"], 0.0
    for wheel in [100] * 40 + [0] * 40:
        turned += room.update(frame) or 0.0
        frame, info = sim.step(wheel, 28)
        true = info["theta"] - start
        if wheel == 100:
            most = true
    turned += room.update(frame) or 0.0
    assert np.degrees(most) > 90
    assert abs(turned - true) < np.radians(3)


def test_no_turn_from_a_picture_without_a_room():
    room = BackgroundTurn()
    assert room.update(np.zeros((360, 640, 3), np.uint8)) is None
    assert room.update(np.zeros((360, 640, 3), np.uint8)) is None


def test_sees_a_pale_road_edge():
    """Far away the edge is too pale for the road's colour test, but it is still a long thin line."""
    light = np.full((200, 200, 3), 150, np.uint8)
    light[40:43, 20:180] = 120                              # the edge
    dashes = [(x, 100) for x in range(30, 180, 30)]
    for x, y in dashes:
        light[y:y + 3, x - 8:x + 8] = 60
    everywhere = np.ones((200, 200), bool)
    res = 0.002
    points = np.array([((x - 100) * res, (200 - y) * res) for x, y in dashes])
    state = no_road()
    state.debug = {"bev": light, "road": everywhere}
    state.bev_valid, state.bev_grid = everywhere, (-100 * res, 200 * res, res)
    state.dashes, state.path, state.line_source = points, points, "dashes"
    edges = EdgeDriver().edges(state)
    assert edges[41, 30:170].mean() > 0.9
    assert not edges[95:110].any()


def test_drives_through_the_tight_bends(monkeypatch):
    """A whole lap, one fixed noise, with a car that fits the pink board: 10 cm radius right, 18 cm left.
    The real one (12 / 20 cm) cannot stay inside the lines there, see docs/calibration.md."""
    curvature = (-1 / 0.18, -1 / 0.18, -2.1, 0.8, 5.2, 1 / 0.102)
    monkeypatch.setattr(real_car, "STEER_CURVATURE", curvature)
    monkeypatch.setattr(edge_driver, "CURVATURE", curvature)
    sim = Simulator(make_track("pink_board", "pink_board"), real_camera(), vehicle=real_vehicle(), seed=7)
    perception, driver = make_perception(), EdgeDriver()
    frame, info = sim.reset()
    while info["t"] < 15:
        frame, info = sim.step(*driver.step(perception.process(frame), info["t"], frame))
    assert info["off_track_events"] == 0
    assert info["laps"] == 1
