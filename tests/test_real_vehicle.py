"""The simulated real car must drive like docs/calibration.md: by hand, and the first run by itself."""
import numpy as np
import pytest

from sim.vehicle import Vehicle, real_vehicle

DT = 1 / 25


def drive(wheel, speed, seconds, then_stop=2.0):
    """Drive one command, then stop. Returns the car and every pose."""
    car, poses = Vehicle(real_vehicle()), []
    for i in range(int((seconds + then_stop) / DT)):
        car.command(*((wheel, speed) if i * DT < seconds else (wheel, 0)))
        car.step(DT)
        poses.append(car.pose)
    return car, np.array(poses)


@pytest.mark.parametrize("wheel, radius_cm, side", [(0, 18.0, -1), (100, 10.2, 1)])
def test_turning_radius(wheel, radius_cm, side):
    _, poses = drive(wheel, 25, 5, then_stop=0)
    late = poses[50:]                                   # after the steering has settled
    path = np.hypot(*np.diff(late[:, :2], axis=0).T).sum()
    turned = late[-1, 2] - late[0, 2]
    assert np.sign(turned) == side
    assert path / abs(turned) * 100 == pytest.approx(radius_cm, rel=0.03)


@pytest.mark.parametrize("speed, distance_cm", [(25, 23.0), (30, 30.0), (40, 42.0), (50, 51.0)])
def test_distance_in_one_second(speed, distance_cm):
    _, poses = drive(50, speed, 1)
    assert np.hypot(*poses[-1, :2]) * 100 == pytest.approx(distance_cm, rel=0.05)


def test_hardly_moves_at_low_speed_and_drifts_right():
    assert np.hypot(*drive(50, 15, 1)[1][-1, :2]) < 0.03
    assert 2 < np.degrees(drive(50, 40, 1)[1][-1, 2]) < 25
