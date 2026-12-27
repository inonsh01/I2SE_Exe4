"""Learning the car from the camera, checked against the simulator's true car."""
import numpy as np

from control.car_model import CarLearner, CarProfile, EgoMotion
from control.controller import Controller
from control.perception import Perception
from sim.camera import CameraParams
from sim.simulator import Simulator
from sim.track import make_track
from sim.vehicle import VehicleParams


def drive(seconds, vehicle, track=("snake", "dark_mat", 0)):
    name, style, seed = track
    sim = Simulator(make_track(name, style, seed=seed), CameraParams(), vehicle=vehicle, seed=seed)
    perc, ctrl = Perception(), Controller()
    frame, info = sim.reset()
    for _ in range(int(seconds * 25)):
        st = perc.process(frame)
        frame, info = sim.step(*ctrl.step(st))
    return sim, perc, ctrl


def test_ego_motion_matches_the_true_motion():
    sim = Simulator(make_track("snake", "dark_mat", seed=0), CameraParams(), seed=0)
    perc, ctrl, ego = Perception(), Controller(), EgoMotion()
    frame, info = sim.reset()
    errs = []
    for k in range(150):
        st = perc.process(frame)
        if st.bev_grid is None:                  # perception still calibrating
            frame, info = sim.step(*ctrl.step(st))
            prev_ds = 0.0
            continue
        m = ego.update(st.debug["bev"], st.bev_valid, st.bev_grid)
        x0, y0, th0 = sim.car.x, sim.car.y, sim.car.theta
        if k > 0 and m.ok and prev_ds > 0.005:
            errs.append(m.ds / prev_ds - 1)
        frame, info = sim.step(*ctrl.step(st))
        prev_ds = (sim.car.x - x0) * np.cos(th0) + (sim.car.y - y0) * np.sin(th0)
    # the motion measured at frame k+1 is the step taken after frame k
    assert len(errs) > 50 and abs(np.median(errs)) < 0.05


def test_learns_a_slower_car_that_turns_worse():
    _, _, ctrl = drive(30, VehicleParams(max_steer_deg=22, max_speed_mps=0.8, latency_s=0.2), ("random", "random", 1))
    car = ctrl.learner.profile
    assert car.samples > 0
    assert abs(car.mps_per_pct * 100 - 0.8) < 0.08                 # true: 0.8 m/s at 100%
    assert 18 < car.max_steer_deg(0.065) < 25                       # true: 22 deg
    assert abs(ctrl.cfg.max_steer_deg - car.max_steer_deg(0.065)) < 1e-6   # and the controller uses it


def test_profile_save_and_load(tmp_path):
    p = CarProfile(mps_per_pct=0.009, curv_per_pct=0.12, steer_trim=1.5, latency_s=0.3, samples=200)
    path = tmp_path / "car.json"
    p.save(str(path))
    q = CarProfile.load(str(path))
    assert q == p
    assert CarProfile.load(str(tmp_path / "missing.json")) == CarProfile()


def test_learns_a_car_that_turns_wider_to_the_left():
    # like the real car: about half the curvature to the left
    # (on the S-track: it turns both ways; a car that has hardly turned left keeps its guess)
    _, _, ctrl = drive(30, VehicleParams(max_steer_deg=30, max_steer_left_deg=16), ("snake", "dark_mat", 0))
    car = ctrl.learner.profile
    right, left = car.max_steer_deg(0.065), car.max_steer_left_deg(0.065)
    # true: 16 left, 30 right (slowest until lined up drives the S-bends slower: ~13 learned)
    assert 12 < left < 20 and right > 20 and left < 0.8 * right
    assert abs(ctrl.max_steer_left_deg - left) < 1e-6              # and the controller uses it
