"""The line finder keeps to the car's own lane when two dashed lines a lane apart are in view
(control/perception.py, lane_width_m). Hand-made dash positions: no images."""
import numpy as np

from control.perception import Perception, PerceptionConfig


def dashes(x0: float, ys=np.arange(0.08, 0.40, 0.04)):
    """Dash centers of a straight dashed line x0 to the side (m), pointing ahead."""
    pts = np.stack([np.full(len(ys), x0), ys], axis=1)
    dirs = np.tile([0.0, 1.0], (len(ys), 1))
    return pts, dirs, np.full(len(ys), 3.0)


def two_lanes(own_x=0.01, other_x=0.12):
    a, b = dashes(own_x), dashes(other_x)
    return tuple(np.concatenate([u, v]) for u, v in zip(a, b))


def prior_near_other(other_x=0.12):
    """The previous line, as seen coming out of a corner: closer to the other lane's line."""
    ys = np.arange(0.06, 0.40, 0.01)
    return np.stack([np.full(len(ys), other_x - 0.01), ys], axis=1)


def test_chain_takes_the_own_lane_line_with_the_lane_width_known():
    pts, dirs, el = two_lanes()
    prior = prior_near_other()
    off = Perception(PerceptionConfig())._fit_path(pts, dirs, el, prior)
    assert abs(off["path"][len(off["path"]) // 2, 0] - 0.12) < 0.02          # without: the other lane
    on = Perception(PerceptionConfig(lane_width_m=0.11))._fit_path(pts, dirs, el, prior)
    assert abs(on["path"][len(on["path"]) // 2, 0] - 0.01) < 0.02            # with: its own lane


def test_fit_takes_the_own_lane_line_with_the_lane_width_known():
    pts, dirs, el = two_lanes()
    prior = np.array([0.0, 0.0, 0.11])                                       # X(Y) = 0.11: near the other line
    poly, _, _ = Perception(PerceptionConfig())._fit_line(pts, dirs, el, prior)
    assert abs(np.polyval(poly, 0.12) - 0.12) < 0.02
    poly, _, _ = Perception(PerceptionConfig(lane_width_m=0.11))._fit_line(pts, dirs, el, prior)
    assert abs(np.polyval(poly, 0.12) - 0.01) < 0.02


def test_one_line_to_the_side_is_still_followed():
    """Only one dashed line, off to the side (the car is off-centre or angled): no other
    line to prefer, so it is still the line."""
    pts, dirs, el = dashes(0.10)
    res = Perception(PerceptionConfig(lane_width_m=0.11))._fit_path(pts, dirs, el, None)
    assert res is not None and abs(res["path"][len(res["path"]) // 2, 0] - 0.10) < 0.02


def test_chain_does_not_kink_onto_a_line_curving_alongside():
    """The car's own line runs straight; the next lane's line curves in close beside it
    (course 3, after the start). Without the bend limit the chain steps across onto it;
    with it the chain stays straight."""
    own = np.array([[0.04, 0.05], [0.04, 0.08], [0.045, 0.12], [0.04, 0.16]])
    other = np.array([[0.06, 0.18], [0.08, 0.185], [0.11, 0.19], [0.15, 0.20]])
    pts = np.concatenate([own, other])
    dirs = np.concatenate([np.tile([0.0, 1.0], (4, 1)), np.tile([1.0, 0.3], (4, 1))])
    dirs /= np.hypot(dirs[:, 0], dirs[:, 1])[:, None]
    el = np.full(len(pts), 3.0)
    old = Perception(PerceptionConfig(lane_width_m=0.11))._fit_path(pts, dirs, el, None)
    assert old["path"][-1, 0] > 0.10                                        # kinked across
    new = Perception(PerceptionConfig(lane_width_m=0.11, path_min_radius_m=0.05))._fit_path(pts, dirs, el, None)
    assert new is not None and new["path"][-1, 0] < 0.07                    # stayed on its own line
