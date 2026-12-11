"""Planner on a hand-made drivable-road map (no images)."""
import numpy as np

from control.perception import TrackState
from control.planner import Planner, curvature_along

RES, X0, Y0 = 0.002, -0.35, 0.8                     # same grid layout as perception's bird's-eye view
H, W = 370, 350


def grid_xy():
    rows, cols = np.mgrid[0:H, 0:W]
    return X0 + cols * RES, Y0 - rows * RES


def bend(k=6.0, length=0.45):
    s = np.arange(0.0, length, 0.01)
    return np.stack([(1 - np.cos(k * s)) / k, np.sin(k * s) / k], axis=1)


def state_with_road(guide, half_width):
    X, Y = grid_xy()
    d = np.full(X.shape, np.inf)
    for p in guide[::2]:
        d = np.minimum(d, np.hypot(X - p[0], Y - p[1]))
    drivable = d <= half_width - 0.025                 # perception erodes the road by the car's half width
    return TrackState(line_poly=None, line_conf=0.9, line_source="dashes", left_edge_poly=None,
                      right_edge_poly=None, left_conf=0, right_conf=0, road_visible=True, road_conf=1,
                      path=guide, drivable=drivable, bev_valid=np.ones_like(drivable), bev_grid=(X0, Y0, RES))


def test_racing_line_stays_in_the_corridor_and_is_straighter():
    guide = bend(6.0)
    p = Planner().plan(state_with_road(guide, 0.10), guide, 30)
    assert p.edges_trusted
    n = len(p.guide)
    t = np.gradient(p.guide, axis=0)
    t /= np.hypot(t[:, 0], t[:, 1])[:, None]
    normals = np.stack([t[:, 1], -t[:, 0]], axis=1)
    off = np.einsum("ij,ij->i", p.line - p.guide, normals)
    assert np.all(off <= p.right + 1e-6) and np.all(off >= -p.left - 1e-6)
    assert off[n // 2] > 0.01                          # cuts toward the inside (right) of a right bend
    k_guide = np.abs(curvature_along(p.guide, 0.06)).max()
    assert np.abs(p.curvature).max() < 0.8 * k_guide


def test_implausibly_wide_road_is_not_trusted():
    guide = bend(0.0 + 1e-3)
    p = Planner().plan(state_with_road(guide, 0.30), guide, 30)
    assert not p.edges_trusted
    assert p.left.max() <= Planner().cfg.corridor_default_m + 1e-9


def test_slower_before_a_bend_the_car_cannot_take():
    straight, sharp = bend(1e-3), bend(16.0, 0.3)
    v_straight = Planner().plan(state_with_road(straight, 0.10), straight, 40).speed
    p = Planner().plan(state_with_road(sharp, 0.06), sharp, 40)
    assert p.too_sharp and p.speed < v_straight
