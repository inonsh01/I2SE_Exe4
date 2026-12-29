"""Planner on a hand-made drivable-road map (no images)."""
import pytest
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
    k_guide = np.abs(curvature_along(p.guide, 0.06)).max()
    assert np.abs(p.curvature).max() <= k_guide + 1e-6   # never asks more of the car than the middle


def test_racing_line_outside_apex_before_a_bend_ahead():
    """A 90 degree bend 25 cm ahead (radius 10 cm, road +-4 cm): cut toward the apex,
    and the curve the car needs gets clearly easier - on both sides, the weak left included."""
    from control.planner import _normals, _resample
    pl = Planner()
    pl.set_car(np.degrees(np.arctan(0.065 / 0.10)), np.degrees(np.arctan(0.065 / 0.18)))   # like the real car
    for side in (1, -1):
        ys = np.arange(0, 0.25, 0.005)
        th = np.linspace(0, np.pi / 2, 60)
        g = _resample(np.vstack([np.stack([np.zeros_like(ys), ys], 1),
                                 np.stack([side * (0.1 - 0.1 * np.cos(th)), 0.25 + 0.1 * np.sin(th)], 1)[1:]]),
                      pl.cfg.step_m)
        road = np.full(len(g), 0.04)
        line, off = pl.racing_line(g, _normals(g), road, road)
        assert np.all(np.abs(off) <= 0.04 + 1e-9)
        assert (off * side).max() > 0.01                   # toward the inside at the apex
        assert pl._peak_need(line) < 0.75 * pl._peak_need(g)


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


def test_lane_width_caps_the_corridor_where_two_lanes_look_like_one():
    """Two lanes side by side seen as one 22 cm road (course 3): with the lane's real width
    (11 cm) the plan stays within its own lane, however wide the map says the road is."""
    from control.planner import PlannerConfig
    guide = bend(6.0)
    st = state_with_road(guide, 0.11)                       # a 22 cm "road"
    wide = Planner().plan(st, guide, 30)
    pl = Planner(PlannerConfig(lane_width_m=0.11))
    capped = pl.plan(st, guide, 30)
    room = 0.11 / 2 - pl.cfg.car_half_width_m - pl.cfg.margin_m
    assert max(wide.left.max(), wide.right.max()) > room + 0.02    # without the cap: into the other lane
    assert capped.left.max() <= room + 1e-9 and capped.right.max() <= room + 1e-9
    assert pl.road_half == 0.055                                    # fixed, not learned from the map


def test_left_outside_keeps_right_of_the_line_through_a_tight_left_bend():
    """A 14 cm left bend ahead: with left_outside on, the racing line stays at least ~4 cm
    right of the line through the bend; off, it cuts to the inside (left)."""
    from control.planner import Planner, PlannerConfig, _normals, _resample
    s = np.arange(0.0, 0.40, 0.01)
    r = 0.14
    straight = np.stack([np.zeros(10), 0.05 + s[:10]], axis=1)
    a = (s[10:] - s[10]) / r
    bend = np.stack([-(r - r * np.cos(a)), 0.15 + r * np.sin(a)], axis=1)
    guide = _resample(np.vstack([straight, bend]), 0.01)
    normals = _normals(guide)
    side = np.full(len(guide), 0.055)
    for on in (False, True):
        pl = Planner(PlannerConfig(left_outside_m=0.04 if on else 0.0))
        left = pl._left_outside(guide, side, side) if on else side
        _, off = pl.racing_line(guide, normals, left, side)
        mid = off[15:30]
        if on:
            assert mid.min() >= 0.04 - 1e-6                            # right of the line, all through
        else:
            assert mid.min() < 0.0                                      # the usual line cuts inside


def test_right_outside_keeps_left_of_the_line_through_a_tight_right_bend():
    from control.planner import Planner, PlannerConfig, _normals, _resample
    s = np.arange(0.0, 0.40, 0.01)
    r = 0.14
    straight = np.stack([np.zeros(10), 0.05 + s[:10]], axis=1)
    a = (s[10:] - s[10]) / r
    bend = np.stack([(r - r * np.cos(a)), 0.15 + r * np.sin(a)], axis=1)          # bends RIGHT
    guide = _resample(np.vstack([straight, bend]), 0.01)
    normals = _normals(guide)
    side = np.full(len(guide), 0.055)
    pl = Planner(PlannerConfig(right_outside_m=0.03))
    plan_right = pl._left_outside(guide * np.array([-1.0, 1.0]), side, side, 0.03)
    _, off = pl.racing_line(guide, normals, side, plan_right)
    assert off[15:30].max() <= -0.03 + 1e-6                            # left of the line, all through


def test_apex_cut_hugs_the_inside_of_left_bends_more_than_right_ones():
    """Course 6's hump: the line runs up to 4.5 cm inside a tight left bend, but at most 2 cm
    inside a right one (the car turns right tightly anyway)."""
    from control.planner import Planner, PlannerConfig, _normals, _resample
    pl = Planner(PlannerConfig(apex_cut_m=0.045, apex_cut_right_m=0.02))
    for k in (-7.0, 7.0):                                             # r 14 cm, left / right
        guide = _resample(bend(k, 0.40), pl.cfg.step_m)
        line = pl.apex_cut(guide, _normals(guide))
        off = np.sum((line - guide) * _normals(guide), axis=1)        # + = right of the guide
        mid = off[len(off) // 3: 2 * len(off) // 3]
        if k < 0:
            assert mid.min() == pytest.approx(-0.045, abs=1e-3)        # inside = left, the full 4.5 cm
        else:
            assert mid.max() == pytest.approx(0.02, abs=1e-3)          # inside = right, 2 cm only
    straight = _resample(bend(1e-3, 0.40), pl.cfg.step_m)
    assert np.abs(pl.apex_cut(straight, _normals(straight)) - straight).max() < 1e-3
