"""Perception on simulator frames, checked against the simulator's ground truth."""
import numpy as np

from control.perception import Perception
from sim.camera import CameraParams
from sim.simulator import Simulator
from sim.track import make_track
from tools.race_sim import oracle_state


def start(track="oval_s", style="white_board", seed=0):
    sim = Simulator(make_track(track, style, seed=seed), CameraParams(), seed=seed)
    frame, _ = sim.reset()
    return sim, frame


def run(perc, frame, n=10):
    for _ in range(n):
        st = perc.process(frame)
    return st


def test_finds_the_dashed_line():
    for track, style in (("oval_s", "white_board"), ("snake", "dark_mat")):
        sim, frame = start(track, style)
        st = run(Perception(), frame)
        assert st.line_source == "dashes" and st.line_conf >= 0.5
        truth = oracle_state(sim)
        pts = st.path if st.path is not None else np.stack([[st.line_x(0.15), 0.15]])
        x = pts[np.argmin(np.abs(pts[:, 1] - 0.15)), 0]
        assert abs(x - truth.line_x(0.15)) < 0.02          # within 2 cm, 15 cm ahead


import pytest


@pytest.mark.parametrize("track,style,seed", [
    ("snake", "dark_mat", 0), ("random", "random", 1), ("random", "random", 3),
    pytest.param("oval_s", "white_board", 0, marks=pytest.mark.xfail(
        reason="known gap: on the white board the road looks like the floor around it, "
               "so the drivable map covers the whole view (the planner must not trust it there)")),
])
def test_drivable_map(track, style, seed):
    sim, frame = start(track, style, seed)
    st = run(Perception(), frame)
    x0, y0, res = st.bev_grid

    def at(X, Y):
        r, c = int(round((y0 - Y) / res)), int(round((X - x0) / res))
        return bool(st.drivable[r, c]), bool(st.bev_valid[r, c])

    line = oracle_state(sim).line_x(0.15)
    half = sim.track.road_width_m / 2
    assert at(line, 0.15) == (True, True)                  # on the guide line: road
    for X in (line - half - 0.02, line + half + 0.02):     # just beyond the road edges: not drivable
        drivable, seen = at(X, 0.15)
        assert seen and not drivable


def test_no_line_on_an_empty_floor():
    rng = np.random.default_rng(0)
    floor = np.clip(rng.normal(120, 12, (360, 640, 3)), 0, 255).astype(np.uint8)
    perc = Perception()
    confident = sum(perc.process(floor).line_conf >= 0.5 for _ in range(30))
    assert confident == 0


def test_start_line_is_seen():
    tr = make_track("snake", "dark_mat", seed=0)
    sim = Simulator(tr, CameraParams(), seed=0)
    cl = tr.centerline
    step = np.hypot(*np.diff(cl[:2], axis=0)[0])

    def frame_before(dist):
        back = int(round(dist / step))
        p0, p1 = cl[-back], cl[-back + 1]
        return sim.reset(pose=(float(p0[0]), float(p0[1]), float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))))[0]

    perc = Perception()
    for d in np.arange(0.60, 0.14, -0.01):               # drive up to 15 cm before the start line
        st = perc.process(frame_before(d))
    assert st.start_line and 0.03 < st.start_dist_m < 0.3
    assert st.debug["start_mask"].any()


def test_no_start_line_on_a_plain_track():
    tr = make_track("snake", "dark_mat", seed=0)
    sim = Simulator(tr, CameraParams(), seed=0)
    p0, p1 = tr.centerline[300], tr.centerline[301]           # far from the start line
    frame, _ = sim.reset(pose=(float(p0[0]), float(p0[1]), float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))))
    assert not run(Perception(), frame).start_line


def test_clear_line_with_long_dashes_locks_quickly():
    """random 10: long dashes and gaps leave only 3 in view; a very clear line must
    still be accepted at once (it used to wait ~18 s for a 4th dash)."""
    from sim.camera import CameraParams
    from sim.simulator import Simulator
    from sim.track import make_track
    sim = Simulator(make_track("random", "random", seed=10), CameraParams(), seed=10)
    perc = Perception()
    frame, _ = sim.reset()
    for _ in range(25):                            # 1 s, the car standing still
        st = perc.process(frame)
        frame, _ = sim.step(50, 0)
    assert st.line_source == "dashes" and st.line_conf > 0.5
