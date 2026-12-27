"""Track memory on a hand-made drive: a track of known length and bends."""
import numpy as np

from control.track_memory import TrackMemory

LAP = 4.0                       # m
STEP = 0.02                     # m per frame


def bend_at(s):
    """A test track: straight, then a right bend (curvature 5) from 1.0 to 1.6 m."""
    return 5.0 if 1.0 <= s % LAP < 1.6 else 0.0


def drive(mem, laps, trouble_at=None, false_line_at=None):
    s = getattr(mem, "_test_s", 0.0)              # where the car is on the test track
    for _ in range(int(round(laps * LAP / STEP))):
        on_line = (s % LAP) < 0.04
        line = on_line or (false_line_at is not None and abs(s % LAP - false_line_at) < 0.04)
        bad = trouble_at is not None and abs(s % LAP - trouble_at) < 0.1
        mem.update(STEP, bend_at(s) * STEP, line, 0.05 if line else float("nan"), trouble=bad)
        s += STEP
    mem._test_s = s


def test_map_from_the_first_lap_knows_the_bends_on_lap_2():
    mem = TrackMemory()
    drive(mem, 0.9)
    assert not mem.known()                         # the first lap is not over yet
    drive(mem, 0.6)
    assert mem.known() and abs(mem.length - LAP) < 0.1
    k = mem.curv_at(np.arange(0, LAP, 0.1))
    assert k[13] > 3 and abs(k[30]) < 0.5          # the bend is where it was driven
    assert not mem.race_ready()                    # cutting bends waits for a second lap


def test_lap_1_trouble_slows_lap_2_there():
    mem = TrackMemory()
    drive(mem, 1.05, trouble_at=1.3)
    g = mem.grip_at(np.array([1.3 - mem.s, 3.0 - mem.s]))
    assert g[0] < 1.0 and g[1] == 1.0


def test_false_start_line_mid_lap_is_ignored():
    mem = TrackMemory()
    drive(mem, 3.2)
    lap = mem.lap
    drive(mem, 1.0, false_line_at=2.5)
    assert mem.known() and mem.lap == lap + 1


def test_lost_when_the_track_does_not_match():
    mem = TrackMemory()
    drive(mem, 3.2)
    assert mem.known()
    for _ in range(40):                            # a bend where the map has a straight
        mem.update(STEP, -6.0 * STEP, False, float("nan"))
    assert not mem.known()


def test_grip_up_after_clean_laps_down_where_there_was_trouble():
    mem = TrackMemory()
    drive(mem, 3.05)
    drive(mem, 1.0, trouble_at=1.3)
    g = mem.grip_at(np.array([1.3 - mem.s, 3.0 - mem.s]))
    assert g[0] < 1.0 < g[1]


def test_racing_line_outside_apex_outside():
    mem = TrackMemory()
    drive(mem, 3.2)
    mem.plan_race_line(0.06)
    off = lambda s: float(mem.race_off[int(round(s / mem.cfg.bin_m))])
    assert off(0.7) < -0.04                        # before the right bend: outside (left)
    assert off(1.3) > 0.04                         # apex: inside (right)
    assert off(1.9) < -0.04                        # after it: outside again
    assert np.abs(mem.race_off).max() <= 0.06 + 1e-9
    assert np.abs(mem.race_curv).max() < 0.9 * np.abs(mem.curv).max()   # straighter than the road


def _start_line(mem):
    """The car drives off at the start point (lap 0 -> 1), as the race tool tells it."""
    mem.update(0.0, 0.0, True, 0.0)
    mem._test_s = 0.0


def test_track_kept_for_the_next_run_is_known_from_lap_1():
    first = TrackMemory()
    drive(first, 1.05, trouble_at=1.3)
    saved = first.export()
    assert saved is not None and abs(saved["length_m"] - LAP) < 0.1
    nxt = TrackMemory()
    nxt.load_map(saved)
    _start_line(nxt)
    drive(nxt, 0.2)
    assert nxt.known()                             # lap 1 of the next run already knows the bends
    assert nxt.grip_at(np.array([1.3 - nxt.s]))[0] < 1.0     # and where it had trouble


def test_a_kept_track_that_does_not_fit_is_learned_again():
    wrong = {"length_m": 2.5, "curvature": [0.0] * 125, "grip": None}
    mem = TrackMemory()
    mem.load_map(wrong)
    _start_line(mem)
    drive(mem, 1.05)
    assert mem.known() and abs(mem.length - LAP) < 0.1
    assert mem.curv_at(np.array([1.3 - mem.s + LAP]))[0] > 3
