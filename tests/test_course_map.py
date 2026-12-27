"""Course map from a mapping session (control/course_map.py)."""
import json

import numpy as np

from control.course_map import CourseMapper, draw_map


def drive_circle(mapper, radius=0.3, laps=2, turn_read=0.9, ds=0.01, width=0.12, right=True):
    """Laps of a circle; the camera reads the turns turn_read times too small."""
    n = int(round(2 * np.pi * radius / ds))
    sign = 1 if right else -1
    for _ in range(laps):
        for i in range(n):
            mapper.add(ds, sign * turn_read * ds / radius, width if i % 3 else None)
        mapper.lap(0.0)


def test_a_lap_closes_and_gives_size_width_and_direction(tmp_path):
    m = CourseMapper()
    drive_circle(m)
    r = m.result()
    assert r["laps"] == 2 and r["direction"] == "cw"
    assert abs(r["length_m"] - 2 * np.pi * 0.3) < 0.02
    assert abs(r["turn_fix"] - 1 / 0.9) < 0.01                    # the turn reading is corrected
    k = np.array(r["curvature"])
    assert abs(np.median(k) - 1 / 0.3) < 0.15                     # a 30 cm radius, bending right
    assert abs(np.median([w for w in r["width_m"] if w]) - 0.12) < 1e-6
    xy = np.array(r["xy"])
    assert np.hypot(*xy[-1]) < 1e-9                               # the drawing closes on its start
    path = m.save(str(tmp_path), "2")
    assert path.endswith("2_cw_map.json") and json.load(open(path))["course"] == "2"
    assert (tmp_path / "2_cw_map.png").exists()


def test_the_other_way_round_is_another_map():
    m = CourseMapper()
    drive_circle(m, right=False)
    assert m.result()["direction"] == "ccw"


def test_a_false_start_is_not_a_lap():
    m = CourseMapper()
    for _ in range(10):
        m.add(0.01, 0.0, None)
    m.lap(0.0)
    assert m.result() is None


def test_the_part_after_the_start_point_belongs_to_the_next_lap():
    m = CourseMapper()
    n = int(round(2 * np.pi * 0.3 / 0.01))
    for _ in range(n + 20):                                        # one lap and 20 cm more
        m.add(0.01, 0.01 / 0.3, None)
    m.lap(0.20)                                                    # start point passed 20 cm ago
    assert len(m.laps) == 1
    assert abs(m.laps[0]["s"][-1] - 2 * np.pi * 0.3) < 0.02
    assert abs(m._s[-1] - 0.20) < 0.011                            # the 20 cm start the next lap


def test_draw_map_shows_the_numbers():
    m = CourseMapper()
    drive_circle(m)
    img = draw_map(dict(course="1", **m.result()))
    assert img.shape == (600, 600, 3) and img.max() > 100


def test_sessions_add_up_and_a_wrong_lap_is_rejected(tmp_path):
    a = CourseMapper()
    drive_circle(a, laps=1)
    a.save(str(tmp_path), "3")
    b = CourseMapper()
    n = int(round(2 * np.pi * 0.3 / 0.01))
    for _ in range(int(n * 1.6)):                                   # cut far too late: 1.6 turns
        b.add(0.01, 0.01 / 0.3, None)
    b.lap(0.0)
    assert b.rejected == 1 and not b.laps
    drive_circle(b, laps=1, radius=0.31)
    path = b.save(str(tmp_path), "3")
    m = json.load(open(path))
    assert m["laps"] == 2 and len(m["lap_data"]) == 2                # the first session's lap is kept
    assert abs(m["length_m"] - 2 * np.pi * 0.305) < 0.05


def test_a_lap_far_too_long_is_left_out():
    m = CourseMapper()
    drive_circle(m, laps=2)
    drive_circle(m, laps=1, radius=0.45)                             # 50% longer: something went wrong
    r = m.result()
    assert r["laps"] == 2 and r["laps_left_out"] == 1
