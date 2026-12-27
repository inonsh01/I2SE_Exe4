"""Start point: laps on a loop without a start line, from turning + the remembered view."""
import numpy as np

from control.start_point import StartPoint
from control.track_memory import TrackMemory

LAP_FRAMES = 200                 # frames per lap on the test loop
STEP = 0.02                      # m per frame -> a 4 m lap


def view(i):
    """The camera view at frame i of the lap: a fixed random picture per spot, smooth along the lap."""
    rng = np.random.default_rng(i % LAP_FRAMES // 10)
    a = rng.integers(0, 255, (36, 64), dtype=np.uint8)
    b = np.random.default_rng((i % LAP_FRAMES // 10 + 1) % (LAP_FRAMES // 10)).integers(0, 255, (36, 64), dtype=np.uint8)
    w = (i % 10) / 10
    return np.repeat(((1 - w) * a + w * b).astype(np.uint8)[:, :, None], 3, axis=2)


def drive(sp, laps, turn_scale=1.0, views=True, start=0):
    """Drive whole laps (a full circle each); returns the frames where laps ended and how."""
    ends = []
    for i in range(start, start + int(laps * LAP_FRAMES)):
        frame = view(i) if views else np.full((36, 64, 3), 128, np.uint8)
        if sp.update(frame, STEP, turn_scale * 2 * np.pi / LAP_FRAMES, t=i / 25):
            ends.append((round(sp.t_at_start * 25), sp.how))
    return ends


def test_laps_end_at_the_start_point():
    sp = StartPoint()
    sp.start(view(0))
    ends = drive(sp, 3.6, start=1)
    assert [i for i, _ in ends] == [200, 400, 600] and all(h == "view" for _, h in ends)
    assert np.isclose(sp.lap_m, 4.0, atol=0.03)


def test_turning_under_measured_still_finds_the_start():
    """On a plain floor the camera measures less turn than there was (here 15% less)."""
    sp = StartPoint()
    sp.start(view(0))
    ends = drive(sp, 4.6, turn_scale=0.85, start=1)
    assert [i for i, _ in ends] == [200, 400, 600, 800]


def test_no_matching_view_falls_back_to_one_full_turn():
    sp = StartPoint()
    sp.start(np.zeros((36, 64, 3), np.uint8) + np.arange(64, dtype=np.uint8)[None, :, None])
    ends = drive(sp, 2.6, views=False, start=1)
    assert [h for _, h in ends] == ["turn", "turn"]
    assert all(abs(i - k * LAP_FRAMES) <= 2 for k, (i, _) in enumerate(ends, 1))


def test_memory_gives_the_distance_past_a_late_start_line_to_the_next_lap():
    mem = TrackMemory()
    mem.update(0.0, 0.0, True, 0.0)                                   # the start
    for _ in range(int(4.3 / STEP)):                                  # 4 m lap + 0.3 m past the start
        mem.update(STEP, 0.01, False, float("nan"))
    mem.update(STEP, 0.01, True, 0.0, start_since=0.3 + STEP)          # told late: 0.32 m ago
    assert mem.lap == 2
    assert np.isclose(mem.s, 0.32, atol=1e-6)
    assert np.isclose(mem._rec_s[-1], 0.32, atol=1e-6) and np.isclose(mem._rec_th[-1], 0.16, atol=0.011)


def test_turn_running_ahead_of_the_distance_still_ends_the_lap():
    """Lap 2 on the real car: the turn measured ran 35% ahead, so the turn window (at ~0.74
    of the lap) and the distance window (0.85-1.15) never met. The lap ends on distance."""
    sp = StartPoint()
    sp.start(view(0))
    ends = drive(sp, 1.1, start=1)
    for i in range(221, 221 + 300):
        if sp.update(view(i), STEP, 1.35 * 2 * np.pi / LAP_FRAMES, t=i / 25):
            ends.append((round(sp.t_at_start * 25), sp.how))
    assert [i for i, _ in ends] == [200, 400]
    assert ends[1][1] == "view"


def test_look_alike_views_on_a_straight_end_the_lap_near_a_whole_turn():
    """The start is on a plain straight where 1.2 m look the same (+-1% noise): the picture alone
    would pick any of these places."""
    rng, ends = np.random.default_rng(0), []
    plain = view(0).astype(float)
    sp = StartPoint()
    sp.start(view(0))
    for i in range(1, int(3.6 * LAP_FRAMES)):
        near = min(i % LAP_FRAMES, LAP_FRAMES - i % LAP_FRAMES) <= 30
        frame = np.clip(plain + rng.normal(0, 12, plain.shape), 0, 255).astype(np.uint8) if near else view(i)
        if sp.update(frame, STEP, 2 * np.pi / LAP_FRAMES, t=i / 25):
            ends.append(round(sp.t_at_start * 25))
    assert len(ends) == 3
    assert all(abs(e - k * LAP_FRAMES) <= 8 for k, e in enumerate(ends, 1))      # within 16 cm
