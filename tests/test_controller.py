"""Controller rules on hand-made perception outputs (no images)."""
import numpy as np

from control.controller import Controller, ControllerConfig
from control.perception import TrackState


def arc(k: float, length: float = 0.45) -> np.ndarray:
    """Line points near -> far starting ahead of the camera; k > 0 bends right (1/m)."""
    s = np.arange(0.0, length, 0.01)
    if abs(k) < 1e-6:
        return np.stack([np.zeros_like(s), 0.06 + s], axis=1)
    return np.stack([(1 - np.cos(k * s)) / k, 0.06 + np.sin(k * s) / k], axis=1)


def state(path=None, conf=0.9, source="dashes", road=True) -> TrackState:
    return TrackState(line_poly=None, line_conf=conf if path is not None else 0.0,
                      line_source=source if path is not None else "none",
                      left_edge_poly=None, right_edge_poly=None, left_conf=0.0, right_conf=0.0,
                      road_visible=road, road_conf=1.0 if road else 0.0,
                      path=path, path_len_m=0.0 if path is None else float(len(path) - 1) * 0.01)


def drive(ctrl, st, n):
    for _ in range(n):
        out = ctrl.step(st)
    return out


def test_waits_until_line_is_confident():
    c = Controller()
    wheel, speed = c.step(state(arc(0)))
    assert c.state == Controller.WAITING and speed == 0
    _, speed = drive(c, state(arc(0)), 5)
    assert c.state == Controller.NORMAL and speed > 0


def test_never_moves_without_a_line():
    c = Controller()
    _, speed = drive(c, state(None), 100)
    assert speed == 0


def test_steers_toward_the_line():
    for k, side in ((0.0, 0), (4.0, 1), (-4.0, -1)):
        c = Controller()
        wheel, _ = drive(c, state(arc(k)), 10)
        if side == 0:
            assert abs(wheel - 50) < 2
        else:
            assert (wheel - 50) * side > 5


def test_slower_before_a_sharp_bend():
    straight, sharp = Controller(), Controller()
    _, v_straight = drive(straight, state(arc(0)), 60)
    _, v_sharp = drive(sharp, state(arc(12.0)), 60)
    assert v_sharp < v_straight


def test_slower_when_unsure():
    sure, unsure = Controller(), Controller()
    _, v_sure = drive(sure, state(arc(0), conf=0.9), 60)
    drive(unsure, state(arc(0), conf=0.9), 5)
    _, v_unsure = drive(unsure, state(arc(0), conf=0.3), 60)
    assert v_unsure < v_sure


def test_lost_line_slows_down():
    c = Controller()
    drive(c, state(arc(0)), 60)
    _, speed = drive(c, state(None), 3)
    assert c.state == Controller.LOST and speed <= c.cfg.lost_speed


def test_off_track_recovers_the_way_the_track_went():
    cfg = ControllerConfig()
    for k, side in ((6.0, 1), (-6.0, -1)):
        c = Controller(cfg)
        drive(c, state(arc(k)), 30)
        wheel, speed = drive(c, state(None, road=False), cfg.offtrack_frames + 2)
        assert c.state == Controller.OFF_TRACK
        assert (wheel - 50) * side > 0 and 0 < speed <= cfg.offtrack_speed


def test_stopped_when_not_racing():
    c = Controller()
    drive(c, state(arc(0)), 30)
    wheel, speed = c.step(state(arc(0)), racing=False)
    assert (wheel, speed) == (50.0, 0.0)


def test_not_off_track_while_road_is_right_in_front():
    """Inside a sharp bend the camera mostly sees floor, but the car is on the road."""
    cfg = ControllerConfig()
    c = Controller(cfg)
    drive(c, state(arc(6.0)), 30)
    H, W = 370, 350
    blind = state(None, road=False)
    blind.drivable = np.zeros((H, W), bool)
    blind.drivable[-20:, 165:186] = True            # only the road just ahead of the nose
    blind.bev_valid = np.ones((H, W), bool)
    blind.bev_grid = (-0.35, 0.8, 0.002)
    drive(c, blind, cfg.offtrack_frames + 3)
    assert c.state != Controller.OFF_TRACK


def test_goal_is_ahead_even_if_the_line_starts_beside_the_car():
    """A hairpin: the line comes in from the right, beside the car, and turns hard left."""
    s = np.arange(0.0, 0.5, 0.01)
    k = -9.0                                              # bends left
    side = np.stack([0.28 - s[:25] * 0.98, 0.02 + s[:25] * 0.2], axis=1)
    c0 = side[-1]
    turn = np.stack([c0[0] - (1 - np.cos(k * s)) / k * 0 - np.sin(-k * s) / -k * 0.98, c0[1] + 0.2 * s + (1 - np.cos(k * s)) / -k], axis=1)
    path = np.vstack([side, turn[1:]])
    c = Controller()
    wheel, _ = drive(c, state(path), 10)
    assert wheel < 50                                     # steers left, toward the line ahead, not right


def test_bend_hold_keeps_full_lock_slowly_until_the_line_is_back():
    """Lost in a sharp right bend: full right at the hold speed through no line and no road,
    then back to following once the dashed line is seen again."""
    c = Controller(ControllerConfig(bend_hold_s=2.0, bend_hold_speed=18.0))
    wheel, _ = drive(c, state(arc(9.0)), 40)
    assert wheel > 75                                               # turning hard right on the line
    for _ in range(30):                                             # 1.2 s: no line, no road
        wheel, speed = c.step(state(None, road=False))
        assert (wheel, speed) == (100.0, 18.0) and c.holding
    wheel, _ = drive(c, state(arc(0.0)), 3)
    assert not c.holding and c.state == Controller.NORMAL


def test_bend_hold_ends_after_its_time():
    c = Controller(ControllerConfig(bend_hold_s=1.0))
    drive(c, state(arc(9.0)), 40)
    drive(c, state(None, road=False), 40)                          # 1.6 s lost: longer than the hold
    assert not c.holding


def sideways(direction: float, length: float = 0.3) -> np.ndarray:
    """A line that starts in front of the car and runs off across the view (-1 left, +1 right)."""
    s = np.arange(0.0, length, 0.01)
    return np.stack([direction * s, 0.08 + 0.15 * s], axis=1)


def test_sideways_lines_after_a_lock_keep_turning_the_bend_way():
    """Full right into a bend, then the line runs across the view to the left (the car has
    turned across the road): keep turning right, slowly, instead of following it left."""
    c = Controller(ControllerConfig(sideways_deg=60.0))
    wheel, _ = drive(c, state(arc(12.0)), 40)
    assert wheel > 85                                               # locked right
    wheel, speed = c.step(state(sideways(-1.0)))
    assert wheel == 100.0 and c.sideways and speed <= c.cfg.sideways_speed
    wheel, _ = drive(c, state(arc(0.0)), 3)                         # the line ahead again
    assert not c.sideways


def test_sideways_lines_are_followed_when_off_or_without_a_recent_lock():
    off = Controller(ControllerConfig())                            # off by default
    drive(off, state(arc(12.0)), 40)
    wheel, _ = drive(off, state(sideways(-1.0)), 10)
    assert wheel < 50 and not off.sideways
    on = Controller(ControllerConfig(sideways_deg=60.0))
    drive(on, state(arc(0.0)), 40)                                  # straight: no lock
    wheel, _ = drive(on, state(sideways(-1.0)), 10)
    assert wheel < 50 and not on.sideways


def test_sideways_keeps_turning_at_most_its_time():
    c = Controller(ControllerConfig(sideways_deg=60.0, sideways_max_frames=10))
    drive(c, state(arc(12.0)), 40)
    n = sum(1 for _ in range(30) if (c.step(state(sideways(-1.0))), c.sideways)[1])
    assert n == 10


def test_softer_hold_lock_on_right_turns_only():
    c = Controller(ControllerConfig(bend_hold_s=2.0, hold_right_wheel=85.0))
    drive(c, state(arc(9.0)), 40)
    wheel, _ = c.step(state(None, road=False))
    assert wheel == 85.0 and c.holding                              # right: the softer lock
    c = Controller(ControllerConfig(bend_hold_s=2.0, hold_right_wheel=85.0))
    drive(c, state(arc(-9.0)), 40)
    wheel, _ = c.step(state(None, road=False))
    assert wheel == 0.0 and c.holding                               # left: still full lock


def test_inside_check_no_lock_when_already_inside_the_bend():
    """Turning right with the line last seen 5 cm to the LEFT (the car is cutting inside),
    then lost: no full lock and no hold - it keeps its steering. On the line: the usual lock."""
    inside = Controller(ControllerConfig(bend_hold_s=2.0, inside_check_m=0.035))
    wheel_before, _ = drive(inside, state(arc(9.0)), 40)
    assert wheel_before > 75
    inside._last_off = -0.05                                        # the line was off to the left (outside)
    wheel, _ = inside.step(state(None, road=False))
    assert not inside.holding and wheel == wheel_before
    on_line = Controller(ControllerConfig(bend_hold_s=2.0, inside_check_m=0.035))
    drive(on_line, state(arc(9.0)), 40)
    wheel, _ = on_line.step(state(None, road=False))
    assert wheel == 100.0 and on_line.holding


def test_inside_check_records_where_the_line_was():
    c = Controller(ControllerConfig())
    drive(c, state(arc(0.0) + [0.03, 0.0]), 10)
    assert abs(c._last_off - 0.03) < 0.005


def test_sideways_ignores_a_brief_lock():
    """One or two full-lock frames (a road guess, a swerve) do not make a lock for the
    sideways rule: the line running off the other way is just followed."""
    c = Controller(ControllerConfig(sideways_deg=60.0))
    drive(c, state(arc(0.0)), 20)
    drive(c, state(arc(-9.0)), 2)                                   # a brief swerve left
    wheel, _ = c.step(state(sideways(+1)))
    assert not c.sideways and wheel > 50


def test_road_guide_against_the_bend_is_not_followed():
    """Steering right into a corner, then only a road guide that runs off 50 degrees to the
    LEFT (a light floor beside the board taken for road): with the check on, the car does
    not follow it; it keeps turning right. Guides along the bend are still followed."""
    c = Controller(ControllerConfig(road_against_deg=35.0))
    drive(c, state(arc(6.0)), 30)
    assert c.wheel > 60
    left_guide = np.stack([-np.arange(0, 0.3, 0.01) * 0.77, 0.07 + np.arange(0, 0.3, 0.01) * 0.64], axis=1)
    assert c._road_against_bend(left_guide)
    right_guide = left_guide * np.array([-1.0, 1.0])
    assert not c._road_against_bend(right_guide)
    off = Controller(ControllerConfig())
    drive(off, state(arc(6.0)), 30)
    assert not off._road_against_bend(left_guide)


def test_bend_hold_eases_off_when_it_runs_out():
    """A left hold that runs out without the line coming back: the wheel goes most of the
    way back to straight, not kept at full lock while lost."""
    c = Controller(ControllerConfig(bend_hold_s=1.0))
    drive(c, state(arc(-9.0)), 40)
    wheel, _ = c.step(state(None, road=False))
    assert wheel == 0.0 and c.holding
    for _ in range(int(1.0 * 25) + 1):
        wheel, _ = c.step(state(None, road=False))
    assert not c.holding and 25.0 <= wheel <= 35.0                  # 50 - 50 x 0.4 = 30
    for _ in range(2):
        wheel, _ = c.step(state(None, road=False))
    assert not c.holding and 25.0 <= wheel <= 35.0                  # and it does not lock again


def test_slow_in_tight_bends():
    fast = Controller(ControllerConfig(speed_max=30.0))
    slow = Controller(ControllerConfig(speed_max=30.0, slow_bend_speed=18.0))
    _, s_fast = drive(fast, state(arc(5.0)), 40)
    _, s_slow = drive(slow, state(arc(5.0)), 40)
    assert s_slow <= 18.0 + 1e-6 and s_fast > s_slow
    _, s_straight = drive(Controller(ControllerConfig(speed_max=30.0, slow_bend_speed=18.0)), state(arc(0.0)), 40)
    assert s_straight > 18.0                                            # straights are not slowed


def test_keep_lost_holds_the_steering_slowly_until_the_line_is_back():
    c = Controller(ControllerConfig(keep_lost_speed=18.0))
    w_on, _ = drive(c, state(arc(6.0)), 40)
    for _ in range(60):                                                 # lost for 2.4 s: no lock, no change
        wheel, speed = c.step(state(None, road=False))
        assert wheel == w_on and speed == 18.0 and c.state == c.LOST
    wheel, _ = drive(c, state(arc(0.0)), 10)                           # line back: follow it again
    assert c.state == c.NORMAL and abs(wheel - 50) < abs(w_on - 50)


def test_keep_lost_eases_off_after_turning_far_enough():
    import dataclasses
    c = Controller(ControllerConfig(keep_lost_speed=18.0, keep_lost_max_deg=120.0))
    w_on, _ = drive(c, state(arc(9.0)), 40)
    assert w_on > 80
    lost = dataclasses.replace(state(None, road=False), room_turn=np.radians(5.0))     # 5 deg a frame
    wheels = [c.step(lost)[0] for _ in range(40)]
    assert wheels[10] == w_on                                           # 55 deg: still keeping it
    assert abs(wheels[-1] - 50) < 0.35 * abs(w_on - 50)                 # past 120 deg: eased off


def test_flip_guard_keeps_a_lock_through_a_line_that_flips_side():
    c = Controller(ControllerConfig(flip_guard_frames=6))
    w_lock, _ = drive(c, state(arc(-9.0)), 30)                          # locked into a tight left bend
    assert w_lock < 15
    flipped = [c.step(state(arc(9.0)))[0] for _ in range(10)]          # the road across the board
    assert all(w == w_lock for w in flipped[:6])                        # kept for 6 frames...
    assert flipped[-1] > 60                                             # ...then followed: it is real


def test_left_commit_holds_full_left_until_turned_far_enough():
    import dataclasses
    c = Controller(ControllerConfig(commit_left_deg=110.0))
    drive(c, state(arc(-12.0)), 30)                                     # full left: commits
    assert c._commit is not None
    # the camera now sees a line straight ahead (or the road across): still full left...
    st = dataclasses.replace(state(arc(0.0)), room_turn=-np.radians(2.0))   # turning left 2 deg a frame
    left = int((110.0 - np.degrees(c._commit)) / 2.0)                  # frames still to turn
    wheels = [c.step(st)[0] for _ in range(left + 10)]
    assert all(w == 0.0 for w in wheels[:left - 1])                     # still committed
    assert wheels[-1] > 30 and c._commit is None                        # past 110 deg: back to the line
