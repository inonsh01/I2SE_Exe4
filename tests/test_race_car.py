"""When race_car.py lets the controller drive the real car (no window, no car)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from race_car import should_drive  # noqa: E402

OK = dict(stop=False, focused=True, video_ok=True, elapsed=5.0, seconds=60.0)


def test_hold_mode_drives_only_while_g_is_held():
    assert should_drive(True, True, True, **OK)
    assert not should_drive(True, False, True, **OK)                  # let go


def test_no_hold_mode_drives_once_started():
    assert should_drive(False, False, True, **OK)
    assert not should_drive(False, True, False, **OK)                 # not started yet


def test_every_safety_stop_wins():
    for key, value in (("stop", True), ("focused", False), ("video_ok", False), ("elapsed", 60.0)):
        assert not should_drive(True, True, True, **{**OK, key: value}), key
        assert not should_drive(False, True, True, **{**OK, key: value}), key


def test_driver_laps_the_simulator_and_rests_when_not_driving():
    """The real car's per-frame code (Driver) closes the loop around the simulator."""
    from race_car import Driver
    from sim.camera import CameraParams
    from sim.simulator import SimCar, Simulator
    from sim.track import make_track

    sim = Simulator(make_track("oval_s", "white_board", seed=0), CameraParams(), seed=0)
    car, driver = SimCar(sim), Driver(max_speed=40, cam_height=sim.camera.p.height_m)
    _, frame, _ = car.read()
    for k in range(25 * 25):                                          # 25 s
        drive = k >= 25                                               # 1 s resting first
        wheel, speed, _ = driver.step(frame, drive, k / 25)
        assert speed <= 40
        if not drive:
            assert (wheel, speed) == (50.0, 0.0)
        car.send(wheel, speed)
        _, frame, _ = car.read()
    assert car.info["laps"] >= 1 and car.info["off_track_events"] == 0


def test_laps_without_a_start_line_in_the_simulator():
    """The sim's checkered line is hidden: laps come from the remembered start point only."""
    from race_car import Driver
    from sim.camera import CameraParams
    from sim.simulator import SimCar, Simulator
    from sim.track import make_track

    sim = Simulator(make_track("oval_s", "dark_mat", seed=1), CameraParams(), seed=1)
    car, driver = SimCar(sim), Driver(max_speed=40, cam_height=sim.camera.p.height_m)
    perceive = driver.perc.process

    def no_start_line(frame):
        st = perceive(frame)
        st.start_line = False
        return st
    driver.perc.process = no_start_line

    _, frame, _ = car.read()
    where, start_s = [], None
    for k in range(25 * 40):                                          # 40 s
        n = len(driver.crossings)
        wheel, speed, _ = driver.step(frame, True, k / 25)
        where.append(sim.track.project(sim.car.x, sim.car.y)["s_m"])
        if start_s is None and len(driver.crossings) > n:
            start_s = where[-1]
        car.send(wheel, speed)
        _, frame, _ = car.read()

    L, times = sim.track.length_m, driver.lap_times
    assert len(times) >= 3 and car.info["off_track_events"] == 0
    assert max(times[1:]) - min(times[1:]) < 0.5                       # the same spot every lap
    for t in driver.crossings[1:]:                                    # ...and that spot is the start
        e = (where[int(round(t * 25))] - start_s) % L
        assert min(e, L - e) < 0.35                                    # (a plain straight looks the same for a meter)
    assert driver.ctrl.memory.known()                                 # the track map was learned


def test_left_turns_get_the_whole_steering_range():
    from race_car import LEFT_REACH, RIGHT_REACH, to_car_wheel
    from car.commands import build_packet
    byte = lambda w: build_packet(to_car_wheel(w), 0, reach=LEFT_REACH)[9]
    assert byte(50) == 0x80                                    # straight stays straight
    assert byte(0) == 0x80 - LEFT_REACH                        # full left: the strongest the car takes
    assert abs(byte(100) - (0x80 + RIGHT_REACH)) <= 1          # full right: 0x60 (tighter than 0x40, as 0x7F)
    assert abs(byte(75) - (0x80 + RIGHT_REACH // 2)) <= 1      # and in proportion in between


def test_courses_list_and_speed_cap(tmp_path):
    from race_car import COURSES_FILE, course_cap, course_label, load_courses
    known = load_courses(COURSES_FILE)
    assert set(known) == {"1", "2", "3", "4", "5"}              # the five pictured courses
    path = tmp_path / "courses.json"
    path.write_text('{"_about": "x", "1": {"name": "loop", "max_speed": 20}, "2": {"name": "s"}}')
    courses = load_courses(path)
    assert set(courses) == {"1", "2"}                           # "_about" is not a course
    assert course_cap(courses, "1", 25) == 20 and course_cap(courses, "1", 15) == 15
    assert course_cap(courses, "2", 25) == 25 and course_cap(courses, "0", 25) == 25
    assert course_label(courses, "1") == "course 1: loop" and course_label(courses, "0") == "course: unknown"


def test_a_pause_starts_again_and_its_lap_is_not_counted():
    import race_car as rc
    d = rc.Driver(25.0, rc.CAM_HEIGHT_M, None, camera=rc.REAL_CAMERA, min_move=rc.MIN_MOVE,
                  start_car=rc.MEASURED_CAR)
    d.crossings = [0.0, 10.0]
    d._last_drive_t = 10.0
    d._restart()
    d.crossings.append(30.0)                       # driving off again after the pause
    d.crossings.append(39.0)
    assert d.lap_times == [10.0, 9.0]              # 10 -> 30 (the pause) is no lap


def test_the_first_lap_is_slower():
    import race_car as rc
    d = rc.Driver(30.0, rc.CAM_HEIGHT_M, None, camera=rc.REAL_CAMERA, min_move=rc.MIN_MOVE,
                  start_car=rc.MEASURED_CAR)
    d.crossings = [0.0]
    assert d.in_first_lap
    d.crossings.append(12.0)
    assert not d.in_first_lap
    d._restart()                                   # put down again: a first lap again
    d.crossings.append(40.0)
    assert d.in_first_lap


def test_race_clock_ends_after_the_laps():
    from race_car import race_clock
    assert race_clock([], None, 5.0, 3) == (0.0, None, False)            # not on a lap yet
    total, cur, done = race_clock([13.0, 9.5], 30.0, 34.0, 3)            # lap 3 running for 4 s
    assert (round(total, 2), round(cur, 2), done) == (26.5, 4.0, False)
    assert race_clock([13.0, 9.5, 9.0], 31.5, 40.0, 3) == (31.5, None, True)   # done: the clock stops
    assert race_clock([13.0, 9.5, 9.0, 8.0], 39.5, 41.0, 3)[0] == 31.5        # only the first 3 count
    assert not race_clock([1.0] * 10, 0.0, 1.0, 0)[2]                    # 0: no end
