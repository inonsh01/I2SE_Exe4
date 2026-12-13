"""Web app (FR-W1/W2): the race session behind the page, and the HTTP endpoints."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from sim.camera import CameraParams
from sim.simulator import SimCar, Simulator
from sim.track import make_track
from webapp.server import make_handler
from webapp.session import RaceSession, SessionConfig


def make_car():
    sim = Simulator(make_track("oval_s", "white_board", seed=0), CameraParams(), seed=0)
    return SimCar(sim, realtime=False)


def wait_for(cond, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def make_snake():
    sim = Simulator(make_track("snake", "dark_mat", seed=0), CameraParams(), seed=0)
    return SimCar(sim, realtime=False)


@pytest.fixture
def server():
    tracks = {"oval": ("Oval", make_car), "snake": ("Snake", make_snake)}
    session = RaceSession(make_car, SessionConfig(record_dir=None, race_seconds=0), tracks=tracks, track="oval")
    session.start_thread()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(session))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield session, url
    httpd.shutdown()
    session.close()


def call(url, path, client="a", body=None):
    req = urllib.request.Request(f"{url}{path}?client={client}", method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_and_video_are_served(server):
    _, url = server
    with urllib.request.urlopen(url + "/", timeout=5) as r:
        assert b"EMERGENCY STOP" in r.read()
    with urllib.request.urlopen(url + "/video?client=a", timeout=5) as r:
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        assert b"image/jpeg" in r.read(2000)


def test_start_drives_autonomously_and_estop_stops(server):
    session, url = server
    code, s = call(url, "/start", body={})
    assert code == 200 and s["running"] and s["mode"] == "auto"
    assert wait_for(lambda: call(url, "/status")[1]["speed"] > 0)       # the controller drives
    code, s = call(url, "/estop", client="someone-else", body={})        # any phone may stop it
    assert code == 200 and not s["running"] and s["estop"] and s["speed"] == 0


def test_one_phone_controls_at_a_time(server):
    _, url = server
    assert call(url, "/start", client="a", body={})[0] == 200
    code, s = call(url, "/stop", client="b", body={})
    assert code == 409 and "emergency stop" in s["error"]
    assert call(url, "/status", client="b")[1]["control"] is False


def test_another_phone_takes_over_when_the_first_goes_quiet(server):
    session, url = server
    session.cfg.owner_timeout_s = 0.3
    assert call(url, "/start", client="a", body={})[0] == 200
    time.sleep(0.5)                                  # phone a is gone
    assert call(url, "/status", client="b")[1]["control"] is True
    assert call(url, "/stop", client="b", body={})[0] == 200


def test_manual_stops_when_the_phone_goes_quiet(server):
    session, url = server
    call(url, "/mode", body={"mode": "manual"})
    call(url, "/start", body={})
    call(url, "/drive", body={"wheel": 70, "speed": 30})
    assert wait_for(lambda: session.speed == 30, timeout=0.4)
    assert wait_for(lambda: session.speed == 0, timeout=3)               # dead-man: no command -> stop
    assert session.running


def test_laps_counted_from_the_start_line():
    session = RaceSession(make_car, SessionConfig(record_dir=None, race_seconds=0))
    session.start_thread()
    try:
        session.start()
        assert wait_for(lambda: (session.car.info or {}).get("t", 0) > 25, timeout=120)
        s = session.status()
        assert s["laps"] >= 1 and abs(s["laps"] - s["sim_laps"]) <= 1
    finally:
        session.close()


def test_choose_a_track(server):
    session, url = server
    with urllib.request.urlopen(url + "/tracks", timeout=5) as r:
        assert [t["id"] for t in json.loads(r.read())] == ["oval", "snake"]
    call(url, "/start", body={})
    code, s = call(url, "/track", body={"track": "snake"})
    assert code == 200 and s["track"] == "snake" and not s["running"]      # a new race, stopped
    assert session.car.sim.track.length_m > 8                               # the snake is ~10.7 m
    assert call(url, "/track", body={"track": "nowhere"})[1]["track"] == "snake"
