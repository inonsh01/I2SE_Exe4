"""Short closed-loop race in the simulator (perception + controller)."""
from tools.race_sim import race


def test_oval_lap_without_leaving_the_track():
    r = race("oval_s", "white_board", 0, 30.0, headless=True, verbose=False)
    assert r["off_track"] == 0
    assert r["laps"] >= 1
