"""The race window's settings panel (tools/race_panel.py), drawn off screen and clicked."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from tools.race_panel import WIDTH, Panel, Settings  # noqa: E402

COURSES = {"0": "unknown course", "2": "pink rectangle", "3": "pink serpentine"}


def make():
    pygame.init()
    surf = pygame.Surface((640 + WIDTH, 400))
    return surf, Panel(640, 400, COURSES, Settings(course="2"))


def click(panel, surf, label_action, locked=False, phase="ready"):
    """Click the widget whose action matches label_action; returns the panel's actions."""
    panel.draw(surf, locked, phase)
    rect = next(r for r, a in panel._hits if a[:len(label_action)] == label_action)
    down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center)
    up = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=rect.center)
    return panel.handle(down, locked) + panel.handle(up, locked)


def test_settings_change_by_clicking():
    surf, p = make()
    assert click(p, surf, ("step", "max_speed", 1)) == [("set", "max_speed")] and p.s.max_speed == 26
    click(p, surf, ("step", "laps", 1))
    assert p.s.laps == 5
    assert click(p, surf, ("set", "bend_hold", 2.0)) == [("set", "bend_hold")] and p.s.bend_hold == 2.0
    click(p, surf, ("set", "direction", "ccw"))
    assert p.s.direction == "ccw"
    click(p, surf, ("open",))                           # the course drop-down
    assert click(p, surf, ("course", "3")) == [("set", "course")] and p.s.course == "3" and not p.open


def test_locked_while_running_and_start_stop_new():
    surf, p = make()
    assert click(p, surf, ("start",)) == [("start",)]
    p.draw(surf, True, "driving")
    assert not any(a[0] in ("step", "open") for _, a in p._hits)   # settings locked
    assert click(p, surf, ("stop",), locked=True, phase="driving") == [("stop",)]
    assert click(p, surf, ("new",), locked=True, phase="done") == [("new",)]


def test_hold_mode_drive_button_is_held():
    surf, p = make()
    click(p, surf, ("set", "hold", True))
    p.draw(surf, False, "ready")
    rect = next(r for r, a in p._hits if a == ("drive",))
    assert p.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center), False) == [("drive", True)]
    assert p.drive_held
    assert p.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=rect.center), False) == [("drive", False)]


def test_settings_as_command_line():
    s = Settings(course="3", max_speed=20, laps=0, bend_hold=2.0, hold=True)
    a = s.args()
    assert a[a.index("--course") + 1] == "3" and a[a.index("--laps") + 1] == "0" and "--hold" in a
