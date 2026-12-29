"""The settings panel of the race window (tools/race_car.py): buttons, toggles, steppers and a
drop-down, drawn with pygame next to the video.

The panel only holds the settings and says what was clicked; race_car applies it. Settings
can be changed only while the car stands still before a run (locked = True greys them out).

  panel = Panel(x0, height, courses={"0": "unknown", "2": "pink rectangle"}, settings=Settings())
  for event in pygame.event.get():
      for action in panel.handle(event, locked):   # ("start",), ("stop",), ("set", "course"), ...
          ...
  panel.draw(screen, locked, phase)                # phase: "ready", "driving", "done"
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pygame

WIDTH = 260
BG, CARD, BORDER = (18, 18, 24), (30, 30, 40), (60, 60, 74)
FG, MUTED, ACCENT = (240, 242, 248), (150, 156, 172), (96, 165, 250)
GO, HALT, WARN = (34, 197, 94), (239, 68, 68), (245, 158, 11)

LAPS = (1, 2, 3, 5, 0)                 # 0 = no end
BEND_HOLD = (0.0, 1.0, 1.5, 2.0)       # seconds; 0 = off
TURN_IN = (0.0, 4.0, 7.0)              # cm; 0 = off
LANE = (0.0, 11.0, 13.0, 15.0)         # cm, the road between its two solid lines; 0 = auto
SIDEWAYS = (0.0, 60.0)                 # degrees; 0 = off
HOLD_LOCK = (100.0, 85.0)              # Wheel % of a right-turn bend hold / lost lock
TRUCK = (0.0, 1.0)                     # off / on
KEEP_LOST = (0.0, 18.0)                # Speed % while the line is lost; 0 = the usual recovery
HUMP = (0.0, 1.0)                      # off / on: cut the inside of bends, commit to tight left ones
INSIDE = (0.0, 3.5)                    # cm; 0 = off


@dataclass
class Settings:
    course: str = "0"
    direction: str = "cw"
    max_speed: float = 25.0
    laps: int = 3
    hold: bool = False                 # True: drive only while G (or the Drive button) is held
    bend_hold: float = 0.0
    turn_in: float = 0.0
    lane_width: float = 0.0
    sideways: float = 0.0
    hold_lock: float = 100.0
    inside_check: float = 0.0
    left_outside: float = 0.0
    truck: float = 0.0
    keep_lost: float = 0.0
    hump: float = 0.0
    extra: dict = field(default_factory=dict)

    def args(self) -> list[str]:
        """The same settings as command-line options (for a new run)."""
        a = ["--course", self.course, "--dir", self.direction, "--max-speed", f"{self.max_speed:g}",
             "--laps", str(self.laps), "--bend-hold", f"{self.bend_hold:g}", "--turn-in", f"{self.turn_in:g}",
             "--lane-width", f"{self.lane_width:g}", "--sideways", f"{self.sideways:g}",
             "--hold-lock", f"{self.hold_lock:g}", "--inside-check", f"{self.inside_check:g}",
             "--left-outside", f"{self.left_outside:g}"] + (["--truck"] if self.truck else []) + ["--keep-lost", f"{self.keep_lost:g}"] + (["--hump"] if self.hump else [])
        return a + (["--hold"] if self.hold else [])


class Panel:
    ROW = 34

    def __init__(self, x0: int, height: int, courses: dict, settings: Settings):
        """courses: {id: label}, in the order to show ("0" = unknown course)."""
        self.x0, self.h = x0, height
        self.courses = courses
        self.s = settings
        self.font = pygame.font.SysFont("helvetica,arial", 15)
        self.small = pygame.font.SysFont("helvetica,arial", 13)
        self.bold = pygame.font.SysFont("helvetica,arial", 17, bold=True)
        self.open = False               # the course drop-down is open
        self.drive_held = False         # hold mode: the Drive button is pressed
        self._hits: list = []           # (rect, action) from the last draw

    # Layout ---------------------------------------------------------------------------
    def _rows(self):
        """(label, widget kind, key) top to bottom."""
        return [("Course", "dropdown", "course"), ("Direction", "seg", "direction"),
                ("Speed cap", "step", "max_speed"), ("Laps", "step", "laps"),
                ("Start by", "seg", "hold"), ("Bend hold", "seg", "bend_hold"), ("Turn-in", "seg", "turn_in"),
                ("Lane width", "seg", "lane_width"), ("Sideways", "seg", "sideways"),
                ("Hold lock", "seg", "hold_lock"), ("Inside chk", "seg", "inside_check"),
                ("Truck mode", "seg", "truck"), ("Line lost", "seg", "keep_lost"),
                ("Hump", "seg", "hump")]

    def _options(self, key):
        """(value, text) choices of a segmented control."""
        if key == "direction":
            return [("cw", "clockwise"), ("ccw", "counter")]
        if key == "hold":
            return [(False, "Start button"), (True, "hold G")]
        if key == "bend_hold":
            return [(v, "off" if not v else f"{v:g} s") for v in BEND_HOLD]
        if key == "turn_in":
            return [(v, "off" if not v else f"{v:g} cm") for v in TURN_IN]
        if key == "lane_width":
            return [(v, "auto" if not v else f"{v:g}") for v in LANE]
        if key == "sideways":
            return [(v, "off" if not v else "keep turning") for v in SIDEWAYS]
        if key == "hold_lock":
            return [(v, "full" if v >= 100 else f"right {v:g}%") for v in HOLD_LOCK]
        if key == "inside_check":
            return [(v, "off" if not v else "on") for v in INSIDE]
        if key == "hump":
            return [(v, "off" if not v else "on") for v in HUMP]
        if key == "keep_lost":
            return [(v, "usual" if not v else "keep steer") for v in KEEP_LOST]
        if key == "truck":
            return [(v, "off" if not v else "wide + slow") for v in TRUCK]
        return []

    def _value_text(self, key):
        if key == "max_speed":
            return f"{self.s.max_speed:.0f}%"
        if key == "laps":
            return "no end" if not self.s.laps else str(self.s.laps)
        return ""

    # Events -----------------------------------------------------------------------------
    def handle(self, event, locked: bool) -> list:
        """Mouse events -> actions. Settings change here; race_car is told which one."""
        out = []
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.drive_held:
                self.drive_held = False
                out.append(("drive", False))
            return out
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return out
        for rect, action in reversed(self._hits):      # the open drop-down is drawn last: on top
            if not rect.collidepoint(event.pos):
                continue
            kind = action[0]
            if kind == "open":
                if not locked:
                    self.open = not self.open
                return out
            if kind == "course":
                self.open = False
                if not locked and action[1] != self.s.course:
                    self.s.course = action[1]
                    out.append(("set", "course"))
                return out
            self.open = False
            if kind == "set" and not locked:
                _, key, value = action
                if getattr(self.s, key) != value:
                    setattr(self.s, key, value)
                    out.append(("set", key))
            elif kind == "step" and not locked:
                _, key, d = action
                if key == "max_speed":
                    self.s.max_speed = float(min(max(self.s.max_speed + d, 10), 60))
                else:
                    i = LAPS.index(self.s.laps) if self.s.laps in LAPS else 2
                    self.s.laps = LAPS[min(max(i + d, 0), len(LAPS) - 1)]
                out.append(("set", key))
            elif kind == "drive":
                self.drive_held = True
                out.append(("drive", True))
            elif kind in ("start", "stop", "new", "remote", "quit"):
                out.append((kind,))
            return out
        self.open = False                                # a click elsewhere closes the drop-down
        return out

    # Drawing ----------------------------------------------------------------------------
    def _text(self, surf, s, pos, color=FG, font=None, center=False):
        img = (font or self.font).render(s, True, color)
        r = img.get_rect()
        if center:
            r.center = pos
        else:
            r.midleft = pos
        surf.blit(img, r)

    def _button(self, surf, rect, label, action, color=CARD, ink=FG, enabled=True, font=None):
        pygame.draw.rect(surf, color if enabled else CARD, rect, border_radius=8)
        pygame.draw.rect(surf, BORDER, rect, 1, border_radius=8)
        self._text(surf, label, rect.center, ink if enabled else MUTED, font, center=True)
        if enabled:
            self._hits.append((rect, action))

    def draw(self, surf, locked: bool, phase: str, remote: bool = False):
        """phase: "ready" (before the run), "driving", "done" (run over)."""
        self._hits = []
        x, w = self.x0 + 12, WIDTH - 24
        pygame.draw.rect(surf, BG, (self.x0, 0, WIDTH, self.h))
        y = 10
        self._text(surf, "Settings" + ("  - locked during the run" if locked else ""), (x, y + 8), MUTED, self.small)
        y += 22
        drop = None
        for label, kind, key in self._rows():
            self._text(surf, label, (x, y + self.ROW // 2 - 2), MUTED, self.small)
            cx, cw = x + 78, w - 78
            r = pygame.Rect(cx, y + 3, cw, self.ROW - 8)
            if kind == "dropdown":
                name = self.courses.get(self.s.course, "unknown")
                self._button(surf, r, f"{self.s.course}: {name}"[:22] + "  v", ("open",), enabled=not locked,
                             font=self.small)
                drop = r
            elif kind == "seg":
                opts = self._options(key)
                bw = cw // len(opts)
                for i, (v, t) in enumerate(opts):
                    br = pygame.Rect(cx + i * bw, r.y, bw - 2, r.h)
                    on = getattr(self.s, key) == v
                    self._button(surf, br, t, ("set", key, v), color=ACCENT if on else CARD,
                                 ink=(6, 18, 31) if on else FG, enabled=not locked or on, font=self.small)
            else:
                b = r.h
                self._button(surf, pygame.Rect(cx, r.y, b, b), "-", ("step", key, -1), enabled=not locked)
                self._text(surf, self._value_text(key), (cx + cw // 2, r.centery), FG, self.bold, center=True)
                self._button(surf, pygame.Rect(cx + cw - b, r.y, b, b), "+", ("step", key, +1), enabled=not locked)
            y += self.ROW
        if locked:                                       # dim the settings: they cannot change now
            veil = pygame.Surface((WIDTH, y - 30), pygame.SRCALPHA)
            veil.fill((18, 18, 24, 150))
            surf.blit(veil, (self.x0, 30))
        y += 6
        big = pygame.Rect(x, y, w, 40)
        if remote:
            self._button(surf, big, "REMOTE CONTROL (R)", ("remote",), color=WARN, ink=(30, 20, 0), font=self.bold)
        elif phase == "driving":
            self._button(surf, big, "STOP", ("stop",), color=HALT, font=self.bold)
        elif phase == "done":
            self._button(surf, big, "NEW RUN", ("new",), color=ACCENT, ink=(6, 18, 31), font=self.bold)
        elif self.s.hold:
            self._button(surf, big, "HOLD HERE TO DRIVE", ("drive",), color=GO if self.drive_held else CARD,
                         ink=(4, 33, 15) if self.drive_held else FG, font=self.bold)
        else:
            self._button(surf, big, "START", ("start",), color=GO, ink=(4, 33, 15), font=self.bold)
        y += 46
        half = (w - 6) // 2
        self._button(surf, pygame.Rect(x, y, half, 30), "Remote (R)", ("remote",), font=self.small,
                     color=WARN if remote else CARD, ink=(30, 20, 0) if remote else FG)
        self._button(surf, pygame.Rect(x + half + 6, y, half, 30), "Quit (Q)", ("quit",), font=self.small)
        if self.open and drop is not None and not locked:
            items = list(self.courses.items())
            lr = pygame.Rect(drop.x - 60, drop.bottom + 2, drop.w + 60, 26 * len(items) + 4)
            pygame.draw.rect(surf, CARD, lr, border_radius=8)
            pygame.draw.rect(surf, ACCENT, lr, 1, border_radius=8)
            for i, (cid, name) in enumerate(items):
                ir = pygame.Rect(lr.x + 2, lr.y + 2 + 26 * i, lr.w - 4, 26)
                if cid == self.s.course:
                    pygame.draw.rect(surf, (40, 56, 84), ir, border_radius=6)
                self._text(surf, f"{cid}: {name}"[:30], (ir.x + 8, ir.centery), FG, self.small)
                self._hits.append((ir, ("course", cid)))
