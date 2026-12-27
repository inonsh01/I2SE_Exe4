"""Course map from a mapping session: the car goes round a known course slowly, once or a
few times, and the course is drawn from its own motion and camera - no measuring tape.

Per frame: how far the car went and how much it turned (ego-motion), and the road width the
camera sees just ahead. Per lap (cut at the remembered start point): the lap's turn is
corrected to exactly one full turn (a closed course turns 360 degrees; the camera reads turns
a little short or long), so the drawing closes on itself. The map is the average of the laps:

  length      lap length (m)
  curvature   per bin along the lap (1/m, + = bends right)
  width       road width per bin (m), where the camera saw both borders
  xy          the path, for drawing (m; x right / y forward of the start)
  direction   "cw" (turns right overall) or "ccw": a board driven the other way round is
              another map

Distances along the driven path, which is near the road middle on a slow lap.
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np


def road_width(state, half_width_m: float, y_range=(0.08, 0.16)) -> float | None:
    """Road width just ahead of the car (m), where both borders are seen; None if not."""
    from .overlay import road_borders
    left, right = road_borders(state, half_width_m, y_range=y_range)
    if not left or not right:
        return None
    lp, rp = np.vstack(left), np.vstack(right)
    widths = []
    for y in np.unique(np.round(lp[:, 1], 3)):
        r = rp[np.abs(rp[:, 1] - y) < 1e-3]
        if len(r):
            widths.append(float(r[0, 0] - lp[np.abs(lp[:, 1] - y) < 1e-3][0, 0]))
    return float(np.median(widths)) if widths else None


class CourseMapper:
    """Laps add up across sessions: save() merges this session's laps with the ones already
    in the course's map file, and the map is rebuilt from all of them."""

    turn_tol = 0.30          # a lap must turn one full turn +-30%, else it was cut in the wrong place
    length_tol = 0.15        # laps this far from the median length are left out of the map

    def __init__(self, bin_m: float = 0.02):
        self.bin_m = bin_m
        self._s, self._th, self._w = [0.0], [0.0], [np.nan]   # the lap being driven
        self.laps: list[dict] = []                            # finished laps: s, th, width
        self.rejected = 0                                     # laps that did not turn ~360 deg

    def add(self, ds: float, dtheta: float, width: float | None):
        self._s.append(self._s[-1] + max(ds, 0.0))
        self._th.append(self._th[-1] + dtheta)
        self._w.append(np.nan if width is None else width)

    def lap(self, since_m: float = 0.0):
        """The start point was passed since_m ago: the lap before it is finished."""
        s = np.array(self._s)
        cut = s[-1] - since_m
        i = int(np.searchsorted(s, cut, side="right"))
        if i >= 20 and s[i - 1] > 0.5:                        # a real lap, not a false start
            if abs(abs(self._th[i - 1]) / (2 * np.pi) - 1) <= self.turn_tol:
                self.laps.append(dict(s=s[:i].copy(), th=np.array(self._th[:i]), width=np.array(self._w[:i])))
            else:
                self.rejected += 1
        th_cut = self._th[i - 1] if i > 0 else 0.0
        self._s = [x - cut for x in self._s[i - 1:]] if i > 0 else [0.0]
        self._th = [x - th_cut for x in self._th[i - 1:]] if i > 0 else [0.0]
        self._w = self._w[i - 1:] if i > 0 else [np.nan]

    def result(self) -> dict | None:
        """The map from the finished laps, or None before the first one."""
        if not self.laps:
            return None
        lengths = np.array([lap["s"][-1] for lap in self.laps])
        med = float(np.median(lengths))
        laps = [lap for lap, n in zip(self.laps, lengths) if abs(n / med - 1) <= self.length_tol]
        length = float(np.median([lap["s"][-1] for lap in laps]))
        n = max(8, int(round(length / self.bin_m)))
        u = np.linspace(0, 1, n, endpoint=False)              # share of the lap
        ths, ws, fixes = [], [], []
        for lap in laps:
            turn = lap["th"][-1]
            fix = 2 * np.pi * np.sign(turn) / turn if abs(turn) > np.radians(90) else 1.0
            fixes.append(fix)
            un = lap["s"] / lap["s"][-1]
            ths.append(np.interp(u, un, lap["th"] * fix))
            w = lap["width"]
            ok = ~np.isnan(w)
            ws.append(np.interp(u, un[ok], w[ok]) if ok.sum() >= 5 else np.full(n, np.nan))
        th = np.mean(ths, axis=0)
        width = np.nanmedian(np.vstack(ws), axis=0) if not np.all(np.isnan(ws)) else np.full(n, np.nan)
        ds = length / n
        # Curvature: turn over a 10 cm window, around the closed lap.
        w = max(1, int(round(0.05 / ds)))
        full = np.concatenate([th[-w:] - th[-1] - (th[1] - th[0]), th, th[:w] + th[-1] + (th[1] - th[0])])
        curv = (full[2 * w:] - full[:-2 * w]) / (2 * w * ds)
        heading = th + (th[1] - th[0]) / 2
        xy = np.cumsum(np.stack([np.sin(heading), np.cos(heading)], axis=1) * ds, axis=0)
        xy = np.vstack([[0.0, 0.0], xy])
        gap = float(np.hypot(*xy[-1]))                        # how far the raw drawing misses the start
        # Loop closure: the lap ends where it began, so the leftover gap is spread back along
        # the lap (a little at every point), as mapping usually does.
        xy = xy - np.linspace(0, 1, len(xy))[:, None] * xy[-1][None, :]
        return dict(laps=len(laps), laps_left_out=len(self.laps) - len(laps), length_m=round(length, 3),
                    bin_m=round(ds, 4),
                    direction="cw" if th[-1] > 0 else "ccw",
                    turn_fix=round(float(np.mean(fixes)), 3), closes_within_m=round(gap, 3),
                    curvature=np.round(curv, 2).tolist(),
                    width_m=[None if np.isnan(x) else round(float(x), 3) for x in width],
                    xy=np.round(xy, 3).tolist())

    def save(self, folder: str, course: str) -> str | None:
        """Add this session's laps to <course>_<direction>_map.json (made if new) and rebuild
        the map and its picture from all laps; returns the json path."""
        m = self.result()
        if m is None:
            return None
        base = os.path.join(folder, f"{course}_{m['direction']}_map")
        old = {}
        if os.path.exists(base + ".json"):
            with open(base + ".json") as f:
                old = json.load(f)
            self.laps = [_unpack(d) for d in old.get("lap_data", [])] + self.laps
            m = self.result()
        keep = {k: old[k] for k in ("grip", "runs") if k in old}   # learned in races: kept
        m = dict(course=course, **m, **keep, lap_data=[_pack(lap) for lap in self.laps])
        with open(base + ".json", "w") as f:
            json.dump(m, f)
        cv2.imwrite(base + ".png", draw_map(m))
        return base + ".json"


def _pack(lap: dict, step_m: float = 0.01) -> dict:
    """A lap, every ~1 cm, for the map file."""
    s = lap["s"]
    g = np.arange(0, s[-1], step_m)
    g = np.append(g, s[-1])
    w = lap["width"]
    ok = ~np.isnan(w)
    wg = np.interp(g, s[ok], w[ok]) if ok.sum() >= 2 else np.full(len(g), np.nan)
    return dict(s=np.round(g, 3).tolist(), th=np.round(np.interp(g, s, lap["th"]), 4).tolist(),
                width=[None if np.isnan(x) else round(float(x), 3) for x in wg])


def _unpack(d: dict) -> dict:
    return dict(s=np.array(d["s"]), th=np.array(d["th"]),
                width=np.array([np.nan if x is None else x for x in d["width"]], float))


def draw_map(m: dict, size: int = 600) -> np.ndarray:
    """A picture of the map: the path colored by how sharp it bends (green gentle -> red
    sharp), the start, the direction, and the numbers."""
    img = np.full((size, size, 3), 30, np.uint8)
    xy = np.array(m["xy"])
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = max(float((hi - lo).max()), 0.2)
    scale = (size - 80) / span
    mid = (lo + hi) / 2

    def px(p):
        return int(size / 2 + (p[0] - mid[0]) * scale), int(size / 2 - (p[1] - mid[1]) * scale)

    k = np.abs(np.array(m["curvature"]))
    for i in range(len(xy) - 1):
        t = float(np.clip(k[min(i, len(k) - 1)] / 10.0, 0, 1))        # 10 1/m (radius 10 cm) = red
        cv2.line(img, px(xy[i]), px(xy[i + 1]), (0, int(220 * (1 - t)), int(255 * t)), 3, cv2.LINE_AA)
    cv2.circle(img, px(xy[0]), 7, (255, 255, 255), -1)
    j = min(8, len(xy) - 1)
    cv2.arrowedLine(img, px(xy[0]), px(xy[j]), (255, 255, 255), 2, tipLength=0.4)
    widths = [w for w in m["width_m"] if w is not None]
    lines = [f"course {m.get('course', '?')} {m['direction']}  laps {m['laps']}"
             + (f" (+{m['laps_left_out']} left out)" if m.get("laps_left_out") else "")
             + f"  length {m['length_m'] * 100:.0f} cm",
             f"road width {np.median(widths) * 100:.1f} cm" if widths else "road width: not seen",
             f"sharpest bend: radius {100 / max(k.max(), 1e-6):.0f} cm   gap before closing {m['closes_within_m'] * 100:.0f} cm"]
    for i, s in enumerate(lines):
        cv2.putText(img, s, (12, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    return img


# Racing on a mapped course -------------------------------------------------------------
def find_map(folder: str, course: str, direction: str | None = None) -> str | None:
    """The map file of this course: in the given direction ("cw"/"ccw"), or the only one there
    is; clockwise when both exist and no direction is given. None if the course is not mapped."""
    paths = {d: os.path.join(folder, f"{course}_{d}_map.json") for d in ("cw", "ccw")}
    if direction:
        return paths[direction] if os.path.exists(paths[direction]) else None
    have = [d for d in ("cw", "ccw") if os.path.exists(paths[d])]
    return paths[have[0]] if have else None


def load_map(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def photo_map_path(folder: str, course: str) -> str | None:
    """courses/<N>_photo_map.json (tools/course_from_photo.py), if there is one."""
    p = os.path.join(folder, f"{course}_photo_map.json")
    return p if os.path.exists(p) else None


def oriented(m: dict, direction: str) -> dict:
    """A photo map (stored clockwise) for driving this way round, with what earlier runs in
    that direction learned (grip_<dir>, speed_cap_<dir>)."""
    out = dict(m)
    if direction == "ccw":
        out["curvature"] = [-k for k in m["curvature"][::-1]]
        out["width_m"] = m["width_m"][::-1]
        out["xy"] = m["xy"][::-1]
    out["direction"] = direction
    out["grip"] = m.get(f"grip_{direction}")
    if f"speed_cap_{direction}" in m:
        out["speed_cap"] = m[f"speed_cap_{direction}"]
    else:
        out.pop("speed_cap", None)
    return out


def learn_from_run(path: str, grip: list | None, laps: int, lap_times: list, off_frames: int,
                   driven_s: float, min_cap: float, max_cap: float, start_cap: float,
                   direction: str | None = None) -> dict:
    """After a race on a mapped course: keep what it taught for the next run.

    - grip per stretch (the track memory): slower where the car had trouble, a little
      faster where it was clean
    - the course's speed cap: down 2% after a run that left the track, up 1% after a run
      with a clean lap and no off-track - finishing first, speed after
    - the run itself, in the course's history
    Returns the run's entry."""
    m = load_map(path)
    sfx = f"_{direction}" if direction else ""      # a photo map keeps each direction apart
    clean = off_frames == 0 and laps >= 1
    cap = float(m.get("speed_cap" + sfx, start_cap))
    if off_frames > 0:
        cap -= 2.0
    elif clean:
        cap += 1.0
    m["speed_cap" + sfx] = round(float(np.clip(cap, min_cap, max_cap)), 1)
    if grip is not None:
        m["grip" + sfx] = grip
    run = dict(laps=laps, lap_times=[round(t, 2) for t in lap_times],
               best_lap=round(min(lap_times), 2) if lap_times else None,
               off_track_s=round(off_frames / 25, 1), driven_s=round(driven_s, 1), clean=clean,
               cap_after=m["speed_cap" + sfx], direction=direction)
    m.setdefault("runs", []).append(run)
    with open(path, "w") as f:
        json.dump(m, f)
    return run


def learned_track_path(folder: str, course: str, direction: str) -> str:
    """Where a course's track memory (from the car's own laps) is kept between runs."""
    return os.path.join(folder, f"{course}_{direction}_learned.json")


def save_learned_track(path: str, data: dict, lap_times: list):
    """Keep the track memory of a run for the next one (with how many runs built it)."""
    old = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = {}
    data = dict(data, runs=int(old.get("runs", 0)) + 1,
                best_lap=min([x for x in [old.get("best_lap")] + list(lap_times) if x], default=None))
    with open(path, "w") as f:
        json.dump(data, f)


def load_learned_track(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            d = json.load(f)
        return d if d.get("length_m") and d.get("curvature") else None
    except (OSError, ValueError):
        return None
