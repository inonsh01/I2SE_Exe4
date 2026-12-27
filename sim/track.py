"""Tracks for the simulator.

A track is a top-down image plus its geometry:
  - image: what the track looks like from above (BGR, numpy array)
  - centerline: the dashed center line, as points in meters (closed loop)
  - px_per_m: image scale

World coordinates follow the image convention: x to the right, y DOWN,
in meters. A heading angle theta points along (cos(theta), sin(theta)), so an
increasing theta turns clockwise on screen = a right turn.

Tracks can be generated from presets (shapes) and styles (looks), or from
random parameters, so we can test that perception works on ANY track style.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# -----------------------------------------------------------------------------
# Styles: how a track looks. Colors are BGR.
# -----------------------------------------------------------------------------


@dataclass
class TrackStyle:
    name: str
    floor: tuple            # room floor around the track
    surface: tuple          # mat / board area that is not road
    road: tuple             # road surface
    dash: tuple             # dashed center line
    edge: tuple             # edge line color (or first curb stripe color)
    edge_alt: tuple | None  # second curb stripe color; None = solid edge line
    edge_width_m: float = 0.012
    stripe_len_m: float = 0.03   # curb stripe length
    dash_len_m: float = 0.03
    gap_len_m: float = 0.03
    dash_width_m: float = 0.008
    dashes: bool = True          # False: no center line (a course marked by its borders only)
    start_line: bool = True      # False: no checkered start line
    board_margin_m: float | None = None  # the board ends this far from the road; None = no end in sight


STYLES = {
    # Dark printed mat: dark road, white dashes, red-white curbs (course videos 2026110811*).
    "dark_mat": TrackStyle(
        name="dark_mat", floor=(120, 130, 140), surface=(70, 120, 90),
        road=(70, 55, 45), dash=(235, 235, 235),
        edge=(40, 40, 210), edge_alt=(235, 235, 235),
        edge_width_m=0.015, dash_len_m=0.022, gap_len_m=0.038, dash_width_m=0.009,
    ),
    # White board: white road, black dashes, black solid edge lines (course videos 4-8).
    "white_board": TrackStyle(
        name="white_board", floor=(110, 120, 130), surface=(225, 228, 230),
        road=(225, 228, 230), dash=(25, 25, 25),
        edge=(25, 25, 25), edge_alt=None,
        edge_width_m=0.006, dash_len_m=0.022, gap_len_m=0.029, dash_width_m=0.008,
    ),
    # Hand-drawn pink board: thin black marker lines, no start line (photo, 2026-12-24).
    "pink_board": TrackStyle(
        name="pink_board", floor=(125, 130, 130), surface=(170, 147, 237),
        road=(170, 147, 237), dash=(46, 21, 29),
        edge=(46, 21, 29), edge_alt=None,
        edge_width_m=0.0035, dash_len_m=0.036, gap_len_m=0.025, dash_width_m=0.0035,
        start_line=False, board_margin_m=0.015,
    ),
}


def random_style(rng: np.random.Generator) -> TrackStyle:
    """A random but valid style: the dashes must contrast with the road."""
    def color():
        return tuple(int(c) for c in rng.integers(0, 256, 3))

    while True:
        road, dash = color(), color()
        if abs(np.mean(road) - np.mean(dash)) > 90:
            break
    surface = color()
    edge = color()
    edge_alt = color() if rng.random() < 0.5 else None
    return TrackStyle(
        name="random", floor=color(), surface=surface, road=road, dash=dash,
        edge=edge, edge_alt=edge_alt,
        edge_width_m=float(rng.uniform(0.006, 0.02)),
        dash_len_m=float(rng.uniform(0.02, 0.05)),
        gap_len_m=float(rng.uniform(0.02, 0.05)),
        dash_width_m=float(rng.uniform(0.005, 0.012)),
    )


def random_course_style(rng: np.random.Generator) -> TrackStyle:
    """Any course: the real courses change and the last one is unknown, so every look the
    car might meet is drawn at random - never modelled on one course.

    - center line: dashed (70%) or none (30%: the course is marked by its borders only)
    - borders: thin drawn lines (50%), solid bands (25%) or two-color curbs (25%)
    - outside the road: the same surface as the road (drawn on one mat/board) or another
    - colors, line widths, dash sizes: random, with enough contrast to be seen
    - never a checkered start line
    """
    def color():
        return tuple(int(c) for c in rng.integers(0, 256, 3))

    def contrasting(ref):
        while True:
            c = color()
            if abs(np.mean(c) - np.mean(ref)) > 70:
                return c

    road = color()
    dash = contrasting(road)
    kind = rng.choice(["drawn", "band", "curb"], p=[0.5, 0.25, 0.25])
    edge = dash if (kind == "drawn" and rng.random() < 0.6) else contrasting(road)
    edge_alt = contrasting(edge) if kind == "curb" else None
    width = float(rng.uniform(0.003, 0.008) if kind == "drawn" else rng.uniform(0.01, 0.025))
    surface = road if (kind == "drawn" and rng.random() < 0.7) or rng.random() < 0.3 else color()
    return TrackStyle(
        name=f"course_{kind}", floor=color(), surface=surface, road=road, dash=dash,
        edge=edge, edge_alt=edge_alt, edge_width_m=width,
        dash_len_m=float(rng.uniform(0.015, 0.05)),
        gap_len_m=float(rng.uniform(0.015, 0.05)),
        dash_width_m=float(rng.uniform(0.004, 0.012)),
        dashes=bool(rng.random() < 0.7), start_line=False,
    )


# -----------------------------------------------------------------------------
# Shapes: the centerline, as control points in meters (closed loop).
# -----------------------------------------------------------------------------

PRESETS = {
    # Oval with an S-bend on one side, like the white board track.
    "oval_s": dict(
        road_width_m=0.14,   # estimated from course videos, see docs/calibration.md
        points=[(0.35, 0.30), (1.10, 0.25), (1.85, 0.30), (2.15, 0.65),
                (1.90, 1.05), (1.55, 1.05), (1.35, 0.80), (1.10, 0.65),
                (0.85, 0.80), (0.65, 1.05), (0.35, 1.05), (0.12, 0.68)],
    ),
    # Long straight + serpentine, like the dark mat track.
    "snake": dict(
        road_width_m=0.22,   # estimated from course videos, see docs/calibration.md
        scale=1.4,           # tightest turn radius ~0.13 m (car minimum ~0.11 m)
        points=[(0.35, 1.50), (1.30, 1.55), (2.25, 1.50), (2.60, 1.15),
                (2.45, 0.40), (2.15, 0.22), (1.90, 0.50), (1.80, 0.95),
                (1.55, 1.10), (1.30, 0.95), (1.20, 0.50), (0.95, 0.22),
                (0.65, 0.40), (0.45, 0.80), (0.20, 1.10), (0.15, 1.35)],
    ),
    # The 70x100 cm pink board, traced from its photo, in the direction the real car can
    # drive (both U-turns to the right, see docs/calibration.md).
    "pink_board": dict(
        road_width_m=0.12,
        points=[(0.350, 0.068), (0.405, 0.068), (0.465, 0.068), (0.524, 0.068), (0.584, 0.067), (0.643, 0.066), 
                (0.703, 0.066), (0.763, 0.065), (0.822, 0.070), (0.874, 0.093), (0.899, 0.144), (0.906, 0.203), 
                (0.907, 0.263), (0.907, 0.322), (0.909, 0.377), (0.912, 0.437), (0.913, 0.496), (0.905, 0.555), 
                (0.869, 0.599), (0.813, 0.617), (0.758, 0.604), (0.730, 0.555), (0.719, 0.496), (0.713, 0.437), 
                (0.708, 0.377), (0.695, 0.320), (0.649, 0.288), (0.596, 0.280), (0.536, 0.279), (0.476, 0.280), 
                (0.417, 0.279), (0.359, 0.289), (0.309, 0.316), (0.284, 0.369), (0.270, 0.427), (0.262, 0.486), 
                (0.255, 0.545), (0.227, 0.595), (0.173, 0.610), (0.118, 0.590), (0.088, 0.548), (0.081, 0.489), 
                (0.081, 0.429), (0.078, 0.370), (0.075, 0.310), (0.074, 0.250), (0.076, 0.191), (0.082, 0.132), 
                (0.114, 0.086), (0.171, 0.072), (0.231, 0.069), (0.291, 0.069)],
    ),
}


def _catmull_rom_closed(points, samples_per_segment=60) -> np.ndarray:
    """Smooth closed curve through the control points."""
    p = np.asarray(points, dtype=float)
    n = len(p)
    t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)[:, None]
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        out.append(0.5 * (2 * p1 + (-p0 + p2) * t
                          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.vstack(out)


def _resample_closed(points: np.ndarray, step_m: float) -> np.ndarray:
    """Resample a closed polyline to (almost) equal spacing."""
    closed = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_new = np.arange(0.0, s[-1], step_m)
    return np.stack([np.interp(s_new, s, closed[:, 0]),
                     np.interp(s_new, s, closed[:, 1])], axis=1)


def _random_points(rng: np.random.Generator) -> list:
    """A random star-shaped loop (never crosses itself)."""
    n = 14
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 0.7 + sum(rng.uniform(0, 0.12) * np.cos(k * phi + rng.uniform(0, 2 * np.pi))
                  for k in (2, 3, 4))
    cx, cy = 1.2, 0.95
    return [(cx + 1.3 * ri * np.cos(a), cy + 0.8 * ri * np.sin(a)) for ri, a in zip(r, phi)]


# -----------------------------------------------------------------------------
# Track
# -----------------------------------------------------------------------------


# The pink board, measured (docs/calibration.md): 12 cm road, pieces in driving order as
# (kind, length along the middle of the road in m; + = left bend, - = right).
BOARD_PIECES = [("S", 0.665), ("L90", 0.14), ("S", 0.36), ("L180", 0.31), ("S", 0.15),
                ("R90", 0.17), ("S", 0.185), ("R90", 0.19), ("S", 0.15), ("L180", 0.28),
                ("S", 0.355), ("L90", 0.14)]


def _photo_points(preset: str):
    """'photo2' / 'photo2_rev': a real course as drawn from its photo (courses/2_photo_map.json,
    tools/course_from_photo.py): its road middle and width, clockwise ('_rev': the other way).
    The car starts where the photo map starts (the start line, or the longest straight)."""
    import json
    from pathlib import Path
    course = preset[len("photo"):].split("_")[0]
    path = Path(__file__).resolve().parents[1] / "courses" / f"{course}_photo_map.json"
    m = json.loads(path.read_text())
    xy = np.asarray(m["xy"], float)
    xy = xy - xy.min(axis=0) + 0.25                      # floor around the board
    if preset.endswith("_rev"):
        xy = np.vstack([xy[:1], xy[:0:-1]])              # the same start, driven the other way
    return [tuple(p) for p in xy], float(m.get("road_width_m", 0.114))


def _pieces_points(pieces, reverse=False, step_m=0.01) -> list:
    """Straights and arcs -> centerline points (closed: the small measuring error is spread
    along the lap). reverse: the same board driven the other way round."""
    if reverse:
        flip = {"L90": "R90", "R90": "L90", "L180": "R180", "R180": "L180", "S": "S"}
        pieces = [(flip[k], n) for k, n in reversed(pieces)]
    # Start 20 cm into the longest straight, as a car is placed on the board.
    i = max(range(len(pieces)), key=lambda j: pieces[j][1] if pieces[j][0] == "S" else -1)
    pieces = pieces[i:] + pieces[:i]
    pieces = [("S", pieces[0][1] - 0.20)] + pieces[1:] + [("S", 0.20)]
    x, y, th, pts = 0.0, 0.0, 0.0, [(0.0, 0.0)]
    for kind, length in pieces:
        # (the simulator's heading grows when the car turns RIGHT: a left bend turns it down)
        turn = 0.0 if kind == "S" else np.radians(float(kind[1:])) * (-1 if kind[0] == "L" else 1)
        n = max(2, int(np.ceil(length / step_m)))
        for _ in range(n):
            th_mid = th + turn / n / 2
            x, y = x + length / n * np.cos(th_mid), y + length / n * np.sin(th_mid)
            th += turn / n
            pts.append((x, y))
    pts = np.array(pts[:-1])
    gap = np.array([x, y]) - np.array([0.0, 0.0])
    pts -= np.linspace(0, 1, len(pts))[:, None] * gap[None, :]
    pts -= pts.min(axis=0) - 0.15
    return [tuple(p) for p in pts]


@dataclass
class Track:
    image: np.ndarray        # top-down BGR image
    px_per_m: float
    centerline: np.ndarray   # (N, 2) meters, closed loop, equal spacing
    road_width_m: float
    style: TrackStyle
    s: np.ndarray = field(init=False)        # arc length at each centerline point
    length_m: float = field(init=False)
    tangent: np.ndarray = field(init=False)  # unit tangent at each point

    def __post_init__(self):
        nxt = np.roll(self.centerline, -1, axis=0)
        d = nxt - self.centerline
        seg = np.linalg.norm(d, axis=1)
        self.tangent = d / seg[:, None]
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.length_m = float(seg.sum())

    @property
    def start_pose(self) -> tuple[float, float, float]:
        x, y = self.centerline[0]
        tx, ty = self.tangent[0]
        return float(x), float(y), float(np.arctan2(ty, tx))

    def project(self, x: float, y: float) -> dict:
        """Where is (x, y) relative to the centerline?

        Returns the signed lateral offset (meters, positive = right of the line
        when driving in track direction), the arc-length position and the line
        heading there.
        """
        d = self.centerline - (x, y)
        i = int(np.argmin(np.einsum("ij,ij->i", d, d)))
        tx, ty = self.tangent[i]
        dx, dy = x - self.centerline[i, 0], y - self.centerline[i, 1]
        lateral = tx * dy - ty * dx
        return {"index": i, "lateral_m": float(lateral), "s_m": float(self.s[i]),
                "heading": float(np.arctan2(ty, tx))}

    def point_at(self, s_m: float) -> np.ndarray:
        """Centerline point at arc length s (wraps around)."""
        s_m = s_m % self.length_m
        i = int(np.searchsorted(self.s, s_m, side="right") - 1)
        return self.centerline[i]

    def to_px(self, pts_m: np.ndarray) -> np.ndarray:
        return np.asarray(pts_m) * self.px_per_m


def _draw_polyline(img, pts_px, color, thickness_px, closed):
    pts = np.round(pts_px * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], closed, color, max(1, int(round(thickness_px))),
                  cv2.LINE_AA, shift=4)


def render_topdown(centerline_m: np.ndarray, road_width_m: float, style: TrackStyle,
                   px_per_m: float, margin_m: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Draw the track from above. Returns (image, centerline shifted into image)."""
    lo = centerline_m.min(axis=0) - road_width_m / 2 - margin_m
    cl = centerline_m - lo
    hi = cl.max(axis=0) + road_width_m / 2 + margin_m
    w, h = int(np.ceil(hi[0] * px_per_m)), int(np.ceil(hi[1] * px_per_m))
    img = np.full((h, w, 3), style.surface, np.uint8)
    if style.board_margin_m is not None:
        b = int((margin_m - style.board_margin_m) * px_per_m)
        img[:] = style.floor
        img[b:h - b, b:w - b] = style.surface
    pts = cl * px_per_m
    edge_px = style.edge_width_m * px_per_m
    road_px = road_width_m * px_per_m

    # Edges: one thick line under the road (solid) or alternating stripes (curbs).
    if style.edge_alt is None:
        _draw_polyline(img, pts, style.edge, road_px + 2 * edge_px, True)
    else:
        closed = np.vstack([pts, pts[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1) / px_per_m
        s = np.concatenate([[0.0], np.cumsum(seg)])
        stripe = (s // style.stripe_len_m).astype(int)
        start = 0
        for i in range(1, len(closed)):
            if stripe[i] != stripe[start] or i == len(closed) - 1:
                color = style.edge if stripe[start] % 2 == 0 else style.edge_alt
                _draw_polyline(img, closed[start:i + 1], color, road_px + 2 * edge_px, False)
                start = i
    _draw_polyline(img, pts, style.road, road_px, True)

    # Dashed center line.
    closed = np.vstack([pts, pts[:1]]) if style.dashes else np.zeros((0, 2))
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1) / px_per_m
    s = np.concatenate([[0.0], np.cumsum(seg)])
    period = style.dash_len_m + style.gap_len_m
    on = (s % period) < style.dash_len_m
    i = 0
    while i < len(closed):
        if on[i]:
            j = i
            while j + 1 < len(closed) and on[j + 1]:
                j += 1
            if j > i:
                # Draw each dash as a filled strip (square ends, like real tape/paint).
                seg_pts = closed[i:j + 1]
                tan = np.gradient(seg_pts, axis=0)
                tan /= np.linalg.norm(tan, axis=1, keepdims=True)
                off = np.stack([-tan[:, 1], tan[:, 0]], axis=1) * style.dash_width_m * px_per_m / 2
                poly = np.vstack([seg_pts + off, (seg_pts - off)[::-1]])
                cv2.fillPoly(img, [np.round(poly * 16).astype(np.int32)], style.dash, cv2.LINE_AA, shift=4)
            i = j + 1
        else:
            i += 1

    # Checkered start/finish line across the road at s = 0.
    if not style.start_line:
        return img, cl
    p0 = pts[0]
    t = pts[1] - pts[0]
    t /= np.linalg.norm(t)
    nrm = np.array([-t[1], t[0]])
    sq = road_px / 8
    for a in range(8):
        for b in range(2):
            c = p0 + nrm * (-road_px / 2 + a * sq) + t * (b * sq)
            quad = np.array([c, c + nrm * sq, c + nrm * sq + t * sq, c + t * sq])
            col = (20, 20, 20) if (a + b) % 2 == 0 else (240, 240, 240)
            cv2.fillConvexPoly(img, np.round(quad * 16).astype(np.int32), col, cv2.LINE_AA, shift=4)
    return img, cl


def make_track(preset: str = "oval_s", style: str | TrackStyle = "white_board",
               px_per_m: float = 800.0, seed: int | None = None) -> Track:
    """Build a track from a preset shape ('oval_s', 'snake', 'pink_board', 'random', 'board' = the
    pink board as measured, 'board_rev' = driven the other way round, 'photo2' = course 2 from its
    photo, 'photo2_rev' the other way) and a style ('dark_mat', 'white_board', 'pink_board',
    'random', 'course' (any course, see random_course_style) or a TrackStyle)."""
    rng = np.random.default_rng(seed)
    if preset == "random":
        points, road_width = _random_points(rng), float(rng.uniform(0.16, 0.24))
    elif preset in ("board", "board_rev"):
        points, road_width = _pieces_points(BOARD_PIECES, reverse=preset == "board_rev"), 0.12
    elif preset.startswith("photo"):
        points, road_width = _photo_points(preset)
    else:
        cfg = PRESETS[preset]
        points = [(x * cfg.get("scale", 1.0), y * cfg.get("scale", 1.0)) for x, y in cfg["points"]]
        road_width = cfg["road_width_m"]
    if isinstance(style, str):
        style = (random_style(rng) if style == "random" else random_course_style(rng)
                 if style == "course" else STYLES[style])
    centerline = _resample_closed(_catmull_rom_closed(points), step_m=0.005)
    image, centerline = render_topdown(centerline, road_width, style, px_per_m)
    return Track(image=image, px_per_m=px_per_m, centerline=centerline,
                 road_width_m=road_width, style=style)
