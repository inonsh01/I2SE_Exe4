"""Course map from a photo of the board: the road's middle, its width and bends, and the
racing line, drawn on the photo - a map the car starts from, before it ever drove there.

  python tools/course_from_photo.py            # all courses in courses/courses.json
  python tools/course_from_photo.py 2 4        # some of them

How:
  1. The board: the biggest pink or white area; its four corners are pulled square
     (a photo taken at an angle becomes a top-down view).
  2. The ink: everything clearly darker (or bluer) than the board around it. Small
     separate marks are the dashes of the middle line, the long ones are the borders.
  3. The middle: the dashes chained into a closed loop, smoothed.
  4. Scale: the road (border to border) is road_width_m wide - from courses.json, or the
     11.4 cm the car's camera measured on course 2. The car corrects it while driving.
  5. The racing line: the straightest line around the lap inside the road, less the
     car's half width and a margin (control/track_memory.py), in both directions.

Writes courses/<N>_photo_map.json (the map, clockwise; the car reverses it to drive the
other way) and courses/<N>_photo_map.png (the photo with the middle and racing line).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.track_memory import TrackMemory  # noqa: E402

COURSES = ROOT / "courses"
ROAD_WIDTH_M = 0.114        # border to border, as the car's camera measured it (course 2)
CAR_HALF_M = 0.016          # half the car's width (3.2 cm)
MARGIN_M = 0.015            # kept from the border on the racing line
WORK_PX = 1400              # the straightened board's long side


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:                                   # HEIC: macOS converts it
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "x.jpg")
            subprocess.run(["sips", "-s", "format", "jpeg", str(path), "--out", out],
                           check=True, capture_output=True)
            img = cv2.imread(out)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    s = 1600 / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


# 1. The board ------------------------------------------------------------------------
def board_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    pink = ((h > 150) | (h < 12)) & (s > 35) & (v > 120)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    white = (s < 45) & (gray > 0.86 * np.percentile(gray, 99)) & (gray > 150)
    best = None
    for m in (pink, white):
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if best is None or stats[i, cv2.CC_STAT_AREA] > best.sum():
                best = lab == i
    filled = np.zeros(img.shape[:2], np.uint8)
    cs, _ = cv2.findContours(best.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, [max(cs, key=cv2.contourArea)], -1, 1, -1)
    # Shadows punch holes in it and light floor can touch it: the board is where the
    # course is drawn - the hull around the long ink lines on it.
    ink = ink_mask(img, cv2.dilate(filled, np.ones((61, 61), np.uint8)) > 0)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    long_ = [i for i in range(1, n) if max(stats[i, 2], stats[i, 3]) > 0.15 * max(img.shape[:2])]
    if long_:
        pts = np.column_stack(np.nonzero(np.isin(lab, long_)))[:, ::-1]
        hull = np.zeros_like(filled)
        cv2.fillConvexPoly(hull, cv2.convexHull(pts.astype(np.int32)), 1)
        hull = cv2.dilate(hull, np.ones((41, 41), np.uint8))
        filled = cv2.bitwise_or(filled & hull, cv2.erode(hull, np.ones((31, 31), np.uint8)))
        cs, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(filled)
        cv2.fillConvexPoly(filled, cv2.convexHull(max(cs, key=cv2.contourArea)), 1)
    return filled.astype(bool)


def straighten(img: np.ndarray, board: np.ndarray):
    """Warp the board to a top-down rectangle. Returns (image, board mask, homography)."""
    cs, _ = cv2.findContours(board.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    quad = None
    for eps in np.linspace(0.01, 0.06, 11):
        a = cv2.approxPolyDP(cv2.convexHull(c), eps * cv2.arcLength(c, True), True)
        if len(a) == 4:
            quad = a.reshape(4, 2).astype(np.float32)
            break
    if quad is None:                                  # no clean corners: the bounding box
        quad = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    # order: top-left, top-right, bottom-right, bottom-left
    s, d = quad.sum(1), np.diff(quad, axis=1).ravel()
    quad = np.array([quad[np.argmin(s)], quad[np.argmin(d)], quad[np.argmax(s)], quad[np.argmax(d)]])
    w = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    h = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    k = WORK_PX / max(w, h)
    W, H = int(w * k), int(h * k)
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    top = cv2.warpPerspective(img, M, (W, H), borderValue=(0, 0, 0))
    inside = cv2.warpPerspective(board.astype(np.uint8), M, (W, H)) > 0
    inside = cv2.erode(inside.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0   # not the board's edge
    return top, inside, M


# 2. The ink ----------------------------------------------------------------------------
def ink_mask(top: np.ndarray, inside: np.ndarray, faint: float = 18.0) -> np.ndarray:
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY).astype(np.float32)
    back = cv2.medianBlur(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), 41).astype(np.float32)
    b, g, r = [x.astype(np.float32) for x in cv2.split(top)]
    diff = back - gray
    bluish = b - (r + g) / 2
    strong = ((diff > 45) | ((bluish > 40) & (diff > 20))) & inside
    weak = ((diff > faint) | ((bluish > 20) & (diff > 10))) & inside
    # faint ink (glare) counts where it joins clearly dark ink: a border fading in the light
    n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    ink = keep[lab]
    return cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0


def split_ink(ink: np.ndarray):
    """(dash centers (N,2), dash directions (N,2), border mask)."""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    diag = np.hypot(*ink.shape)
    centers, dirs = [], []
    border = np.zeros_like(ink)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        size = max(w, h)
        if area < 12:
            continue
        if size > 0.06 * diag:                        # a long line: a border
            border |= lab == i
            continue
        if size > 0.035 * diag or area > 0.5 * size * size:
            continue                                  # a blob, a letter, a sign: not a dash
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
        if len(pts) < 5:
            continue
        cov = np.cov((pts - pts.mean(0)).T)
        ev, evec = np.linalg.eigh(cov)
        if ev[1] < 4 * max(ev[0], 1e-6):              # not elongated
            continue
        centers.append(cent[i])
        dirs.append(evec[:, 1])
    return np.array(centers), np.array(dirs), border


def start_lines(top: np.ndarray, border: np.ndarray):
    """A start line drawn across the road in another color than the borders (course 4:
    blue pen on black borders). Returns (border without it, its mask or None)."""
    b, g, r = [x.astype(np.float32) for x in cv2.split(top)]
    blu = b - (r + g) / 2
    med = float(np.median(blu[border]))
    off = border & (np.abs(blu - med) > 25)
    if off.sum() < 50:
        return border, None
    grown = cv2.dilate(off.astype(np.uint8), np.ones((25, 25), np.uint8))   # its pieces, joined
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grown)
    mark = np.zeros_like(border)
    for i in range(1, n):
        w, h = stats[i, 2], stats[i, 3]
        if max(w, h) > 0.06 * max(border.shape) and min(w, h) < 0.25 * max(w, h):   # a straight stroke
            mark |= lab == i
    if not mark.any():
        return border, None
    return border & ~mark, mark


# 3. The middle line ------------------------------------------------------------------------
def crosses(border: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """Does the straight step from a to b cross a border line?"""
    n = int(np.linalg.norm(b - a) / 2) + 2
    t = np.linspace(0.1, 0.9, n)
    p = a[None] + t[:, None] * (b - a)[None]
    xi = np.clip(p[:, 0].round().astype(int), 0, border.shape[1] - 1)
    yi = np.clip(p[:, 1].round().astype(int), 0, border.shape[0] - 1)
    return bool(border[yi, xi].any())


def chain_dashes(c: np.ndarray, d: np.ndarray, border: np.ndarray) -> np.ndarray:
    """Order the dashes along the road: from each dash, the nearest one ahead in its
    direction that is not across a border; the longest chain that closes on itself."""
    n = len(c)
    thick = cv2.dilate(border.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    blocked = {}

    def ok(i, j):
        if (i, j) not in blocked:
            blocked[(i, j)] = blocked[(j, i)] = not crosses(thick, c[i], c[j])
        return blocked[(i, j)]
    D = np.linalg.norm(c[:, None] - c[None], axis=2)
    np.fill_diagonal(D, np.inf)
    gap = np.median(np.sort(D, 1)[:, 0])
    best = []
    for start in np.argsort(D.min(1))[: min(n, 40)]:
        order, used = [start], {start}
        heading = d[start]
        for _ in range(n):
            cur = order[-1]
            v = c - c[cur]
            dist = D[cur]
            ahead = v @ heading
            cosang = ahead / np.maximum(dist, 1e-6)
            cand = np.nonzero(((cosang > 0.6) & (dist < 6 * gap)) | ((cosang > 0.85) & (dist < 14 * gap)))[0]
            cand = [j for j in cand if (j not in used or (j == start and len(order) > 10)) and ok(cur, j)]
            if not cand:
                break
            j = min(cand, key=lambda j: dist[j] * (2 - cosang[j]))
            if j == start:
                if len(order) > len(best):
                    best = list(order)
                break
            step = c[j] - c[cur]
            heading = step / np.linalg.norm(step)
            order.append(j)
            used.add(j)
        else:
            continue
    if len(best) < 10:
        raise RuntimeError("the dashes do not close into a loop")
    return c[best]


def middle_of_road(border: np.ndarray, inside: np.ndarray, dashes: np.ndarray) -> np.ndarray:
    """The road's middle; border gaps (glare, a lifted pen) closed as much as needed for
    the road to be a ring around a big island."""
    err = None
    for k in (21, 41, 71, 111):
        try:
            return _middle_of_road(border, inside, dashes, k)
        except RuntimeError as e:
            err = e
    raise err


def _middle_of_road(border: np.ndarray, inside: np.ndarray, dashes: np.ndarray, close_px: int) -> np.ndarray:
    """The road's middle line (closed, image pixels): the road is the ring between the two
    borders - the area (with the most dashes) left when the borders are taken out; its
    middle is equally far from the ring's outer edge and from the island inside it."""
    walls = cv2.morphologyEx(border.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    walls = cv2.dilate(walls, np.ones((5, 5), np.uint8)) > 0
    free = (inside & ~walls).astype(np.uint8)
    n, lab = cv2.connectedComponents(free, connectivity=4)
    if n < 2:
        raise RuntimeError("no road area")
    di = np.clip(dashes[:, 1].astype(int), 0, lab.shape[0] - 1), np.clip(dashes[:, 0].astype(int), 0, lab.shape[1] - 1)
    votes = np.bincount(lab[di], minlength=n)
    votes[0] = 0
    road = (lab == int(np.argmax(votes))).astype(np.uint8)
    cs, hier = cv2.findContours(road, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer_i = max(range(len(cs)), key=lambda i: cv2.contourArea(cs[i]) if hier[0][i][3] < 0 else -1)
    holes = [i for i in range(len(cs)) if hier[0][i][3] == outer_i]
    if not holes:
        raise RuntimeError("the road is not a closed ring (a border has a gap?)")
    hole = max(holes, key=lambda i: cv2.contourArea(cs[i]))
    if cv2.contourArea(cs[hole]) < 0.15 * cv2.contourArea(cs[outer_i]):
        raise RuntimeError("the road leaks into the island (a border has a gap?)")
    H, W = road.shape
    outer_line = np.full((H, W), 255, np.uint8)
    cv2.drawContours(outer_line, cs, outer_i, 0, 1)
    inner_fill = np.zeros((H, W), np.uint8)
    cv2.drawContours(inner_fill, cs, hole, 1, -1)
    inner_line = np.full((H, W), 255, np.uint8)
    cv2.drawContours(inner_line, cs, hole, 0, 1)
    d_out = cv2.distanceTransform(outer_line, cv2.DIST_L2, 5)
    d_in = cv2.distanceTransform(inner_line, cv2.DIST_L2, 5)
    near_inner = (inner_fill > 0) | ((road > 0) & (d_in < d_out))
    near_inner = cv2.morphologyEx(near_inner.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mc, _ = cv2.findContours(near_inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mid = max(mc, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    return mid


def smooth_loop(pts: np.ndarray, step_px: float, sigma_px: float) -> np.ndarray:
    """A closed polyline resampled every step_px and smoothed (periodic Gaussian)."""
    seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    u = np.arange(0, L, step_px)
    loop = np.vstack([pts, pts[:1]])
    p = np.stack([np.interp(u, s, loop[:, 0]), np.interp(u, s, loop[:, 1])], 1)
    k = int(3 * sigma_px / step_px)
    w = np.exp(-0.5 * (np.arange(-k, k + 1) * step_px / sigma_px) ** 2)
    w /= w.sum()
    padded = np.vstack([p[-k:], p, p[:k]]) if k else p
    out = np.stack([np.convolve(padded[:, i], w, mode="valid") for i in range(2)], 1)
    return out


def curvature(xy: np.ndarray, ds: float) -> np.ndarray:
    """Signed curvature of a closed path (1/units), + = bends right (image y down)."""
    d1 = (np.roll(xy, -1, 0) - np.roll(xy, 1, 0)) / (2 * ds)
    d2 = (np.roll(xy, -1, 0) - 2 * xy + np.roll(xy, 1, 0)) / ds ** 2
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(*d1.T) ** 3, 1e-9)


# Whole pipeline --------------------------------------------------------------------------
def course_from_photo(path: Path, road_width_m: float = ROAD_WIDTH_M):
    img = read_image(path)
    board = board_mask(img)
    top, inside, M = straighten(img, board)
    # Tries, until the road is a ring: as drawn; without thin lines across it (a start line
    # in pen); with fainter ink (a border fading in the light).
    err = None
    for faint, thin in ((18.0, 0), (18.0, 7), (9.0, 0), (9.0, 7)):
        ink = ink_mask(top, inside, faint)
        c, d, border = split_ink(ink)
        border, start_mark = start_lines(top, border)
        if thin:
            border = cv2.morphologyEx(border.astype(np.uint8), cv2.MORPH_OPEN, np.ones((thin, thin), np.uint8)) > 0
        if len(c) < 10:
            err = RuntimeError(f"only {len(c)} dashes found")
            continue
        # a real dash is about half a road from the borders; pieces of a broken border are not
        dist = cv2.distanceTransform((~border).astype(np.uint8), cv2.DIST_L2, 5)
        bd = dist[np.clip(c[:, 1].astype(int), 0, dist.shape[0] - 1), np.clip(c[:, 0].astype(int), 0, dist.shape[1] - 1)]
        keep = bd > 0.5 * np.median(bd)
        c, d = c[keep], d[keep]
        try:
            chain = middle_of_road(border, inside, c)
            break
        except RuntimeError as e:
            err = e
    else:
        raise err
    # road width in pixels: from the middle to the nearest border on each side
    dist = cv2.distanceTransform((~border).astype(np.uint8), cv2.DIST_L2, 5)

    def half_width(pts):
        xi = np.clip(pts[:, 0].round().astype(int), 0, dist.shape[1] - 1)
        yi = np.clip(pts[:, 1].round().astype(int), 0, dist.shape[0] - 1)
        return dist[yi, xi]

    width_px = 2 * float(np.median(half_width(smooth_loop(chain, 2.0, 12.0))))
    m_per_px = road_width_m / width_px
    mid = smooth_loop(chain, step_px=2.0, sigma_px=0.03 / m_per_px)      # 3 cm: the pen's wobble out
    half_px = half_width(mid)
    xy = mid * m_per_px
    ds = 2.0 * m_per_px
    k = curvature(xy, ds)
    turn = float(np.sum(k) * ds)
    if turn < 0:                                     # store it clockwise (bends right overall)
        xy, mid, half_px = xy[::-1], mid[::-1], half_px[::-1]
        k = curvature(xy, ds)
    length = len(xy) * ds
    # the racing line (track memory's whole-lap solver), in the clockwise direction
    mem = TrackMemory()
    mem.length = length
    nb = int(np.ceil(length / mem.cfg.bin_m)) + 1
    s = np.arange(len(k)) * ds
    mem.curv = np.interp(np.arange(nb) * mem.cfg.bin_m, s, k, period=length)
    free = road_width_m / 2 - CAR_HALF_M - MARGIN_M
    mem.plan_race_line(free)
    off = np.interp(s, np.arange(nb) * mem.cfg.bin_m, mem.race_off, period=length)
    rk = np.interp(s, np.arange(nb) * mem.cfg.bin_m, mem.race_curv, period=length)
    # the racing line on the photo: offset to the right of the direction of travel
    t = np.gradient(mid, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    right = np.stack([-t[:, 1], t[:, 0]], 1)        # image y down: right of travel
    race_px = mid + right * (off / m_per_px)[:, None]
    # the start point: where the middle crosses a start line drawn on the board
    start_i = None
    if start_mark is not None:
        xi = np.clip(mid[:, 0].round().astype(int), 0, start_mark.shape[1] - 1)
        yi = np.clip(mid[:, 1].round().astype(int), 0, start_mark.shape[0] - 1)
        on = np.nonzero(start_mark[yi, xi])[0]
        if len(on):
            start_i = int(on[len(on) // 2])
    info = dict(length_m=round(length, 3), start_line=start_i is not None, road_width_m=road_width_m, m_per_px=m_per_px,
                board_m=[round(top.shape[1] * m_per_px, 3), round(top.shape[0] * m_per_px, 3)],
                dashes=len(c), dashes_used=len(c),
                width_spread=round(float(np.percentile(half_px, 90) / max(np.percentile(half_px, 10), 1)), 2))
    if start_i is None:                              # no start line: the middle of the longest straight
        straight = np.abs(np.convolve(np.concatenate([k[-25:], k, k[:25]]), np.ones(51) / 51, "valid")) < 2.0
        if straight.any() and not straight.all():
            first = int(np.argmin(straight))         # begin the scan at a bend, so no run wraps
            sr = np.roll(straight, -first)
            best, run, b0 = (0, 0), 0, 0
            for i, v in enumerate(sr):
                if v:
                    if run == 0:
                        b0 = i
                    run += 1
                    if run > best[0]:
                        best = (run, b0)
                else:
                    run = 0
            start_i = (first + best[1] + best[0] // 2) % len(k)
        else:
            start_i = 0
    if start_i:                                      # the lap starts at the start spot
        roll = lambda a: np.roll(a, -start_i, axis=0)
        mid, race_px, xy, k, off, rk = map(roll, (mid, race_px, xy, k, off, rk))
    return dict(img=img, top=top, M=M, mid=mid, start_mark=start_mark, race_px=race_px, xy=xy, k=k, off=off, race_k=rk,
                ds=ds, info=info, chain=chain, border=border)


def to_map(r: dict, course: str) -> dict:
    """The course map (same form as a mapping session's, clockwise), resampled every 2 cm."""
    L = r["info"]["length_m"]
    n = int(round(L / 0.02))
    s = np.arange(len(r["k"])) * r["ds"]
    u = np.arange(n) * L / n
    xy = np.stack([np.interp(u, s, r["xy"][:, i], period=L) for i in range(2)], 1)
    xy = (xy - xy[0]) * [1, -1]                      # x right, y forward (image y is down)
    k = np.interp(u, s, r["k"], period=L)
    return dict(course=course, source="photo", start_line=r["info"]["start_line"], laps=0, length_m=round(L, 3), bin_m=round(L / n, 4),
                direction="cw", curvature=np.round(k, 2).tolist(),
                width_m=[r["info"]["road_width_m"]] * n, xy=np.round(xy, 3).tolist(),
                race_offset_m=np.round(np.interp(u, s, r["off"], period=L), 4).tolist(),
                race_curvature=np.round(np.interp(u, s, r["race_k"], period=L), 2).tolist(),
                board_m=r["info"]["board_m"], road_width_m=r["info"]["road_width_m"])


def draw(r: dict, course: str, name: str) -> np.ndarray:
    """The photo, top-down, with the road middle (white), the racing line (colored by how
    sharp it bends: green gentle, red at the car's limit) and the numbers."""
    top = r["top"].copy()
    shade = (top * 0.75).astype(np.uint8)
    mid = r["mid"].astype(np.int32)
    cv2.polylines(shade, [mid], True, (255, 255, 255), 2, cv2.LINE_AA)
    if r.get("start_mark") is not None:
        shade[r["start_mark"]] = (255, 0, 255)
    # the start spot: put the car here, pointing along the arrow (clockwise); for the other
    # way round, the same spot pointing back
    p0 = tuple(int(v) for v in mid[0])
    p1 = tuple(int(v) for v in mid[min(25, len(mid) - 1)])
    cv2.circle(shade, p0, 22, (255, 0, 255), 5)
    cv2.arrowedLine(shade, p0, p1, (255, 0, 255), 5, tipLength=0.35)
    cv2.putText(shade, "START", (p0[0] + 26, p0[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(shade, "START", (p0[0] + 26, p0[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 255), 3, cv2.LINE_AA)
    rp = r["race_px"]
    ak = np.abs(r["race_k"])
    for i in range(len(rp)):
        j = (i + 1) % len(rp)
        t = float(np.clip(ak[i] / 10.0, 0, 1))      # 10 1/m = 10 cm radius: the car's tightest right
        cv2.line(shade, tuple(rp[i].astype(int)), tuple(rp[j].astype(int)),
                 (0, int(230 * (1 - t)), int(255 * t)), 5, cv2.LINE_AA)
    for i in range(0, len(mid), max(1, len(mid) // 12)):  # direction arrows (clockwise)
        j = (i + 8) % len(mid)
        cv2.arrowedLine(shade, tuple(mid[i]), tuple(mid[j]), (255, 255, 0), 2, tipLength=0.8)
    info = r["info"]
    kmax = np.abs(r["k"]).max()
    lines = [f"course {course}: {name}",
             f"lap {info['length_m'] * 100:.0f} cm (road middle), board ~{info['board_m'][0] * 100:.0f} x {info['board_m'][1] * 100:.0f} cm",
             f"road width {info['road_width_m'] * 100:.1f} cm (assumed), sharpest bend radius {100 / kmax:.0f} cm",
             f"racing line sharpest radius {100 / np.abs(r['race_k']).max():.0f} cm"]
    for i, s in enumerate(lines):
        cv2.putText(shade, s, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(shade, s, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return shade


def main(argv=None):
    courses = json.load(open(COURSES / "courses.json"))
    want = (argv if argv is not None else sys.argv[1:]) or [k for k in courses if not k.startswith("_")]
    for n in want:
        c = courses[n]
        try:
            r = course_from_photo(COURSES / c["picture"], c.get("road_width_m") or ROAD_WIDTH_M)
        except RuntimeError as e:
            print(f"course {n}: no map from the photo ({e})")
            continue
        m = to_map(r, n)
        with open(COURSES / f"{n}_photo_map.json", "w") as f:
            json.dump(m, f)
        cv2.imwrite(str(COURSES / f"{n}_photo_map.png"), draw(r, n, c.get("name", "")))
        i = r["info"]
        print(f"course {n}: lap {i['length_m']:.2f} m, board ~{i['board_m'][0]:.2f} x {i['board_m'][1]:.2f} m, "
              f"dashes {i['dashes_used']}/{i['dashes']}, sharpest bend r {100 / np.abs(r['k']).max():.0f} cm, "
              f"racing line r {100 / np.abs(r['race_k']).max():.0f} cm")


if __name__ == "__main__":
    main()
