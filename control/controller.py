"""Controller: track state -> Wheel % and Speed %.

Per frame (SRS 3.7):
  1. The planner (control/planner.py) turns the guide line and the drivable road
     into a racing line and a target speed.
  2. Steering: Pure Pursuit - aim at a point on the racing line a lookahead
     distance ahead. Shorter lookahead in sharp corners, longer on straights.
  3. Speed: the planner's speed, lower when perception is unsure; accelerate
     smoothly, brake at once.
  4. Driving states: WAITING (at the start: stand still until perception has
     locked on the line) -> NORMAL -> ROAD (dashed line lost, road still seen:
     slowly follow the middle of the road) -> LOST (line missing or only held from the
     past: slow to a crawl, keep the last steering) -> OFF_TRACK (no road: crawl
     forward, turn toward where the road was last seen). STOPPED when not racing.

Safety first: leaving the track disqualifies, driving slowly does not. Whenever
perception is unsure, the car slows down instead of guessing at speed.

Ground coordinates match perception: X = right, Y = forward, meters, relative
to the camera on the floor.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .car_model import CarLearner, CarProfile
from .perception import TrackState
from .planner import Planner, PlannerConfig, curvature_along
from .track_memory import TrackMemory


@dataclass
class ControllerConfig:
    # Car geometry (estimates, see docs/calibration.md).
    wheelbase_m: float = 0.065
    max_steer_deg: float = 30.0
    camera_forward_m: float = 0.03   # camera ahead of the rear axle
    steer_trim: float = 0.0          # Wheel % added so that 50% really drives straight
    # Pure Pursuit lookahead.
    lookahead_min_m: float = 0.18
    lookahead_max_m: float = 0.35
    lookahead_curv_gain: float = 0.08   # shorter lookahead as |curvature| grows
    # The car points far away from the line's direction (course 2, second bend: 45 deg off,
    # a far aim turns back too slowly and the car crosses the border first): steer harder
    # toward the line's direction - from head_steer_from (rad) on, full lock at head_full.
    # (Aiming closer instead was tried: it reacts to a few cm sideways in front of the car,
    # full lock the wrong way.)
    head_steer_from: float = 0.44       # 25 deg
    head_full: float = 0.79             # 45 deg; head_steer_from >= head_full: off
    # Steer at least as hard as the bend right in front needs (the planned line's curvature
    # over its first curv_ff_m); 0 = off. Tried with a closer lookahead on the real car's
    # course 2 recording and in the simulator: no better (and a close lookahead jerked to full
    # lock on stray line points), so off.
    curv_ff: float = 0.0
    curv_ff_m: float = 0.18
    # Steer by the car's measured steering table (CarProfile.steer_table) once it has one.
    use_steer_table: bool = True
    # Speed (Speed %); the speed along the line is planned by control/planner.py.
    speed_max: float = 100.0            # no fixed limit: the speed plan slows down where needed
    speed_preview_m: float = 0.40       # curvature preview for the lookahead
    speed_rate_up: float = 3.0          # max Speed % increase per frame (smooth acceleration)
    conf_full: float = 0.6              # at/above this confidence: full speed allowed
    # Driving states.
    lock_conf: float = 0.5              # WAITING -> NORMAL: a line this confident...
    lock_frames: int = 3                # ...in this many frames in a row
    wait_creep_frames: int = 50         # still not locked after this long: creep forward for a better view
    lost_conf: float = 0.15
    # Turning on time (the car's delay, latency_s, is ~0.23 s: ~6 cm at its slowest):
    steer_predict: float = 0.0          # steer for where the car will be after the delay (0 = off:
                                        # in the simulator it cut bends - 80 off-tracks against 59)
    # Pointing this far off the line (deg): slowest speed until lined up again (back on the
    # line at a big angle, speeding up made the correction overshoot - course 2 at 30%). 0 = off.
    head_slow_deg: float = 20.0
    lost_lock_from: float = 20.0        # lost the line while steering more than this off straight:
                                        # full lock that way (the bend is at least that tight); 0 = off
    # ...the way the car was steering on the line, not a brief road-middle guess between: in a
    # sharp right corner one ROAD frame from the edge fits steered left (26%) and the lock went
    # full LEFT, off the board (recordings/race_car_20261227_202427, frame 62).
    lost_lock_road_frames: int = 3
    # Turning further into a bend the way it already turns: at least this much trust in a weak
    # line (the line fades in a sharp corner just as the car must turn in; at 0.3 trust the
    # wheel took ~0.4 s to reach full lock and the car ran wide - 20261227_204052). 0 = off:
    # in the simulator (4 photo courses) 1.0 gave 68 off-tracks against 52, 0.7 gave 59.
    deepen_trust: float = 0.0
    # Off-track right after locking into a bend: turn back that way (the track direction seen
    # before the corner pointed the other way - 20261227_204052 steered off, away from the road).
    # Corner turn-in: a corner of the dashed line sharper than the car can turn, closer than
    # corner_lead_m + the distance driven during the car's delay: full lock that way now. The
    # steering aims ~18 cm ahead, at a point still on the straight before the corner, so it turned
    # in ~0.2 s late and ran off the outside (20261227_204052: corner first seen 20 cm ahead,
    # full right only once it was 0-2 cm ahead). 0 = off.
    corner_lead_m: float = 0.0
    corner_sides: str = "right"         # "right", "left" or "both": the left turns ~18 cm wide, and
                                        # an early full left cut the inside of left corners (simulator)
    corner_min_turn_deg: float = 35.0   # the sharp part must turn at least this much (not a wiggle)
    corner_hold_frames: int = 10        # after a lock, no lock the other way for this long (S-bends:
                                        # the guide's curvature flipped side frame to frame)
    # Bend hold: lost the line while locked into a bend (lost_lock_from): keep that full lock,
    # slowly, until the dashed line is seen again (line_conf >= bend_hold_conf) - through LOST,
    # the road-middle guess and off-track recovery, which eased or straightened the steering
    # in the middle of the U-turns (course 3, 20261227_203803: 13 exits). bend_hold_s = 0: off.
    bend_hold_s: float = 0.0            # at most this long (then the usual recovery)
    bend_hold_speed: float = 18.0       # Speed % while holding (below the race minimum on purpose)
    bend_hold_conf: float = 0.5
    # When a hold runs out without the line coming back, the wheel goes this share of the
    # way back to straight (1 = keep the lock). Kept at full left after a timed-out hold,
    # the car was still turning left at the next bend, a right U-turn, and locked left
    # there instead (20261229_193409).
    bend_hold_release: float = 0.4
    # How hard a bend hold steers on a RIGHT turn (100 = full lock). The car turns right
    # tightly (~10 cm), tighter than a 90 deg corner needs: at full lock it cut course 3's
    # bottom-left corner over the inner line (20261229_135607). Left turns keep full lock
    # (the left is the weak side). Also the lost-in-a-bend lock without a hold.
    hold_right_wheel: float = 100.0
    # Lost the line while already inside it on the bend's side (the line was seen more than
    # inside_check_m to the outside of the car, 10 cm ahead): no full lock and no hold - the
    # car is cutting the bend already; it keeps its steering. 0 = off.
    inside_check_m: float = 0.0
    # Commit to a bend: the dashed line leaves the view (from NORMAL) while it was last seen
    # going off by more than this (degrees, 10 -> 30 cm ahead): start the bend hold at once,
    # toward the side the LINE was going - not the wheel's side (a wide entry steers the other
    # way first) and before the road-edge guesses get a say (they flip the steering in the
    # U-turns: course 3 in the simulator). 0 = off; needs bend_hold_s > 0.
    bend_commit_deg: float = 0.0
    # Sideways lines: just after a full lock into a bend, the line close in front of the car
    # runs across the view, the OTHER way (more than sideways_deg off the car's heading): the
    # car has turned across the road, and "follow the line" would pick the wrong way along it
    # (course 3, 20261229_132951: full right in a U-turn, then the lines ran sideways and the
    # road guess steered full left, across the middle of the board). Keep turning the bend's
    # way, slowly, until the line ahead is no longer sideways (at most sideways_max_frames).
    # 0 = off.
    sideways_deg: float = 0.0
    sideways_lock_from: float = 35.0    # a "lock": the wheel at least this far off straight
    # A lock counts only once held this many frames in a row on one side: a single full-lock
    # frame (a road guess flipping, or a swerve to a wrong line) set the side the wrong way
    # and the rule then turned full lock out of a bend (20261229_141144, _141210).
    sideways_lock_frames: int = 4
    # A road guide that runs off more than this to one side while the car steers the other
    # way (by road_against_wheel or more) is not followed: the car is lost in a bend
    # instead (bend lock that way). A light floor next to the board looked like road and
    # the guide ran off along the board's edge, away from the corner (20261229_192324).
    # 0 = off.
    road_against_deg: float = 0.0
    road_against_wheel: float = 10.0
    # Slow to this Speed % while a bend sharper than slow_bend_k (1/m) is in view (0 = off).
    slow_bend_speed: float = 0.0
    # From the course map: slow to map_slow_speed from map_slow_before_m before a bend sharper
    # than map_slow_k (1/m) to its end. 0 = off.
    map_slow_speed: float = 0.0
    map_slow_before_m: float = 0.25
    map_slow_k: float = 5.0
    # Lost the dashed line: keep the steering it had when last on the line, at this Speed %,
    # until the line is back - no road guide, no lock, no recovery turns. 0 = off (the usual
    # ROAD / LOST / OFF_TRACK recovery).
    keep_lost_speed: float = 0.0
    # Flip guard: locked into a bend (sideways_lock_frames in a row past sideways_lock_from), a
    # line that would steer to the OTHER side in one frame is not followed for up to this many
    # frames (the lock is kept): in a tight bend the camera can pick up the road across the
    # board (course 6's hump in the simulator: Wheel 11 -> 62 in one frame, off the road). 0 = off.
    flip_guard_frames: int = 0
    # Left commit: the car turns left only at 20 cm, so a tight left bend is driven as one
    # manoeuvre - once the wheel has been at full left (<= commit_left_wheel) for
    # commit_left_frames in a row, it stays at full left, whatever the camera sees, until the
    # car has turned commit_left_deg (measured in the room, st.room_turn; without it, at
    # commit_left_rate_dps), or for commit_left_max_s at most. An ideal driver in the
    # simulator holds full left for ~120 deg through course 6's hump. 0 = off.
    commit_left_deg: float = 0.0
    commit_left_wheel: float = 8.0
    commit_left_frames: int = 3
    commit_left_rate_dps: float = 50.0
    commit_left_max_s: float = 3.5
    # ...but only until the car has turned this far since it lost the line (measured from the
    # room, st.room_turn): then the wheel goes most of the way back to straight (it circled
    # at full right otherwise, 20261229_210102). A glimpse of the line does not reset the
    # count: the line must be seen keep_lost_seen frames in a row.
    keep_lost_max_deg: float = 120.0
    keep_lost_seen: int = 5
    slow_bend_k: float = 4.0
    sideways_recent_frames: int = 25    # the lock was at most this many frames ago (1 s)
    sideways_max_frames: int = 40       # keep turning at most this long (1.6 s)
    sideways_speed: float = 22.0
    offtrack_from_bend: bool = True     # (simulator, 4 photo courses: the same laps and off-tracks)
    tight_curv: float = 6.0             # a bend this sharp ahead (1/m; radius < 17 cm) ...
    tight_speed: float = 0.0            # ... caps the speed here before it (Speed %; 0 = off)
    lost_speed: float = 25.0            # first frames of LOST
    crawl_speed: float = 14.0           # after lost_crawl_frames of LOST
    lost_crawl_frames: int = 10
    slow_conf: float = 0.4              # below this confidence: at most slow_speed
    slow_speed: float = 30.0
    offtrack_frames: int = 5
    offtrack_road_frac: float = 0.3     # OFF_TRACK only if this little road is near the car (a sharp
                                        # bend also hides road, but the car is still on it)
    offtrack_nose_frac: float = 0.2     # ...and this little road right in front of the car's nose
    start_line_near_m: float = 0.20     # a start line seen this close: the car is about to drive over it...
    start_line_frames: int = 15         # ...for this many frames it is not off-track (squares look like a hole)
    offtrack_speed: float = 18.0
    offtrack_wheel_delta: float = 40.0  # how hard to turn back toward the road
    road_speed: float = 25.0            # ROAD state: no dashed line, driving on the middle of the seen road
    # Racing line (lap 3 on): keep this far from the road edge - the car's own tracking error
    # at racing speed is a few cm, so the line must not use the last centimeter.
    race_margin_m: float = 0.03
    # Learn the car while driving (control/car_model.py): its real speed per Speed %,
    # how sharp it turns, its response time. The planner and steering use what is learned.
    learn_car: bool = True
    # Learn the track lap to lap (control/track_memory.py; needs learn_car for the motion).
    track_memory: bool = True


class Controller:
    WAITING, NORMAL, ROAD, LOST, OFF_TRACK, STOPPED = "WAITING", "NORMAL", "ROAD", "LOST", "OFF_TRACK", "STOPPED"

    def __init__(self, config: ControllerConfig | None = None, planner: PlannerConfig | None = None,
                 car: CarProfile | None = None):
        # Copies: learning the car changes some numbers, never the caller's configs.
        self.cfg = c = replace(config) if config else ControllerConfig()
        pc = replace(planner) if planner else PlannerConfig()
        # The car is described once, here; the planner uses the same numbers.
        pc.wheelbase_m, pc.max_steer_deg = c.wheelbase_m, c.max_steer_deg
        pc.camera_forward_m, pc.speed_max = c.camera_forward_m, c.speed_max
        self.planner = Planner(pc)
        self.plan = None
        # Starting numbers: a saved profile (learned in earlier races), else the config.
        if car is None:
            car = CarProfile(mps_per_pct=1.0 / pc.speed_pct_per_mps,
                             curv_per_pct=float(np.tan(np.radians(c.max_steer_deg)) / c.wheelbase_m / 50),
                             steer_trim=c.steer_trim, latency_s=pc.lag_s)
        self.learner = CarLearner(car, wheelbase_m=c.wheelbase_m) if c.learn_car else None
        self._car_version = 0
        self.memory = TrackMemory() if (c.track_memory and c.learn_car) else None
        self._last_motion = (0.0, 0.0)
        self.apply_car(car)
        self.reset()

    def apply_car(self, car: CarProfile):
        """Use (learned) car numbers for steering and planning, within sane limits."""
        c, pc = self.cfg, self.planner.cfg
        self.car = car
        c.max_steer_deg = float(np.clip(car.max_steer_deg(c.wheelbase_m), 10.0, 45.0))
        self.max_steer_left_deg = float(np.clip(car.max_steer_left_deg(c.wheelbase_m), 5.0, 45.0))
        c.steer_trim = float(np.clip(car.steer_trim, -15.0, 15.0))
        pc.max_steer_deg, pc.max_steer_left_deg = c.max_steer_deg, self.max_steer_left_deg
        pc.speed_pct_per_mps = float(np.clip(car.speed_pct_per_mps, 20.0, 500.0))
        pc.lag_s = float(np.clip(car.latency_s, 0.1, 0.8))
        self.planner.set_car(pc.max_steer_deg, pc.max_steer_left_deg)

    def reset(self):
        self.state = self.STOPPED
        self.wheel, self.speed = 50.0, 0.0
        self._no_road = 0
        self._start_recent = 0      # frames left while driving over a start line seen just ahead
        self._locked = False       # perception has locked on the line at least once
        self._lock_count = 0
        self._wait = 0
        self._lost = 0             # frames in LOST
        self._last_side = 0.0      # where the line was last seen: +1 right, -1 left
        self._last_off = 0.0       # how far to the side it was, 10 cm ahead (m, + = right)
        self._bend_wheel = 50.0    # the steering when last on the line (NORMAL) or locked (LOST)
        self._hold_wheel, self._hold_frames = None, 0   # bend hold: the lock and how long so far
        self.holding = False       # this frame is a bend hold (its speed may be below the race minimum)
        self._road_run = 0         # frames in a row in ROAD
        self._track_head = 0.0     # direction the track was going, relative to the car (rad, + = right)
        self.debug: dict = {}
        self.used_state: TrackState | None = None   # the state the last command was based on
        self.corner_lock = False   # this frame's steering is a corner turn-in
        self._corner_side, self._corner_age = 0.0, 999
        self._lock_side, self._lock_age = 0.0, 999   # the last full-ish lock (sideways lines)
        self._lock_run, self._run_side = 0, 0.0      # frames in a row locked, and which side
        self._flip_n = 0                              # flip guard: frames the lock was kept
        self.map_slowing = False                      # slowed for a bend on the map (slow on purpose)
        self._commit, self._commit_frames = None, 0   # left commit: turned so far (rad), frames
        self._commit_cool, self._left_run = 0, 0
        self._seen_run, self._lost_turn = 0, 0.0      # keep_lost: frames seeing the line, turn since lost
        self._sideways_n = 0       # frames in a row kept turning across sideways lines
        self.sideways = False      # this frame kept turning across sideways lines

    def _wheel_for_point(self, x: float, y: float) -> float:
        """Pure Pursuit: Wheel % that drives the rear axle on an arc through (x, y)."""
        c = self.cfg
        yr = y + c.camera_forward_m              # point relative to the rear axle
        ld = float(np.hypot(x, yr))
        alpha = np.arctan2(x, yr)
        car = getattr(self, "car", None)
        if c.use_steer_table and car is not None and car.has_table():
            # The arc through the point, and the Wheel % that the car was MEASURED to turn
            # that tight with (not what a straight-line model says).
            return car.wheel_for_curv(float(2 * np.sin(alpha) / max(ld, 1e-3)))
        delta = np.arctan(2 * c.wheelbase_m * np.sin(alpha) / max(ld, 1e-3))
        # Each side by its own strength: a left turn needs more Wheel % on a car that
        # turns wider to the left.
        side = c.max_steer_deg if delta >= 0 else self.max_steer_left_deg
        return float(np.clip(50 + 50 * delta / np.radians(side) + c.steer_trim, 0, 100))

    @staticmethod
    def _heading_off(line: np.ndarray) -> float:
        """Where the line goes relative to where the car points (rad, + = to the right): the
        direction of the line over its first ~12 cm."""
        sarc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        j = int(np.searchsorted(sarc, 0.12))
        if j < 2 or j >= len(line):
            return 0.0
        dx, dy = line[j] - line[0]
        return float(np.arctan2(dx, max(dy, 1e-6)))

    def _wheel_for_curvature(self, line, k_s, sarc, span_m: float) -> float | None:
        """Wheel % for an arc as curved as the planned line right in front of the car (the
        median of the planner's smooth curvature over its first span_m; + = bends right)."""
        c = self.cfg
        near = (sarc >= 0.02) & (sarc <= span_m)
        if near.sum() < 3:
            return None
        k = float(np.median(k_s[near]))
        self.debug_ff_k = k
        delta = np.arctan(c.wheelbase_m * k)
        side = c.max_steer_deg if delta >= 0 else self.max_steer_left_deg
        return float(np.clip(50 + 50 * delta / np.radians(side) + c.steer_trim, 0, 100))

    def _predict(self, line: np.ndarray, d: float) -> np.ndarray:
        """The line (camera frame: X right, Y forward) as seen after the rear axle drives
        d meters on along the arc the current steering makes."""
        c = self.cfg
        side = c.max_steer_deg if self.wheel - c.steer_trim >= 50 else self.max_steer_left_deg
        delta = (self.wheel - 50 - c.steer_trim) / 50 * np.radians(side)
        k = np.tan(delta) / c.wheelbase_m                      # + = right
        phi = k * d
        if abs(k) < 1e-6:
            dx, dy = 0.0, d
        else:
            dx, dy = (1 - np.cos(phi)) / k, np.sin(phi) / k
        px, py = line[:, 0] - dx, line[:, 1] + c.camera_forward_m - dy
        cs, sn = np.cos(phi), np.sin(phi)
        return np.stack([px * cs - py * sn, px * sn + py * cs - c.camera_forward_m], axis=1)

    @staticmethod
    def _line_points(st: TrackState):
        """The line as points near -> far (X right, Y forward) and how far it was seen."""
        if st.path is not None and len(st.path) >= 2:
            return st.path, max(st.path_len_m, float(np.ptp(st.path[:, 1])))
        y_seen = float(np.clip(st.y_max_m, 0.08, 0.8))   # never extrapolate the fit beyond the data
        ys = np.linspace(0.06, y_seen, 40)
        return np.stack([np.polyval(st.line_poly, ys), ys], axis=1), st.y_max_m

    def _road_at_nose(self, st: TrackState) -> bool:
        """Is there road right in front of the car (the nearest floor the camera sees)?
        Inside a sharp bend the camera mostly sees the floor beyond the bend, but the
        car itself is still on the road: that is not off-track."""
        c = self.cfg
        if st.drivable is None or st.bev_grid is None:
            return False
        x0, y0, res = st.bev_grid
        H, W = st.drivable.shape
        rows = slice(max(0, int((y0 - 0.10) / res)), H)               # 6-10 cm ahead of the camera
        cols = slice(int((-0.02 - x0) / res), int((0.02 - x0) / res) + 1)   # +-2 cm around the car's axis
        seen = st.bev_valid[rows, cols]
        if seen.sum() < 10:
            return False
        return float(st.drivable[rows, cols][seen].mean()) >= c.offtrack_nose_frac

    def _corner_turn_in(self, guide: np.ndarray) -> float | None:
        """Full lock (100 / 0) if a corner of the guide line sharper than the car can turn is
        close enough that the turn must start now; else None."""
        c, pc = self.cfg, self.planner.cfg
        if len(guide) < 4:
            return None
        k = curvature_along(guide, 0.04)
        sharp = np.abs(k) > self.planner.k_limit(k)
        if not sharp.any():
            return None
        i = int(np.argmax(sharp))
        side = float(np.sign(k[i]))
        if c.corner_sides != "both" and side != (1.0 if c.corner_sides == "right" else -1.0):
            return None
        seg = np.hypot(*np.diff(guide, axis=0).T)
        j = i
        while j < len(k) - 1 and np.sign(k[j]) == side and abs(k[j]) > 0.5 * self.planner.k_limit(k[j]):
            j += 1                                                     # the whole bend from there
        turn = float(np.sum(np.abs(k[i:j]) * seg[i:j])) if j > i else 0.0
        if np.degrees(turn) < c.corner_min_turn_deg:
            return None
        v = max(self.speed, 0.0) / pc.speed_pct_per_mps               # m/s
        dist = float(np.hypot(*guide[i]))                              # from the camera
        if dist > c.corner_lead_m + v * pc.lag_s:
            return None
        return 100.0 if side > 0 else 0.0

    def _road_against_bend(self, road: np.ndarray) -> bool:
        """The road guide runs off steeply to one side while the car steers the other way."""
        c = self.cfg
        ref = self._bend_wheel if self.state == self.ROAD else self.wheel
        if c.road_against_deg <= 0 or abs(ref - 50) < c.road_against_wheel or len(road) < 2:
            return False
        rng = np.hypot(road[:, 0], road[:, 1])
        far = np.nonzero(rng >= 0.20)[0]
        q = road[far[0]] if len(far) else road[-1]
        d = q - road[0]
        head = float(np.arctan2(d[0], d[1]))
        return abs(head) > np.radians(c.road_against_deg) and np.sign(head) != np.sign(ref - 50)

    def _sideways_side(self, pts: np.ndarray) -> float:
        """The side to keep turning (+1 right, -1 left) when the line close in front runs
        sideways against the bend the car was just locked into; 0 otherwise."""
        c = self.cfg
        if self._lock_age > c.sideways_recent_frames or not self._lock_side or len(pts) < 2:
            return 0.0
        rng = np.hypot(pts[:, 0], pts[:, 1])
        a = np.nonzero(rng >= 0.05)[0]
        b = np.nonzero(rng >= 0.15)[0]
        if not len(a) or not len(b) or b[0] <= a[0]:
            return 0.0
        dx, dy = pts[b[0]] - pts[a[0]]
        head = float(np.arctan2(dx, dy))                # + = the line goes off to the right
        if abs(head) > np.radians(c.sideways_deg) and np.sign(head) != self._lock_side:
            return self._lock_side
        return 0.0

    def _follow(self, st: TrackState, pts: np.ndarray, conf: float, cap: float):
        """Plan along a guide line (dashed line or road middle) and drive the plan."""
        c = self.cfg
        self.plan = plan = self.planner.plan(st, pts, self.speed, self.memory)
        line, k_s = plan.line, plan.curvature
        sarc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        near, far = sarc <= 0.20, sarc <= c.speed_preview_m
        kappa_near = float(np.abs(k_s[near]).max()) if near.any() else 0.0
        kappa_far = float(np.abs(k_s[far]).max()) if far.any() else 0.0
        kappa = max(kappa_near, kappa_far)

        # Lookahead point on the racing line: the first point at distance >= lookahead
        # from the rear axle, within the seen range.
        ld = float(np.clip(c.lookahead_max_m / (1 + c.lookahead_curv_gain * kappa),
                           c.lookahead_min_m, c.lookahead_max_m))

        dist = np.hypot(line[:, 0], line[:, 1] + c.camera_forward_m)
        # Only the part of the line ahead of the point nearest the car: a line that
        # starts beside the car must never pull the goal there.
        i0 = int(np.argmin(dist))
        ahead = np.nonzero(dist[i0:] >= ld)[0]
        j = i0 + int(ahead[0]) if len(ahead) else len(line) - 1
        x_goal, y_goal = line[j]
        if c.steer_predict > 0 and self.speed > 0:
            # The command acts after the delay: by then the car has gone on along its
            # current arc. Steer for the line as seen from there.
            pc = self.planner.cfg
            d = c.steer_predict * self.speed / pc.speed_pct_per_mps * pc.lag_s
            pred = self._predict(line, d)
            dist_p = np.hypot(pred[:, 0], pred[:, 1] + c.camera_forward_m)
            i0p = int(np.argmin(dist_p))
            ahead_p = np.nonzero(dist_p[i0p:] >= ld)[0]
            jp = i0p + int(ahead_p[0]) if len(ahead_p) else len(pred) - 1
            x_goal, y_goal = pred[jp]
        new_wheel = self._wheel_for_point(float(x_goal), float(y_goal))
        head = self._heading_off(line)
        if c.head_steer_from < c.head_full and abs(head) > c.head_steer_from:
            share = min(1.0, (abs(head) - c.head_steer_from) / (c.head_full - c.head_steer_from))
            lock = 100.0 if head > 0 else 0.0
            hw = new_wheel + share * (lock - new_wheel)                   # toward full lock that way
            if (hw - 50) * (lock - 50) > 0 and abs(hw - 50) > abs(new_wheel - 50):
                new_wheel = hw
        if c.curv_ff > 0:
            ff = self._wheel_for_curvature(line, k_s, sarc, c.curv_ff_m)
            if ff is not None and (ff - 50) * (new_wheel - 50) >= 0 and abs(ff - 50) > abs(new_wheel - 50):
                new_wheel = 50 + c.curv_ff * (ff - 50) + (1 - c.curv_ff) * (new_wheel - 50)
        # Trust a weak measurement less: move only part of the way toward its steering.
        trust = float(np.clip(conf / c.conf_full, 0.3, 1.0))
        self.corner_lock = False
        self._corner_age += 1
        if c.corner_lead_m > 0 and (conf >= c.slow_conf or self._corner_age <= 1):
            lock = self._corner_turn_in(plan.guide)
            side = 1.0 if lock is not None and lock > 50 else -1.0
            if lock is not None and (side == self._corner_side or self._corner_age > c.corner_hold_frames):
                new_wheel, trust, self.corner_lock = lock, 1.0, True
                self._corner_side, self._corner_age = side, 0
        if c.deepen_trust > 0 and (new_wheel - 50) * (self.wheel - 50) > 0 and abs(new_wheel - 50) > abs(self.wheel - 50):
            trust = max(trust, c.deepen_trust)
        self.wheel += trust * (new_wheel - self.wheel)
        self.sideways = False
        if c.sideways_deg > 0:
            side = self._sideways_side(pts)
            if side and self._sideways_n < c.sideways_max_frames:
                self.sideways, self._sideways_n = True, self._sideways_n + 1
                self.wheel = 100.0 if side > 0 else 0.0
                cap = min(cap, c.sideways_speed)
            elif not side:
                self._sideways_n = 0
        # Remember where the guide was and where the track was going (for recovery).
        rng = np.hypot(pts[:, 0], pts[:, 1])
        i_now = int(np.argmin(np.abs(rng - 0.1)))
        if abs(pts[i_now, 0]) > 0.005:
            self._last_side = float(np.sign(pts[i_now, 0]))
        if conf >= c.lost_conf:
            self._last_off = float(pts[i_now, 0])
        i_far = int(np.argmin(np.abs(rng - 0.3)))
        if i_far > i_now and conf >= c.slow_conf:
            dx, dy = pts[i_far] - pts[i_now]
            self._track_head = float(np.arctan2(dx, dy))

        # Speed: the planner's speed, lower for low confidence; accelerate smoothly.
        if c.tight_speed > 0 and kappa > c.tight_curv:
            cap = min(cap, c.tight_speed)                     # a tight bend ahead: in at the slowest
        if c.head_slow_deg > 0 and abs(head) > np.radians(c.head_slow_deg):
            cap = min(cap, c.tight_speed if c.tight_speed > 0 else c.slow_speed)   # not lined up yet
        target = min(plan.speed * float(np.clip(conf / c.conf_full, 0.4, 1.0)), cap)
        if c.slow_bend_speed > 0 and len(plan.guide) >= 3 and \
                np.abs(curvature_along(plan.guide, self.planner.cfg.curv_window_m)).max() > c.slow_bend_k:
            target = min(target, c.slow_bend_speed)                     # a tight bend in view: slowly
        if c.map_slow_speed > 0 and self.memory is not None and self.memory.known():
            mem = self.memory                                           # the road's bends, not the racing line's
            ss = mem.s + np.arange(0.0, c.map_slow_before_m + 1e-9, mem.cfg.bin_m)
            k_road = mem.curv[np.round(ss / mem.cfg.bin_m).astype(int) % len(mem.curv)]
            if np.abs(k_road).max() > c.map_slow_k:
                target = min(target, c.map_slow_speed)                  # a tight bend just ahead (map)
                self.map_slowing = True
        self.speed = min(target, self.speed + c.speed_rate_up)            # brake at once, accelerate smoothly
        self.debug = {"lookahead": ld, "kappa": kappa, "goal": (float(x_goal), float(y_goal)),
                      "edges_trusted": plan.edges_trusted, "too_sharp": plan.too_sharp}

    def step(self, st: TrackState, racing: bool = True, dt: float = 1 / 25,
             at_start: bool = False, start_since_m: float = 0.0) -> tuple[float, float]:
        """at_start: the car passed the start point (control/start_point.py) start_since_m ago -
        for the track memory it is a start line there; driving itself does not change."""
        self.sideways = False
        self.map_slowing = False
        wheel, speed = self._step(st, racing)
        c = self.cfg
        side = float(np.sign(wheel - 50)) if abs(wheel - 50) >= c.sideways_lock_from else 0.0
        self._lock_run = self._lock_run + 1 if side and side == self._run_side else (1 if side else 0)
        self._run_side = side
        if c.commit_left_deg > 0:
            self._left_run = self._left_run + 1 if (racing and wheel <= c.commit_left_wheel) else 0
            self._commit_cool = max(0, self._commit_cool - 1)
            if (self._commit is None and self._commit_cool == 0 and self._left_run >= c.commit_left_frames):
                self._commit, self._commit_frames = 0.0, 0         # commit to the left bend
            if not racing:
                self._commit = None
        if not racing:
            self._lock_side, self._lock_age, self._sideways_n = 0.0, 999, 0
            self._lock_run, self._run_side = 0, 0.0
        elif side and self._lock_run >= c.sideways_lock_frames:
            self._lock_side, self._lock_age = side, 0
        else:
            self._lock_age += 1
        # Learn the car from how the floor moved, paired with the commands sent.
        if self.learner is not None and racing and st.bev_grid is not None and "bev" in st.debug:
            self.learner.update(st.debug["bev"], st.bev_valid, st.bev_grid, wheel, speed, room_turn=st.room_turn)
            if self.learner.version != self._car_version:
                self._car_version = self.learner.version
                self.apply_car(self.learner.profile)
            if self.memory is not None and self._locked:
                m = self.learner.mot[-1]
                if m.ok:
                    self._last_motion = (m.ds, m.dtheta)
                ds, dth = self._last_motion     # a frame without a measurement: as the last one
                trouble = self.state in (self.ROAD, self.LOST) or (self.state == self.NORMAL
                                                                    and st.line_conf < self.cfg.slow_conf)
                self.memory.update(ds, dth, st.start_line or at_start, 0.0 if at_start else st.start_dist_m,
                                   start_since=start_since_m if at_start else 0.0,
                                   trouble=trouble, off_track=self.state == self.OFF_TRACK,
                                   room_turn=st.room_turn)
                if self.memory.known() and self.memory.race_off is None:
                    pc = self.planner.cfg               # the road as learned, minus the car and a margin
                    self.memory.plan_race_line(self.planner.road_half - pc.car_half_width_m - self.cfg.race_margin_m)
        return wheel, speed

    def _step(self, st: TrackState, racing: bool) -> tuple[float, float]:
        c = self.cfg
        self.corner_lock = False
        if not racing:
            self.state = self.STOPPED
            self.wheel, self.speed = 50.0, 0.0
            self.used_state = st
            self._locked, self._lock_count, self._wait = False, 0, 0
            self._bend_wheel, self._road_run = 50.0, 0
            self._hold_wheel, self._hold_frames, self.holding = None, 0, False
            return self.wheel, self.speed
        self.used_state = st

        # Waiting: do not move before perception has a confident line.
        if not self._locked:
            good = st.has_line() and st.line_conf >= c.lock_conf and st.line_source != "hold"
            # A course without a center line: road seen ahead is enough to drive off.
            good = good or (not st.center_line and self.planner.road_guide(st) is not None)
            self._lock_count = self._lock_count + 1 if good else 0
            if self._lock_count < c.lock_frames:
                self.state = self.WAITING
                self._wait += 1
                # Standing still gives the same view forever (e.g. started inside a bend):
                # after a while creep forward, following a weak line if there is one.
                # Never creep blind: only along a (weak) line that perception does see.
                # Not along a "line" guessed from edge fits: unreliable in a bend.
                creep = (self._wait >= c.wait_creep_frames and st.has_line()
                         and st.line_conf > 0.05 and st.line_source == "dashes")
                if creep:
                    lp, _ = self._line_points(st)
                    q = lp[int(np.argmin(np.abs(np.hypot(lp[:, 0], lp[:, 1]) - 0.15)))]
                    self.wheel = self._wheel_for_point(float(q[0]), float(q[1]))
                self.speed = c.crawl_speed if creep else 0.0
                if not creep:
                    self.wheel = 50.0
                return self.wheel, self.speed
            self._locked = True

        if c.commit_left_deg > 0 and self._commit is not None:
            self._commit_frames += 1
            turn = (-float(st.room_turn) if st.room_turn is not None      # + = turned left (signed:
                    else np.radians(c.commit_left_rate_dps) / 25.0)       # the noise cancels out)
            self._commit += turn
            if (self._commit >= np.radians(c.commit_left_deg)
                    or self._commit_frames > c.commit_left_max_s * 25):
                self._commit, self._commit_cool = None, 10         # done: back to the line, from
                self.wheel = self._bend_wheel = 50.0                # straight (no lost-line lock
                self._hold_wheel, self._hold_frames = None, 0       # back into the left bend)
            else:
                self.state, self.holding = self.LOST, True
                self.wheel, self._bend_wheel = 0.0, 0.0
                self.speed = c.bend_hold_speed
                return self.wheel, self.speed

        if c.keep_lost_speed > 0:
            seen = st.has_line() and st.line_source == "dashes" and st.line_conf >= c.lost_conf
            self._seen_run = self._seen_run + 1 if seen else 0
            if self._seen_run >= c.keep_lost_seen:
                self._lost_turn = 0.0
            if not seen:
                if st.room_turn is not None:
                    self._lost_turn += float(st.room_turn)
                w = self._bend_wheel
                if abs(self._lost_turn) > np.radians(c.keep_lost_max_deg):
                    w = 50.0 + (w - 50.0) * 0.3                         # turned enough: ease off
                self.state, self.holding = self.LOST, True
                self.wheel, self.speed = w, c.keep_lost_speed
                return self.wheel, self.speed

        # Bend hold: locked into a bend and lost the line - keep the lock, slowly, until the
        # dashed line is back (or for at most bend_hold_s).
        self.holding = False
        if self._hold_wheel is not None:
            back = st.has_line() and st.line_source == "dashes" and st.line_conf >= c.bend_hold_conf
            self._hold_frames += 1
            if back or self._hold_frames > c.bend_hold_s * 25:
                if not back:                                    # ran out: the bend should be done
                    self.wheel = 50.0 + (self._hold_wheel - 50.0) * c.bend_hold_release
                    self._bend_wheel = self.wheel
                self._hold_wheel, self._hold_frames = None, 0
            else:
                self.state, self.holding = self.LOST, True
                self.wheel, self.speed = self._hold_wheel, c.bend_hold_speed
                return self.wheel, self.speed

        if (c.bend_commit_deg > 0 and c.bend_hold_s > 0 and self.state == self.NORMAL
                and abs(self._track_head) > np.radians(c.bend_commit_deg)
                and not (st.has_line() and st.line_conf >= c.lost_conf and st.line_source == "dashes")):
            self.wheel = c.hold_right_wheel if self._track_head > 0 else 0.0
            self._hold_wheel, self._hold_frames, self._bend_wheel = self.wheel, 0, self.wheel
            self.state, self.holding, self.speed = self.LOST, True, c.bend_hold_speed
            return self.wheel, self.speed

        # Road: the dashed line is lost (typical inside a sharp bend, where the dashes
        # leave the view) or the view looks off-track, but the drivable road is still
        # seen ahead: keep driving, slowly, on the middle of the road. The road edges
        # are the walls; the dashed line is only the guide.
        if st.start_line and st.start_dist_m < c.start_line_near_m:
            self._start_recent = c.start_line_frames
        else:
            self._start_recent = max(0, self._start_recent - 1)
        off = ((not st.road_visible) and st.road_conf < c.offtrack_road_frac
               and not self._road_at_nose(st) and self._start_recent == 0)
        line_ok = st.has_line() and st.line_conf >= c.lost_conf and st.line_source != "hold"
        # A line guessed from the edge fits is weaker than the middle of the drivable road.
        if not line_ok or off or st.line_source == "edges":
            road = self.planner.road_guide(st)
            if road is not None and self._road_against_bend(road):
                road = None
            if road is not None:
                self._road_run = self._road_run + 1 if self.state == self.ROAD else 1
                self.state = self.ROAD
                self._no_road, self._lost = 0, 0
                # A course without a center line: the road middle IS the line, at full plan
                # speed. Otherwise it is the slow fallback for a lost dashed line.
                normal = not st.center_line and line_ok and not off
                # (Slower where the borders are seen less surely.)
                self._follow(st, road, conf=max(st.line_conf, 0.3) if normal else c.conf_full,
                             cap=c.speed_max if normal else c.road_speed)
                return self.wheel, self.speed

        # Off-track: no road under / ahead of the car for a few frames.
        self._no_road = self._no_road + 1 if off else 0
        if self._no_road >= c.offtrack_frames:
            self.state = self.OFF_TRACK
            # Turn toward the direction the track was GOING when it was lost (not just
            # the side the line was on): that keeps the car driving the same way round
            # instead of finding the track again facing backwards.
            if c.offtrack_from_bend and abs(self._bend_wheel - 50) > c.lost_lock_from:
                side = float(np.sign(self._bend_wheel - 50))      # the bend it was locked into
            elif abs(self._track_head) > np.radians(10):
                side = float(np.sign(self._track_head))
            else:
                side = self._last_side or 1.0
            self.wheel = 50 + side * c.offtrack_wheel_delta
            self.speed = c.offtrack_speed
            return self.wheel, self.speed

        # Lost: no usable line, or only one held from earlier frames. Slow down to a
        # crawl, keep the last steering.
        # A line guessed from the edge fits (no road guide either) is not followed as a
        # line: in a bend it points the wrong way. Crawl on as when lost.
        if (not st.has_line() or st.line_conf < c.lost_conf or st.line_source in ("hold", "edges")):
            ref = self.wheel
            if self.state == self.ROAD and self._road_run <= c.lost_lock_road_frames:
                ref = self._bend_wheel                          # a brief road guess: not the bend's way
            # Already inside the line on the bend's side (the line was off to the outside):
            # cutting the bend already - no lock.
            inside = c.inside_check_m > 0 and np.sign(ref - 50) * self._last_off < -c.inside_check_m
            if c.lost_lock_from > 0 and self.state != self.LOST and abs(ref - 50) > c.lost_lock_from and not inside:
                self.wheel = c.hold_right_wheel if ref > 50 else 0.0     # lost in a bend: (full) lock that way
                if c.bend_hold_s > 0:
                    self._hold_wheel, self._hold_frames, self.holding = self.wheel, 0, True
                    self.state, self.speed = self.LOST, c.bend_hold_speed
                    self._bend_wheel = self.wheel
                    return self.wheel, self.speed
            self._bend_wheel = self.wheel
            self.state = self.LOST
            self._lost += 1
            cap = c.lost_speed if self._lost < c.lost_crawl_frames else c.crawl_speed
            self.speed = min(self.speed, cap) if self.speed > 0 else cap
            return self.wheel, self.speed
        self._lost = 0

        self.state = self.NORMAL
        pts, _ = self._line_points(st)
        cap = c.speed_max
        if st.line_conf < c.slow_conf or st.line_source != "dashes":
            # Weak line, or one guessed from the road edges: slow.
            cap = c.slow_speed
        prev = self.wheel
        self._follow(st, pts, conf=st.line_conf, cap=cap)
        if (c.flip_guard_frames > 0 and self._lock_run >= c.sideways_lock_frames and self._run_side
                and np.sign(self.wheel - 50) == -self._run_side and abs(self.wheel - 50) > 10
                and self._flip_n < c.flip_guard_frames):
            self.wheel = prev                                   # keep the lock this frame
            self._flip_n += 1
        else:
            self._flip_n = 0
        self._bend_wheel = self.wheel
        return self.wheel, self.speed
