# Testing Strategy & Benchmark

Three levels. Every change is checked by all three before it is committed.

| Level | What it checks | Command | Time |
|---|---|---|---|
| 1. Unit tests | Each component on its own, on small known inputs | `python -m pytest tests` | ~30 s |
| 2. Simulator benchmark | The whole loop (perception → controller → car) on a fixed set of tracks | `python tools/benchmark.py` | ~10 min |
| 3. Real videos | Perception on the course's FPV videos | (part of `tools/benchmark.py`) | – |

Quick check while working: `python tools/benchmark.py --quick` (6 tracks, 30 s, a few minutes).

## 1. Unit tests (`tests/`)

| File | Checks |
|---|---|
| `test_controller.py` | Hand-made perception outputs, no images: waits until the line is confident; never moves without a line; steers toward the line; slower before a sharp bend and when unsure; slows when the line is lost; off-track recovery turns the way the track went; stops when not racing. |
| `test_perception.py` | Simulator frames vs ground truth: finds the dashed line within 2 cm (15 cm ahead); the drivable-road map covers the road and not beyond its edges; no line on an empty floor; the checkered start line is seen 15 cm ahead, and not on a plain track. |
| `test_planner.py` | Hand-made road map: the racing line stays in the corridor, cuts toward the inside, is straighter than the guide line; an impossibly wide road is not trusted; slower before a bend the car cannot take. |
| `test_car_model.py` | Ego-motion vs the simulator's true motion; learns a slower car that turns worse (0.8 m/s, 22 degrees) and the controller uses it; car profile save/load. |
| `test_track_memory.py` | Hand-made drive on a known track: the map needs two agreeing laps and puts the bend where it was driven; a false start line mid-lap is ignored; a bend that does not match the map -> not sure; grip rises after clean laps and drops where there was trouble. |
| `test_webapp.py` | Web app: page and live video served; Start drives autonomously, the emergency stop works from any phone; only one phone controls; manual driving stops when the phone goes quiet; laps counted from the start line match the simulator. |
| `test_track_memory.py` (racing line) | On a known bend: outside before, inside at the apex, outside after; never past the half width; straighter than the road. |
| `test_edge_driver.py` | The real car's driver: waits until the road is known; stops when the road is gone; its idea of the car's motion matches the simulated car; drives through the pink board's tight bends. |
| `test_car_race.py` | The race tool without a car: records video, overlay and CSV; SPACE stops the car with the very next command; full left uses the stronger steering command; the real car never drives without the window. |
| `test_race.py` | A 30 s closed-loop race on the oval: at least one lap, no off-track. |

Known gap (marked `xfail`): on the white-board style the road looks like the floor
around it, so the drivable-road map covers the whole view.

## The real car's driver, in the simulator (2026-12-24)

These runs used a car with a 10 cm radius to the right and 18 cm to the left. Speed 25-28%.

| Board | Runs | Result |
|---|---|---|
| Pink board, first lap (16 s) | 12 noise conditions | 12 without leaving the road |
| 6 random boards (24 s) | 1 each | 6 without leaving the road, body at least 0.9 cm from the edges |

**The real car turns wider** (12 / 20 cm, filmed from above, see docs/calibration.md). With those numbers the pink
board does not work: 2 of 4 runs of 9 s stayed on the road (one of those never started), and the body goes over the
lines. The real car has no clean lap yet: it leaves the pink board, and on a white board it drove two
laps but went over the outer line in right bends. See [HANDOFF.md](HANDOFF.md).

## 2. Simulator benchmark

- **Tracks:** oval (white board), snake (dark mat), random tracks 1–10. Fixed seeds, so
  every run sees the same tracks. The random generator is **not** limited: it makes
  bends down to ~6 cm radius, sharper than the real track is expected to be.
- **Each race:** 60 s, the controller sees only camera frames; ground truth only scores.
- **Measures:** laps, best lap, off-track events, share of time waiting at the start.
- **Goal, in this order:** 0 off-track on every track (leaving the track = disqualified),
  then more laps / faster laps.
- **Car variants:** `--steer-deg` (a car that turns worse) and `--max-speed` (slower or
  faster car), because the real car's numbers are still estimates.
- **Comparing changes:** `--save file.json` keeps the results of a run.

## 3. Real videos

No ground truth, so two indirect measures:
- **Track videos** (`data/videos/4–8.mp4`, `2026…mp4`): share of frames with a confident
  line (conf ≥ 0.5). Higher is better; check doubtful cases by eye with
  `tools/eval_perception.py video … --out …` or `tools/overlay_video.py`.
- **Videos without a track** (`demo1`, `demo2`, `starter_…`): any confident frame is a
  false detection. Must stay **0%**.

## 4. The real car (`tools/race_car.py`)

Every run saves `result.json` (laps, lap times, time per state, settings). Courses where the car was filmed from
above were checked frame by frame against `overlay.mp4`, which is how the course 3 problems below were found.

| Course | Runs (3 s or more driving) | Runs with a counted lap | Laps counted | Runs with 3+ laps |
|---|---|---|---|---|
| White board (2026-12-24, older driver) | 9 | 0 | 0 | 0 |
| 1 (2026-12-27) | 3 | 1 | 2 | 0 |
| 2, pink course (2026-12-27) | 49 | 20 | 33 | 4 |
| 3, pink serpentine (2026-12-27, 12-29) | 30 | 5 | 6 | 0 |

Best on course 2: 3 laps in a row, 11.2 / 10.5 / 8.2 s, off the road 0.6% of the time.

**Course 3 changes (2026-12-29) were tested without the simulator**, at the team's choice:
- unit tests for each rule (`tests/test_own_lane.py`, `tests/test_controller.py`, `tests/test_planner.py`);
- **open-loop replays** of the recorded camera frames through perception and the controller, comparing a rule on and
  off. These cannot show where the car would have gone, only what it would have seen and commanded;
- then runs on the car.

From the replays: the tight-bend limit on the dash chain removed the step onto the next lane's line (run
20261229_141836) and cost at most 3 more frames without a line in about 500 on three good runs. Requiring a lock of
4 frames stopped the two wrong "sideways" turns (141144, 141210) and kept the right one (135607).

## Baseline (2026-12-11, commit after the cleanup)

Simulator, 12 tracks: 10 with 0 off-track; random6 2 and random9 4 off-track;
random7 waits at the start (its dashes are too faint to lock on safely).
Track videos ~78% confident; videos without a track 0%.

## Results log

| Date | Change | Off-track (12 tracks) | Clean tracks | Laps | Track videos | No-track videos |
|---|---|---|---|---|---|---|
| 2026-12-11 | Baseline after cleanup | 6 | 10/12 | 49 | 76.7% | 0% |
| 2026-12-11 | Planner + ROAD state + nose rule | 4 | 10/12 | 44 | 76.7% | 0% |
| 2026-12-12 | Start line counts as road; road middle preferred over edge fits | 2 | 10/12 | 47 | 76.7% | 0% |
| 2026-12-12 | Controller: lookahead goal only ahead of the nearest line point (hairpin / S-bend) | 1 | 11/12 | 47 | 76.7% | 0% |
| 2026-12-13 | Learning the car from the camera (speed, turning, response time) | 0 | 12/12 | 52 | 76.7% | 0% |
| 2026-12-13 | Track memory: map after two agreeing laps, bends past the view from the map, grip per stretch | 0 | 12/12 | 57 | 76.7% | 0% |
| 2026-12-13 | Branch racing-line: no fixed speed limit (100%); from lap 3 the lap's racing line (outside - apex - inside) sets where the line ends in view | 0 | 12/12 | 56 | 76.7% | 0% |
| 2026-12-13 | Calibration accepts 3 dashes when the line is very clear (contrast >= 2x, shape >= 0.75): random10 starts at 0.2 s instead of ~18 s (4 -> 6 laps); random6 no longer waits and meets its old start-line exit (1) | 1 | 11/12 | 58 | 76.7% | 0% |

Start-line detection on the real videos (strict: alternating black/white squares, within
35 cm): 7 of ~10,000 frames, some on the real start line, some on red/white curbs.

Other cars (same 12 tracks, car learned during each race):

| Date | Car | Off-track | Clean tracks | Laps |
|---|---|---|---|---|
| 2026-12-11 | turns worse (22 degrees), not learned | 33 | 6/12 | 42 |
| 2026-12-13 | turns worse (22 degrees), learned | 3 | 9/12 | 51 |
| 2026-12-13 | fast (1.8 m/s at 100%), learned | 13 | 8/12 | 58 |

Lap by lap with track memory (60 s): oval 11.7, 10.2, 10.4, 9.4, 8.9, 8.9 s; random1
9.9, 8.9, 8.8, 7.4, 7.4, 7.3, 7.2 s. Lap 1 learns the car, laps 2-3 build and confirm the
map, from lap 4 the car knows what is past its view.

Harder camera (`tools/benchmark.py --realism`: glare, shadows, shake, JPEG 35, more noise;
our own addition, not an assignment requirement - kept as an option, not fixed):

| Date | Effects | Off-track | Clean tracks | Laps |
|---|---|---|---|---|
| 2026-12-13 | each alone (6 quick tracks, 30 s): glare / shake / JPEG 35 + noise | 0 / 1 / 0 | - | - |
| 2026-12-13 | shadows alone, 20% / 30% / 45% darker | 0 / 3 / 10 | - | - |
| 2026-12-13 | all together (shadows 20%), 12 tracks | 12 | 6/12 | 24 (3 tracks never lock on) |

Known weakness: perception's road model does not cope with shadows of 30% or more,
or with all the effects at once. Worth checking on the real track before investing.

Racing line (branch racing-line, random1): at the apex the car is ~4 cm toward the inside
(was ~1 cm); near-car curvature of the line median 1.07 vs 1.58 1/m on the road middle.
Best laps: random1 7.20 -> 6.72 s, random3 7.64 -> 7.08 s, oval 8.88 -> 8.60 s.
Sideways acceleration limit (speed plan): 1.0 m/s2 -> 0 off-track; 1.5 -> 4; 2.0 -> 8 (59 laps).
Kept at 1.0; the grip factor per stretch (track memory) raises it lap by lap where it is safe.

Speed rule (branch racing-line): past the end of the view the planner always assumes the
sharpest bend this car can turn, and must be able to slow down for it within what the
camera sees (response time x speed + braking distance). The track map may only lower the
speed, never raise it (its position error is ~10-20 cm). So the top speed follows from the
view length, the learned response time and the car's real speed: a slow car may use 100%,
a fast one is held back. The racing line keeps 3 cm from the road edge (the car's own
tracking error at speed). Result: 0 off-track, 12/12 clean, 57 laps.

Known limits of the random tracks (not worth tuning for; real tracks are not like this):
- random6: the start line sits in an S-bend, followed by a bend of 8.5 cm radius - sharper
  than the car can turn at all (11 cm). Driven without exits now, but with no margin.
- random4, random7: the dashed line is almost the road's color (contrast 20-45; real
  tracks are white on dark or black on white). random4 waits 28%, random7 never starts.

Other cars with the speed rule (branch racing-line, 12 tracks, car learned during each race):

| Car | Off-track | Note |
|---|---|---|
| normal (1.2 m/s at 100%, 30 degrees) | 0 | 57 laps |
| slow (0.6 m/s at 100%) | 0 | after learning: median command 92%, at 95%+ 42% of the time |
| turns worse (22 degrees) | 8 | main: 4 (same cause, see below) |
| fast (1.8 m/s at 100%) | 48 | main: 13; very fast cars are out of scope |

Why the 22-degree car leaves the track (same on main): the car starts by assuming it
steers 30 degrees, so until it has learned its real steering it turns ~30% less than it
thinks and drifts out of bends. 6 of its 8 exits are in the first lap (6-10 s), before the
steering is learned; main exits at the same places (random2, random8). The extra exits on
the branch are timing luck: on the oval main learned its steering at 5 s and the branch at
12 s, with the same steering seen. The learned value is also sometimes off (random2: 0.08
instead of 0.124 1/m per Wheel %). Fix for the real car, no code needed: measure the car's
steering once (docs/calibration.md), save it as a car profile and race with
--car-profile, so the first lap already uses the right number.
