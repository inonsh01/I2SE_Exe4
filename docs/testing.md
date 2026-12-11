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
| `test_perception.py` | Simulator frames vs ground truth: finds the dashed line within 2 cm (15 cm ahead); the drivable-road map covers the road and not beyond its edges; no line on an empty floor. |
| `test_race.py` | A 30 s closed-loop race on the oval: at least one lap, no off-track. |

Known gap (marked `xfail`): on the white-board style the road looks like the floor
around it, so the drivable-road map covers the whole view.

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

## Baseline (2026-12-11, commit after the cleanup)

Simulator, 12 tracks: 10 with 0 off-track; random6 2 and random9 4 off-track;
random7 waits at the start (its dashes are too faint to lock on safely).
Track videos ~78% confident; videos without a track 0%.
