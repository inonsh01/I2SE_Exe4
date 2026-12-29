# 🏎️ The Amazing Race – a toy RC car that drives itself

**A mini RC car races laps on its own, seeing the track only through a 3 cm-high WiFi camera.**
A laptop receives the video, finds the line and the road edges, plans a path the car can
really turn, and sends steering and speed back about 25 times a second. No sensors, no
hardware changes, no human in the loop. A phone can watch, start and stop it.

![The real car driving the pink course by itself, from the start](docs/media/one_lap.gif)

*The car's own camera, driving by itself from a standing start. Yellow: the line it follows. Red: the road edges it
sees. Wheel / Speed: the commands it sends. ([MP4](docs/media/one_lap.mp4); cropped to the board.)*

| | |
|---|---|
| 🏁 **3 laps in a row, by itself** | 11.2 → 10.5 → 8.2 s on the pink course (it gets faster as it learns) |
| ⏱️ **Best lap** | about 8 s for a 2.5 m lap |
| 🎯 **On the dashed line** | 99% of the time in the cleanest run (2 laps) |
| 🧪 **Simulator** | 12 generated tracks, 0 off-track, 57 laps in total (one 60 s race each) |
| ✅ **Tests** | about 120 unit and closed-loop tests |

*Course assignment Ex4 – Introduction to Software Engineering.*

---

## The track and the car

| The pink course (course 2) | The same course as the car's code sees it |
|---|---|
| ![The pink board with its dashed center line](docs/media/board.jpg) | ![Course map: the road middle, the racing line and the start](docs/media/course_map.png) |

A 70 × 100 cm board, a 2.5 m lap, an 11–12 cm wide road and bends down to a 5 cm radius. The car is the lecturer's
shared car: 4 cm between the axles, a camera 3 cm above the floor looking 2–3° up, and a video delay of about 0.16 s.
All measurements and how they were made: [docs/calibration.md](docs/calibration.md).

## How it works

```mermaid
flowchart LR
    CAM[Car camera<br/>WiFi video] --> PER[Perception<br/>dashed line + drivable road]
    PER --> PLAN[Planner<br/>corridor, racing line, speed]
    PLAN --> CTRL[Controller<br/>Pure Pursuit + recovery states]
    CTRL --> CMD[Wheel % / Speed %<br/>UDP to the car]
    CMD --> CAR((Car))
    CAR --> CAM
    CTRL -.-> LEARN[Learns the car<br/>speed, turning, delay]
    LEARN -.-> PLAN
    PER -.-> LAP[Lap counter<br/>start view + turning]
    SIM[Simulator<br/>same camera, same car] -.->|replaces car + camera| PER
    CTRL -.-> WEB[Phone web app<br/>live view, Start/Stop, E-stop]
```

1. **Perception** finds the dashed center line by contrast, chained dash to dash so it can bend any way, and maps the
   drivable road. It learns each track's colors at the start, so nothing is hard-coded.
2. **The road edges are the walls.** Crossing the dashed line is allowed; leaving the road is not.
3. **The planner** fits a racing line inside the road (outside → apex → outside) that the car can actually turn, and
   sets the speed so it can always brake in time, including for a bend just past the end of the view.
4. **The controller** steers with Pure Pursuit and switches between states: waiting for a confident line, following
   it, following the middle of the road when the line is lost, and recovering when off the road.
5. **Learning:** while driving, the car measures itself from how the floor moves: its real speed, turning radius
   and delay. From lap 2 it also learns the track.
6. **Simulation first:** everything was developed in our own FPV simulator (same camera model, same car), then
   moved to the real car.

## Challenges and how we solved them

| Challenge | What we did |
|---|---|
| **The car turns very differently each way:** about 11–13 cm radius to the right but 18–24 cm to the left | Measured it from the car's own video, then gave each side its own steering strength (left at the maximum the car takes, right at the level that turns tightest, ~10 cm). The planner plans each side with its own limit. |
| **Only a camera:** no speed sensor, no IMU | Speed and turning are measured from how the floor and the room move in the image (`control/car_model.py`, `control/background_turn.py`). |
| **A low camera and a delay:** the dashed line leaves the view inside sharp corners, and commands act ~0.23 s late | Plans for the delay, slows before sharp bends, and when the line is lost mid-bend keeps turning the way the bend goes instead of guessing. |
| **No start line on most courses** | The car remembers what it saw where it started. A lap ends where the view matches again *and* it has turned once around (`control/start_point.py`). |
| **Safety with a shared car** | Hold-to-drive, an emergency stop on every phone, auto-stop when the video is late or the phone goes quiet, and the car stops by itself when commands stop. |
| **Testing without the car** | A simulator with the measured camera and car, photo-traced copies of the real courses, and a benchmark that scores laps and off-tracks. |

## Quick Start

```bash
pip install -r requirements.txt
python -m pytest tests                    # unit + closed-loop tests (~3 min)
python tools/race_sim.py                  # a 60 s autonomous race in the simulator
python -m webapp.server                   # the same race from your phone (open the printed address)
```

**The real car.** Join the car's WiFi first (it has no internet). There are two drivers:

```bash
# race_car.py: the main race driver. One command; everything else is set in its window
python tools/race_car.py                                   # pick the course, speed, laps... then START
python tools/race_car.py --web                             # also watch and control it from a phone

# car_race.py: the second driver, built on a map of the road edges and a path search
python tools/car_race.py                                   # one minute, SPACE = start / emergency stop
python tools/car_race.py --sim                             # try it on the simulated pink board
```

The race window shows the camera with the line it follows and a lap clock, and a settings panel: course,
direction, speed cap, laps, start by button or by holding G, bend hold and turn-in, the course 3 settings (lane
width, sideways, hold lock, inside check), then START / STOP /
NEW RUN (a fresh recording with the same settings), Remote and Quit. Settings lock while the car drives.

<table><tr>
<td width="290"><img src="docs/media/web_app.png" width="270" alt="The phone web app during a race: live camera with the guide line, laps, lap times, Wheel and Speed, Stop"></td>
<td>

**The phone web app** (`--web`): join the car's WiFi and open the printed address. The phone shows

- the live camera with the dashed line it follows (yellow) and the planned line, and the race clock
- the laps, the lap being driven and the best lap
- the Wheel % and Speed % the car is being sent
- Start / Stop, a manual mode for testing, and an **emergency stop** that works from every phone
- statistics: time per state, off-tracks, how tight the car turns

One phone drives at a time; the others can watch. If the phone goes quiet for a second, the car stops.

*Here: the real car on the pink course, 2 laps done (11.2 s and 10.5 s), the third on its way.
The room above the board is blacked out.*

</td>
</tr></table>

Every run is recorded under `recordings/`: the camera video, an overlay video and a CSV of
`time, frame, wheel, speed, state, ...`. That folder is kept out of git because the videos show people.

More tools:

```bash
python tools/benchmark.py --quick                          # simulator benchmark, 6 tracks
python tools/overlay_video.py data/videos/5.mp4 --show     # the yellow line + Wheel/Speed on a recorded video
python tools/car_drive_test.py --right                     # measure the car's turning (no tape measure needed)
python tools/sim_drive.py                                  # drive the simulator yourself (W/A/S/D)
```

## Results

**Most of the successful runs were on course 2** (the pink course below). All the results in this table are from it.

**Real car** (pink course, 2026-12-27; speed 22–25%):

| What | Result |
|---|---|
| Before the stronger right steering | 0 laps in 6 runs: it went off at the first sharp right bend |
| After | 3 laps (13.1, 9.4, 8.9 s) in the next good run |
| Best run | 3 laps in a row by itself: 11.2, 10.5, 8.2 s, off the road 0.6% of the time |
| Cleanest run | 2 laps (15.1, 14.1 s), on the dashed line 99% of the time |
| Runs with 3 or more laps | 4 |

**Course 3** (the pink serpentine, 2026-12-29; speed 20%) is much harder: two lanes side by side, separated only by
a thin line, with U-turns about as tight as the car can turn. The car drove whole laps there (about 12 s each), but
in most runs it left the track or moved into the next lane at some point. The run settings for it (lane width,
bend hold, sideways, hold lock) are in the race window.

**Simulator:** 12 generated tracks (bends down to a 6 cm radius) and photo-traced copies of the real courses. On the
generated tracks: 0 off-track on all 12, 57 laps in total in one 60 s race each. Full log: [docs/testing.md](docs/testing.md).

## Known limitations

- **The sharpest right corner is at the edge of what the car can turn.** It sometimes turns in a little late and
  runs wide, mostly the first time it meets that corner.
- **Course 3 works only sometimes.** On its U-turns and where the two lanes run close together, the car can lose
  its line or follow the other lane's dashed line. Its lap counter also recognises the start too late there.
- **A floor that looks like the board** (for example light tiles) can be taken for road, which confuses the steering
  in corners. A plain, different-looking floor works best.
- **Below about 20% speed the car barely moves**, so there is little room to go slower in tight bends.
- Not in scope: driving in reverse, obstacles, other cars on the track.

## Goals of the assignment

| Level | Criterion | Status |
|---|---|---|
| Pass | One full lap in under 1 minute without leaving the track | ✅ |
| Race goal | As many laps as possible in 1 minute | 3 laps in about 30 s; working on the speed |
| Prerequisite 1 | Overlay on the real FPV video: the line (yellow) + Wheel % and Speed % | ✅ |
| Prerequisite 2 | A simulator close to the real car, driven by our controller | ✅ |

*Leaving the track* means crossing the outer edges; crossing the dashed line is allowed. **Wheel %**: 0–100,
50 = straight, above 50 = right. **Speed %**: 0–100, forward. Full requirements: [docs/SRS.md](docs/SRS.md).

## Roadmap

**Done**

| # | Task | Where |
|---|---|---|
| 1 | Problem, scope and requirements | this README, [SRS](docs/SRS.md) (v1.0, with the status of every requirement) |
| 2 | Review of existing simulators | [simulator review](docs/research/simulator-review.md) |
| 3 | Our own FPV simulator, matched to the measured car and camera | `sim/` |
| 4 | Autonomous driving in the simulator: perception, planner, controller | `control/`, `tools/race_sim.py` |
| 5 | Overlay on real FPV video: the line (yellow) + Wheel % / Speed % | `tools/overlay_video.py` |
| 6 | Benchmark and testing strategy, ~120 tests | [testing](docs/testing.md), `tests/`, `tools/benchmark.py` |
| 7 | The real car: measured, then driving by itself (3 laps in a row on the pink course) | `tools/race_car.py`, [calibration](docs/calibration.md) |
| 8 | Races recorded: camera video, overlay video, CSV | `recordings/` (not in git: the videos show people) |
| 9 | Race window with a settings panel, and a phone web app | `tools/race_panel.py`, `webapp/` |
| 10 | Course 3: keep to the car's own lane, bend hold 1–2 s, softer right hold, sideways lines | `control/`, [handover](docs/HANDOFF.md) |

**Next**

| # | Task | Why |
|---|---|---|
| 11 | Course 3: count its laps reliably | its lap counter sees the start too late or not at all |
| 12 | Course 3: the left U-turn followed at once by a right bend, from the course map | the car turns left at about half its right rate |
| 13 | Turn in on time at the sharpest right corners | the car still runs wide there sometimes, mostly the first time it meets the corner |
| 14 | Faster than 25% | every clean run so far was at 22–25% |
| 15 | Recorded live demo in class, and the conclusions | assignment |

## Repository structure

```
├── car/          connection to the real car: video in, commands out
├── control/      perception, planner, controller, car learning, lap counting (shared by simulator and car)
├── sim/          our FPV simulator: tracks, camera, car
├── tools/        race drivers, simulator races, benchmark, overlay, car measurements
├── webapp/       the phone web app
├── courses/      photos and maps of the real courses
├── tests/        unit and closed-loop tests
└── docs/
    ├── SRS.md            requirements
    ├── calibration.md    every measurement of the car and camera
    ├── testing.md        testing strategy and simulator results
    ├── HANDOFF.md        where the real car stands, for whoever continues
    ├── research/         racing strategies, simulator review
    └── media/            the pictures and video on this page
```

## Team and credits

- [@inonsh01](https://github.com/inonsh01) and [@tzoofe](https://github.com/tzoofe)
- Assignment starter code (car connection): [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master)
- Background research: [racing strategies](docs/research/racing-strategies.md) ·
  [simulator review](docs/research/simulator-review.md)

Continuing the work on the real car? Start with [docs/HANDOFF.md](docs/HANDOFF.md).
