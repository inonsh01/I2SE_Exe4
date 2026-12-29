# Handover: where the real car stands (2026-12-29)

Start here if you continue the work. Goal: as many laps as possible in one minute without leaving the road, on **any**
track.

## Get it running

```bash
git clone https://github.com/inonsh01/I2SE_Exe4.git
cd I2SE_Exe4
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests          # ~118 tests, ~3 min; one known failure (below)
.venv/bin/python tools/race_sim.py        # a 60 s race in the simulator, no car needed
```

With the car: join its WiFi (no internet there), put it on the road, then:

```bash
.venv/bin/python tools/race_car.py         # the race window: pick course, speed, laps..., then START
.venv/bin/python tools/race_car.py --web   # also watch and drive it from a phone
```

Every setting is in the window's panel, and SPACE stops the run. Every run is saved in
`recordings/race_car_<date>_<time>/`: `raw.mp4`, `overlay.mp4`, `run.csv`, `result.json` (laps, times, settings),
`map.png`. That folder is **not in git**: the videos show people, and this repository is public.

**Course 3 settings** (the best so far):

```bash
.venv/bin/python tools/race_car.py --course 3 --max-speed 20 --bend-hold 1.5 --lane-width 11 --sideways 60 --hold-lock 85
```

## Branches

`main` and `tzoofe-dev` are the same (2026-12-29). Start a new branch from `main`.

## The driver

`tools/race_car.py` is the race driver: `control/perception.py` (dashed line + drivable road), `control/planner.py`
(corridor and racing line), `control/controller.py` (Pure Pursuit and the driving states), `control/start_point.py`
(laps from the start view), `tools/race_panel.py` (the settings panel). `tools/car_race.py` +
`control/edge_driver.py` is a second driver (a map of the road edges + a path search); it was not developed further.

## Results on the real car

| Course | Runs | Runs with a counted lap | Laps counted | Runs with 3+ laps |
|---|---|---|---|---|
| 2, the pink course (2026-12-27) | 49 | 20 | 33 | 4 |
| 3, the pink serpentine (2026-12-27, 12-29) | 30 | 5 | 6 | 0 |

**Course 2 is where it works:** 3 laps in a row by itself (11.2, 10.5, 8.2 s) at 22–25%.

**Course 3 works only sometimes.** Its two lanes run side by side, split only by a thin line, and its U-turns are
about as tight as the car turns. The overhead videos show whole laps of about 12 s, but in most runs the car leaves
the track or moves into the next lane at some point.

## Course 3: what was found and what was built (2026-12-29)

All of it is off by default (course 2 is unchanged) and set in the window or on the command line.

| Problem seen in a run | Setting | What it does |
|---|---|---|
| The camera sees two lanes as one road; the plan swung across both | Lane width 11 cm (`--lane-width`) | The plan never goes wider than the real road |
| After a corner the line finder took the next lane's dashed line | (with Lane width) | Of two lines a lane apart, the one in the car's own lane wins |
| The dash chain stepped across onto the next lane's line where it curves in alongside | (with Lane width) | The chain may not bend tighter than 5 cm |
| In a U-turn the next straight's lines run across the view and pulled the car out | Sideways (`--sideways 60`) | After a lock held 4+ frames, keep turning the bend's way |
| A full-right hold cut the 90° corners over the inside line | Hold lock right 85% (`--hold-lock 85`) | A softer hold on right turns; left stays full |
| The same, when the car is already inside the line | Inside check (`--inside-check 3.5`) | No lock then; tested only in unit tests |
| A 2 s hold after the left U-turn was too long for the next right bend | Bend hold 1 / 1.5 / 2 s | 1.5 s covers every right U-turn seen |

Measured from the recordings (the room turning above the horizon): in a bend hold at 18% the car turns right at
about **110°/s** and left at only about **50°/s**.

## Still open

1. **Course 3's lap counter** sees the start too late or not at all (a 12 s lap was logged as 16.4 s, or not at all).
   The distance and turn estimates drift there; see `control/start_point.py`.
2. **Course 3, the left U-turn** that is followed at once by a right bend: the car's left turn is too slow for it.
   The next idea is to use the course map, which knows that the right bend comes next.
3. **Course 3, the top-left corner and after the start:** the line finder still sometimes sees the other lane's line
   crossing in front of the car.
4. `tests/test_race_car.py::test_laps_without_a_start_line_in_the_simulator` fails, and it already did before the
   course 3 work.
5. **The car did not move at all (2026-12-29 15:00)** even with Remote at 100%, while the camera worked. The code that
   sends the commands did not change. Check the car's battery and the camera module's plug, then test with
   `tools/car_command_test.py` (wheels off the ground).
6. For the assignment: a recorded live demo, and the conclusions document.

## Where things are

| File | What |
|---|---|
| `tools/race_car.py` | The race driver and its window |
| `tools/race_panel.py` | The window's settings panel |
| `control/perception.py` | The dashed line and the drivable road |
| `control/planner.py` | Corridor, racing line, speed |
| `control/controller.py` | Steering and speed, driving states, bend hold, sideways |
| `control/start_point.py` | Laps: recognising the start view |
| `control/course_map.py` | Course maps traced from photos (`courses/`) |
| `control/real_car.py` | Every measured number of the car |
| `webapp/` | The phone web app |
| `sim/` | The simulator |
| [calibration.md](calibration.md) | All measurements and how they were made |
| [testing.md](testing.md) | Tests and simulator results |
