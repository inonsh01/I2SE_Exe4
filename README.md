# 🏎️ The Amazing Race – Autonomous FPV RC Car

> Real-time autonomous control of a mini RC car from its own FPV camera feed.
> Course assignment **Ex4 – Introduction to Software Engineering**.

---

**Continuing the work on the real car? Start with [docs/HANDOFF.md](docs/HANDOFF.md).**

### The real car driving by itself

![The real car driving the pink course by itself, from the start](docs/media/one_lap.gif)

The car on the pink course (course 2), driving on its own from a standing start, as its
camera saw it: 10.6 s at up to 35% speed, through the corners and back to the start
straight (filmed 2026-12-27; the picture is cropped to the board). Yellow: the line the car
follows. Red: the road edges it sees. Wheel / Speed: the commands sent to the car.
[Video (MP4)](docs/media/one_lap.mp4)

## 1. Problem Statement

A small RC car carries a WiFi FPV camera on its roof and streams live video of
the track in front of it. Our computer receives that video, decides **where to
steer and how fast to drive**, and sends the commands back to the car, with
**no human in the loop**.

The track is a flat surface with a **dashed center line** and visible **outer
edges**. Its look changes between races: the course videos already show a dark
mat with white dashes and red-white curbs, and a white board with black dashes
and black edge lines. The system must adapt to **any** such track.

**The challenge:** drive as many laps as possible in **1 minute** without
leaving the track.

## 2. Goals & Success Criteria

| Level | Criterion |
|---|---|
| ✅ **Pass (minimum)** | One full lap on the given track in **under 1 minute**, without leaving the track |
| 🏆 **Race goal** | **Maximum number of laps** in 1 minute, without leaving the track |
| 🎯 **Prerequisite 1** | Real-time overlay on a real FPV video: lane center line (yellow) + **Wheel %** and **Speed %** |
| 🎯 **Prerequisite 2** | A simulation close to the real car and video, with our controller driving it autonomously |

**Definitions**
- *Leaving the track* = crossing the track's outer edges (curbs, solid edge lines, etc.).
  Crossing the dashed center line is allowed.
- **Wheel %**: 0–100, where **50% = straight**, above 50 = right, below 50 = left.
- **Speed %**: 0–100, forward only.

## 3. Scope

### In scope
- **Perception**: detect the dashed center line and the track edges from the camera.
- **Control**: compute Wheel % and Speed % for every frame in real time.
- **Simulator**: an FPV car simulator that looks and behaves like the real car and track.
- **Overlay**: draw the detected line and the commands on the video.
- **Logging**: for every run, record the original video, the overlay video and a
  CSV of `time, frame, wheel, speed` at the original frame rate.
- **Web app**: a simple smartphone-friendly web page to watch and start or stop a run.
- **Documentation**: SRS, simulator review, benchmark, testing strategy, results.

### Out of scope (for now)
- Any hardware change to the car (it is the lecturer's shared car).
- Driving in reverse (the assignment does not require it; may be added later).
- Obstacles on the track (the design leaves room for this later).
- Racing against other cars on the track at the same time.

## 4. Constraints

- **Fixed, shared hardware**: same car for all teams; we only get the camera
  feed and send steering and throttle commands. No extra sensors.
- **Camera only**: no speed sensor and no IMU, so everything is inferred from
  the image.
- **Track may change** between races: layout, colors and style (it stays the
  same within one race).
- **Real time**: commands are sent about 20 times per second over WiFi, so
  processing must keep up and latency matters.
- **KISS & fun**: setup and usage must be simple enough for any student,
  not only CS students.

## 5. Approach (in short)

1. **Guide line**: the dashed center line, detected by contrast and color and
   chained dash to dash, so it can bend any way. At the start of each run the
   car learns the current track's look – no hard-coded colors.
2. **The road edges are the walls**: perception also maps the drivable road.
   Crossing the dashed line is allowed; leaving the road is not.
3. **Racing line**: inside the road, straighten the guide line like an elastic
   band (outside, apex, outside), within what the car can turn.
4. **Speed**: look along everything the car sees; brake early enough for every
   bend, and for a sharp bend just past the end of the view.
5. **Steering**: Pure Pursuit on the racing line.
6. **Learning**: race to race the car learns itself (real speed, turning
   radius, latency); lap to lap it learns the track and raises the speed only
   where the last lap was clean.
7. **Recovery**: wait for a confident line before moving; if the line is lost but
   the road is seen, drive slowly on the middle of the road; if both are lost,
   slow down; if off the track, crawl forward turning the way the track went.
8. **Simulation first**: develop and tune everything in our own simulator,
   then adapt to the real car.

Background research: [racing strategies](docs/research/racing-strategies.md) ·
[simulator review](docs/research/simulator-review.md)

## 6. Quick Start

```bash
pip install -r requirements.txt
python tools/sim_drive.py                                    # drive the simulator with the keyboard
python tools/sim_drive.py --track snake --style dark_mat     # another track
python tools/sim_drive.py --mode gt-pilot --style random     # demo autopilot on a random track
```

Race from your phone (web app, nothing to install on the phone):

```bash
python -m webapp.server                                      # simulator race, prints the address to open
python -m webapp.server --track snake                        # start on another track (or pick it on the page)
```

Open the printed address on a phone on the same WiFi (or `http://localhost:8000` on this
computer): live video with the guide line, Start / Stop, an always-visible emergency
stop, Wheel % / Speed %, laps and lap times, and a manual mode for calibration. A race
stops by itself after 60 s and is recorded under `recordings/`.

Autonomous race in the simulator (perception + controller, no human in the loop):

```bash
python tools/race_sim.py                                     # 60 s race with a window
python tools/race_sim.py --oracle                            # controller alone, with perfect perception
python tools/race_sim.py --car-profile recordings/car.json   # learn the car, keep it for the next race

# The real car (join its WiFi first). SPACE = start / emergency stop, Q = quit
python tools/car_race.py                                     # one minute, live view, recorded
python tools/car_race.py --no-drive                          # only look: sends nothing to the car
python tools/car_race.py --sim                               # try it on the simulated pink board
```

Tests and benchmark ([testing strategy](docs/testing.md)):

```bash
python -m pytest tests                                       # unit tests (~30 s)
python tools/benchmark.py --quick                            # 6 tracks, a few minutes
python tools/benchmark.py                                    # 12 tracks + real videos, one table
```

Overlay on a recorded FPV video (yellow line + Wheel/Speed, saved with the original and a CSV under `recordings/`):

```bash
python tools/overlay_video.py data/videos/5.mp4 --show
```

Keys: `A`/`D` steer · `W`/`S` faster/slower · `C` center · `SPACE` stop · `R` reset · `Q` quit.
Add `--record <folder>` to save the raw video, HUD video and CSV.

## 7. Repository Structure

> Planned layout. Folders are added as the work progresses.

```
I2SE_Exe4/
├── README.md              ← you are here
├── docs/
│   ├── SRS.md             ← Software Requirements Specification
│   ├── research/          ← racing strategies, simulator review
│   ├── testing.md         ← testing strategy & benchmark
│   └── results.md         ← final conclusions
├── sim/                   ← our FPV "Mat Simulator"
├── control/               ← perception + control loop (shared by sim and car)
├── car/                   ← real car connection (video in, commands out)
├── webapp/                ← smartphone web app
├── tools/                 ← overlay on recorded videos, CSV export, etc.
├── tests/
└── recordings/            ← race videos, overlay videos and CSV logs
```

## 8. Roadmap

| # | Task | Status |
|---|---|---|
| 1 | Repository + README: problem and scope | 🟡 in progress |
| 2 | [SRS document](docs/SRS.md) | 🟡 draft |
| 3 | [Technical review of related simulations](docs/research/simulator-review.md) | 🟡 draft |
| 4 | Find or build the simulation | 🟡 first version in `sim/` (calibration pending) |
| 5 | Control loop in simulation | 🟡 first version (`control/controller.py`, `tools/race_sim.py`) |
| 6 | Overlay on real FPV video (lane center + Wheel/Speed) | 🟡 first version (`tools/overlay_video.py`) |
| 7 | Training mechanism & benchmark (sim + real videos) | 🟡 benchmark done; learning planned (SRS 3.7) |
| 8 | [Testing strategy](docs/testing.md) | 🟡 unit tests + benchmark (`tests/`, `tools/benchmark.py`) |
| 9 | Races + recordings (video, overlay video, CSV) | ⬜ |
| 10 | Recorded live demo in class | ⬜ |
| 11 | Conclusions | ⬜ |

## 9. Resources

- Assignment starter code (car connection): [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master)
- Real FPV videos: provided in the course's shared Drive folder
