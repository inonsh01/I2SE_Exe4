# 🏎️ The Amazing Race – Autonomous FPV RC Car

> Real-time autonomous control of a mini RC car from its own FPV camera feed.
> Course assignment **Ex4 – Introduction to Software Engineering**.

---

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

1. **Reference line**: detect the dashed center line by contrast and pattern
   (any color) and fit a smooth curve through it. At the start of each run,
   learn the current track's look automatically – no hard-coded colors.
2. **Racing line**: on straights, follow the reference line. In corners, cut
   toward the inside (outside, apex, outside), always staying inside the track edges.
3. **Steering**: Pure Pursuit, which steers toward a point a set distance ahead
   on the target path. The lookahead distance adapts to how sharp the corner is.
4. **Speed**: fast on straights, slower before and in sharp corners.
5. **Lap memory**: on lap 1, learn the track as a sequence of segments
   (straight, left, right). On later laps, brake earlier and accelerate harder
   because we know what comes next.
6. **Recovery**: if the line is lost, slow down and keep the last heading. If
   the car is off the track, crawl forward while turning back toward the road.
7. **Simulation first**: develop and tune everything in our own simulator,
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

Autonomous race in the simulator (perception + controller, no human in the loop):

```bash
python tools/race_sim.py                                     # 60 s race with a window
python tools/race_sim.py --benchmark                         # all track styles, summary table
python tools/race_sim.py --benchmark --oracle                # controller alone, with perfect perception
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
│   ├── benchmark.md       ← training mechanism & benchmark
│   ├── testing.md         ← testing strategy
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
| 7 | Training mechanism & benchmark (sim + real videos) | ⬜ |
| 8 | Testing strategy | ⬜ |
| 9 | Races + recordings (video, overlay video, CSV) | ⬜ |
| 10 | Recorded live demo in class | ⬜ |
| 11 | Conclusions | ⬜ |

## 9. Resources

- Assignment starter code (car connection): [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master)
- Real FPV videos: provided in the course's shared Drive folder
