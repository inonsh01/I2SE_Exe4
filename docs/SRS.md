# Software Requirements Specification (SRS)
## The Amazing Race – Autonomous FPV RC Car

Version 1.0 (2026-12-29; status of every requirement in 3.9) · Structure based on [Hebrew Wikipedia – SRS](https://he.wikipedia.org/wiki/SRS) (IEEE 830 style)

---

## 1. Purpose

Specifies the requirements for a system that drives a mini FPV RC car
autonomously around a printed track, using only the car's camera feed. This
document is the agreed basis for design, implementation, testing and acceptance.

### 1.1 Definitions
| Term | Meaning |
|---|---|
| **Reference line** | The dashed center line of the road (any color), as detected |
| **Track edges** | The outer boundaries of the road (curbs, solid lines, or road/background border); crossing them = leaving the track |
| **Track style** | The visual look of a track: road, line and edge colors, materials, layout |
| **Wheel %** | Steering 0–100; **50 = straight**, >50 right, <50 left |
| **Speed %** | Throttle 0–100, forward only; 0 = stop |
| **Perception** | Translates a frame into track data (the **track state**) |
| **Confidence** | 0–1, how sure perception is about a result |
| **Lap memory** | Ordered list of track segments learned on lap 1 |
| **Frame source / command sink** | Where frames come from / commands go: real car, simulator, or video file |
| **P0 / P1 / P2** | Priority: critical / needed to compete well / nice to have |
| **Course** | A known track, with a map traced from a photo (`courses/`); course 0 = unknown track |
| **Bend hold** | Keeping the wheel locked into a bend for a short time after the line is lost there |

### 1.2 Background
Course assignment Ex4. All teams use the lecturer's shared WiFi FPV RC car.
Winner = most laps in 1 minute without leaving the track. To receive a car, a
team must first show (a) a real-time overlay of the lane center and commands on
a real FPV video and (b) autonomous driving in a realistic simulation.

### 1.3 System overview
Each frame (from car, video or simulator) is translated into track data
(perception), turned into Wheel % and Speed % (control), sent to the car or
simulator, shown as an overlay and logged.

**Perception first:** a perfect controller cannot fix a wrong line, so
perception has the strictest requirements and the most tests, and is built first.

**Any track:** the course videos already show two very different tracks
(dark mat with white dashes and red-white curbs; white board with black dashes
and black edge lines). The system must not be built for specific tracks: it
adapts to any track that has a dashed center line and visible edges.

**Autonomous racing, manual driving available:** the goal is that during a race
the car drives fully autonomously – the human only starts, stops or triggers the
emergency stop. Separately, the system offers a general manual driving mode,
intended mainly for development and calibration (recording videos, measuring
turning radius, speed and latency).

### 1.4 References
Assignment Ex4 · Starter code [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master) ·
[README](../README.md) · [Racing strategies](research/racing-strategies.md) · [Simulator review](research/simulator-review.md) · IEEE 830 / ISO 29148

---

## 2. Overall Description

### 2.1 Product perspective

```
 Frame source ──frames──▶ Perception ──track state──▶ Control ──wheel, speed──▶ Command sink
 (car/video/sim)                  └──────── Overlay · Logger · Web app ◀────────┘   (car/sim/none)
```

The car, the simulator and video files all implement the same frame-source and
command-sink interfaces, so perception and control never know which one is in use.

| Interface | Details |
|---|---|
| User | Laptop race window: live overlay + a settings panel (course, direction, speed cap, laps, start mode, course 3 settings; START / STOP / NEW RUN, Remote, Quit); smartphone web app (start / stop / emergency stop, live overlay); one CLI command to start |
| Hardware | Lecturer's FPV car (no extra sensors); laptop with WiFi, no GPU; smartphone |
| Software | Python 3.10+, OpenCV, NumPy; Windows / macOS / Linux |
| Car video | RTSP `rtsp://172.16.11.1/live/ch00_1`, processed at 640×360, newest frame only |
| Car commands | UDP `172.16.11.1:23458`, 16-byte packet, ~20 Hz heartbeat, XOR checksum (bytes 9–11) |
| Wheel → byte | `0x40 + wheel/100 × 0x80` (range `0x40`–`0xC0`, 50% → `0x80`) |
| Speed → byte | `0x80 + speed/100 × (max_forward − 0x80)`; `max_forward` from calibration |

### 2.2 Product functions
1. Translate each frame into track data (line, edges, curvature, on/off track, start line, confidence).
2. Compute steering and speed in real time along a racing line.
3. Recover when the line is lost or the car leaves the track.
4. Learn the track on lap 1, drive faster on later laps.
5. Simulate the car and track realistically.
6. Show the overlay; record video, overlay video and CSV.
7. Operate a race from a phone.
8. Benchmark perception and driving automatically.
9. Drive the car manually (mainly for development and calibration).

### 2.3 Users
| User | Needs |
|---|---|
| Team | Develop, tune and test in simulation and on recorded videos |
| Race operator (any student) | Start / stop a race from a phone; no programming knowledge |
| Course staff | Overlay, CSV logs, documentation, live demo |

### 2.4 Constraints, assumptions, dependencies
- **Constraints:** fixed shared hardware, no added sensors · camera is the only
  sensor · track may change between races: layout, colors and style · KISS
  (`pip install` + one command) · forward driving only.
- **Assumptions:** the track is flat, has a dashed center line that contrasts
  with the road, and visible outer edges; everything else (colors, materials,
  layout, start-line marking) may vary · indoor lighting that may vary · one car
  on the track at a time.
- **Dependencies:** car protocol as in the starter code · course-provided real FPV videos.

---

## 3. Specific Requirements

### 3.1 Perception (image → data) ⭐ highest priority
| ID | Requirement | P |
|---|---|---|
| FR-P1 | Detect the dashed center-line segments in every frame, **whatever their color** (bright on dark or dark on bright). | P0 |
| FR-P2 | Fit one smooth reference line through the segments, filling the gaps. | P0 |
| FR-P3 | Detect the left and right track edges when visible, whatever their form (curbs, solid lines, road/background border). | P0 |
| FR-P4 | Decide whether road is visible at all (on / off track). | P0 |
| FR-P5 | Ignore everything above the horizon. | P0 |
| FR-P6 | Never confuse edge stripes or other marks with the center line. | P0 |
| FR-P14 | **Track-agnostic**: no hard-coded colors. At the start of a run, learn the current track's style automatically from the first frames (road, line and edge appearance); an optional per-track profile in the config may override it. | P0 |
| FR-P15 | Validate perception on every known track style and on simulated tracks with random colors and layouts. | P1 |
| FR-P7 | Keep a stable line when dashes are missing, blurred or partly hidden; no frame-to-frame jumps. | P0 |
| FR-P8 | Tolerate lighting changes, reflections, motion blur and compression artifacts. | P0 |
| FR-P9 | Output a **track state** per frame: line points, lateral offset, heading angle, curvature ahead, edge positions, road-visible flag, start-line flag – **each with a confidence 0–1**. | P0 |
| FR-P10 | Identical code for car, video and simulator. | P0 |
| FR-P11 | Estimate curvature ahead (straight / left / right, how sharp). | P1 |
| FR-P12 | Detect the checkered start/finish line (black/white squares that alternate); it counts as road. | P1 |
| FR-P13 | Fall back to edges when the center line is unreliable, and vice versa. | P1 |
| FR-P16 | When the road's width is known and two dashed lines a lane apart are in view (lanes side by side), take the one in the car's own lane; the dash chain must not bend tighter than any road does. | P1 |

### 3.2 Control
| ID | Requirement | P |
|---|---|---|
| FR-C1 | Compute Wheel % and Speed % for every frame. | P0 |
| FR-C2 | Slow down before and in sharp corners; slow down when confidence is low. | P0 |
| FR-C3 | Recover from a lost line or leaving the track, forward only (states in 3.7). | P0 |
| FR-C4 | All tuning parameters in one config file. | P0 |
| FR-C5 | Racing line: cut toward the inside of corners, staying inside the edges with a margin. | P1 |
| FR-C6 | Lap memory (`control/track_memory.py`): learn the track from the car's own motion; the checkered start line starts every lap; the map is trusted only after two laps of the same length (a false start line mid-lap is ignored); bends past the view come from the map; every stretch keeps a grip factor (up after a clean pass, down after trouble); a bend that does not match the map -> drive without it until the next start line. | P1 |
| FR-C8 | When the road's real width is given, the planned corridor never goes past it, even where the camera sees two lanes as one road. | P1 |
| FR-C9 | When the line is lost in a bend, keep turning that way for a set time (bend hold), with a configurable strength per side; keep turning when the lines ahead run across the view against the bend. | P1 |
| FR-C7 | Learn the car (speed per Speed %, turning radius, steering trim, response time) from the camera while driving (ego-motion in the bird's-eye view); keep it between races (`--car-profile`). | P1 |

### 3.3 Simulator
| ID | Requirement | P |
|---|---|---|
| FR-S1 | Render FPV frames from a top-down mat image with a virtual camera matching the real one (height, pitch, FOV). | P0 |
| FR-S2 | Car-like (kinematic bicycle) motion driven by Wheel % and Speed %. | P0 |
| FR-S3 | Configurable latency, max speed, turning radius, frame rate, resolution. | P0 |
| FR-S4 | New track = any top-down track image + small config file. | P0 |
| FR-S8 | Generate synthetic tracks with random layouts and colors, for robustness testing of FR-P14. | P1 |
| FR-S5 | Ground truth: pose, distance from line, on/off track, laps, lap times. | P0 |
| FR-S6 | Realism effects: blur, brightness, noise, compression, shake. | P1 |
| FR-S7 | Extension point for obstacles. | P2 |

### 3.4 Car interface, overlay, recordings, web app, benchmark, modes
| ID | Requirement | P |
|---|---|---|
| FR-R1 | Read the car's RTSP video (newest frame) and send UDP commands at ~20 Hz (2.1). | P0 |
| FR-R2 | On exit, error or lost video: stop and center. | P0 |
| FR-O1 | Overlay: reference line in **yellow** + `Wheel: NN%` / `Speed: NN%`, on recorded and live video. | P0 |
| FR-O2 | Optional debug layers (dashes, edges, target path, state, confidence). | P1 |
| FR-L1 | Every run saves, in its own time-stamped folder under `recordings/`: original video, overlay video, and CSV `time,frame,wheel,speed` with one row per original frame. | P0 |
| FR-W1 | Smartphone web page (no install): start, stop, always-visible **emergency stop**. | P0 |
| FR-W2 | Web page shows live overlay, Wheel %, Speed %, laps, lap time. | P1 |
| FR-B1 | Simulator benchmark: laps in 60 s, lap times, off-track count, mean/max distance from line. | P0 |
| FR-B2 | Perception benchmark on labeled real frames (3.5). | P0 |
| FR-A1 | **Race mode is fully autonomous**: from start to stop, all steering and speed commands come from the controller; the human only starts, stops or triggers the emergency stop. | P0 |
| FR-M1 | **Manual mode**: drive the car (or the simulator) from the keyboard, based on the starter code, mainly for development and calibration. | P1 |
| FR-U1 | **One command** starts the race program; all race settings are chosen in its window and lock while the car drives; each run saves the settings it used. | P1 |
| FR-M2 | Manual runs are recorded in the same format as autonomous runs (video, overlay video, CSV), so they can be used for calibration and testing. | P1 |

### 3.5 Performance requirements
> Initial targets; to be revised after measuring real videos and the real car.

| ID | Requirement |
|---|---|
| NFR-A1 ⭐ | Detected line within **3% of image width** of the true line (bottom third of frame) in **≥ 95%** of labeled frames – **for each known track style separately**. |
| NFR-A2 ⭐ | Line detected in **≥ 98%** of frames where it is visible; false detections **≤ 1%**. |
| NFR-A3 ⭐ | On/off-track decision correct in **≥ 99%** of frames; low confidence ⇒ clearly higher error. |
| NFR-T1 | Perception + control **≤ 30 ms/frame** on a laptop CPU; frame → command **≤ 50 ms**; no growing delay. |
| NFR-G1 | **Pass:** 1 lap < 60 s, 0 off-track. **Goal:** max laps in 60 s, laps 2+ faster than lap 1. |

### 3.6 Software system attributes
| Attribute | Requirement |
|---|---|
| Reliability | Our code stops giving commands (WiFi up) ⇒ stop + center within 0.5 s. WiFi lost or the program dies ⇒ the car stops by itself after ~1 s (measured 2026-12-23; cannot be shortened from the laptop); a full race needs no manual intervention. |
| Availability | Emergency stop works in any state; ready to race within 1 min of connecting. |
| Security | Web app on the local network only; one controller commands the car at a time. |
| Maintainability | Separate modules with clear interfaces (3.7); automated tests for perception and control; no magic numbers. |
| Portability / KISS | Windows / macOS / Linux, CPU only; `pip install -r requirements.txt`; a non-CS student runs the sim demo within 10 min. |

### 3.7 Functional partitioning & control description

**Modules:** `car/` (RTSP in, UDP out) · `sim/` (simulator + ground truth) ·
`control/` (perception, track memory, planner, controller) · `tools/` (overlay,
recording, benchmark) · `webapp/`.

**Responsibilities (one question per component):**
| Component | Question it answers | In → Out |
|---|---|---|
| Connection (`sim/` or `car/`) | How do we get a frame and send a command? | frame ← → Wheel %, Speed % |
| Perception | What do I see? | frame → guide line (dashed line), drivable-road map, confidence |
| Track memory & learning | What do I know about the track and the car? | what was seen each lap → expected bends beyond the view, safe speed per segment, car speed / turning radius / latency |
| Planner | Where to drive, and how fast? | line + road + memory → racing line inside the road, speed at every point |
| Controller | How do I get there safely? | planned line → Wheel %, Speed %; driving states |

**Control loop (per frame):**
1. Newest frame → **perception** → guide line + drivable-road map.
2. **Planner – corridor:** along the guide line, how far left and right the car may go and stay on the road (minus a margin). No edges seen → narrow corridor around the guide line.
3. **Planner – racing line:** straighten the guide line like an elastic band, never leaving the corridor (outside → apex → outside). From lap 3 (track map known) the racing line of the whole lap is planned once (straightest line within the road, outside → apex → outside) and tells where the line should be at the end of the view; in view it is still straightened on what the camera sees. If it is still sharper than the car can turn, slow down early and take the widest arc the corridor allows.
4. **Planner – speed:** at every point of the racing line, the speed its curvature allows; the car must be able to brake to it in time (after the command/motor lag), and to an unknown sharp bend just past the end of its view (known from lap memory on later laps).
5. **Controller:** Pure Pursuit on the racing line, planned speed, driving states.
6. Send command; draw overlay; log.

**Learning:**
- *Race to race – the car:* speed per Speed %, turning radius per Wheel %, latency, measured from the camera while driving; saved to a file and refined every race.
- *Lap to lap – the track:* lap 1 (careful) builds a map of segments (straight / bend, direction, sharpness, road width); the start line (checkered) marks each lap; distance driven locates the car on the map, corrected by matching the bends it sees. Every segment keeps a safe speed: raised a little after a clean pass with margin, lowered after nearing an edge or losing the line, lowered a lot after leaving the track. Not sure where we are → drive as on lap 1.

**Driving states:**
| State | When | Behavior |
|---|---|---|
| WAITING | Start, until the line is seen confidently for a few frames | Stand still (later: creep forward, only along a seen line) |
| NORMAL | Line seen, good confidence | Control loop |
| ROAD | Dashed line lost (e.g. inside a sharp bend), drivable road still seen ahead | Slow; plan along the middle of the seen road (the edges are the walls) |
| LOST | Line missing or weak | Lost in a bend: lock into the bend (bend hold). Otherwise slow down, keep last heading, then crawl |
| OFF-TRACK | Little road near the car | Crawl forward, turning in the direction the track was going |
| STOPPED | Not started, race over, emergency stop, error | Speed 0, wheel 50% |

### 3.8 Acceptance & traceability
| Assignment item | Requirements | Verified by |
|---|---|---|
| Real-time middle line + controls overlay | FR-P*, FR-O1, NFR-A*, NFR-T1 | Demo on real videos |
| Simulation close to the real car | FR-S* | Side-by-side frames, FR-B1 |
| Control loop, no human in the loop | FR-C*, FR-A1, 3.7 | Sim benchmark, live race |
| Training & benchmark | FR-B1, FR-B2 | Benchmark reports |
| Recordings (video, overlay, CSV) | FR-L1 | Files in `recordings/` |
| Smartphone web app, KISS | FR-W*, 3.6 | Demo |
| ≥ 1 lap < 60 s on the real track | NFR-G1 | Live race + recorded demo |

### 3.9 Status (2026-12-29)
Done = built and shown on the real car or by the stated test. Partial = built, but it does not yet hold everywhere.

| Requirement | Status | Evidence |
|---|---|---|
| FR-P1–P11, FR-P13, FR-P14 | Done | Unit tests; real runs on white board, course 2 and course 3 |
| FR-P12 checkered start line | Done (detection) | Courses without one use the start view instead (`control/start_point.py`) |
| FR-P15 | Done | 12 generated tracks in the simulator benchmark |
| FR-P16 own lane | Partial | Unit tests and replays of course 3 recordings; still loses its lane sometimes |
| FR-C1–C5, FR-C7 | Done | Real car, course 2: 3 laps in a row |
| FR-C6 lap memory | Done | Simulator; on course 3 the lap count drifts (see below) |
| FR-C8, FR-C9 | Done | Unit tests; course 3 runs |
| FR-S1–S6, FR-S8 | Done | `sim/`, [testing](testing.md) |
| FR-S7 obstacles | Not done | P2, out of scope |
| FR-R1, FR-R2, FR-O1, FR-O2, FR-L1 | Done | Every run in `recordings/` (not in git: the videos show people) |
| FR-W1, FR-W2 | Done | Phone web app (`--web`), README screenshot |
| FR-B1, FR-B2 | Done | `tools/benchmark.py`, `tools/eval_perception.py` |
| FR-A1, FR-M1, FR-M2, FR-U1 | Done | Race window; Remote mode records like a race |
| NFR-T1 | Done | 13–18 ms per frame on the laptop (`result.json`) |
| NFR-G1 pass: 1 lap < 60 s, 0 off-track | **Done on course 2** | 3 laps in a row by itself, 11.2 / 10.5 / 8.2 s; laps 2+ faster than lap 1 |
| NFR-G1 on course 3 | Partial | Whole laps of about 12 s, but 5 of 30 runs counted a lap and most left the track at some point |
| NFR-A1–A3 | Partial | Measured in the simulator against ground truth (`tools/eval_perception.py`); the real videos have no labels, only detection rates (0% false lines on videos without a track) |

**Real runs:** course 2, 49 runs: 20 counted a lap, 33 laps in all, 4 runs with 3 or more. Course 3, 30 runs:
5 counted a lap, 6 laps in all. Course 3's lap counter also recognises the start too late. Open work:
[HANDOFF](HANDOFF.md).
