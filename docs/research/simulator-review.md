# Technical Review: Simulators for an FPV RC Mini Car

Goal: choose (or build) a simulator that is **as close as possible to the real
car's FPV video and control behavior**, so a controller developed in simulation
transfers to the real car with minimal changes.

## 1. What the real system looks like (our "ground truth")

From the course's starter repo ([naomital/my-car-control][starter]) and the
assignment images:

| Aspect | Real car |
|---|---|
| Camera | WiFi FPV module on the roof, very low (a few cm above the mat), streamed over **RTSP**; starter code resizes to **640×360** |
| Control | **UDP** 16-byte packet, resent ~**20 Hz** (heartbeat) |
| Steering | byte `0x40`–`0xC0`, center `0x80` → maps to our **Wheel 0–100%** (50% = straight) |
| Throttle | byte, `0x80` = stop, `>0x80` forward, `<0x80` backward → **Speed 0–100%** (forward only for us) |
| Steering type | Ackermann (car-like), limited turning radius |
| Track | flat surface with a dashed center line and visible edges; **style varies**: dark mat / white dashes / red-white curbs, or white board / black dashes / black edge lines (course videos) |
| Hardware | fixed – shared lecturer car, no extra sensors |

Note: the starter code includes a backward throttle value (`0x76`), so reverse
*likely* exists – we still design forward-only and keep reverse as an optional extra.

## 2. Evaluation criteria

| # | Criterion | Why |
|---|---|---|
| C1 | **Visual fidelity** to the real FPV video | the vision pipeline must see the same thing |
| C2 | **Control fidelity** (Ackermann, Wheel/Speed %, latency) | the controller must behave the same |
| C3 | **Custom tracks** | the real track changes between races |
| C4 | **KISS setup** – laptop, no GPU, `pip install` | assignment: usable by any student |
| C5 | **Python integration** – same frame→command interface as the real car | swap sim ↔ car with one flag |

## 3. Candidates

### 3.1 Donkey Car Simulator (Unity + `gym-donkeycar`)
- Car-like (Ackermann) RC car, camera sensor with configurable offsets,
  Python gym API; widely used in DIY Robocars. ([docs][donkeysim])
- Tracks can be imported without recompiling (since v21.04), but the look is
  its own Unity scenes, not our mat. ([releases][donkeyrel])
- Requires downloading a Unity binary; heavier than pure Python.

### 3.2 AWS DeepRacer (`deepracer-for-cloud`)
- Built for reinforcement learning; local training via Docker. ([repo][dr4c])
- Tracks are large (≈8×6 m), custom tracks limited/unclear, NVIDIA GPU
  recommended for local install. ([HKU][hku], [UB report][ub])
- Overkill and poor fit for KISS.

### 3.3 CARLA
- Full open-source autonomous-driving simulator, aimed at urban, street-legal
  driving; needs a strong GPU. ([capstone][capstone])
- Nothing resembling a small printed mat; far too heavy.

### 3.4 Duckietown (`gym-duckietown`)
- Pure Python/OpenGL, small lane-following robots, accurate camera distortion,
  **domain randomization** (lighting, textures, camera params). ([repo][duckie])
- Roads have dashed center lines – visually close in spirit.
- But: **differential drive** (not car steering), tile-based maps, Duckietown
  colors; agents trained only in sim failed on the real Duckietown track
  without extra sim2real work. ([2012.07461][duck-s2r])

### 3.5 Lightweight 2D simulators (e.g. `tinycarlo`)
- Render camera images from a track description/image, gym-based. ([PyPI][tinycarlo])
- Not verified in depth; generally top-down/simplified views, not a low FPV camera.

### 3.6 Custom "Mat Simulator" (build our own) ⭐
Idea: the track is a **flat printed mat**, so the camera view of it is exactly a
**perspective warp (homography)** of a top-down photo of the mat.

- **Track** = any top-down image of a track (like the photo in the assignment).
  New track ⇒ new image; synthetic tracks with random layouts and colors can be
  generated to test that perception works on *any* track style. ✅ C3
- **Camera** = virtual pinhole camera at the real height/pitch/FOV; render the
  ground with `cv2.warpPerspective`; above the horizon paste a background
  (e.g. blurred frame from a real video). ✅ C1
- **Car motion** = kinematic bicycle model (Ackermann) driven by the same
  Wheel/Speed % commands, + configurable command latency, max speed, turn
  radius, steering noise. ✅ C2
- **Realism extras**: motion blur, brightness changes, JPEG/compression noise,
  slight camera shake – cheap OpenCV ops, also act as domain randomization.
- **Ground-truth for free**: we know the car's true pose → automatic metrics
  (off-track detection, distance from center line, lap time). Great for the
  benchmark & testing sections.
- Only `numpy` + `opencv-python`. ✅ C4 · Same `frame → (wheel, speed)` interface ✅ C5
- Limits: flat-world only (fine for a mat), no real 3D objects/shadows,
  needs one-time calibration of camera height/pitch/FOV against real video.

## 4. Comparison

| | C1 Visual | C2 Control | C3 Custom track | C4 KISS | C5 Python | Effort |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Donkey Sim | ◑ | ● | ◑ | ◑ | ● | low |
| DeepRacer | ◑ | ● | ○ | ○ | ◑ | high |
| CARLA | ○ | ● | ○ | ○ | ◑ | high |
| Duckietown | ◑ | ○ | ◑ | ● | ● | medium |
| 2D sims | ○ | ◑ | ● | ● | ● | low |
| **Custom Mat Sim** | **●** | **●** | **●** | **●** | **●** | medium |

● good · ◑ partial · ○ poor

## 5. Recommendation

**Build the custom Mat Simulator** as the primary simulator:
it is the only option that literally uses the real track's appearance, supports
track changes by swapping an image, runs on any laptop, and shares one interface
with the real car.

**Optional secondary**: Donkey Sim as a robustness test (3D scene, different
look) – if our controller works there too, it is less likely to overfit.

### Future extension: obstacles on the track
Obstacles are out of scope now, but the choice must not block them later:

- **In our simulator – sprites (billboards)**: each obstacle is a flat image
  standing at a ground position. Project its base point into the camera, scale
  by distance, draw far-to-near so closer objects hide farther ones. Collision
  checks are trivial in the top-down view. Good enough for obstacles detected by
  **color or shape**.
- **Limit**: sprites give no real depth cues. If obstacle detection is later
  based on **depth estimation** (e.g. Depth Anything, as hinted in the starter
  repo), a 3D simulator (e.g. Donkey Sim / Unity) is needed.
- **What we do now so it stays cheap**: (1) one frame-source interface, so a 3D
  simulator can be swapped in without touching perception/control;
  (2) an obstacle-layer extension point in the renderer (SRS FR-S7);
  (3) validate on real videos with objects when available.

→ The recommendation does not change.

### Calibration plan (sim ↔ real)
1. Measure / estimate camera height, pitch and FOV by matching the mat's known
   geometry (lane width, dash length) in real frames.
2. Compare real vs. simulated frames side-by-side from the same pose.
3. Estimate turn radius and speed per Speed% from real video (or later, on the car).
4. Measure command latency on the real car and set it in the sim.

## Sources
- [starter]: https://github.com/naomital/my-car-control/tree/master
- [donkeysim]: https://docs.donkeycar.com/guide/deep_learning/simulator/
- [donkeyrel]: https://github.com/tawnkramer/gym-donkeycar/releases
- [dr4c]: https://github.com/larsll/deepracer-for-cloud
- [hku]: https://aihub.hkuspace.hku.hk/2024/12/02/aws-deepracer-how-to-master-physical-racing/
- [ub]: https://cse.buffalo.edu/~avereshc/rl_spring20/Xingtong_Li.pdf
- [capstone]: https://du-xinnan.github.io/asset/documents/Capstone_Report.pdf
- [duckie]: https://www.github.com/duckietown/gym-duckietown
- [duck-s2r]: https://arxiv.org/pdf/2012.07461
- [tinycarlo]: https://pypi.org/project/tinycarlo

[starter]: https://github.com/naomital/my-car-control/tree/master
[donkeysim]: https://docs.donkeycar.com/guide/deep_learning/simulator/
[donkeyrel]: https://github.com/tawnkramer/gym-donkeycar/releases
[dr4c]: https://github.com/larsll/deepracer-for-cloud
[hku]: https://aihub.hkuspace.hku.hk/2024/12/02/aws-deepracer-how-to-master-physical-racing/
[ub]: https://cse.buffalo.edu/~avereshc/rl_spring20/Xingtong_Li.pdf
[capstone]: https://du-xinnan.github.io/asset/documents/Capstone_Report.pdf
[duckie]: https://www.github.com/duckietown/gym-duckietown
[duck-s2r]: https://arxiv.org/pdf/2012.07461
[tinycarlo]: https://pypi.org/project/tinycarlo
