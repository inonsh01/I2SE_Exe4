# Simulator Calibration (sim ↔ real)

Status: **the real car and the pink board are measured** (2026-12-24, below). The code and
the simulator still use the older estimates from the course videos, until the next task.

## Method

On a flat track with a level camera, a ground point that appears `dv` pixels
below the horizon is at distance `Z = h·f / dv`, and a horizontal span of `du`
pixels on that row is `W = du·h / dv` (independent of the lens focal length `f`).

1. Pick frames where the car drives straight (`5.mp4` frame 188 for the white
   board, `2026110811243200.mp4` frame 55 for the dark mat), at 640×360.
2. Read the horizon row and the road edges / dash positions in pixels.
3. Assume a camera height `h` and field of view, convert to centimeters.
4. Render the simulator from the same pose and compare side by side.

## Estimates still used in the code (from the course videos)

| Parameter | Value | Source |
|---|---|---|
| Horizon | ~50% of frame height → pitch ≈ 0° | both tracks |
| Camera height | 4.5 cm | assumed (car + roof camera module) |
| Horizontal FOV | 100° (f ≈ 269 px at 640 px) | assumed, typical wide FPV lens |
| White board – road width (edge to edge) | ~14 cm | `W = 360·4.5/115` |
| White board – dash / gap | ~2.2 / ~2.9 cm, dash width ~0.8 cm | dash spacing in perspective |
| Dark mat – road width | ~22 cm | `W = 475·4.5/96` |
| Dark mat – dash / gap | ~2.2 / ~3.8 cm | dash spacing in perspective |
| Car wheelbase / max steer | 6.5 cm / 30° (min radius ≈ 11 cm) | guess |
| Max speed / latency | 1.2 m/s / 0.1 s | guess |

All lengths scale with the assumed camera height: if the real height is 5 cm,
every length above grows by 5/4.5.

## Measured on the real car: video and commands (2026-12-23)

| What | Value | How |
|---|---|---|
| Video | 1280×720, ~24-25 fps | `tools/car_view.py` |
| Video delay, low-delay decoding (used) | median 0.16 s, max 0.22 s | `tools/car_delay.py` |
| Video delay, OpenCV's normal decoding | median 0.46 s, max 0.61 s | `tools/car_delay.py` |
| Speed % that already turns the wheels (in the air) | 8% or less | `tools/car_command_test.py`; on the floor it may need more |
| Steering direction, forward, emergency stop | correct | `tools/car_command_test.py` |
| Stops by itself when we go silent | ~1 s | 1.26-1.28 s in 3 runs, minus ~0.25 s human reaction |

The delay is from a change in front of the camera to the frame in our code.

## Measured on the real car: camera and driving (2026-12-24)

Camera: computed from two photos of an A4 page on the floor. The page moved 15.0 cm between
them and the fit says 15.1 cm.

| What | In the code | Measured | Another team, same car model |
|---|---|---|---|
| Camera height (3.3 cm is used, see the second drives below) | 4.5 cm | 3.0 cm | 3.1-3.2 cm |
| Horizontal field of view (pinhole) | 100° | 95-98° | ~95° |
| Tilt | 0° | 2-3° up | 2.4° up |
| Lens distortion k1 | 0.12 | ~0.22 | - |
| Camera ahead of the rear axle | 3 cm | 3.7 cm | 3.5-3.6 cm |
| Wheelbase | 6.5 cm | 4.0 cm | 4.0-4.4 cm |
| Car width | - | 3.4 cm | 3.2 cm (body) |

Driving, on a smooth floor (`tools/car_drive_test.py`):

| What | Value | Note |
|---|---|---|
| Distance in 1 s at Speed 25 / 30 / 40 / 50% | 20 / 27 / 42 / 51 cm | includes starting and rolling out |
| Speed 12-20% | ~3 cm/s, hardly moves | speed is not proportional to Speed % |
| Command -> motion seen in the video | ~0.24 s (0.22-0.30, 8 runs) | includes the video delay |
| Radius right, Wheel 100% | 10.4, 10.1 cm | other team ~13 cm |
| Radius left, Wheel 0% | 24.3, 24.0 cm | other team ~15.5 cm |
| Radius left, stronger steering byte (reach 96 / 127) | 19.8 / 20.0 cm | the starter code's limit (64) is not the car's limit; 96 is enough |
| Wheel 50% | drifts right, 8-22° in 1 s | needs a constant correction to the left |

All turns were measured at Speed 25%; faster turns may be wider. The top speed was not
measured (the box says 47-83 cm/s, depending on the speed mode).

### From the first run by itself (2026-12-24)

Recording `car_race_20261224_150628`: the turning seen in the background of the video, against the commands sent.

| What | By hand | Fitted to the run | Used |
|---|---|---|---|
| Command -> the wheels start to turn (with the video delay) | 0.24 s until motion was seen | 0.18 s, then the steering follows in 0.05 s | 0.18 + 0.05 s |
| Radius left / right | 20 / 10.2 cm | about 15 / 9 cm, if the speed is right | 18 / 10.2 cm |
| Speed at 25 / 30% | 20 / 27 cm/s | up to 28 cm/s at 28% | 23 / 30 cm/s |

The turn rate is speed x curvature, so the run alone cannot tell a faster car from a sharper one.
The values used are in between; measure again when there are more runs.

The dashes there look grey and striped (ceiling lamps shining on the paint): contrast 46-60, while the
start of a drive needed 60. That is why the car waited. A row of 7 dashes is now enough at 42.

### From the second drives (2026-12-24)

Recordings `car_race_20261224_152432` and `_152516`; both left the road at the first U-turn.

- **Turning seen from the floor is ~20% too small** at every turning speed (lamp reflections, blur). Turning seen
  in the room above the horizon gives 166-185° on the half circles driven by hand, so the driver now uses that.
- **Camera height 3.3 cm** instead of 3.0: with 3.0 the 12 cm road looked 10.8 cm wide. This rests on the road
  width and board shape we were given; worth checking with a ruler.
- Steering strength and delay: the numbers above still fit best, not changed.
- **The outer edge of the bends was seen but not recognised** (too pale). It is now found as a long thin line.
- The simulator did not leave the road with the old camera height and floor turning, so it does not explain the
  exits; the missing outer edge is the likely cause, from the recordings. Only a new drive can confirm it.

### Filmed from above (2026-12-24)

Three drives (`car_race_20261224_155618`, `_155629`, `_155653`) were also filmed from above. The board (70 x 100 cm)
gives the scale, so this is the car's true path. It is matched to the commands by the car's heading, which agrees
with the turning seen in the room to 2-5°.

| What | Value | Before |
|---|---|---|
| Radius at full right, Speed 25% | 12-13.5 cm | 10.2 cm (slow half circles by hand) |
| Speed at 25 / 28% | 24 / 28 cm/s | 23 / 27 cm/s |
| Command -> turning | 0.20 s, then 0.04 s | 0.18 + 0.05 s |
| Road width | ~12 cm | 12 cm |

All seven drives together give the steering curve in `control/real_car.py`; below Wheel ~15% it turns no sharper.

**The car as it is barely fits the pink board, or does not.** The body passes the line by ~3 mm, which is within the
measuring error. Farthest from the middle of the road on the best
possible lap (computed; at 4.3 cm the body touches the line, 6 cm is the line itself):

| Radius right | left 16 cm | left 20 cm |
|---|---|---|
| 10 cm | 1.8 cm | 2.7 cm |
| 11 cm | 2.5 cm | 3.4 cm |
| **12 cm (now)** | 3.5 cm | **4.6 cm** |
| 13 cm | 4.7 cm | 7.7 cm |

Next: measure stronger steering to the right (`tools/car_drive_test.py --right`); it helped to the left.

### White board (2026-12-24)

Recording `car_race_20261224_155852`, driven before the numbers above were put in: 36 s without being touched, two laps
of about 13 s each (the same view of the room comes back). In right bends the car went over the outer line and came
back (seen at 5, 13 and 26 s), so these are not clean laps.

## Pink board (measured by another team)

70 x 100 cm, road 12 cm wide, one lap in the middle of the road 310 cm, one dash + gap
~5.3 cm. In driving order (cm): straight 66.5, left 90° 14, straight 36, left U-turn 31,
straight 15, right 90° 17, straight 18.5, right 90° 19, straight 15, left U-turn 28,
straight 35.5, left 90° 14. Checked: the pieces add up to 309.5 cm, close to within ~6 cm
and fit on the board.

Does the car fit (ideal path, car 3.2 cm wide, so its center has 4.4 cm to each side)?

- In this order, no: a U-turn has room for a radius of ~13-14 cm and our car needs 20 to the left.
- **In the opposite direction, yes** (allowed): the U-turns become right turns. With a left
  radius of 20 cm the center moves up to ~2 cm from the middle; with 24 cm, over 3 cm.

## Check from perception (bird's-eye view of the real videos, Dec 2026)

With the parameters above, straight road in the bird's-eye view (BEV) has
parallel edges and a straight dash column on both tracks, so the camera model
is good enough and was **not changed**. Remaining distortion comes from the car
rolling/pitching and from mat wrinkles (frame-to-frame, not a fixed offset).

Dash spacing (center to center) measured in the BEV on confident frames:

| Track | Measured period | Estimate above (dash + gap) | Note |
|---|---|---|---|
| Dark mat | ~5.8 cm | 6.0 cm | dashes are ~3-5 cm long and thin (~3-4 mm), longer than the 2.2 cm estimate |
| White board | ~4.2 cm | 5.1 cm | either the board dashes are denser or the camera height / FOV differ slightly |

Far dashes (> ~30 cm ahead) blur into one continuous streak in the BEV, so
perception uses them only to extend a line already found from the near dashes.
Perception's dash size limits are wide (0.8-10 cm) so they do not depend on
these numbers; the simulator's `dark_mat` dash length (2.2 cm) could be raised
to ~4 cm once measured with a ruler.

## Turning in a bend hold, course 3 (2026-12-29)

Measured from the recordings by how the room above the horizon turns (`control/background_turn.py`), while the
car was held at full lock at Speed 18%:

| Side | Turned | In | Rate |
|---|---|---|---|
| Right | 161–178° | 1.4–1.7 s | about **110°/s** |
| Left | 100° | 2.1 s | about **50°/s** |

So a U-turn to the left takes about twice as long as one to the right. On course 3 the left U-turn is followed
soon by a right bend, and a 2 s hold made the car miss it. The window's Bend hold therefore offers 1 and 1.5 s too.

## Learned by the car itself (control/car_model.py)

While driving, the controller measures from the camera how the floor moves between
frames (ego-motion in the bird's-eye view) and pairs it with the commands it sent:
speed per Speed %, curvature per Wheel % (-> max steering angle), steering trim,
and the command -> motion response time. In the simulator it converges within
10-20 s to the true car (speed within ~2%, max steering within 1-3 degrees,
slightly under = the safe side). `--car-profile file.json` keeps it between races.
On the real car this replaces most of the hand measurements below; the camera
geometry (height, tilt, field of view) still has to be measured.

## Still to measure

1. Driving on the board itself (grip may differ from the floor) and turning at higher speed.
2. The exact Wheel % that drives straight.

## Known differences (sim vs real)

- Room above the horizon is a plain gradient (could use a real frame as background).
- The real dark mat is not perfectly flat (wrinkles make the horizon wobble).
- Real dashes are hand-made and irregular on the white board.
