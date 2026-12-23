# Simulator Calibration (sim ↔ real)

Status: **estimated from course videos**, to be replaced by real measurements
(ruler on the track and the car).

## Method

On a flat track with a level camera, a ground point that appears `dv` pixels
below the horizon is at distance `Z = h·f / dv`, and a horizontal span of `du`
pixels on that row is `W = du·h / dv` (independent of the lens focal length `f`).

1. Pick frames where the car drives straight (`5.mp4` frame 188 for the white
   board, `2026110811243200.mp4` frame 55 for the dark mat), at 640×360.
2. Read the horizon row and the road edges / dash positions in pixels.
3. Assume a camera height `h` and field of view, convert to centimeters.
4. Render the simulator from the same pose and compare side by side.

## Current estimates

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

## Measured on the real car (2026-12-23)

| What | Value | How |
|---|---|---|
| Video | 1280×720, ~24-25 fps | `tools/car_view.py` |
| Video delay, low-delay decoding (used) | median 0.16 s, max 0.22 s | `tools/car_delay.py` |
| Video delay, OpenCV's normal decoding | median 0.46 s, max 0.61 s | `tools/car_delay.py` |
| Speed % that already turns the wheels (in the air) | 8% or less | `tools/car_command_test.py`; on the floor it may need more |
| Steering direction, forward, emergency stop | correct | `tools/car_command_test.py` |
| Stops by itself when we go silent | ~1 s | 1.26-1.28 s in 3 runs, minus ~0.25 s human reaction |

The delay is from a change in front of the camera to the frame in our code. The time from
sending a command until the car moves is not measured yet and comes on top of it.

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

## Learned by the car itself (control/car_model.py)

While driving, the controller measures from the camera how the floor moves between
frames (ego-motion in the bird's-eye view) and pairs it with the commands it sent:
speed per Speed %, curvature per Wheel % (-> max steering angle), steering trim,
and the command -> motion response time. In the simulator it converges within
10-20 s to the true car (speed within ~2%, max steering within 1-3 degrees,
slightly under = the safe side). `--car-profile file.json` keeps it between races.
On the real car this replaces most of the hand measurements below; the camera
geometry (height, tilt, field of view) still has to be measured.

## Still to measure on the real track and car

1. Camera height above the floor.
2. Road width, dash length and gap on each track; overall track size or a top-down photo.
3. Wheelbase; turning radius at Wheel 0% / 100%.
4. Speed at a few Speed % values; command latency.

## Known differences (sim vs real)

- Room above the horizon is a plain gradient (could use a real frame as background).
- The real dark mat is not perfectly flat (wrinkles make the horizon wobble).
- Real dashes are hand-made and irregular on the white board.
