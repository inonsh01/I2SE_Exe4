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

## Still to measure on the real track and car

1. Camera height above the floor.
2. Road width, dash length and gap on each track; overall track size or a top-down photo.
3. Wheelbase; turning radius at Wheel 0% / 100%.
4. Speed at a few Speed % values; command latency.

## Known differences (sim vs real)

- Room above the horizon is a plain gradient (could use a real frame as background).
- The real dark mat is not perfectly flat (wrinkles make the horizon wobble).
- Real dashes are hand-made and irregular on the white board.
