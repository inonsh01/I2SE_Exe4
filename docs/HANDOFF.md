# Handover: where the real car stands (2026-12-24)

Start here if you continue the work. Goal: as many laps as possible in one minute without leaving the road, on **any**
track. The pink board is only an example.

## Get it running

```bash
git clone https://github.com/inonsh01/I2SE_Exe4.git
cd I2SE_Exe4
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests          # everything passes, 1 expected failure
.venv/bin/python tools/car_race.py --sim  # try it without the car
```

With the car: join its WiFi (no internet there), put it on the road, then:

```bash
.venv/bin/python tools/car_race.py
```

Click the video window. SPACE starts, SPACE again is the emergency stop, Q quits. It stops by itself after a minute.
Every run is saved in `recordings/` (original video, overlay video, CSV, summary). That folder is **not in git**:
the videos show people, and this repository is public. Ask for the existing ones directly.

## Branches

Everything here is in `main`. Start a new branch from it, or merge it into yours.

`tzoofe-dev` has a second driver for the real car (`tools/race_car.py`, built on the older controller), a keyboard
remote and start point detection. It is not merged. Merging `main` into it conflicts in `sim/track.py` and
`sim/vehicle.py`. Still to decide: which driver to continue with. Run both on the white board and compare; the start
point detection is useful either way, since laps are only estimated here.

## What works

- Live video, commands, emergency stop, recording.
- Finding the road at the start (3-5 frames) and following it, on the pink board and on a white board.
- **White board: two laps by itself, about 13 s each** (`car_race_20261224_155852`, stopped by hand after 36 s).

## What does not work yet

- **No clean lap.** On the white board the car went over the outer line in right bends and came back. On the pink
  board it leaves the road at the first or second bend.
- Why: at full right it turns with a 12-13.5 cm radius, and the driver assumed 10. It turned in too late.
- The driver now uses the true numbers, but **this version has not been driven on the real car**. All the drives above
  were with the version before it. In the simulator, with the true numbers, it still leaves the pink board in some runs.
- The pink board may be too tight for this car: by calculation the body passes the line by about 3 mm even on the
  best possible lap. That is within the measuring error, so it is a warning and not a proof.
- The drive weaves on straights: hard right, then hard left. It then reaches a bend pointing outward.

## Next steps, in this order

1. **Drive this version on the white board** and look at the right bends in `overlay.mp4`.
2. **Measure stronger steering to the right** (not done yet, 5 minutes, needs a ruler):
   `.venv/bin/python tools/car_drive_test.py --right`. To the left it took the radius from 24 to 20 cm. Stop at once if
   the steering buzzes. If it helps, set `STEER_REACH_RIGHT` and the right side of `STEER_CURVATURE` in
   `control/real_car.py`; the driver and the simulator both read them from there.
3. Calm the weaving on straights (`steer_change_cost` in `control/edge_driver.py`; raising it alone did not give
   fewer exits in the simulator).
4. Only after clean laps: raise the speed (`--speed`, now 28).

Drive so that the U-turns are **to the right**: the car turns much wider to the left (20 cm).

## Where things are

| File | What |
|---|---|
| `control/real_car.py` | Every measured number of the car, in one place |
| `control/edge_driver.py` | The real car's driver: map of the edges, path search, commands |
| `control/background_turn.py` | How much the car turned, from the room above the horizon |
| `control/perception.py` | Finds the dashed line and the road |
| `tools/car_race.py` | The one-minute run |
| `sim/` | The simulator; `real_vehicle()` and `real_camera()` are our car |
| [calibration.md](calibration.md) | All measurements and how they were made |
| [testing.md](testing.md) | Tests and simulator results |

`control/controller.py` and `control/planner.py` are the older driver. The web app still uses it, with the simulator only.

## Still missing for the assignment

- The web app driving the real car with the new driver.
- Laps on screen are only an estimate (total turning / 360°): there is no start line detection.
- Recorded one-minute races, the class demo, the conclusions document.
