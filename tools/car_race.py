"""Drive the real car by itself for a minute: live view, emergency stop, everything recorded.

  python tools/car_race.py                  # the real car (join its WiFi first)
  python tools/car_race.py --no-drive       # the real car's camera only: no drive commands
  python tools/car_race.py --sim            # the simulated car on the pink board

Keys (click the video window first): SPACE = start / emergency stop, Q = quit.
Saved in recordings/: raw.mp4, overlay.mp4, run.csv, result.json.
"""

import argparse
import copy
import csv
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from car.commands import CarCommands  # noqa: E402
from car.video import RTSP_URL, CarVideo  # noqa: E402
from control.edge_driver import EdgeDriver, EdgeDriverConfig  # noqa: E402
from control.overlay import _text, draw_overlay  # noqa: E402
from control.real_car import STEER_REACH_LEFT, STEER_REACH_RIGHT, make_perception  # noqa: E402

FPS = 25
WINDOW = "Car - SPACE: start / STOP, Q: quit"
MAX_SPEED = 40.0


class RealCar:
    """The car's camera and commands. drive=False: never sends anything to the car."""

    def __init__(self, source=RTSP_URL, drive=True):
        self.video = CarVideo(source)
        self.commands = CarCommands() if drive else None
        self._last = None

    def read(self):
        """(ok, new, frame, time): ok = the video is alive, new = a frame not seen before."""
        ok, frame, t = self.video.read()
        new = ok and t != self._last
        if new:
            self._last = t
        return ok, new, frame, t

    def send(self, wheel, speed):
        if self.commands is not None:
            self.commands.steer_reach = STEER_REACH_LEFT if wheel < 50 else STEER_REACH_RIGHT
            self.commands.send(wheel, speed)

    def close(self):
        if self.commands is not None:
            self.commands.close()                # stops the car
        self.video.close()


class PretendCar:
    """The simulated car behind the same functions."""

    def __init__(self):
        from sim.camera import real_camera
        from sim.simulator import SimCar, Simulator
        from sim.track import make_track
        from sim.vehicle import real_vehicle
        self.car = SimCar(Simulator(make_track("pink_board", "pink_board"), real_camera(),
                                    vehicle=real_vehicle()), realtime=True)

    def read(self):
        ok, frame, t = self.car.read()
        return ok, ok, frame, t

    def send(self, wheel, speed):
        self.car.send(wheel, speed)

    def close(self):
        pass


class Recorder:
    """raw.mp4, overlay.mp4 and run.csv of one run. Draws and writes in the background, so driving does not wait."""

    def __init__(self, folder, size):
        folder.mkdir(parents=True)
        self.folder, self.frame = folder, 0
        code = cv2.VideoWriter_fourcc(*"mp4v")
        self.raw = cv2.VideoWriter(str(folder / "raw.mp4"), code, FPS, size)
        self.overlay = cv2.VideoWriter(str(folder / "overlay.mp4"), code, FPS, size)
        self.file = open(folder / "run.csv", "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["time", "frame", "wheel", "speed", "state", "laps"])
        self.view = None                         # the newest picture with the overlay
        self.waiting = queue.Queue()
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def _write(self):
        while (item := self.waiting.get()) is not None:
            view = draw(*item)
            self.view = view
            self.raw.write(item[0])
            self.overlay.write(view)

    def add(self, t, frame, driver, cam, note):
        self.waiting.put((frame, copy.copy(driver), cam, driver.wheel, driver.speed, note))
        self.csv.writerow([f"{t:.3f}", self.frame, f"{driver.wheel:.1f}", f"{driver.speed:.1f}",
                           driver.state, f"{driver.laps:.2f}"])
        self.frame += 1

    def close(self, result):
        self.waiting.put(None)
        self.thread.join()
        self.raw.release()
        self.overlay.release()
        self.file.close()
        (self.folder / "result.json").write_text(json.dumps(result, indent=2))


def draw(frame, driver, cam, wheel, speed, note):
    out = draw_overlay(frame, driver.used_state, cam, wheel, speed, driver.state, racing_line=driver.path)
    _text(out, note, (15, 58), 0.6, (255, 255, 255), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--speed", type=float, default=28.0, help="Speed %% while driving, 25-40 (default 28)")
    ap.add_argument("--no-drive", action="store_true", help="never send a command to the car")
    ap.add_argument("--sim", action="store_true", help="the simulated car")
    ap.add_argument("--source", default=RTSP_URL, help="a video file instead of the camera (never drives)")
    ap.add_argument("--headless", action="store_true", help="simulator or file only: no window, start at once")
    args = ap.parse_args()
    drive = not args.no_drive and args.source == RTSP_URL
    if args.headless and drive and not args.sim:
        ap.error("the real car needs the window: it has the emergency stop")
    if not 25 <= args.speed <= MAX_SPEED:
        ap.error(f"--speed must be 25 to {MAX_SPEED:.0f}")

    def new_driver():
        return make_perception(), EdgeDriver(EdgeDriverConfig(speed=args.speed))

    perception, driver = new_driver()
    car = PretendCar() if args.sim else RealCar(args.source, drive)
    recorder, started, first_t, why, work_ms = None, None, None, "", []
    folder, last_t = None, 0.0

    def stop(reason):
        """Stop the car first, then finish the recording."""
        nonlocal recorder, started, why
        t = last_t
        car.send(50.0, 0.0)
        if recorder is not None:
            result = {"reason": reason, "seconds": round(time.monotonic() - started, 2),
                      "laps_estimate": round(driver.laps, 2), "frames": recorder.frame,
                      "frames_per_s": round(recorder.frame / max(t - first_t, 0.1), 1) if first_t else None,
                      "speed": args.speed,
                      "drive": drive or args.sim, "work_ms": round(float(np.mean(work_ms)), 1) if work_ms else None}
            recorder.close(result)
            print(f"Stopped: {reason}. About {driver.laps:.1f} laps in {result['seconds']:.0f} s.")
            print("Saved in", folder)
        recorder, started, why = None, None, reason

    print("Waiting for video ... then click the video window. SPACE = start / emergency stop, Q = quit.")
    begin, seen = time.monotonic(), False
    try:
        while True:
            ok, new, frame, t = car.read()
            if ok and not seen:
                seen = True
                print("Video is on.")
            if not seen and time.monotonic() - begin > 15:
                print("No video from the car. Is the computer on the car's WiFi, and is the car on?")
                break
            if started is not None and not ok:
                stop("the video stopped")
            if new:
                last_t = t
                running = started is not None
                work = time.perf_counter()
                if running:
                    first_t = t if first_t is None else first_t
                    state = perception.process(frame)
                    wheel, speed = driver.step(state, t, frame)
                    car.send(wheel, speed)
                    work_ms.append(1000 * (time.perf_counter() - work))
                    note = f"{time.monotonic() - started:4.1f} s   laps ~{driver.laps:.1f}"
                else:                                # parked: show what is seen, stay still
                    driver.used_state, driver.path = perception.process(frame), None
                    wheel, speed = 50.0, 0.0
                    car.send(wheel, speed)
                    ready = "road" in driver.used_state.debug
                    note = (f"{why}  " if why else "") + ("SPACE = start" if ready else "looking for the dashed line")
                if running:
                    recorder.add(t - first_t, frame, driver, perception.cam, note)
                    view = recorder.view
                    if time.monotonic() - started >= args.seconds:
                        stop("time is up")
                    elif driver.state == driver.STOPPED:
                        stop("lost the road")
                else:
                    view = draw(frame, driver, perception.cam, wheel, speed, note)
                if view is not None and not args.headless:
                    cv2.imshow(WINDOW, cv2.resize(view, None, fx=1.5, fy=1.5))
            if args.headless and why:                # one run only
                break
            key = 255 if args.headless else cv2.waitKey(1) & 0xFF
            if args.headless and not new:
                time.sleep(0.002)
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and started is not None:
                stop("emergency stop")
            elif (key == ord(" ") or args.headless) and started is None and new:
                perception, driver = new_driver()    # a fresh start for every run
                name = time.strftime("car_race_%Y%m%d_%H%M%S") + f"_{int(time.time() * 100) % 100:02d}"
                folder = ROOT / "recordings" / name
                recorder = Recorder(folder, (frame.shape[1], frame.shape[0]))
                started, first_t, why, work_ms = time.monotonic(), None, "", []
                print("Driving." if drive or args.sim else "Recording (no commands are sent).")
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if started is not None:
                stop("quit")
        finally:
            car.close()                              # always ends with stop commands
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
