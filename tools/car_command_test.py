"""First test of the drive commands, one step at a time. KEEP THE WHEELS OFF THE GROUND.

  python tools/car_command_test.py --dry-run    # try the steps without the car
  python tools/car_command_test.py              # the real car (join its WiFi first)
  python tools/car_command_test.py --lost-only  # only: does it stop when the connection is lost?
"""
import argparse
import json
import select
import sys
import termios
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from car.commands import CAR_ADDRESS, CarCommands  # noqa: E402


def ask(text):
    """Ask in the terminal, ignoring keys that were pressed before the question."""
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return input(text).strip().lower()


def yes(text):
    return ask(text + " [y/n] ") == "y"


def drive(car, wheel, speed, seconds, until_enter=False):
    """Hold a command for some seconds, or until Enter, then stop."""
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        car.send(wheel, speed)
        if until_enter and select.select([sys.stdin], [], [], 0.05)[0]:
            sys.stdin.readline()
            break
        if not until_enter:
            time.sleep(0.05)
    car.send(50, 0)


def lost_connection(car, address, speed, result):
    """Go silent while the wheels spin, and time how long the car keeps going."""
    ask("\nLOST CONNECTION: we spin the wheels, then go silent. Press Enter to start ")
    car.send(50, speed)
    time.sleep(0.4)                             # shorter than the sender's own automatic stop
    car.close(stop_car=False)
    print("Silent now. Press Enter the moment the wheels stop (we stop them after 5 seconds).")
    start = time.monotonic()
    pressed = bool(select.select([sys.stdin], [], [], 5)[0])
    result["stops_without_connection_s"] = round(time.monotonic() - start, 2) if pressed else None
    CarCommands(address).close()                # closing sends a stop, whatever happened
    result["stops_without_connection"] = pressed or yes("Did the wheels stop before the 5 seconds were over?")


def run(car, address, result):
    """All the steps; fills `result` on the way, so a stopped test is saved too."""
    for name, wheel in (("left", 0), ("right", 100), ("straight", 50)):
        ask(f"\nSTEERING {name}: press Enter to start ")
        drive(car, wheel, 0, 1.5)
        result[f"steer_{name}"] = yes(f"Did the front wheels go {name}?")

    for speed in (8, 12, 16, 20):
        ask(f"\nFORWARD at {speed}% for 1 second: press Enter to start ")
        drive(car, 50, speed, 1.0)
        if yes("Did the wheels spin?"):
            result["first_moving_speed"] = speed
            result["spins_forward"] = yes("Did they spin forward?")
            result["stopped_after"] = yes("Did they stop by themselves after the second?")
            break
    if not (result.get("spins_forward") and result.get("stopped_after")):
        print("\nSkipping the last two steps: forward and stop must work first.")
        return

    ask("\nEMERGENCY STOP: the wheels will spin. Press Enter to start, then Enter again to stop ")
    drive(car, 50, speed, 10, until_enter=True)
    result["emergency_stop"] = yes("Did they stop at once?")

    lost_connection(car, address, speed, result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="send to this computer, not to the car")
    ap.add_argument("--lost-only", action="store_true", help="only the lost connection step")
    args = ap.parse_args()
    address = ("127.0.0.1", CAR_ADDRESS[1]) if args.dry_run else CAR_ADDRESS

    if not yes("Are the car's wheels off the ground?"):
        return
    result, car = {"dry_run": args.dry_run}, CarCommands(address)
    try:
        if args.lost_only:
            lost_connection(car, address, 8, result)
        else:
            run(car, address, result)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        car.close()
        CarCommands(address).close()            # again on a new socket, if the first was already closed
        text = json.dumps(result, indent=2)
        out = Path(__file__).resolve().parents[1] / "recordings" / time.strftime("car_command_%Y%m%d_%H%M%S.json")
        out.parent.mkdir(exist_ok=True)
        out.write_text(text)
        print(text)
        print("Saved in", out)


if __name__ == "__main__":
    main()
