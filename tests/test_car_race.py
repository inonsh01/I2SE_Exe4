"""The race tool, without a car: the simulated car, and never driving from a video file."""
import csv
import json
import socket
import sys

import pytest

from tools import car_race


def run(monkeypatch, tmp_path, *args):
    monkeypatch.setattr(car_race, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["car_race.py", *args])
    car_race.main()


def test_records_a_race(monkeypatch, tmp_path):
    run(monkeypatch, tmp_path, "--sim", "--headless", "--seconds", "3")
    folder = next((tmp_path / "recordings").iterdir())
    rows = list(csv.DictReader(open(folder / "run.csv")))
    result = json.loads((folder / "result.json").read_text())
    assert result["reason"] == "time is up" and result["frames"] == len(rows) > 10
    assert float(rows[-1]["speed"]) > 0
    assert (folder / "raw.mp4").stat().st_size > 0 and (folder / "overlay.mp4").stat().st_size > 0


def test_real_car_needs_the_window(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        run(monkeypatch, tmp_path, "--headless")


def test_steering_strength_per_side():
    """Full left uses the stronger command, full right the normal one."""
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(2)
    car = car_race.RealCar.__new__(car_race.RealCar)
    car.commands = car_race.CarCommands(receiver.getsockname())
    try:
        for wheel, byte in ((0, 128 - 96), (100, 128 + 64)):
            car.send(wheel, 0)
            packets = [receiver.recv(64)[9] for _ in range(3)]
            assert packets[-1] == byte
    finally:
        car.commands.close()
        receiver.close()


def test_space_starts_and_stops_at_once(monkeypatch, tmp_path):
    """SPACE, 1 s of driving, SPACE again: the very next command is a stop, and it stays stopped."""
    sent, shown = [], [0]

    class Car(car_race.PretendCar):
        def send(self, wheel, speed):
            sent.append(speed)
            super().send(wheel, speed)

    stop_at = []

    def key(_):
        shown[0] += 1
        if shown[0] == 40:
            stop_at.append(len(sent))
        return {5: ord(" "), 40: ord(" "), 50: ord("q")}.get(shown[0], 255)

    monkeypatch.setattr(car_race, "PretendCar", Car)
    monkeypatch.setattr(car_race.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(car_race.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(car_race.cv2, "waitKey", key)
    run(monkeypatch, tmp_path, "--sim")
    assert max(sent[:stop_at[0]]) > 0                       # it did drive
    assert len(sent) > stop_at[0] and not any(sent[stop_at[0]:])
    result = json.loads((next((tmp_path / "recordings").iterdir()) / "result.json").read_text())
    assert result["reason"] == "emergency stop"
