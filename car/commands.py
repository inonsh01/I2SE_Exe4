"""Drive commands to the real car: small UDP packets, repeated 20 times a second."""

from __future__ import annotations

import math
import socket
import threading
import time

CAR_ADDRESS = ("172.16.11.1", 23458)           # from the course starter code
PACKET = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEER_CENTER, STEER_REACH = 0x80, 0x40         # Wheel 0% / 100% = center -/+ reach (starter code's limits)
THROTTLE_STOP, THROTTLE_MAX = 0x80, 0xFF       # starter code's gentle forward 0x8A = Speed 8%
THROTTLE_REVERSE_MAX = 0x00                    # below 0x80 = backward; starter's gentle backward 0x76 = Speed -8%
STOP = (50.0, 0.0)


def build_packet(wheel: float, speed: float, reach: int = STEER_REACH, allow_reverse: bool = False) -> bytes:
    """Wheel % and Speed % -> the car's 16 bytes. Anything that is not a number means stop.

    Speed is 0-100 forward. With allow_reverse, -100-0 drives backward; without it, a
    negative speed is a stop, so the autonomous code can never reverse by mistake.
    """
    if not (math.isfinite(wheel) and math.isfinite(speed)):
        wheel, speed = STOP
    low = -100.0 if allow_reverse else 0.0
    wheel, speed = min(max(wheel, 0.0), 100.0), min(max(speed, low), 100.0)
    packet = bytearray(PACKET)
    packet[9] = round(STEER_CENTER + (wheel - 50) / 50 * min(reach, 0x7F))
    top = THROTTLE_MAX if speed >= 0 else THROTTLE_REVERSE_MAX
    packet[10] = round(THROTTLE_STOP + abs(speed) / 100 * (top - THROTTLE_STOP))
    packet[14] = packet[9] ^ packet[10] ^ packet[11]
    return bytes(packet)


class CarCommands:
    """A CommandSink (control/interfaces.py) for the car. No new command for timeout_s = stop.

    allow_reverse=True lets a negative speed drive backward (manual driving only).
    """

    def __init__(self, address: tuple[str, int] = CAR_ADDRESS, timeout_s: float = 0.5,
                 allow_reverse: bool = False):
        self.address, self.timeout_s, self.allow_reverse = address, timeout_s, allow_reverse
        self.steer_reach = STEER_REACH         # larger = stronger steering, if the car can do it
        self._command = (*STOP, time.monotonic())
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def send(self, wheel: float, speed: float) -> None:
        """Set the command; the background thread keeps sending it."""
        self._command = (wheel, speed, time.monotonic())

    def close(self, stop_car: bool = True):
        """Stop sending. stop_car=False goes silent without a stop, like a lost connection."""
        self._done.set()
        self._thread.join()
        if stop_car:
            for _ in range(10):                # repeated: a UDP packet can get lost
                self._transmit(*STOP)
                time.sleep(0.05)
        self._sock.close()

    def _run(self):
        while not self._done.wait(0.05):
            wheel, speed, since = self._command
            if time.monotonic() - since > self.timeout_s:
                wheel, speed = STOP
            self._transmit(wheel, speed)

    def _transmit(self, wheel: float, speed: float):
        try:
            self._sock.sendto(build_packet(wheel, speed, self.steer_reach, self.allow_reverse), self.address)
        except OSError:                        # WiFi is down: keep trying
            pass
