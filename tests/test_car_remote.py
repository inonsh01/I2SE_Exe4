"""The remote's hold-to-drive logic (no window, no car)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from car_remote import STRAIGHT, update  # noqa: E402


def test_drive_only_while_one_key_is_held():
    assert update(True, False, False, False, False, 50, 0.02)[0] == "FORWARD"
    assert update(False, True, False, False, False, 50, 0.02)[0] == "BACKWARD"
    assert update(False, False, False, False, False, 50, 0.02)[0] == "STOP"   # let go
    assert update(True, True, False, False, False, 50, 0.02)[0] == "STOP"     # both: stop
    assert update(True, False, False, False, True, 50, 0.02)[0] == "STOP"     # SPACE / no focus wins


def test_steering_ramps_to_full_lock_and_back_to_straight():
    wheel = float(STRAIGHT)
    for _ in range(10):                                   # 10 x 0.02 s = 0.2 s of holding A
        _, wheel = update(False, False, True, False, False, wheel, 0.02)
    assert wheel == 30                                    # 100 %/s, partway to full left
    for _ in range(50):
        _, wheel = update(False, False, True, False, False, wheel, 0.02)
    assert wheel == 0                                     # full left, never past it
    for _ in range(100):
        _, wheel = update(False, False, False, False, False, wheel, 0.02)
    assert wheel == STRAIGHT                              # let go: back to straight, not past it
    for _ in range(100):
        _, wheel = update(False, False, False, True, False, wheel, 0.02)
    assert wheel == 100
