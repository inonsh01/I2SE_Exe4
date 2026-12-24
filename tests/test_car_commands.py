"""Car commands, checked against a local UDP socket instead of the car."""
import socket
import time

import pytest

from car.commands import STOP, CarCommands, build_packet


@pytest.fixture
def fake_car():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(1.0)
    yield sock
    sock.close()


def last_packet(sock, seconds):
    """The last packet that arrives within `seconds` (None if none does)."""
    end, packet = time.monotonic() + seconds, None
    while (left := end - time.monotonic()) > 0:
        sock.settimeout(left)
        try:
            packet = sock.recv(64)
        except TimeoutError:
            break
    return packet


def test_packet_matches_the_starter_code():
    assert build_packet(50, 0).hex() == "ca47d500000000006680808000008099"
    assert build_packet(50, 8).hex() == "ca47d5000000000066808a8000008a99"     # gentle forward


def test_steering_range_and_limits():
    assert (build_packet(0, 0)[9], build_packet(100, 0)[9]) == (0x40, 0xC0)
    assert build_packet(-20, 300) == build_packet(0, 100)


def test_reverse_only_when_allowed():
    assert build_packet(50, -8, allow_reverse=True).hex() == "ca47d500000000006680768000007699"  # starter's gentle backward
    assert build_packet(50, -100, allow_reverse=True)[10] == 0x00
    assert build_packet(50, -300, allow_reverse=True) == build_packet(50, -100, allow_reverse=True)
    assert build_packet(50, -8) == build_packet(*STOP)                  # default: never backward
    assert build_packet(50, 8, allow_reverse=True) == build_packet(50, 8)


def test_sender_drives_backward_only_when_allowed(fake_car):
    for allow, expected in ((True, build_packet(50, -10, allow_reverse=True)), (False, build_packet(*STOP))):
        car = CarCommands(fake_car.getsockname(), allow_reverse=allow)
        try:
            car.send(50, -10)
            assert last_packet(fake_car, 0.2) == expected
        finally:
            car.close()
        last_packet(fake_car, 0.2)                                      # drain the stop packets


def test_stronger_steering_keeps_the_center():
    assert [build_packet(w, 0, reach=0x7F)[9] for w in (0, 50, 100)] == [0x01, 0x80, 0xFF]
    assert build_packet(0, 0, reach=500)[9] == 0x01


def test_not_a_number_means_stop():
    assert build_packet(float("nan"), 50) == build_packet(*STOP)
    assert build_packet(50, float("nan")) == build_packet(*STOP)


def test_command_is_repeated_then_stops_by_itself(fake_car):
    car = CarCommands(fake_car.getsockname(), timeout_s=0.3)
    try:
        car.send(70, 20)
        assert last_packet(fake_car, 0.2) == build_packet(70, 20)
        assert last_packet(fake_car, 0.4) == build_packet(*STOP)       # nobody called send() again
    finally:
        car.close()


def test_close_stops_the_car(fake_car):
    car = CarCommands(fake_car.getsockname())
    car.send(70, 20)
    time.sleep(0.1)
    car.close()
    assert last_packet(fake_car, 0.2) == build_packet(*STOP)
