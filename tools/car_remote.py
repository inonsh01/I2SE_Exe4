"""Drive the real car from the keyboard like an RC remote, with its live video.

  python tools/car_remote.py --dry-run    # try the window without the car
  python tools/car_remote.py              # the real car (join its WiFi first)

Click the window first so it gets the keys (English keyboard layout):
  hold W forward · hold S backward · let go = stop
  hold A / D steer left / right · let go = back to straight
  + / - speed · SPACE stop (while held) · L lines on/off · Q or ESC stop and quit

Lines (on by default): the self-driving code's perception runs live on the
video and draws the center line it found. Its Wheel/Speed (bottom right) are
what it WOULD send; only your keys reach the car.

If the window loses focus the car stops. The car also stops by itself if this
program dies (CarCommands sends a stop after 0.5 s without a new command).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from car.commands import CAR_ADDRESS, STOP, CarCommands, build_packet  # noqa: E402
from car.video import RTSP_URL, CarVideo  # noqa: E402
from control.controller import Controller, ControllerConfig  # noqa: E402
from control.overlay import draw_overlay  # noqa: E402
from control.perception import Perception  # noqa: E402

START_SPEED, SPEED_STEP, MAX_SPEED = 5, 5, 100  # % - always starts gentle
STRAIGHT = int(STOP[0])                          # Wheel %: 0 full left, 50 straight, 100 full right
STEER_RATE = 100.0                               # Wheel % per second: straight to full lock in 0.5 s
SIZE = (640, 360)                                # also the size perception works at


def update(forward, backward, left, right, stop, wheel, dt):
    """Held keys -> (direction, wheel). Pure, so it can be tested without a window."""
    if stop or forward == backward:
        direction = "STOP"
    else:
        direction = "FORWARD" if forward else "BACKWARD"
    target = (0.0 if left else 100.0) if left != right else float(STRAIGHT)
    step = STEER_RATE * dt
    wheel = min(wheel + step, target) if wheel < target else max(wheel - step, target)
    return direction, wheel


class LiveLines:
    """Perception + controller on live frames, for display only (nothing is sent)."""

    def __init__(self):
        from control.camera_model import CameraModelParams
        from control.perception import PerceptionConfig
        # The real car's camera, measured (docs/calibration.md); as in race_car.py.
        self.perc = Perception(PerceptionConfig(camera=CameraModelParams(
            height_m=0.03, hfov_deg=96.5, pitch_deg=-2.5, k1=0.22)))
        # No learning: the commands are the driver's, not the controller's.
        self.ctrl = Controller(ControllerConfig(learn_car=False, track_memory=False))
        self.last_t, self.ms = None, 0.0

    def draw(self, frame, t):
        """Frame with the found line and the controller's suggestion; reuses the last result
        when the frame has not changed."""
        if t != self.last_t:
            t0 = time.perf_counter()
            self.st = self.perc.process(frame)
            self.wheel, self.speed = self.ctrl.step(self.st)
            self.ms, self.last_t = 1000 * (time.perf_counter() - t0), t
        over = draw_overlay(frame, self.ctrl.used_state or self.st, self.perc.cam,
                            self.wheel, self.speed, self.ctrl.state)
        text = f"AUTO would send (not sent)  {self.ms:.0f} ms/frame"
        cv2.putText(over, text, (SIZE[0] - 400, SIZE[1] - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
        cv2.putText(over, text, (SIZE[0] - 400, SIZE[1] - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 240, 80), 1)
        return over


def draw(frame, video_ok, direction, speed, wheel, dry_run):
    """The video (or black) with what we send written on it, as a BGR image."""
    view = frame.copy() if frame is not None else np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    signed = {"FORWARD": speed, "BACKWARD": -speed}.get(direction, 0)
    throttle = build_packet(wheel, signed, allow_reverse=True)[10]
    color = {"FORWARD": (0, 200, 0), "BACKWARD": (0, 140, 255)}.get(direction, (0, 0, 255))
    w = round(wheel)
    turn = "straight" if w == STRAIGHT else ("left" if w < STRAIGHT else "right")
    lines = [(f"{direction}  speed {speed}%  throttle 0x{throttle:02X}", 0.9, color),
             (f"wheel {w}% ({turn})", 0.8, (255, 255, 0)),
             ("hold W fwd | S back | A/D steer", 0.55, (255, 255, 255)),
             ("+/- speed | SPACE stop | L lines | Q quit", 0.55, (255, 255, 255))]
    if not video_ok:
        lines.append(("NO VIDEO", 0.8, (0, 0, 255)))
    if dry_run:
        lines.append(("DRY RUN - not sending to the car", 0.6, (0, 255, 255)))
    for i, (text, scale, col) in enumerate(lines):
        y = 65 + 32 * i                              # below the line overlay's status text
        cv2.putText(view, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
        cv2.putText(view, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="send to this computer, not to the car")
    ap.add_argument("--source", default=RTSP_URL, help="video URL or file")
    args = ap.parse_args()
    address = ("127.0.0.1", CAR_ADDRESS[1]) if args.dry_run else CAR_ADDRESS

    car = CarCommands(address, allow_reverse=True)
    video = CarVideo(args.source, size=SIZE)
    pygame.init()
    screen = pygame.display.set_mode(SIZE)
    pygame.display.set_caption("car remote - click here")
    clock = pygame.time.Clock()
    speed, wheel = START_SPEED, float(STRAIGHT)
    lines, show_lines = LiveLines(), True
    print(__doc__)
    try:
        running = True
        while running:
            dt = clock.tick(50) / 1000                 # 50 times a second
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_l:
                        show_lines = not show_lines
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        speed = min(speed + SPEED_STEP, MAX_SPEED)
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        speed = max(speed - SPEED_STEP, 0)

            held = pygame.key.get_pressed()
            focused = pygame.key.get_focused()         # no focus -> keys may look stuck: stop
            direction, wheel = update(held[pygame.K_w], held[pygame.K_s], held[pygame.K_a],
                                      held[pygame.K_d], held[pygame.K_SPACE] or not focused, wheel, dt)
            signed = {"FORWARD": speed, "BACKWARD": -speed}.get(direction, 0)
            car.send(wheel, signed)                    # every loop: keeps the car's 0.5 s timer fed

            ok, frame, t = video.read()
            if show_lines and ok:
                frame = lines.draw(frame, t)
            rgb = cv2.cvtColor(draw(frame, ok, direction, speed, wheel, args.dry_run), cv2.COLOR_BGR2RGB)
            screen.blit(pygame.image.frombuffer(rgb.tobytes(), SIZE, "RGB"), (0, 0))
            pygame.display.flip()
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping the car...")
        car.close()                                    # sends a stop 10 times
        video.close()
        pygame.quit()


if __name__ == "__main__":
    main()
