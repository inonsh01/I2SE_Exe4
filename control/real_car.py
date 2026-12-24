"""The real car, as measured on 2026-12-24 (docs/calibration.md). One place for all its numbers."""

# Size (m).
WHEELBASE_M = 0.040
WIDTH_M = 0.034
CAMERA_FORWARD_M = 0.037          # camera ahead of the rear axle

# Camera, for 640x360 frames.
CAMERA_HEIGHT_M = 0.033           # fits the 12 cm road in the videos; by ruler 3.0-3.2 cm
CAMERA_HFOV_DEG = 97.0
CAMERA_PITCH_DEG = -2.5           # negative = looking slightly up
CAMERA_K1 = 0.22

# Steering: the car turns much sharper to the right, and drifts right at Wheel 50%.
RADIUS_LEFT_M = 0.180             # Wheel 0%, with the stronger command: 20 cm by hand, ~15-18 while driving
RADIUS_RIGHT_M = 0.102            # Wheel 100%
STEER_REACH_LEFT, STEER_REACH_RIGHT = 96, 64   # steering command strength (car/commands.py)
STRAIGHT_CURVATURE = 0.7          # 1/m to the right at Wheel 50% (measured 0.4-1.4)

# Speed % -> m/s. Not proportional: the car hardly moves below ~20%.
SPEED_PCT = (0, 12, 20, 25, 30, 40, 50, 100)
SPEED_MPS = (0, 0.015, 0.035, 0.23, 0.30, 0.42, 0.51, 0.83)   # 25, 30%: from driving; 100%: from the box

# Fitted to the first real run (0.24 s by eye was this delay and lag together).
DELAY_S = 0.18                    # command -> the wheels start to turn, as seen in our video
STEER_LAG_S = 0.05                # how slowly the steering follows


def make_perception():
    """Perception set up for the real car's camera."""
    from .camera_model import CameraModelParams
    from .perception import Perception, PerceptionConfig

    camera = CameraModelParams(hfov_deg=CAMERA_HFOV_DEG, height_m=CAMERA_HEIGHT_M,
                               pitch_deg=CAMERA_PITCH_DEG, k1=CAMERA_K1)
    return Perception(PerceptionConfig(camera=camera, car_half_width_m=WIDTH_M / 2, calib_many_dashes=7))
