"""The real car, as measured on 2026-12-24 (docs/calibration.md). One place for all its numbers."""

# Size (m).
WHEELBASE_M = 0.040
WIDTH_M = 0.034
CAMERA_FORWARD_M = 0.037          # camera ahead of the rear axle

# Camera, for 640x360 frames.
CAMERA_HEIGHT_M = 0.030
CAMERA_HFOV_DEG = 97.0
CAMERA_PITCH_DEG = -2.5           # negative = looking slightly up
CAMERA_K1 = 0.22

# Steering: the car turns much sharper to the right, and drifts right at Wheel 50%.
RADIUS_LEFT_M = 0.200             # Wheel 0%, with the stronger steering command (reach 96)
RADIUS_RIGHT_M = 0.102            # Wheel 100%
STRAIGHT_CURVATURE = 0.7          # 1/m to the right at Wheel 50% (measured 0.4-1.4)

# Speed % -> m/s. Not proportional: the car hardly moves below ~20%.
SPEED_PCT = (0, 12, 20, 25, 30, 40, 50, 100)
SPEED_MPS = (0, 0.015, 0.035, 0.20, 0.27, 0.42, 0.51, 0.83)   # 100%: from the box, not measured

DELAY_S = 0.24                    # command -> motion seen in our video
