"""Show the car's live video, and save a clip and the measured frame rate. Sends no commands.

  python tools/car_view.py                      # the real car (join its WiFi first)
  python tools/car_view.py --source clip.mp4    # try it on a video file
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from car.video import RTSP_URL, CarVideo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=RTSP_URL)
    ap.add_argument("--seconds", type=float, default=30.0)
    args = ap.parse_args()

    out_dir = Path(__file__).resolve().parents[1] / "recordings" / time.strftime("car_view_%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True)
    writer = cv2.VideoWriter(str(out_dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    video, times = CarVideo(args.source), []
    print("Connecting... press q in the video window to stop.")
    start = time.monotonic()
    try:
        while time.monotonic() - start < args.seconds:
            ok, frame, t = video.read()
            if frame is not None and (not times or t != times[-1]):   # a new frame
                times.append(t)
                writer.write(frame)
            view = frame.copy() if frame is not None else np.zeros((360, 640, 3), np.uint8)
            if not ok:
                cv2.putText(view, "NO VIDEO", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("car", view)
            if cv2.waitKey(5) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        video.close()
        writer.release()
        cv2.destroyAllWindows()

    gaps = np.diff(times)
    result = {
        "source_size": video.source_size,
        "frames": len(times),
        "connect_s": round(times[0] - start, 2) if times else None,
        "fps": round(float(1 / gaps.mean()), 1) if len(gaps) else None,
        "longest_gap_s": round(float(gaps.max()), 2) if len(gaps) else None,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("Saved in", out_dir)


if __name__ == "__main__":
    main()
