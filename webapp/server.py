"""Smartphone web app (FR-W1, FR-W2): watch and run a race from the phone's browser.

  python -m webapp.server                                  # simulator; the track is chosen on the page
  python -m webapp.server --track snake                    # start on another track
  python -m webapp.server --track random --style dark_mat --seed 42 --car-profile recordings/car.json

Then open the printed address on a phone on the same network (or on this computer).
Python standard library only: nothing to install beyond requirements.txt.

Endpoints
  GET  /            the page (webapp/static/index.html)
  GET  /video       live overlay video (MJPEG: a stream of JPEG pictures)
  GET  /status      JSON: state, Wheel %, Speed %, laps, lap times, race clock
  GET  /tracks      simulator tracks to choose from
  POST /start /stop /estop /new-race /mode {"mode": "auto"|"manual"} /track {"track": id}
       /drive {"wheel": 0-100, "speed": 0-100}   (manual mode only)
Every request carries the phone's id (?client=...); /estop works for every phone.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.camera import CameraParams, real_camera  # noqa: E402
from sim.simulator import SimCar, Simulator  # noqa: E402
from sim.track import make_track  # noqa: E402
from sim.vehicle import real_vehicle  # noqa: E402
from webapp.session import RaceSession, SessionConfig  # noqa: E402

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# Simulator tracks the page can choose from: id -> (label, preset, style, seed).
TRACKS = {"oval": ("Oval · white board", "oval_s", "white_board", 0),
          "snake": ("Snake · dark mat", "snake", "dark_mat", 0)}
TRACKS["pink"] = ("Pink board · real car", "pink_board", "pink_board", 0)
TRACKS.update({f"random{i}": (f"Random {i}", "random", "random", i) for i in range(1, 11)})


def sim_car_maker(preset: str, style: str, seed: int):
    """A function that builds a fresh simulator race on this track."""
    def make_car():
        real = preset == "pink_board"                # the other tracks were made for the first guess of the car
        sim = Simulator(make_track(preset, style, seed=seed), real_camera() if real else CameraParams(),
                        vehicle=real_vehicle() if real else None, seed=seed)
        return SimCar(sim, realtime=True)
    return make_car


def make_handler(session: RaceSession):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):                # quiet: the page polls often
            pass

        def _client(self) -> str:
            return parse_qs(urlparse(self.path).query).get("client", [""])[0][:64]

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                with open(os.path.join(STATIC, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/status":
                client = self._client()
                session.seen(client)
                self._json(session.status(client))
            elif path == "/tracks":
                self._json([{"id": k, "label": v[0]} for k, v in session.tracks.items()])
            elif path == "/video":
                self._video()
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            path, client = urlparse(self.path).path, self._client()
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except json.JSONDecodeError:
                body = {}
            if path == "/estop":                     # any phone, any time
                session.emergency_stop()
                return self._json(session.status(client))
            actions = {
                "/start": session.start,
                "/stop": session.stop,
                "/new-race": session.new_race,
                "/track": lambda: session.set_track(str(body.get("track", ""))),
                "/mode": lambda: session.set_mode(str(body.get("mode", ""))),
                "/drive": lambda: session.drive(body.get("wheel", 50), body.get("speed", 0)),
            }
            if path not in actions:
                return self._send(404, b"not found", "text/plain")
            if not session.claim(client):
                return self._json({"error": "Another phone is driving. You can still use the emergency stop."}, 409)
            actions[path]()
            self._json(session.status(client))

        def _video(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = -1
            try:
                while True:
                    last, jpeg = session.wait_frame(last)
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass                                 # the page closed the video

    return Handler


def local_ip(toward: str = "10.255.255.255") -> str:
    """This computer's address on the local network (for the phone). toward: an address on
    that network (the car's, on the car's WiFi: it has no internet, so the default is no use)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((toward, 1))                       # no packet is sent; picks the interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="oval", help="start on this track: " + ", ".join(TRACKS)
                    + "; or a preset (oval_s, snake, random) with --style / --seed")
    ap.add_argument("--style", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--race-seconds", type=float, default=60.0, help="a race stops after this long (0 = no limit)")
    ap.add_argument("--no-record", action="store_true", help="do not save runs under recordings/")
    ap.add_argument("--car-profile", default=None, help="learned car (JSON), kept race to race")
    args = ap.parse_args()

    tracks = {k: (label, sim_car_maker(p, st, sd)) for k, (label, p, st, sd) in TRACKS.items()}
    if args.track in TRACKS and args.style is None:
        track_id = args.track
    else:                                            # a track from the command line, added to the list
        style = args.style or "white_board"
        track_id = f"{args.track}-{style}-{args.seed}"
        tracks[track_id] = (f"{args.track} · {style} · {args.seed}", sim_car_maker(args.track, style, args.seed))

    cfg = SessionConfig(race_seconds=args.race_seconds, record_dir=None if args.no_record else "recordings",
                        car_profile=args.car_profile)
    session = RaceSession(tracks[track_id][1], cfg, source="sim", tracks=tracks, track=track_id)
    session.start_thread()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(session))
    server.daemon_threads = True
    print(f"Race web app ({tracks[track_id][0]}) - open on the phone:  http://{local_ip()}:{args.port}")
    print(f"On this computer: http://localhost:{args.port}    Ctrl+C to quit")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
        server.server_close()


if __name__ == "__main__":
    main()
