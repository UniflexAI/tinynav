import json, os, time, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

clock = time.monotonic
gate = threading.Condition()
latest = None
demand = 0
state = "等待相机与定位"


def publish(frame):
    global latest
    with gate:
        latest = frame
        gate.notify_all()


def active():
    return clock() < demand


class Page(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        global demand
        route, _, query = self.path.partition("?")
        if route in ("/", "/go2/", "/go2", "/go2/index.html"):
            data = Path("/web/index.html").read_bytes()
            mime = "text/html; charset=utf-8"
        elif route in ("/go2.png", "/go2/go2.png"):
            data = Path("/web/go2.png").read_bytes()
            mime = "image/png"
        elif route in ("/frame", "/frame82"):
            demand = clock() + 4
            with gate:
                gate.wait_for(
                    lambda: (
                        latest
                        and clock() - latest["ts"] < 1
                        and query != str(latest["id"])
                    ),
                    0.85,
                )
                frame = latest
            if frame:
                # The App needs one JPEG only. Keep legacy consumers unchanged.
                skip = ("cam", "img", "clean") if route == "/frame82" else ("shaded",)
                frame = {k: v for k, v in frame.items() if k not in skip}
            try:
                t, *hz = json.loads(Path("/live/status.json").read_text())
                if clock() - t > 2:
                    hz = None
            except (OSError, ValueError):
                hz = None
            data = json.dumps(
                dict(
                    frame=frame if frame and clock() - frame["ts"] < 1 else None,
                    hz=hz,
                    state=state,
                )
            ).encode()
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        for k, v in [
            ("Content-Type", mime),
            ("Cache-Control", "no-store"),
            ("Content-Length", str(len(data))),
            ("Cross-Origin-Resource-Policy", "same-origin"),
            ("X-Frame-Options", "SAMEORIGIN"),
        ]:
            self.send_header(k, v)
        if route in ("/frame", "/frame82"):
            origin = self.headers.get("Origin")
            host = os.environ["VIEW_BIND"]
            self.send_header("Vary", "Origin")
            if origin in {f"http://{host}:{port}" for port in (8000, 8080, 8781)}:
                self.send_header("Access-Control-Allow-Origin", origin)
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:
            pass


def start():
    http = ThreadingHTTPServer((os.environ["VIEW_BIND"], 8777), Page)
    threading.Thread(target=http.serve_forever, daemon=True).start()
