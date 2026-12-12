"""Built-in web dashboard: live video, people count, alarm state and events. Standard library only."""

import base64
import hmac
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

log = logging.getLogger("roomwatch.web")

DASHBOARD = Path(__file__).with_name("dashboard.html")


def make_handler(app, password, stream_fps):
    page = DASHBOARD.read_bytes()
    frame_gap = 1.0 / max(1, int(stream_fps))

    class Handler(BaseHTTPRequestHandler):
        server_version = "RoomWatch"

        def log_message(self, fmt, *args):  # keep the journal quiet
            pass

        def _authorized(self):
            if not password:
                return True
            header = self.headers.get("Authorization", "")
            if header.startswith("Basic "):
                try:
                    _, _, given = base64.b64decode(header[6:]).decode("utf-8").partition(":")
                except Exception:
                    given = ""
                if hmac.compare_digest(given.encode(), password.encode()):
                    return True
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="RoomWatch"')
            self.end_headers()
            return False

        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0]
            if path == "/":
                self._send(page, "text/html; charset=utf-8")
            elif path == "/api/status":
                self._send(json.dumps(app.status()).encode(), "application/json")
            elif path in ("/snapshot.jpg", "/thermal.jpg"):
                jpeg = app.latest_jpeg("thermal" if path == "/thermal.jpg" else "main")
                if jpeg is None:
                    self._send(b"no frame yet", "text/plain", 503)
                else:
                    self._send(jpeg, "image/jpeg")
            elif path == "/stream.mjpg":
                self._stream("main")
            elif path == "/thermal.mjpg":
                self._stream("thermal")
            else:
                self._send(b"not found", "text/plain", 404)

        def _stream(self, view):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_id = -1
            try:
                while not app.stopping:
                    started = time.time()
                    last_id, jpeg = app.wait_jpeg(last_id, timeout=2.0, view=view)
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(max(0.0, frame_gap - (time.time() - started)))
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return Handler


class WebServer:
    def __init__(self, app, cfg):
        handler = make_handler(app, str(cfg.password or ""), cfg.stream_fps)
        self.httpd = ThreadingHTTPServer((cfg.host, int(cfg.port)), handler)
        self.httpd.daemon_threads = True
        self.port = int(cfg.port)

    def start(self):
        threading.Thread(target=self.httpd.serve_forever, name="web", daemon=True).start()
        log.info("Dashboard on http://<this-device-ip>:%d", self.port)
        return self

    def stop(self):
        self.httpd.shutdown()
