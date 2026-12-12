"""Threaded camera reader that always serves the newest frame and reconnects on its own."""

import logging
import sys
import threading
import time
from pathlib import Path

import cv2

from .thermal import is_thermal_node, video_nodes

log = logging.getLogger("roomwatch.camera")

VIDEO_FILE_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}


class Camera:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg.device
        if isinstance(self.device, str) and self.device.isdigit():
            self.device = int(self.device)
        self.is_file = isinstance(self.device, str) and Path(self.device).suffix.lower() in VIDEO_FILE_EXTS
        self.active_device = self.device
        self._cap = None
        self._cond = threading.Condition()
        self._frame = None
        self._frame_id = 0
        self._last_ok = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)

    # ------------------------------------------------------------------ public
    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3)
        if self._cap is not None:
            self._cap.release()

    @property
    def online(self):
        return time.time() - self._last_ok < 3.0

    def read(self, last_id=0, timeout=1.0):
        """Wait for a frame newer than ``last_id``. Returns (frame_id, frame) or (last_id, None)."""
        with self._cond:
            self._cond.wait_for(lambda: self._frame_id != last_id or self._stop.is_set(), timeout)
            if self._frame_id == last_id:
                return last_id, None
            return self._frame_id, self._frame

    # ---------------------------------------------------------------- internal
    def _open(self):
        if self.is_file:
            cap = cv2.VideoCapture(self.device)
            return cap if cap.isOpened() else None
        if not (isinstance(self.device, int) and sys.platform.startswith("linux")):
            return self._open_one(self.device)
        # Try the configured number first, then every other camera, never the thermal one.
        order = [self.device] + [n for n in video_nodes() if n != self.device]
        for dev in order:
            if is_thermal_node(dev):
                continue
            cap = self._open_one(dev)
            if cap is not None:
                self.active_device = dev
                return cap
        return None

    def _open_one(self, device):
        """Open a webcam and check it really delivers ordinary pictures."""
        if sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(device)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg.height))
        cap.set(cv2.CAP_PROP_FPS, int(self.cfg.fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame = None
        for _ in range(10):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            frame = None
        if frame is None or tuple(frame.shape[:2]) in ((384, 256), (392, 256), (192, 256)):
            cap.release()  # no pictures, or a thermal camera frame
            return None
        log.info("Camera %s opened at %dx%d", device, frame.shape[1], frame.shape[0])
        return cap

    def _transform(self, frame):
        rot = int(self.cfg.rotate) % 360
        if rot == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rot == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.cfg.flip:
            frame = cv2.flip(frame, 1)
        return frame

    def _run(self):
        failures = 0
        file_delay = 0.0
        warned = False
        while not self._stop.is_set():
            if self._cap is None:
                self._cap = self._open()
                if self._cap is None:
                    if not warned:
                        log.warning("Camera %s not available, retrying every 2 s", self.device)
                        warned = True
                    time.sleep(2)
                    continue
                warned = False
                failures = 0
                if self.is_file:
                    fps = self._cap.get(cv2.CAP_PROP_FPS) or 25
                    file_delay = 1.0 / max(1.0, fps)

            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self.is_file:  # loop the test video
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                failures += 1
                if failures > 30:
                    log.warning("Camera %s stopped delivering frames, reconnecting", self.device)
                    self._cap.release()
                    self._cap = None
                    time.sleep(1)
                continue

            failures = 0
            frame = self._transform(frame)
            with self._cond:
                self._frame = frame
                self._frame_id += 1
                self._last_ok = time.time()
                self._cond.notify_all()
            if self.is_file:
                time.sleep(file_delay)
