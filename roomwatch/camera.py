"""Threaded camera reader that always serves the newest frame and reconnects on its own."""

import logging
import sys
import threading
import time
from pathlib import Path

import cv2

log = logging.getLogger("roomwatch.camera")

VIDEO_FILE_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}


class Camera:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg.device
        if isinstance(self.device, str) and self.device.isdigit():
            self.device = int(self.device)
        self.is_file = isinstance(self.device, str) and Path(self.device).suffix.lower() in VIDEO_FILE_EXTS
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
        cap, thermal = self._open_one(self.device)
        if thermal and isinstance(self.device, int):
            # the numbered device is the thermal camera; look for the real webcam after it
            for dev in range(self.device + 1, self.device + 6):
                cap, thermal = self._open_one(dev)
                if cap is not None:
                    break
        return cap

    def _open_one(self, device):
        """Returns (capture or None, looked_like_thermal_camera)."""
        if sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(device)
        if not cap.isOpened():
            cap.release()
            return None, False
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg.height))
        cap.set(cv2.CAP_PROP_FPS, int(self.cfg.fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w == 256 and h in (192, 384):  # Topdon TC001 signature
            cap.release()
            return None, True
        log.info("Camera %s opened at %dx%d", device, w, h)
        return cap, False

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
