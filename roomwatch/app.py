"""Main loop: camera -> detector -> alarm logic -> buzzer, dashboard and logs."""

import csv
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from . import __version__
from .alarm import ALARM, CLEARED, REPEAT, AlarmLogic
from .alerts import Buzzer, EventLog
from .camera import Camera
from .thermal import colorize, open_thermal, person_temperature
from .web import WebServer

log = logging.getLogger("roomwatch")

RED, GREEN, WHITE, BLACK = (60, 60, 230), (90, 200, 90), (255, 255, 255), (0, 0, 0)


class App:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data_dir = Path(cfg.storage.data_dir)
        self.snap_dir = self.data_dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        self.stopping = False
        self.ready = False
        self.message = "Starting"
        self.backend = None
        self.fps = 0.0
        self.count = 0
        self.people = []
        self.scene_max = None

        a = cfg.alarm
        self.alarm = AlarmLogic(a.max_people, a.trigger_seconds, a.clear_seconds,
                                a.smoothing_seconds, a.repeat_minutes)
        self.events = EventLog(self.data_dir)
        self.buzzer = Buzzer(cfg.buzzer)
        self.camera = Camera(cfg.camera)
        self.thermal = open_thermal(cfg.thermal, skip_device=self.camera.device)
        self._hot_logged = {}
        self.detector = None

        self._jpeg_cond = threading.Condition()
        self._annotated = None
        self._frame_id = 0
        self._jpeg = None
        self._jpeg_id = -1

    # ----------------------------------------------------------- web helpers
    def status(self):
        return {
            "version": __version__,
            "room_name": self.cfg.room_name,
            "ready": self.ready,
            "message": self.message,
            "count": self.count,
            "smoothed": self.alarm.smoothed,
            "max_people": self.alarm.max_people,
            "alarm_active": self.alarm.active,
            "alarm_peak": self.alarm.peak if self.alarm.active else None,
            "camera_online": self.camera.online,
            "backend": self.backend,
            "fps": round(self.fps, 1),
            "buzzer": "ready" if self.buzzer.available else "off",
            "thermal_status": self.thermal.status,
            "scene_max_c": self.scene_max,
            "high_temp_c": float(self.cfg.thermal.high_temp_c),
            "people": [{"id": p.track_id, "temp_c": None if p.temperature is None else round(p.temperature, 1)}
                       for p in self.people],
            "events": list(self.events.recent)[:15],
            "uptime_seconds": int(time.time() - self.started),
        }

    def wait_jpeg(self, last_id, timeout=2.0):
        with self._jpeg_cond:
            self._jpeg_cond.wait_for(lambda: self._frame_id != last_id or self.stopping, timeout)
            if self._annotated is None or self._frame_id == last_id:
                return last_id, None
            if self._jpeg_id != self._frame_id:
                self._jpeg = cv2.imencode(".jpg", self._annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                self._jpeg_id = self._frame_id
            return self._frame_id, self._jpeg

    def latest_jpeg(self):
        return self.wait_jpeg(-1, timeout=0)[1]

    # -------------------------------------------------------------- drawing
    def _annotate(self, frame, people, grid):
        img = frame.copy()
        alarm = self.alarm.active
        for p in people:
            x1, y1, x2, y2 = p.box
            color = RED if alarm else GREEN
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"#{p.track_id}" if p.track_id >= 0 else "person"
            if p.temperature is not None:
                label += f" {p.temperature:.1f}C"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ly = y1 if y1 - th - 8 >= 44 else y1 + th + 8  # keep labels below the status bar
            cv2.rectangle(img, (x1, ly - th - 8), (x1 + tw + 6, ly), color, -1)
            cv2.putText(img, label, (x1 + 3, ly - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)

        text = f"People: {len(people)} / limit {self.alarm.max_people}"
        if alarm:
            text += "   OVER CAPACITY"
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), BLACK, -1)
        cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, RED if alarm else WHITE, 2)
        cv2.putText(img, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (img.shape[1] - 230, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
        if alarm:
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), RED, 8)
        if grid is not None and self.cfg.thermal.show_inset:
            w = img.shape[1] // 4
            inset = colorize(grid, (w, w * 3 // 4), [p.thermal_rect for p in people if p.thermal_rect])
            img[img.shape[0] - inset.shape[0]:, img.shape[1] - w:] = inset
        return img

    # --------------------------------------------------------------- events
    def _snapshot(self, jpeg, tag):
        name = datetime.now().strftime(f"%Y%m%d-%H%M%S-{tag}.jpg")
        (self.snap_dir / name).write_bytes(jpeg)
        snaps = sorted(self.snap_dir.glob("*.jpg"))
        for old in snaps[:-int(self.cfg.storage.keep_snapshots)]:
            old.unlink(missing_ok=True)
        return name

    def _handle_events(self, events):
        limit, now_count = self.alarm.max_people, self.alarm.smoothed
        for ev in events:
            if ev == ALARM:
                jpeg = self.latest_jpeg()
                snap = self._snapshot(jpeg, "alarm") if jpeg else ""
                self.events.add("ALARM: over capacity", now_count, f"limit {limit}; {snap}")
                self.buzzer.on()
            elif ev == REPEAT:
                self.events.add("still over capacity", now_count, f"limit {limit}")
            elif ev == CLEARED:
                self.buzzer.off()
                self.events.add("alarm cleared", now_count, f"peak was {self.alarm.peak}")

    def _read_temperatures(self, people, frame, grid, now):
        if grid is None:
            self.scene_max = None
            return
        self.scene_max = round(float(grid.max()), 1)
        limit = float(self.cfg.thermal.high_temp_c)
        for p in people:
            p.temperature, p.thermal_rect = person_temperature(grid, p.box, frame.shape, self.cfg.thermal.map)
            if p.temperature is None or p.temperature < limit or p.track_id < 0:
                continue
            if now - self._hot_logged.get(p.track_id, 0) >= 600:
                self._hot_logged[p.track_id] = now
                self.events.add("high temperature", "", f"person #{p.track_id} reads {p.temperature:.1f} C")

    # ----------------------------------------------------------------- loop
    def run(self, detector_factory):
        self.camera.start()
        web = WebServer(self, self.cfg.web).start() if self.cfg.web.enabled else None
        self.message = "Loading the AI model (first start can take several minutes)"
        try:
            self.detector = detector_factory()
        except Exception:
            self.message = "AI model failed to load; see logs"
            raise
        self.backend = self.detector.backend
        self.ready = True
        self.message = "Monitoring"
        self.events.add("started", "", f"{self.backend}")

        counts_path = self.data_dir / "counts.csv"
        if not counts_path.exists():
            counts_path.write_text("time,max_people,avg_people,max_person_temp_c\n", encoding="utf-8")
        bucket, temps, bucket_start = [], [], time.time()
        last_id, was_offline = 0, False
        fps_frames, fps_start = 0, time.time()

        try:
            while not self.stopping:
                last_id, frame = self.camera.read(last_id, timeout=1.0)
                now = time.time()
                if frame is None:
                    if not self.camera.online and not was_offline:
                        was_offline = True
                        self.message = "Camera offline, reconnecting"
                        self.events.add("camera offline", "", "")
                    continue
                if was_offline:
                    was_offline = False
                    self.events.add("camera back online", "", "")
                self.message = "Monitoring"

                people = self.detector.track(frame)
                grid = self.thermal.latest()
                self._read_temperatures(people, frame, grid, now)
                self.people, self.count = people, len(people)
                events = self.alarm.update(len(people), now)

                annotated = self._annotate(frame, people, grid)
                with self._jpeg_cond:
                    self._annotated = annotated
                    self._frame_id += 1
                    self._jpeg_cond.notify_all()
                self._handle_events(events)

                fps_frames += 1
                if now - fps_start >= 2.0:
                    self.fps = fps_frames / (now - fps_start)
                    fps_frames, fps_start = 0, now

                bucket.append(len(people))
                temps += [p.temperature for p in people if p.temperature is not None]
                if now - bucket_start >= float(self.cfg.storage.log_counts_every_seconds):
                    with open(counts_path, "a", newline="", encoding="utf-8") as fh:
                        csv.writer(fh).writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                 max(bucket), round(sum(bucket) / len(bucket), 2),
                                                 round(max(temps), 1) if temps else ""])
                    bucket, temps, bucket_start = [], [], now
        finally:
            self.stopping = True
            with self._jpeg_cond:
                self._jpeg_cond.notify_all()
            self.buzzer.close()
            self.thermal.stop()
            self.camera.stop()
            if web:
                web.stop()
