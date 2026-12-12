"""Alarm outputs: the event log and an optional GPIO buzzer."""

import csv
import logging
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

log = logging.getLogger("roomwatch.alerts")


class EventLog:
    def __init__(self, data_dir):
        self.path = Path(data_dir) / "events.csv"
        self.recent = deque(maxlen=50)
        self._lock = threading.Lock()
        if not self.path.exists():
            with open(self.path, "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(["time", "event", "people", "details"])

    def add(self, event, people="", details=""):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = [stamp, event, people, details]
        with self._lock:
            self.recent.appendleft({"time": stamp, "event": event, "people": people, "details": details})
            with open(self.path, "a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(row)
        log.info("EVENT %s people=%s %s", event, people, details)


class Buzzer:
    """Beeps a buzzer module on a Jetson header pin. Does nothing if disabled or GPIO is unavailable."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.available = False
        self._on = threading.Event()
        self._stop = threading.Event()
        if not cfg.enabled:
            return
        try:
            import Jetson.GPIO as GPIO

            self.GPIO = GPIO
            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BOARD)
            GPIO.setup(int(cfg.pin), GPIO.OUT, initial=self._level(False))
            self.available = True
            threading.Thread(target=self._run, name="buzzer", daemon=True).start()
            log.info("Buzzer ready on header pin %s", cfg.pin)
        except Exception as exc:
            log.warning("Buzzer disabled, GPIO not available: %s", exc)

    def _level(self, on):
        high = on if self.cfg.active_high else not on
        return self.GPIO.HIGH if high else self.GPIO.LOW

    def on(self):
        self._on.set()

    def off(self):
        self._on.clear()

    def _run(self):
        while not self._stop.is_set():
            if not self._on.wait(timeout=0.5):
                continue
            started = time.time()
            while self._on.is_set() and not self._stop.is_set():
                if time.time() - started > float(self.cfg.max_seconds):
                    self._on.clear()
                    break
                self.GPIO.output(int(self.cfg.pin), self._level(True))
                time.sleep(0.4)
                self.GPIO.output(int(self.cfg.pin), self._level(False))
                time.sleep(0.4)

    def close(self):
        self._stop.set()
        self._on.clear()
        if self.available:
            try:
                self.GPIO.output(int(self.cfg.pin), self._level(False))
                self.GPIO.cleanup()
            except Exception:
                pass
