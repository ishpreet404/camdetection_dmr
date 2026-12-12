"""Person detection and tracking with Ultralytics YOLO, using TensorRT on Jetson when possible."""

import contextlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("roomwatch.detector")


@dataclass
class Person:
    box: tuple          # x1, y1, x2, y2 in pixels
    confidence: float
    track_id: int       # -1 until the tracker has confirmed the person
    temperature: float = None   # head temperature in C, when the thermal camera sees them
    thermal_rect: tuple = None


@contextlib.contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class PersonDetector:
    def __init__(self, cfg, models_dir):
        import torch
        from ultralytics import YOLO

        self.cfg = cfg
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        wanted = str(cfg.device).lower()
        if wanted == "auto":
            self.device = 0 if torch.cuda.is_available() else "cpu"
        elif wanted == "cpu":
            self.device = "cpu"
        else:
            self.device = int(wanted)
        on_gpu = self.device != "cpu"

        weights = self.models_dir / cfg.model
        with _cwd(self.models_dir):  # first run downloads the weights into models_dir
            pt_model = YOLO(cfg.model if not weights.exists() else str(weights))

        self.model = None
        self.half = bool(cfg.half) and on_gpu
        if cfg.use_tensorrt and on_gpu:
            self.model = self._load_tensorrt(pt_model, weights)
        if self.model is None:
            self.model = pt_model
            self.backend = f"PyTorch ({'GPU, FP16' if self.half else 'GPU' if on_gpu else 'CPU'})"
        log.info("Detector ready: %s, model %s", self.backend, cfg.model)

    def _load_tensorrt(self, pt_model, weights):
        from ultralytics import YOLO

        engine = weights.with_suffix(".engine")
        for attempt in (1, 2):
            try:
                if not engine.exists():
                    log.info("Building TensorRT engine for %s; this takes several minutes the first time", weights.name)
                    with _cwd(self.models_dir):
                        out = pt_model.export(format="engine", half=bool(self.cfg.half),
                                              imgsz=int(self.cfg.imgsz), device=self.device, verbose=False)
                    engine = Path(out)
                model = YOLO(str(engine), task="detect")
                model.predict(np.zeros((int(self.cfg.imgsz), int(self.cfg.imgsz), 3), np.uint8),
                              imgsz=int(self.cfg.imgsz), device=self.device, verbose=False)
                self.backend = f"TensorRT ({'FP16' if self.cfg.half else 'FP32'}, GPU)"
                return model
            except Exception as exc:  # stale engine, missing tensorrt, export failure...
                log.warning("TensorRT attempt %d failed: %s", attempt, exc)
                if engine.exists():
                    engine.unlink(missing_ok=True)
        log.warning("Falling back to PyTorch on the GPU")
        return None

    def track(self, frame):
        kwargs = dict(persist=True, classes=[0], conf=float(self.cfg.confidence),
                      imgsz=int(self.cfg.imgsz), tracker=self.cfg.tracker,
                      device=self.device, verbose=False)
        if self.half and not self.backend.startswith("TensorRT"):
            kwargs["half"] = True
        result = self.model.track(frame, **kwargs)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(xyxy)
        return [Person(tuple(int(v) for v in b), float(c), int(i)) for b, c, i in zip(xyxy, conf, ids)]
