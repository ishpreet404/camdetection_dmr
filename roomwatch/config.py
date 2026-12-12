"""Configuration loading: built-in defaults merged with config.yaml."""

import copy
import os
from pathlib import Path

import yaml

DEFAULTS = {
    "room_name": "Room 1",
    "camera": {
        "device": 0,          # 0, 1 ... or "/dev/video0", or a video file for testing
        "width": 1280,
        "height": 720,
        "fps": 30,
        "rotate": 0,          # 0, 90, 180, 270
        "flip": False,        # mirror horizontally
    },
    "detector": {
        "model": "yolo26n.pt",
        "use_tensorrt": True,
        "half": True,
        "imgsz": 640,
        "confidence": 0.40,
        "device": "auto",     # auto, cpu, 0
        "tracker": "bytetrack.yaml",
    },
    "alarm": {
        "max_people": 5,
        "trigger_seconds": 3.0,
        "clear_seconds": 5.0,
        "smoothing_seconds": 1.0,
        "repeat_minutes": 10,
    },
    "buzzer": {
        "enabled": False,
        "pin": 7,             # physical header pin number (BOARD numbering)
        "active_high": True,
        "max_seconds": 60,
    },
    "thermal": {
        "enabled": True,
        "device": "auto",     # auto, "/dev/video2", or "simulate"
        "high_temp_c": 38.0,
        "show_inset": True,
        "map": {"scale_x": 1.25, "scale_y": 1.0, "offset_x": 0.0, "offset_y": 0.0},
    },
    "web": {
        "enabled": True,
        "host": "0.0.0.0",
        "port": 8080,
        "password": "",
        "stream_fps": 12,
    },
    "storage": {
        "data_dir": "data",
        "keep_snapshots": 500,
        "log_counts_every_seconds": 60,
    },
}


class Config(dict):
    """dict with attribute access for nested sections."""

    def __getattr__(self, name):
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        return Config(value) if isinstance(value, dict) else value


def _merge(base, override):
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path):
    cfg = copy.deepcopy(DEFAULTS)
    path = Path(path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            _merge(cfg, yaml.safe_load(fh) or {})
    data_dir = Path(os.path.expanduser(str(cfg["storage"]["data_dir"])))
    if not data_dir.is_absolute():
        data_dir = path.resolve().parent / data_dir
    cfg["storage"]["data_dir"] = str(data_dir)
    return Config(cfg)
