"""Entry point: python -m roomwatch --config config.yaml"""

import argparse
import logging
import logging.handlers
import signal
import sys
from pathlib import Path

from . import __version__
from .config import load_config


def setup_logging(data_dir, quiet_ultralytics=True):
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    fileh = logging.handlers.RotatingFileHandler(Path(data_dir) / "roomwatch.log",
                                                 maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fileh.setFormatter(fmt)
    root.addHandler(fileh)
    if quiet_ultralytics:
        logging.getLogger("ultralytics").setLevel(logging.WARNING)


def main():
    parser = argparse.ArgumentParser(prog="roomwatch", description="People counter with over-capacity alarm")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--prepare", action="store_true",
                        help="download the model and build the TensorRT engine, then exit")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg.storage.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(data_dir, quiet_ultralytics=not args.prepare)
    log = logging.getLogger("roomwatch")
    log.info("RoomWatch %s starting with %s", __version__, Path(args.config).resolve())

    from .detector import PersonDetector

    def make_detector():
        return PersonDetector(cfg.detector, data_dir / "models")

    if args.prepare:
        det = make_detector()
        print(f"READY backend={det.backend}")
        return 0

    from .app import App

    app = App(cfg)

    def stop(signum, _frame):
        log.info("Stopping (signal %s)", signum)
        app.stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    app.run(make_detector)
    log.info("Stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
