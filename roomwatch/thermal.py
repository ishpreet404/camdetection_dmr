"""Thermal camera support (Topdon TC001).

Written from the TC001's community-documented format; not yet verified on real hardware.

The TC001 shows up as a USB video device sending 256x384 YUYV frames. The top
256x192 half is a picture; the bottom half holds raw temperature data, two bytes
per pixel: celsius = (byte1 * 256 + byte0) / 64 - 273.15.

Quick hardware check (stop the service first):  python -m roomwatch.thermal
"""

import glob
import logging
import os
import re
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

log = logging.getLogger("roomwatch.thermal")

W, H = 256, 192


HIK_ROWS = 392       # 2bdf:0102 cameras: 192 rows of sensor counts, 4 info rows, 192 image rows, 4 summary rows
HIK_SUMMARY_ROW = 388


def decode(frame):
    """Raw thermal frame -> 192x256 grid of degrees C (either supported camera layout)."""
    frame = np.asarray(frame)
    if frame.size == W * H * 2 * 2:
        return _decode_tc001(frame)
    if frame.size == W * HIK_ROWS * 2:
        return _decode_hik(frame)
    raise ValueError(f"unexpected frame size {frame.shape}")


def _decode_tc001(frame):
    """Classic TC001 (0bda:5830): bottom half is temperature, kelvin * 64."""
    frame = frame.reshape(H * 2, W, 2)
    raw = frame[H:, :, 1].astype(np.uint16) * 256 + frame[H:, :, 0]
    return raw.astype(np.float32) / 64.0 - 273.15


def hik_summary(frame):
    """(min C, max C) the camera itself reports in a 256x392 frame, or None if absent."""
    frame = np.asarray(frame).reshape(HIK_ROWS, W, 2)
    row = frame[HIK_SUMMARY_ROW, :10]
    words = row[:, 1].astype(np.uint16) * 256 + row[:, 0]
    if words[0] != 0xFFFF or words[1] != 0xEEEE:
        return None
    t_max = float(words[2]) / 64.0 - 50.0
    t_min = float(words[5]) / 64.0 - 50.0
    if not -40.0 <= t_min <= t_max <= 400.0:
        return None
    return t_min, t_max


def _decode_hik(frame):
    """2bdf:0102 cameras: the top rows are uncalibrated sensor counts, and the camera's own
    calibrated minimum and maximum sit in the summary row. Scale the counts between them."""
    summary = hik_summary(frame)
    if summary is None:
        raise ValueError("no temperature summary in frame")
    t_min, t_max = summary
    frame = frame.reshape(HIK_ROWS, W, 2)
    counts = (frame[:H, :, 1].astype(np.uint16) * 256 + frame[:H, :, 0]).astype(np.float32)
    c_min, c_max = float(counts.min()), float(counts.max())
    if c_max - c_min < 1.0:
        return np.full((H, W), (t_min + t_max) / 2.0, np.float32)
    return t_min + (counts - c_min) * ((t_max - t_min) / (c_max - c_min))


def probe_tc001(device):
    """Open ``device`` as a TC001. Returns (capture, "") or (None, why it was rejected)."""
    linux = sys.platform.startswith("linux")
    m = re.fullmatch(r"/dev/video(\d+)", str(device))
    if m:  # OpenCV's V4L2 backend wants the number, not the path
        device = int(m.group(1))
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2 if linux else cv2.CAP_ANY)
    if not cap.isOpened():
        cap.release()
        return None, "could not open (busy, or not a capture device)"
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H * 2)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # keep the raw bytes
    # Judge by a real frame; the size the driver reports is not reliable.
    shape = None
    for _ in range(15):
        ok, frame = cap.read()
        if ok and frame is not None:
            shape = frame.shape
            if frame.size in (W * H * 4, W * HIK_ROWS * 2):
                return cap, ""
    reported = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    if shape is None:
        return None, f"opened but gave no frames (driver reports {reported[0]}x{reported[1]})"
    return None, f"frames have shape {shape}, expected {W}x{H * 2} or {W}x{HIK_ROWS} raw (driver reports {reported[0]}x{reported[1]})"


def open_tc001(device):
    """Open ``device`` and return the capture only if it really is a TC001."""
    return probe_tc001(device)[0]


TC001_USB_IDS = {("0bda", "5830"), ("2bdf", "0102")}


def node_path(device):
    return f"/dev/video{device}" if isinstance(device, int) else str(device)


def video_nodes():
    """Numbers of all /dev/videoN nodes, in order."""
    nums = [re.sub(r"\D", "", p) for p in glob.glob("/dev/video*")]
    return sorted(int(n) for n in nums if n)


def usb_id(device):
    """(vendor, product) of the USB device behind a video node, or None."""
    name = os.path.basename(os.path.realpath(node_path(device)))
    path = os.path.realpath(f"/sys/class/video4linux/{name}/device")
    for _ in range(4):
        try:
            with open(os.path.join(path, "idVendor")) as f:
                vendor = f.read().strip().lower()
            with open(os.path.join(path, "idProduct")) as f:
                return vendor, f.read().strip().lower()
        except OSError:
            path = os.path.dirname(path)
    return None


def list_formats(device):
    try:
        out = subprocess.run(["v4l2-ctl", "-d", node_path(device), "--list-formats-ext"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def is_thermal_node(device):
    """True if the video node belongs to a TC001 (by USB id, or by its 256x384 format)."""
    if usb_id(device) in TC001_USB_IDS:
        return True
    formats = list_formats(device)
    return "256x384" in formats or "256x392" in formats


def candidates(device, skip=None):
    if str(device).lower() != "auto":
        return [int(device) if str(device).isdigit() else device]
    if not sys.platform.startswith("linux"):
        return []
    nodes = video_nodes()
    known = [n for n in nodes if is_thermal_node(n)]
    if known:  # identified for certain, even if it is the webcam's configured number
        return [node_path(n) for n in known]
    return [node_path(n) for n in nodes if n != skip]


class NoThermal:
    status = "off"
    available = False

    def latest(self):
        return None

    def stop(self):
        pass


class SimulatedThermal(NoThermal):
    """Fake data for testing the display without a camera (thermal.device: simulate)."""

    status = "simulated"
    available = True

    def latest(self):
        grid = np.tile(np.linspace(22.0, 36.0, W, dtype=np.float32), (H, 1))
        return grid + np.random.normal(0, 0.1, grid.shape).astype(np.float32)


class TC001Thermal:
    def __init__(self, cfg, skip_device=None):
        self.cfg = cfg
        self.skip = skip_device
        self.status = "searching"
        self.available = False
        self._temps = None
        self._time = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._run, name="thermal", daemon=True).start()

    def latest(self):
        """Newest temperature grid (192x256, degrees C), or None if stale or missing."""
        with self._lock:
            if self._temps is None or time.time() - self._time > 2.0:
                return None
            return self._temps

    def stop(self):
        self._stop.set()

    def _find(self):
        for dev in candidates(self.cfg.device, self.skip):
            cap = open_tc001(dev)
            if cap is not None:
                log.info("Thermal camera found on %s", dev)
                return cap, dev
        return None, None

    def _run(self):
        cap, dev, bad = None, None, 0
        while not self._stop.is_set():
            if cap is None:
                cap, dev = self._find()
                if cap is None:
                    self.status, self.available = "not found", False
                    self._stop.wait(10)
                    continue
                bad = 0
            ok, frame = cap.read()
            try:
                if not ok:
                    raise ValueError("no frame")
                temps = decode(frame)
            except ValueError as exc:
                bad += 1
                if bad > 20:
                    self.status, self.available = f"error on {dev}: {exc}", False
                    cap.release()
                    cap = None
                    self._stop.wait(3)
                continue
            bad = 0
            if not -30.0 < float(np.median(temps)) < 90.0:
                continue  # self-calibration frame
            with self._lock:
                self._temps, self._time = temps, time.time()
            self.status, self.available = f"ok ({dev})", True
        if cap is not None:
            cap.release()


def open_thermal(cfg, skip_device=None):
    if not cfg.enabled:
        return NoThermal()
    if str(cfg.device).lower() == "simulate":
        return SimulatedThermal()
    return TC001Thermal(cfg, skip_device)


def person_temperature(temps, box, frame_shape, mapping):
    """Head temperature for one person box.

    Maps the head area of the RGB box into thermal pixels using ``mapping`` (scale
    around the image centre plus offset, set once the cameras are mounted) and
    returns (degrees C, thermal rectangle), or (None, None) if outside the thermal view.
    """
    fh, fw = frame_shape[:2]
    th, tw = temps.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    head = (x1 + 0.2 * bw, y1, x2 - 0.2 * bw, y1 + 0.3 * bh)

    def to_thermal(x, y):
        u = (x / fw - 0.5) * float(mapping["scale_x"]) + 0.5 + float(mapping["offset_x"])
        v = (y / fh - 0.5) * float(mapping["scale_y"]) + 0.5 + float(mapping["offset_y"])
        return int(round(u * tw)), int(round(v * th))

    tx1, ty1 = to_thermal(head[0], head[1])
    tx2, ty2 = to_thermal(head[2], head[3])
    tx1, tx2 = max(0, tx1), min(tw, tx2)
    ty1, ty2 = max(0, ty1), min(th, ty2)
    if tx2 - tx1 < 2 or ty2 - ty1 < 2:
        return None, None
    return float(np.percentile(temps[ty1:ty2, tx1:tx2], 95)), (tx1, ty1, tx2, ty2)


def colorize(temps, size, rects=()):
    """False-colour picture of the temperature grid, with the sampled head areas outlined."""
    lo, hi = np.percentile(temps, 2), np.percentile(temps, 98)
    norm = np.clip((temps - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    for x1, y1, x2, y2 in rects:
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), (255, 255, 255), 1)
    return cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)


def render_view(temps, marks=(), size=(640, 480)):
    """Thermal picture for the dashboard: smooth false colour, each person's head area
    with its reading, and a cross on the hottest point. ``marks`` is [(rect, label), ...]."""
    lo, hi = np.percentile(temps, 2), np.percentile(temps, 98)
    norm = np.clip((temps - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
    img = cv2.resize(cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO), size, interpolation=cv2.INTER_CUBIC)
    th, tw = temps.shape
    sx, sy = size[0] / tw, size[1] / th
    white, black, font = (255, 255, 255), (0, 0, 0), cv2.FONT_HERSHEY_SIMPLEX

    def text(label, x, y, scale=0.6):
        (w, h), _ = cv2.getTextSize(label, font, scale, 2)
        x = int(min(max(x, 4), size[0] - w - 4))
        y = int(min(max(y, h + 6), size[1] - 6))
        cv2.putText(img, label, (x, y), font, scale, black, 4, cv2.LINE_AA)
        cv2.putText(img, label, (x, y), font, scale, white, 2, cv2.LINE_AA)

    for (x1, y1, x2, y2), label in marks:
        p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx) - 1, int(y2 * sy) - 1)
        cv2.rectangle(img, p1, p2, black, 4)
        cv2.rectangle(img, p1, p2, white, 2)
        text(label, p1[0], p1[1] - 8)
    hy, hx = np.unravel_index(int(np.argmax(temps)), temps.shape)
    cx, cy = int((hx + 0.5) * sx), int((hy + 0.5) * sy)
    cv2.drawMarker(img, (cx, cy), black, cv2.MARKER_CROSS, 22, 4)
    cv2.drawMarker(img, (cx, cy), white, cv2.MARKER_CROSS, 22, 2)
    text(f"max {float(temps.max()):.1f}C", cx + 14, cy + 6, 0.5)
    return img


def dump(device, out):
    """Print the raw layout of a thermal camera's frames so a new model can be supported."""
    devs = candidates(device)
    print("Dump devices:", devs)
    for dev in devs:
        m = re.fullmatch(r"/dev/video(\d+)", str(dev))
        num = int(m.group(1)) if m else dev
        cap = cv2.VideoCapture(num, cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H * 2)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        frame = None
        for _ in range(25):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        cap.release()
        if frame is None:
            print(f"{dev}: no frames")
            continue
        print(f"{dev}: usb {usb_id(dev)} fourcc {fcc.to_bytes(4, 'little')!r} shape {frame.shape} {frame.dtype}")
        if frame.size % (W * 2):
            continue
        np.save(out, frame)
        f = np.asarray(frame).reshape(-1, W, 2)
        rows = f.shape[0]
        u16 = f[:, :, 1].astype(np.uint16) * 256 + f[:, :, 0]

        def line(a, b):
            b0, b1, u = f[a:b, :, 0], f[a:b, :, 1], u16[a:b]
            print(f"r{a:03d}-{b - 1:03d} b0 {b0.min():3d}/{b0.mean():5.1f}/{b0.max():3d} "
                  f"b1 {b1.min():3d}/{b1.mean():5.1f}/{b1.max():3d} "
                  f"u16 {u.min():5d}/{int(np.median(u)):5d}/{u.max():5d}")

        for a in range(0, rows, 16):
            line(a, min(a + 16, rows))
        for r in (192, 193, 194, 195, 388, 389):
            if r < rows:
                print(f"words r{r}:", " ".join(str(int(v)) for v in u16[r, :14]))
        if frame.size == W * HIK_ROWS * 2:
            print("camera summary (min C, max C):", hik_summary(frame))
        print("single rows:")
        for a in list(range(0, 2)) + list(range(190, 202)) + list(range(max(0, rows - 10), rows)):
            if a < rows:
                line(a, a + 1)
        for start in (192, 196, 200):
            if start + H <= rows:
                t = u16[start:start + H]
                c = t[H // 2 - 8:H // 2 + 8, W // 2 - 8:W // 2 + 8]
                print(f"temp@{start}: median {int(np.median(t))} centre {int(np.median(c))} "
                      f"-> /64-273.15 = {np.median(t) / 64 - 273.15:.1f} C, centre {np.median(c) / 64 - 273.15:.1f} C")
        print(f"raw frame saved to {out}")
        return 0
    print("nothing to dump")
    return 1


def main():
    """Hardware check: find the TC001, print temperatures, save a picture."""
    import argparse

    parser = argparse.ArgumentParser(description="Topdon TC001 check")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="thermal-test.png")
    parser.add_argument("--dump", action="store_true", help="print the raw frame layout")
    args = parser.parse_args()
    if args.dump:
        return dump(args.device, args.out)

    devs = candidates(args.device)
    print("Checking devices:", devs or "none (auto-detect needs Linux; pass --device)")
    for dev in devs:
        ident = ""
        if sys.platform.startswith("linux"):
            ident = f" [usb id {':'.join(usb_id(dev) or ('?', '?'))}, thermal={is_thermal_node(dev)}]"
        cap, why = probe_tc001(dev)
        if cap is None:
            print(f"  {dev}{ident}: {why}")
            continue
        print(f"  {dev}: looks like a TC001, reading...")
        good = None
        deadline = time.time() + 10
        while time.time() < deadline:
            ok, frame = cap.read()
            if not ok:
                continue
            try:
                temps = decode(frame)
            except ValueError as exc:
                print("   ", exc)
                break
            if -30.0 < float(np.median(temps)) < 90.0:
                good = temps
                break
        cap.release()
        if good is None:
            print("    no valid temperature frame")
            continue
        print(f"    min {good.min():.1f} C   max {good.max():.1f} C   "
              f"centre {good[H // 2, W // 2]:.1f} C   median {np.median(good):.1f} C")
        cv2.imwrite(args.out, colorize(good, (W * 3, H * 3)))
        print(f"    picture saved to {args.out}")
        print(f"THERMAL OK device={dev}")
        return 0
    print("THERMAL NOT FOUND. Is the camera plugged in, and is the RoomWatch service stopped?")
    return 1


if __name__ == "__main__":
    sys.exit(main())
