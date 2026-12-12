"""Thermal decoding and head-temperature mapping on synthetic data (needs numpy and opencv)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
    from roomwatch.thermal import H, W, colorize, decode, person_temperature
except ImportError:  # plain Python without numpy/opencv
    np = None

MAP = {"scale_x": 1.25, "scale_y": 1.0, "offset_x": 0.0, "offset_y": 0.0}


def tc001_frame(temps):
    raw = np.round((temps + 273.15) * 64).astype(np.uint16)
    frame = np.zeros((H * 2, W, 2), np.uint8)
    frame[H:, :, 0] = raw & 0xFF
    frame[H:, :, 1] = raw >> 8
    return frame


@unittest.skipIf(np is None, "numpy/opencv not installed")
class ThermalTests(unittest.TestCase):
    def setUp(self):
        self.temps = np.full((H, W), 25.0, np.float32)
        self.temps[40:70, 113:143] = 36.5  # a warm head near the top centre

    def test_decode_roundtrip_any_layout(self):
        frame = tc001_frame(self.temps)
        for shaped in (frame, frame.reshape(1, -1), frame.reshape(H * 2, W * 2)):
            out = decode(shaped)
            self.assertEqual(out.shape, (H, W))
            self.assertAlmostEqual(float(out[50, 128]), 36.5, delta=0.02)
            self.assertAlmostEqual(float(out[0, 0]), 25.0, delta=0.02)

    def test_decode_rejects_wrong_size(self):
        with self.assertRaises(ValueError):
            decode(np.zeros((480, 640, 3), np.uint8))

    def test_person_in_view_gets_head_temperature(self):
        grid = decode(tc001_frame(self.temps))
        temp, rect = person_temperature(grid, (560, 150, 720, 650), (720, 1280, 3), MAP)
        self.assertAlmostEqual(temp, 36.5, delta=0.1)
        self.assertEqual(len(rect), 4)

    def test_person_outside_thermal_view(self):
        grid = decode(tc001_frame(self.temps))
        self.assertEqual(person_temperature(grid, (0, 100, 60, 600), (720, 1280, 3), MAP), (None, None))

    def test_colorize(self):
        self.assertEqual(colorize(self.temps, (320, 240), [(10, 10, 30, 30)]).shape, (240, 320, 3))


if __name__ == "__main__":
    unittest.main()
