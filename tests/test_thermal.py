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


@unittest.skipIf(np is None, "numpy/opencv not installed")
class DeviceSelectionTests(unittest.TestCase):
    """The webcam must never open the thermal camera, whatever number it gets."""

    def test_thermal_node_by_usb_id_or_format(self):
        from unittest import mock
        from roomwatch import thermal
        with mock.patch.object(thermal, "usb_id", return_value=("0bda", "5830")), \
                mock.patch.object(thermal, "list_formats", return_value=""):
            self.assertTrue(thermal.is_thermal_node(0))
        with mock.patch.object(thermal, "usb_id", return_value=("046d", "0825")), \
                mock.patch.object(thermal, "list_formats", return_value="Size: Discrete 256x384"):
            self.assertTrue(thermal.is_thermal_node(0))
        with mock.patch.object(thermal, "usb_id", return_value=("046d", "0825")), \
                mock.patch.object(thermal, "list_formats", return_value="Size: Discrete 1280x720"):
            self.assertFalse(thermal.is_thermal_node(0))

    def test_auto_finds_thermal_on_the_webcams_configured_number(self):
        from unittest import mock
        from roomwatch import thermal
        with mock.patch.object(thermal.sys, "platform", "linux"), \
                mock.patch.object(thermal, "video_nodes", return_value=[0, 1, 2, 3]), \
                mock.patch.object(thermal, "is_thermal_node", side_effect=lambda n: n in (0, 1)):
            self.assertEqual(thermal.candidates("auto", skip=0), ["/dev/video0", "/dev/video1"])
        with mock.patch.object(thermal.sys, "platform", "linux"), \
                mock.patch.object(thermal, "video_nodes", return_value=[0, 2]), \
                mock.patch.object(thermal, "is_thermal_node", return_value=False):
            self.assertEqual(thermal.candidates("auto", skip=0), ["/dev/video2"])

    def test_webcam_skips_thermal_node(self):
        from unittest import mock
        from roomwatch import camera
        from roomwatch.config import Config
        cam = camera.Camera(Config({"device": 0, "width": 1280, "height": 720, "fps": 30,
                                    "rotate": 0, "flip": False}))
        tried = []
        with mock.patch.object(camera.sys, "platform", "linux"), \
                mock.patch.object(camera, "video_nodes", return_value=[0, 1, 2]), \
                mock.patch.object(camera, "is_thermal_node", side_effect=lambda n: n in (0, 1)), \
                mock.patch.object(cam, "_open_one", side_effect=lambda d: tried.append(d) or "cap"):
            self.assertEqual(cam._open(), "cap")
        self.assertEqual(tried, [2])
        self.assertEqual(cam.active_device, 2)
