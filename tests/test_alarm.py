"""Run with:  python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roomwatch.alarm import ALARM, CLEARED, REPEAT, AlarmLogic  # noqa: E402
from roomwatch.configure import set_value  # noqa: E402


def feed(logic, counts, start=0.0, step=0.1):
    """Feed one count per ``step`` seconds; return [(time, event), ...]."""
    out = []
    for i, c in enumerate(counts):
        t = start + i * step
        out += [(round(t, 2), e) for e in logic.update(c, t)]
    return out


class AlarmTests(unittest.TestCase):
    def make(self, **kw):
        args = dict(max_people=5, trigger_seconds=3, clear_seconds=5, smoothing_seconds=1, repeat_minutes=0)
        args.update(kw)
        return AlarmLogic(**args)

    def test_exactly_limit_never_alarms(self):
        logic = self.make()
        self.assertEqual(feed(logic, [5] * 200), [])

    def test_over_limit_alarms_after_trigger_time(self):
        logic = self.make()
        events = feed(logic, [6] * 60)
        self.assertEqual(len(events), 1)
        t, e = events[0]
        self.assertEqual(e, ALARM)
        self.assertGreaterEqual(t, 3.0)
        self.assertLess(t, 4.5)
        self.assertTrue(logic.active)

    def test_short_spike_ignored(self):
        logic = self.make()
        self.assertEqual(feed(logic, [3] * 20 + [8] * 15 + [3] * 50), [])

    def test_single_bad_frames_do_not_reset_or_trigger(self):
        logic = self.make()
        counts = [6, 6, 6, 6, 2] * 12  # occasional missed detections
        events = feed(logic, counts)
        self.assertEqual([e for _, e in events], [ALARM])

    def test_clears_after_clear_time(self):
        logic = self.make()
        events = feed(logic, [7] * 40 + [4] * 80)
        self.assertEqual([e for _, e in events], [ALARM, CLEARED])
        self.assertFalse(logic.active)
        self.assertEqual(logic.peak, 7)

    def test_repeat_reminders(self):
        logic = self.make(repeat_minutes=1, smoothing_seconds=0)
        events = feed(logic, [9] * 150, step=1.0)
        self.assertEqual([e for _, e in events], [ALARM, REPEAT, REPEAT])

    def test_zero_trigger_is_immediate(self):
        logic = self.make(trigger_seconds=0, smoothing_seconds=0)
        self.assertEqual(logic.update(6, 0.0), [ALARM])


class ConfigureTests(unittest.TestCase):
    TEXT = [
        'room_name: "Room 1"',
        "alarm:",
        "  max_people: 5          # comment kept",
        "buzzer:",
        "  enabled: false",
        '  pin: 7                 # header pin',
        "web:",
        "  enabled: true",
    ]

    def test_set_values_keeps_comments(self):
        lines = list(self.TEXT)
        self.assertTrue(set_value(lines, "alarm.max_people", "7"))
        self.assertTrue(set_value(lines, "buzzer.enabled", "true"))
        self.assertTrue(set_value(lines, "buzzer.pin", "12"))
        self.assertTrue(set_value(lines, "room_name", 'Lab "A"'))
        self.assertEqual(lines[2], "  max_people: 7          # comment kept")
        self.assertEqual(lines[4], "  enabled: true")
        self.assertEqual(lines[5], '  pin: 12                 # header pin')
        self.assertEqual(lines[0], 'room_name: "Lab \\"A\\""')
        self.assertEqual(lines[7], "  enabled: true")  # web.enabled untouched

    def test_unknown_key(self):
        self.assertFalse(set_value(list(self.TEXT), "alarm.nope", "1"))


if __name__ == "__main__":
    unittest.main()
