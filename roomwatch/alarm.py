"""Over-capacity alarm logic. Pure Python, no camera or model needed, so it is unit-tested."""

from collections import deque
from statistics import median_low

ALARM = "alarm"
REPEAT = "repeat"
CLEARED = "cleared"


class AlarmLogic:
    """Turns a noisy per-frame people count into stable alarm events.

    * The raw count is smoothed with a rolling median over ``smoothing_seconds``,
      so one bad frame cannot raise or clear the alarm.
    * The alarm starts when the smoothed count stays above ``max_people`` for
      ``trigger_seconds``, and clears after it stays at or below the limit for
      ``clear_seconds``.
    * While the alarm is active, a reminder fires every ``repeat_minutes``
      (0 disables reminders).
    """

    def __init__(self, max_people=5, trigger_seconds=3.0, clear_seconds=5.0,
                 smoothing_seconds=1.0, repeat_minutes=10):
        self.max_people = int(max_people)
        self.trigger_seconds = float(trigger_seconds)
        self.clear_seconds = float(clear_seconds)
        self.smoothing_seconds = float(smoothing_seconds)
        self.repeat_seconds = float(repeat_minutes) * 60.0
        self._samples = deque()
        self.active = False
        self.smoothed = 0
        self.peak = 0
        self.active_since = None
        self._above_since = None
        self._below_since = None
        self._last_alert = None

    def update(self, count, now):
        """Feed one frame's count at time ``now`` (seconds). Returns a list of events."""
        self._samples.append((now, int(count)))
        while self._samples and now - self._samples[0][0] > self.smoothing_seconds:
            self._samples.popleft()
        self.smoothed = median_low(c for _, c in self._samples)
        over = self.smoothed > self.max_people
        events = []

        if not self.active:
            if over:
                if self._above_since is None:
                    self._above_since = now
                if now - self._above_since >= self.trigger_seconds:
                    self.active = True
                    self.active_since = now
                    self.peak = self.smoothed
                    self._last_alert = now
                    self._below_since = None
                    events.append(ALARM)
            else:
                self._above_since = None
        else:
            self.peak = max(self.peak, self.smoothed)
            if over:
                self._below_since = None
                if self.repeat_seconds > 0 and now - self._last_alert >= self.repeat_seconds:
                    self._last_alert = now
                    events.append(REPEAT)
            else:
                if self._below_since is None:
                    self._below_since = now
                if now - self._below_since >= self.clear_seconds:
                    self.active = False
                    self.active_since = None
                    self._above_since = None
                    self._below_since = None
                    events.append(CLEARED)
        return events
