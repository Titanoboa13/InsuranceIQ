"""Serving — Question limits for a public demo.

All visitors share one Gemini quota, so a single script could use it up for everyone. Two
limits protect it: one per visitor and hour, one for everybody per day.

Counters live in memory. That is enough for one API process, and it means visitors' addresses
are never written to disk. A restart resets them, which a demo can accept.
"""

from __future__ import annotations

import time
from collections import deque
from threading import Lock

_HOUR = 3600
_DAY = 24 * _HOUR


class RateLimiter:
    """Counts questions in sliding windows; a limit of 0 switches that limit off."""

    def __init__(self, per_visitor_hour: int, total_day: int) -> None:
        self._per_visitor_hour = per_visitor_hour
        self._total_day = total_day
        self._visitors: dict[str, deque[float]] = {}
        self._total: deque[float] = deque()
        self._lock = Lock()

    @staticmethod
    def _wait(times: deque[float], limit: int, window: int, now: float) -> float:
        """Drop expired entries and return the seconds until one more fits (0 = now)."""
        while times and times[0] <= now - window:
            times.popleft()
        return times[0] + window - now if limit and len(times) >= limit else 0.0

    def check(self, visitor: str) -> float:
        """Count one question, unless a limit is reached.

        Returns:
            0 if the question may be asked, otherwise the seconds to wait.
        """
        now = time.monotonic()
        with self._lock:
            # Forget visitors whose window has passed, so memory use stays bounded.
            for name in [n for n, t in self._visitors.items() if t[-1] <= now - _HOUR]:
                del self._visitors[name]
            own = self._visitors.get(visitor, deque())
            wait = max(
                self._wait(own, self._per_visitor_hour, _HOUR, now),
                self._wait(self._total, self._total_day, _DAY, now),
            )
            if not wait:
                own.append(now)
                self._visitors[visitor] = own
                self._total.append(now)
            return wait
