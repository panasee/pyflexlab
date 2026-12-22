"""Shared capture validation and stopping rules. No hardware or plotting imports."""
from collections import deque
from math import isfinite
from statistics import pstdev
from time import monotonic, time


def validate_window(quantity, count, duration_s, until):
    if duration_s is not None and (
            type(duration_s) not in (float, int) or not 0 < duration_s <= 1e308):
        raise ValueError("duration_s must be finite and positive")
    if until is None:
        return
    if not isinstance(until, dict):
        raise ValueError("until must be an object")
    keys = {"kind", "value", "window"}
    if quantity == "lockin":
        keys.add("component")
        if until.get("component") not in ("X", "Y", "R", "theta"):
            raise ValueError("Select a lock-in component: X, Y, R or theta")
    if set(until) != keys or until["kind"] not in ("above", "below", "stable"):
        raise ValueError("Use above, below or stable with value and window")
    k, value = until["window"], until["value"]
    stable = until["kind"] == "stable"
    if type(k) is not int or not (2 if stable else 1) <= k <= count:
        raise ValueError("Invalid window size for the point limit")
    if type(value) not in (int, float) or not isfinite(value) or (stable and value < 0):
        raise ValueError("Use a finite threshold or a nonnegative standard deviation")


class CaptureMonitor:
    """Updated by the instrument worker, including readings from other authorized clients."""
    def __init__(self, plan):
        self.plan = plan
        self.until = plan["until"]
        self.window = deque(maxlen=self.until["window"] if self.until else 0)
        self.changes = []
        self.attempts = []
        self.start = self.started_at = None
        self.reason = self.elapsed_s = self.trigger = None
        self.goal_met = False

    def begin(self):
        if self.start is None:
            self.start, self.started_at = monotonic(), time()

    def elapsed(self):
        return monotonic() - self.start if self.start is not None else 0.

    def finish(self, reason, met=False):
        if self.reason is None:
            self.elapsed_s = self.elapsed()
            self.reason, self.goal_met = reason, met

    def duration_reached(self):
        duration = self.plan["duration_s"]
        return duration is not None and self.elapsed() >= duration

    def adjusted(self, previous, target, action, status, settings=None):
        if previous != target or settings:
            self.changes.append(dict(after_point=len(self.attempts), timestamp=time(),
                                     previous=previous, target=target, action=action,
                                     mode=status["mode"], setpoint=status["setpoint"],
                                     actual=status["actual"], readback=status["readback"]))
            if settings:
                self.changes[-1]["settings"] = settings

    def observe(self, sample):
        index = len(self.attempts) + 1
        attempt = dict(missing_id=index) if sample is None else dict(sample=sample)
        attempt["condition_index"] = len(self.changes)
        self.attempts.append(attempt)
        if sample is None:
            self.window.clear()
        elif self.until:
            value = sample["sense"]
            if "component" in self.until:
                value = value[self.until["component"]]
            self.window.append(value)

        if not self.until and self.duration_reached():
            self.finish("duration", True)
        elif self.until and len(self.window) == self.window.maxlen and (
                self.plan["duration_s"] is None or self.duration_reached()):
            kind = self.until["kind"]
            observed = {"above": min, "below": max, "stable": pstdev}[kind](self.window)
            limit = self.until["value"]
            if (observed >= limit if kind == "above" else observed <= limit):
                self.trigger = dict(first_point=index-len(self.window)+1, last_point=index,
                                    statistic=observed, component=self.until.get("component"))
                self.finish(kind, True)
        if index >= self.plan["count"]:
            self.finish("count", self.until is None and self.plan["duration_s"] is None)

    def progress(self):
        return dict(stop_reason=self.reason, goal_met=self.goal_met, cursor=len(self.attempts),
                    elapsed_s=self.elapsed_s if self.reason else self.elapsed(),
                    conditions_changed=bool(self.changes), condition_index=len(self.changes))

    def report(self):
        return dict(self.progress(), plan=self.plan, started_at=self.started_at,
                    changes=self.changes.copy(), trigger=self.trigger)
