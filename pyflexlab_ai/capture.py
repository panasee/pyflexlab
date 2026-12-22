"""Finite background sampling through an existing authorized direct run."""
from contextlib import ExitStack
from copy import deepcopy
from math import isfinite
from threading import Event, Lock, Thread, TIMEOUT_MAX
from time import monotonic

from . import RequestError
from .conditions import validate_window


def member(client, instrument):
    caps = client.capabilities()
    if not caps.ok:
        raise RequestError(caps)
    if "instruments" in caps:
        if instrument not in caps.instruments:
            raise ValueError("Unknown instrument")
        return caps.instruments[instrument]
    if instrument != caps.limits["instrument"]:
        raise ValueError("Unknown instrument")
    return caps


class Capture:
    """An Agent-side worker. It never renews the operator's grant or sends heartbeats."""

    def __init__(self, client, instrument, quantity, count, interval_s, *,
                 mode=None, value=None, amplitude=None, request_id=None,
                 duration_s=None, until=None, frequency=None, offset=None):
        caps = member(client, instrument)
        limits = caps["limits"]
        if count is None and (duration_s is not None or until is not None):
            count = limits["max_points"]
        if type(count) is not int or not 1 <= count <= limits["max_points"]:
            raise ValueError("Invalid count or point limit exceeded")
        if type(interval_s) not in (float, int) or not 0 < interval_s <= TIMEOUT_MAX:
            raise ValueError("interval_s must be positive and within the system timer range")
        if quantity not in caps["reads"]:
            raise ValueError("Unauthorized quantity")
        validate_window(quantity, count, duration_s, until)
        if mode is None:
            if value is not None or amplitude is not None or (
                    caps["sources"] and quantity != "lockin"):
                raise ValueError("Provide the authorized source mode and value together")
        else:
            if mode not in caps["sources"] or value is None:
                raise ValueError("Provide the authorized source mode and value together")
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("Source value must be a finite number")
            spec = limits["modes"][mode]
            if quantity != limits.get("read", {"volt": "curr", "curr": "volt"}[mode]):
                raise ValueError("Quantity does not match the source mode")
            if count > 1 and interval_s >= spec.get("call_hold_s", 0):
                raise ValueError("Repeated bias measurements require call_hold_s > interval_s")
            if amplitude != spec.get("amplitude"):
                raise ValueError("Wrong amplitude basis")
        self._direct = client.direct(instrument, request_id=request_id, auto_analysis=False)
        self._direct.capture_plan = dict(mode=mode, value=value, amplitude=amplitude,
                                         quantity=quantity, count=count, interval_s=interval_s,
                                         duration_s=duration_s, until=until)
        if frequency is not None:
            self._direct.capture_plan["frequency"] = frequency
        if offset is not None:
            self._direct.capture_plan["offset"] = offset
        self._duration = duration_s if until is None else None
        self._quantity, self._count, self._interval = quantity, count, interval_s
        self._check_interval = limits["heartbeat_s"]
        self._mode, self._value, self._amplitude = mode, value, amplitude
        self._cancel = Event()
        self._lock = Lock()
        self._samples = []
        self._summary = dict(stop_reason=None, goal_met=False, changes=[], conditions_changed=False)
        self._state, self._error, self._final = "running", None, None
        self._thread = Thread(target=self._run, daemon=True)

    def start(self, started, finished):
        self._finished = finished
        self._stack = ExitStack()
        self._stack.enter_context(self._direct)
        self.id = self._direct.id
        self.archive = self._direct.archive
        self._summary.update(archive=self.archive, data_file=None)
        try:
            started(self.id)
            self._thread.start()
        except BaseException:
            # No source operation may precede a successfully recorded plan.
            self._stack.close()
            raise

    def _data(self, offset):
        reply = self._direct.client.call("capture-data", dict(id=self.id, offset=offset))
        if not reply.ok:
            if reply.get("error") == "invalid_offset":
                raise ValueError("Invalid capture offset")
            raise RequestError(reply)
        reply.pop("ok")
        return reply

    def snapshot(self, offset=0):
        """Cursor counts attempts, including explicitly missing samples."""
        with self._lock:
            result = dict(id=self.id, state=self._state, expected=self._count,
                          error=self._error, final=deepcopy(self._final))
            if self._state != "running":
                if type(offset) is not int or not 0 <= offset <= len(self._samples):
                    raise ValueError("Invalid capture offset")
                result.update(deepcopy(self._summary))
                result.update(cursor=len(self._samples), samples=deepcopy(self._samples[offset:]))
                return result
        # The host sees commands from every authorized client, even between two reads.
        try:
            return dict(result, **self._data(offset))
        except ConnectionError:
            # Revocation can close the socket while a live read is in flight.
            # Only a terminal worker failure has an authoritative local error.
            with self._lock:
                if self._state != "failed":
                    raise
            return self.snapshot(offset)

    def cancel(self):
        self._cancel.set()

    def wait(self, timeout=None):
        self._thread.join(timeout)
        return self.snapshot()

    def _cancelled(self, due):
        # Long gaps should notice a withdrawn grant without renewing it.
        while (remaining := due - monotonic()) > self._check_interval:
            if self._cancel.wait(self._check_interval):
                return True
            status = self._direct.client.status(self.id)
            if not status.ok:
                raise RequestError(status)
            if status.capture["stop_reason"]:
                return True
        return self._cancel.wait(max(0, remaining))

    def _collect(self):
        if self._cancel.is_set():
            return
        d = self._direct
        source = self._mode is not None
        params = dict(type_str=self._mode, amplitude=self._amplitude,
                      frequency=d.capture_plan.get("frequency"), offset=d.capture_plan.get("offset"))
        if source and self._count > 1:
            d.ramp_output(self._value, **params)
        due = monotonic()
        deadline = None
        for _ in range(self._count):
            if self._cancelled(min(due, deadline) if deadline is not None else due):
                return
            if deadline is not None and monotonic() >= deadline:
                return
            due = monotonic() + self._interval
            try:
                reply = (d.sample_at(self._value, **params) if source and self._count == 1
                         else d.read(self._quantity))
            except RequestError as exc:
                if exc.reply.get("error") == "capture_finished":
                    return
                raise
            progress = reply.capture
            if (progress["cursor"] != len(self._samples) + 1 or
                    progress["condition_index"] != len(self._summary["changes"])):
                self._sync()
            else:
                attempt = {k: reply[k] for k in ("sample", "missing_id") if k in reply}
                self._samples.append(dict(attempt, condition_index=progress["condition_index"]))
                self._summary.update(progress)
            if self._summary["stop_reason"]:
                return
            if self._duration is not None and deadline is None:
                deadline = monotonic() + self._duration - progress["elapsed_s"]

    def _sync(self):
        summary = self._data(len(self._samples))
        self._samples.extend(summary.pop("samples"))
        self._summary = summary

    def _run(self):
        d = self._direct
        try:
            with self._stack:
                self._collect()
            self._sync()
            result = d.client.status(self.id)
            if not result.ok:
                raise RequestError(result)
            with self._lock:
                self._final = result.final
                self._state = result.state
        except Exception as exc:
            # Propagate all worker errors to the caller, including unconfirmed cleanup.
            with self._lock:
                self._state = "failed"
                self._summary.update(stop_reason="error", goal_met=False)
                self._error = "\n".join([f"{type(exc).__name__}: {exc}",
                                         *getattr(exc, "__notes__", ())])
        try:
            self._finished(self)
        except (OSError, ValueError, TypeError) as exc:
            with self._lock:
                self._state = "failed"
                detail = f"Notebook write failed: {exc}"
                self._error = f"{self._error}. {detail}" if self._error else detail
