"""Operator-side authorizations. Only the window runs in a separate process."""
import atexit
from contextlib import suppress
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Lock, Thread

from .devices import PROFILES, SINE, channel
from .group import GroupHost
from .host import Host
from .iv import MODELS
from .policy import common_limits, label, require


def _inventory(flow):
    """Inspect cached identity and channel metadata only, never a hardware reading."""
    seen = set()
    devices = {}
    for key, group in list(flow.instrs.items()):
        multiple = isinstance(group, (tuple, list))
        for index, obj in enumerate(list(group) if multiple else [group], 1):
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            name = f"{key}_{index}" if multiple else key
            require(name not in devices, "duplicate_name", name=name)
            devices[name] = obj
    return devices


def _describe(name, device):
    cls = type(device)
    if cls in MODELS:
        model, kind, read = MODELS[cls], "smu", "I / V"
    elif cls in PROFILES:
        model, read, _ = PROFILES[cls]
        kind = model if model in ("6221", "B2902B") else "lockin" if model in SINE else "read"
    else:
        return dict(name=name, model=cls.__name__, kind="unsupported")
    address = getattr(device, "_pylab_resource", None)
    return dict(name=name, model=model, kind=kind, read=read, channel=channel(device),
                addresses=[address] if address else list(getattr(device, "_pylab_addresses", ())))


class _Controller:
    """Only this side can construct a Host or supply operator validation records."""
    def __init__(self, flow, acceptance=None, unsupported=None):
        self.flow = flow
        self.acceptance = self._records(acceptance)
        self.unsupported = self._records(unsupported)
        self.session = self.pending = None
        self._handoff = Lock()

    @staticmethod
    def _records(records):
        result = {}
        for key, reference in (records or {}).items():
            require(isinstance(key, tuple) and len(key) == 2, "expected_model_and_mode")
            model, mode = key
            result.setdefault(label(model), {})[label(mode)] = label(reference)
        return result

    def refresh(self):
        self._idle()
        self.pending = None
        self.project = Path(self.flow.proj_path).resolve(strict=True)
        self.devices = _inventory(self.flow)
        self.rows = {name: _describe(name, obj) for name, obj in self.devices.items()}
        defaults = common_limits(dict(modes={}))
        del defaults["modes"]
        return dict(project=str(self.project), defaults=defaults, devices=[
            dict(row, acceptance=self.acceptance.get(row["model"], {}),
                 unsupported=self.unsupported.get(row["model"], {}))
            for row in self.rows.values()])

    def _idle(self):
        require(self.session is None or self.session.closed.is_set(), "session_still_active")

    def _check_inventory(self, names):
        require(self.project == Path(self.flow.proj_path).resolve(strict=True), "project_changed")
        now = _inventory(self.flow)
        for name in names:
            require(name in now and now[name] is self.devices.get(name)
                    and self.rows[name] == _describe(name, now[name]),
                    "instrument_changed_refresh_required", instrument=name)

    def preview(self, selection):
        self._idle()
        self.pending = None
        require(selection, "select_instruments")
        self._check_inventory(selection)
        hosts = []
        for name, limits in selection.items():
            row = self.rows[name]
            model = row["model"]
            records = {(model, k): v for k, v in self.acceptance.get(model, {}).items()}
            exceptions = {k: v for k, v in self.unsupported.get(model, {}).items()
                          if k in limits["modes"]}
            hosts.append(Host(project=self.project, instrument=self.devices[name],
                              instrument_id=name, acceptance=records, unsupported=exceptions))
        if len(hosts) == 1:
            host = hosts[0]
            review = host.preview(next(iter(selection.values())))
        else:
            host = GroupHost(*hosts)
            review = host.preview(selection)
        self.pending = host, review, tuple(selection)
        return review

    def authorize(self, confirmed):
        self._idle()
        require(self.pending is not None, "preview_required")
        host, review, names = self.pending
        self.pending = None
        require(confirmed == review, "review_changed")
        with self._handoff:
            self._check_inventory(names)
            self.session = host.authorize(confirmed)
        return str(self.session.file)

    def reclaim(self, *, wait=True):
        with self._handoff:
            if self.session is not None:
                return self.session.reclaim(wait=wait)

    def status(self):
        if self.session is None:
            return None
        status = self.session.status()
        if "instruments" in status:
            return status
        return dict(reason=status["reason"], closed=status["closed"], alerts=[],
                    instruments={self.session.config["instrument"]: status})


class AgentPanel:
    """Notebook handle. The child has a private JSON pipe, no driver or grant contents."""
    def __init__(self, flow, acceptance=None, unsupported=None):
        self._control = _Controller(flow, acceptance, unsupported)
        initial = self._control.refresh()
        self._ready = Event()
        self._done = Event()
        self._started = False
        env = os.environ.copy()
        env.pop("PYFLEXLAB_AI_SESSION", None)
        self._process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", "-X", "utf8", str(Path(__file__).with_name("_window.py"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self._thread = Thread(target=self._serve, args=(initial,), daemon=True)
        atexit.register(self.reclaim)
        self._thread.start()
        if not self._ready.wait(15) or not self._started:
            if self._process.poll() is None:
                self._process.terminate()
            raise RuntimeError("Agent GUI failed to start. Check PyQt6 and the desktop display.")

    @property
    def is_open(self):
        return not self._done.is_set()

    def check_records(self, acceptance, unsupported):
        control = self._control
        for supplied, existing in ((acceptance, control.acceptance), (unsupported, control.unsupported)):
            if supplied is not None and control._records(supplied) != existing:
                raise RuntimeError("Close the existing panel before changing evidence")

    def status(self):
        """Read cached worker state without sending a heartbeat or querying instruments."""
        return self._control.status()

    def reclaim(self, *, wait=True):
        """Stop the entire grant, including when the window is unresponsive."""
        return self._control.reclaim(wait=wait)

    def _send(self, action, **fields):
        self._process.stdin.write(json.dumps(dict(action=action, **fields), allow_nan=False) + "\n")
        self._process.stdin.flush()

    def _serve(self, initial):
        process = self._process
        control = self._control
        try:
            for line in process.stdout:
                message = json.loads(line)
                action = message["action"]
                if action == "ready":
                    self._send("refresh", value=initial)
                    continue
                if action == "loaded":
                    self._started = True
                    self._ready.set()
                    continue
                try:
                    if action == "refresh":
                        value = control.refresh()
                    elif action == "preview":
                        value = control.preview(message["data"])
                    elif action == "authorize":
                        value = control.authorize(message["data"])
                    elif action == "status":
                        value = control.status()
                    elif action == "stop":
                        value = control.reclaim(wait=False)
                    else:
                        raise ValueError("Unknown panel action")
                except Exception as exc:
                    # Surface driver/validation failures to the operator, never retry an I/O action.
                    self._send(action, error=f"{type(exc).__name__}: {exc}")
                else:
                    self._send(action, value=value)
        except BrokenPipeError:
            # A window crash during a reply has the same shutdown semantics as EOF.
            pass
        finally:
            self._ready.set()
            try:
                self.reclaim()
            finally:
                atexit.unregister(self.reclaim)
                process.stdout.close()
                with suppress(BrokenPipeError):
                    process.stdin.close()
                process.wait()
                self._done.set()
