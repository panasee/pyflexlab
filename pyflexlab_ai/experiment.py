"""Interactive runtime for one external Agent process and one operator grant."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Lock
from uuid import uuid4

from . import Client, RequestError
from .capture import Capture
from .notebook import Kernel, Notebook, recording_client


class Experiment:
    """Keep this object alive across decisions. The external runner owns heartbeats."""

    def __init__(self, session_file):
        self._session = Path(session_file).resolve(strict=True)
        self._transport = Client.connect(self._session)
        caps = self._transport.capabilities()
        if not caps.ok:
            raise RequestError(caps)
        first = next(iter(caps.instruments.values())) if "instruments" in caps else caps
        self.notebook = Notebook(first["limits"]["project"], self._session)
        self.notebook.record(dict(action="capabilities", response=caps))
        self.client = recording_client(self._session, self.notebook.record)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent-kernel")
        self._kernel = None
        self._kernel_lock = Lock()
        self._capture_lock = Lock()
        self._requests = {}
        self._captures = {}
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _dispatch(self, operation):
        if not self._kernel_lock.acquire(blocking=False):
            raise RuntimeError("Kernel busy")
        try:
            if self._closed:
                raise RuntimeError("Experiment closed")
            return self._worker.submit(operation).result()
        finally:
            self._kernel_lock.release()

    def start_kernel(self):
        """Explicit, idempotent start. Never replace a running namespace."""
        def start():
            if self._kernel is None:
                self._kernel = Kernel(self._session, self.notebook)
                self.notebook.record(dict(action="start_kernel"))
            return dict(state="ready", notebook=str(self.notebook.path))

        return self._dispatch(start)

    def execute_cell(self, code):
        def execute():
            if self._kernel is None:
                raise RuntimeError("Start a Kernel first")
            return self._kernel.execute(code)

        return self._dispatch(execute)

    def interrupt_kernel(self):
        """Interrupt Python only. Use client.stop for an instrument emergency."""
        kernel = self._kernel
        if kernel is None:
            raise RuntimeError("No active Kernel")
        kernel.interrupt.set()
        self.notebook.record(dict(action="interrupt_kernel"))
        return dict(state="interrupt_requested")

    def _shutdown(self):
        if self._kernel is not None:
            self._kernel.close()
            self._kernel = None
            self.notebook.record(dict(action="close_kernel"))
        return dict(state="closed")

    def close_kernel(self):
        return self._dispatch(self._shutdown)

    def start_capture(self, instrument, quantity, count=None, interval_s=None, *, mode=None,
                      value=None, amplitude=None, request_id=None, duration_s=None, until=None,
                      frequency=None, offset=None):
        """Start one direct round and return its ID before sampling completes."""
        key = uuid4().hex if request_id is None else request_id
        plan = dict(instrument=instrument, quantity=quantity, count=count,
                    interval_s=interval_s, mode=mode, value=value, amplitude=amplitude,
                    duration_s=duration_s, until=deepcopy(until), request_id=key,
                    frequency=frequency, offset=offset)
        with self._capture_lock:
            if self._closed:
                raise RuntimeError("Experiment closed")
            if key in self._requests:
                original, run_id = self._requests[key]
                if plan != original:
                    raise ValueError("request_id_conflict")
                return run_id

            def started(run_id):
                self.notebook.record(dict(action="start_capture", plan=plan, id=run_id))

            try:
                capture = Capture(self._transport, **plan)
                capture.start(started, self._finished)
            except (OSError, ValueError, RuntimeError) as exc:
                self.notebook.record(dict(action="start_capture", plan=plan, error=str(exc)))
                raise
            self._requests[key] = (plan, capture.id)
            self._captures[capture.id] = capture
            return capture.id

    def _finished(self, capture):
        with self._capture_lock:
            self.notebook.record(dict(action="capture_result", **capture.snapshot()))

    def capture(self, run_id):
        """Use snapshot(offset), cancel(), or wait(timeout) on the returned job."""
        with self._capture_lock:
            return self._captures[run_id]

    def close(self):
        """Stop owned captures and the child Kernel. The grant has its own lifecycle."""
        with self._capture_lock:
            if self._closed:
                return
            self._closed = True
            jobs = list(self._captures.values())
        for job in jobs:
            job.cancel()
        try:
            if self._kernel_lock.locked() and self._kernel is not None:
                self.interrupt_kernel()
            with self._kernel_lock:
                self._worker.submit(self._shutdown).result()
        finally:
            self._worker.shutdown()
            for job in jobs:
                job.wait()
            self.notebook.save()
