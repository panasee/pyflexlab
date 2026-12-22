"""Standalone Agent API. Importing this client never loads hardware drivers."""
import json
from pathlib import Path
from socket import create_connection
from uuid import uuid4


class Reply(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class RequestError(RuntimeError):
    def __init__(self, reply):
        self.reply = reply
        super().__init__(str(reply))


class Client:
    def __init__(self, send):
        self._send = send

    @classmethod
    def connect(cls, session_file):
        endpoint = json.loads(Path(session_file).read_text(encoding="utf-8"))

        def send(message):
            wire = json.dumps(dict(message, token=endpoint["token"]), allow_nan=False).encode()
            with create_connection(("127.0.0.1", endpoint["port"]), timeout=10) as conn:
                conn.settimeout(None)
                conn.sendall(wire + b"\n")
                with conn.makefile("rb") as file:
                    response = file.readline()
                if not response:
                    raise ConnectionError("Session closed without a reply")
                return json.loads(response)
        return cls(send)

    @classmethod
    def operator(cls, session):
        """In-process human validation only. No external endpoint is issued."""
        if not session.config["supervised"]:
            raise ValueError("Requires a supervised handoff")
        def send(message):
            # Match the wire copy boundary even in a local test.
            wire = json.dumps(message, allow_nan=False)
            return json.loads(json.dumps(session.request(json.loads(wire)), allow_nan=False))
        return cls(send)

    def call(self, action, data=None, *, request_id=None):
        message = dict(action=action, data={} if data is None else data)
        if action in {"start", "begin", "ramp", "source", "sense", "sample-at", "off", "output-status", "end"}:
            message["request_id"] = uuid4().hex if request_id is None else request_id
        return Reply(self._send(message))

    def capabilities(self):
        return self.call("capabilities")

    def set_session_limits(self, changes, *, user_approved):
        """After explicit user approval, update the idle grant and future Host previews."""
        return self.call("set-session-limits", dict(changes=changes, user_approved=user_approved))

    def heartbeat(self):
        return self.call("heartbeat")

    def preflight(self, plan, *, instrument=None):
        data = plan if instrument is None else dict(instrument=instrument, plan=plan)
        return self.call("preflight", data)

    def start(self, plan, *, request_id, instrument=None):
        data = plan if instrument is None else dict(instrument=instrument, plan=plan)
        return self.call("start", data, request_id=request_id)

    def status(self, run_id):
        return self.call("status", dict(id=run_id))

    def result(self, run_id):
        return self.call("result", dict(id=run_id))

    def analysis(self, run_id):
        return self.call("analysis", dict(id=run_id))

    def compare(self, run_ids):
        return self.call("compare", dict(ids=run_ids))

    def stop(self, run_id):
        return self.call("stop", dict(id=run_id))

    def end_session(self):
        return self.call("end-session")

    def direct(self, instrument, *, request_id=None, auto_analysis=None):
        return Direct(self, instrument, request_id, auto_analysis)


class Direct:
    def __init__(self, client, instrument, request_id, auto_analysis=None):
        self.client = client
        self.instrument = instrument
        self.request_id = request_id
        self.auto_analysis = auto_analysis
        self.capture_plan = None

    def _command(self, action, request_id, **data):
        result = self.client.call(action, data, request_id=request_id)
        if not result.ok:
            raise RequestError(result)
        return result

    def __enter__(self):
        data = dict(instrument=self.instrument)
        if self.capture_plan is not None:
            data["capture"] = self.capture_plan
        if self.auto_analysis is not None:
            data["auto_analysis"] = self.auto_analysis
        opened = self._command("begin", self.request_id, **data)
        self.id, self.archive = opened.id, opened.archive
        self._ended = False
        return self

    def end(self, *, hold_value=None, request_id=None):
        """Finish this round, optionally holding an active source within its grant."""
        options = {} if hold_value is None else {"hold_value": hold_value}
        reply = self._command("end", request_id, id=self.id, **options)
        self._ended = True
        return reply

    def __exit__(self, typ, value, traceback):
        if self._ended:
            return
        if typ is None:
            self.end()
        elif isinstance(value, RequestError):
            # A policy rejection must leave the grant usable for corrected requests.
            try:
                self.end()
            except (OSError, RequestError) as exc:
                value.add_note(f"End unconfirmed: {exc}")
        else:
            try:
                self.client.stop(self.id)
            except OSError as exc:
                value.add_note(f"Stop unconfirmed: {exc}")

    def _source(self, action, value, mode, amplitude, request_id, **options):
        if amplitude is not None:
            options["amplitude"] = amplitude
        return self._command(action, request_id, id=self.id, mode=mode, value=value,
                             **{k: v for k, v in options.items() if v is not None})

    def ramp_output(self, value, *, type_str, amplitude=None, request_id=None,
                    frequency=None, waveform=None, duty=None, offset=None):
        return self._source("ramp", value, type_str, amplitude, request_id,
                            frequency=frequency, waveform=waveform, duty=duty, offset=offset)

    def uni_output(self, value, *, type_str, amplitude=None, request_id=None,
                   frequency=None, waveform=None, duty=None, offset=None, pulse=None):
        """Set one level. With permission, pulse=True requests one direct pulse edge."""
        return self._source("source", value, type_str, amplitude, request_id,
                            frequency=frequency, waveform=waveform, duty=duty, offset=offset, pulse=pulse)

    def sample_at(self, value, *, type_str, wait_s=0, amplitude=None, request_id=None,
                  frequency=None, waveform=None, duty=None, offset=None, pulse=None):
        """Ramp or request an authorized pulse edge, optionally settle, then sample."""
        return self._source("sample-at", value, type_str, amplitude, request_id, wait_s=wait_s,
                            frequency=frequency, waveform=waveform, duty=duty, offset=offset, pulse=pulse)

    def read(self, quantity, *, request_id=None):
        """Return the timestamped sample and status, or an explicit missing ID."""
        return self._command("sense", request_id, id=self.id, quantity=quantity)

    def sense(self, quantity, *, request_id=None):
        reply = self.read(quantity, request_id=request_id)
        return reply.get("reading")  # None only for an explicitly recorded acquisition gap

    def get_output_status(self):
        return self._command("output-status", None, id=self.id).status

    def output_switch(self, switch, *, request_id=None):
        if switch != "off":
            raise ValueError("Use an authorized source action to enable output")
        return self._command("off", request_id, id=self.id)
