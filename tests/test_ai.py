"""Only models, fake drivers and loopback. Never open VISA connections."""
import csv
import json
from pathlib import Path
import time
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from pyflexlab.ai import Client, Host, InstrumentBusy, Rejected, RequestError, SampleMissing
from pyflexlab.ai.iv import Movement, SimMeter, Wrapper2400, Wrapper2450, Wrapper6430
from pyflexlab.measure_flow import MeasureFlow, MeasurementRecipe
from pyflexlab.measure_manager import MeasureManager


def limits(**kw):
    base = dict(lower=-1, upper=1, compliance=1, max_step=0.1)
    return dict(modes={"volt": base}, min_interval_s=0.001) | kw


def plan(*points, **kw):
    return dict(mode="volt", unit="V", points=list(points)) | kw


def until(condition, timeout=3):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "test timeout"
        time.sleep(0.01)


def finish(client, run):
    assert run.ok
    until(lambda: client.status(run.id).state != "running")
    return client.result(run.id)


@pytest.fixture
def meter():
    obj = SimMeter()
    obj.setup(source_type="volt")
    obj.set_sense_model(lambda: obj.get_output_status()[0] / 10)
    return obj


@pytest.fixture
def start(tmp_path, meter):
    sessions = []

    def begin(config=None, *, device=meter, **kwargs):
        host = Host(project=tmp_path, instrument=device, **kwargs)
        session = host.authorize(host.preview(config or limits()))
        sessions.append(session)
        return session, Client.connect(session.file)
    yield begin
    for session in sessions:
        session.reclaim()


def test_review_and_defaults(tmp_path, meter):
    host = Host(project=tmp_path, instrument=meter)
    review = host.preview(dict(modes={"volt": dict(lower=-1, upper=1, compliance=1)}))
    assert review["modes"]["volt"]["max_step"] == 0.02
    assert [review[k] for k in ("max_points", "max_rounds", "max_remeasures",
                                 "min_interval_s", "heartbeat_s", "disconnect_s", "stall_s")
            ] == [5000, 10, 1, 0.2, 60, 180, 600]
    review["max_points"] = 6000
    with pytest.raises(Rejected):
        host.authorize(review)
    for spec in (dict(lower=0, upper=1), dict(lower=1, upper=2, compliance=1),
                 dict(lower=0, upper=1, compliance=0), dict(lower=0, upper=1, compliance=1,
                                                          hold_value=0)):
        with pytest.raises(Rejected):
            host.preview(dict(modes={"volt": spec}))
    assert not (tmp_path / "AI").exists()


def test_temporary_session_limits(start, tmp_path, monkeypatch):
    import importlib
    import subprocess
    import sys
    policy = importlib.import_module("pyflexlab.ai.policy")
    monkeypatch.setattr(policy, "_process_limits", {})
    s, c = start()
    changes = dict(max_rounds=14, max_points=6000, max_remeasures=3, stall_s=1200, max_wait_s=5)
    assert c.set_session_limits(changes, user_approved=False).error == "user_approval_required"
    for bad in (dict(max_points=0), dict(max_wait_s=-1), dict(max_points=True),
                dict(heartbeat_s=1), dict(min_interval_s=.1), dict(upper=5), dict(hold_s=10)):
        assert not c.set_session_limits(bad, user_approved=True).ok
    with c.direct("smu"):
        assert c.set_session_limits(changes, user_approved=True).error == "busy"
    assert not c.preflight(plan(.1, wait_s=1)).ok
    assert c.set_session_limits(changes, user_approved=True).process_overrides == changes
    assert c.preflight(plan(.1, wait_s=1)).ok
    assert c.capabilities().remaining == 14
    s.reclaim()
    future = Host(project=tmp_path, instrument=SimMeter()).preview(limits())
    assert all(future[k] == v for k, v in changes.items())
    assert Host(project=tmp_path, instrument=SimMeter()).preview(limits(max_points=1))["max_points"] == 1
    assert json.loads((s.folder / "session.json").read_text())["limits"]["limit_changes"][0]["changes"] == changes
    subprocess.run([sys.executable, "-B", "-c", """
from pyflexlab.ai.policy import common_limits
limits = common_limits(dict(modes={}))
assert [limits[k] for k in ("max_rounds", "max_points", "max_remeasures", "stall_s", "max_wait_s")] == [10, 5000, 1, 600, 0]
"""], check=True, timeout=60)


def test_manual_isolation(start, meter, tmp_path):
    s, c = start()
    other = SimMeter(sense_model=lambda: 4.2)
    manager = object.__new__(MeasureFlow)
    manager.instrs = {}
    for op in (lambda: meter.sense("curr"), lambda: meter.output_switch(False),
               lambda: meter.setup(), lambda: meter.uni_output(0.1, type_str="volt"),
               lambda: manager.run_recipe(MeasurementRecipe((), shutdown=(meter,))),
               lambda: manager.run_recipe(MeasurementRecipe((), shutdown=(meter.shutdown,))),
               lambda: manager.prepare_recipe(MeasurementRecipe((), wrapper_lst=[meter])),
               lambda: manager.watch_sense(("V",), wrapper_lst=[meter]),
               lambda: manager.get_measure_dict(("V",), 1, wrapper_lst=[meter], compliance_lst=[]),
               lambda: start()):
        with pytest.raises(InstrumentBusy):
            op()
        assert other.sense("volt") == 4.2
    assert finish(c, c.start(plan(0.1), request_id="x")).state == "complete"
    with pytest.raises(InstrumentBusy):
        meter.get_output_status()
    assert s.reclaim()["output"] == "off"
    assert meter.get_output_status()[0] == 0 and not s.file.exists()


def test_handoff_during_manual_read(start, meter):
    block, reading = Event(), Event()
    meter.set_sense_model(lambda: (reading.set(), block.wait(3), 0.1)[2])
    thread = Thread(target=meter.sense, args=("curr",))
    thread.start()
    assert reading.wait(1)
    try:
        with pytest.raises(InstrumentBusy):
            start()
    finally:
        block.set()
        thread.join()


def test_transitions_preflight_and_file(start, meter):
    meter.source_range = 2
    config = limits(modes={"volt": dict(lower=1, upper=2, compliance=1, transition=True,
                                        max_step=0.1)})
    s, c = start(config)
    for bad in (plan(0.5), plan(1, compliance=2), plan(1, wait_s=3),
                plan(1, mode="curr"), plan(1, unit="mV"), plan(True), plan(*[1]*5001)):
        assert not c.preflight(bad).ok
        assert not c.start(bad, request_id="invalid").ok
    assert c.preflight(plan(*[1]*5000)).ok
    assert c.preflight(plan(0.5)).allowed == [1, 2]
    assert len(list(s.folder.iterdir())) == 1 and c.capabilities().remaining == 10
    p = plan(1, 1.1, 1)
    a = c.start(p, request_id="a")
    assert c.start(p, request_id="a") == a
    assert c.start(plan(1), request_id="a").error == "request_id_conflict"
    res = finish(c, a)
    assert res.state == "complete" and res.final["output"] == "off"
    assert [r["sense"] for r in res.data] == pytest.approx([0.1, 0.11, 0.1])
    folder = s.folder / a.id
    with (folder / "data.csv").open() as f:
        assert [r["point_id"] for r in csv.DictReader(f)] == ["1", "2", "3"]
    assert json.loads((folder / "metadata.json").read_text())["expected"] == 3
    assert c.capabilities().remaining == 9


def test_direct(start):
    config = limits(max_points=2, max_rounds=1)
    config["modes"]["volt"]["call_hold_s"] = 1
    s, c = start(config)
    with c.direct("smu") as d:
        assert not c.start(plan(0), request_id="busy").ok
        with pytest.raises(RequestError, match="output_off"):
            d.sense("curr")
        with pytest.raises(RequestError, match="use_ramp"):
            d.uni_output(0.4, type_str="volt")
        assert c.capabilities().remaining == 1
        d.ramp_output(0.4, type_str="volt")
        first = d.sense("curr", request_id="point")
        assert first == d.sense("curr", request_id="point") == 0.04
        d.uni_output(first * 10 + 0.05, type_str="volt")
        assert d.sense("curr") == 0.045
        with pytest.raises(RequestError, match="point_count"):
            d.sense("curr")
        d.output_switch("off")
        assert d.get_output_status()["output"] == "off"
    assert c.result(d.id).points == 2
    assert c.result(d.id).targets == [0.4, 0.45]
    metadata = json.loads((s.folder / d.id / "metadata.json").read_text())
    assert metadata["commands"][-1]["response"]["status"]["output"] == "off"
    assert c.preflight(plan(0)).error == "round_limit"


def test_pulse_is_per_mode_and_per_edge(start, meter, monkeypatch):
    cfg = limits()
    cfg["modes"]["volt"].update(allow_pulse=True, call_hold_s=2)
    cfg["modes"]["curr"] = dict(lower=-.01, upper=.01, compliance=1, max_step=.001)
    writes, original = [], meter.uni_output

    def record(value, **kwargs):
        writes.append(value)
        return original(value, **kwargs)

    monkeypatch.setattr(meter, "uni_output", record)
    s, c = start(cfg)
    with c.direct("smu") as d:
        with pytest.raises(RequestError, match="pulse_not_allowed"):
            d.uni_output(.004, type_str="curr", pulse=True)
        with pytest.raises(RequestError, match="invalid_flag"):
            d.uni_output(.4, type_str="volt", pulse=1)
        with pytest.raises(RequestError, match="out_of_range"):
            d.uni_output(1.1, type_str="volt", pulse=True)
        with pytest.raises(RequestError, match="use_ramp"):
            d.uni_output(.4, type_str="volt")
        assert not writes and not s.rounds
        d.ramp_output(.4, type_str="volt")
        assert writes == pytest.approx([.1, .2, .3, .4])
        writes.clear()
        sample = d.sample_at(-.4, type_str="volt", pulse=True, request_id="edge")
        assert sample.reading == -.04
        d.sample_at(-.4, type_str="volt", pulse=True, request_id="edge")
        assert writes == [-.4]
        with pytest.raises(RequestError, match="use_ramp"):
            d.uni_output(.4, type_str="volt")
        d.uni_output(.4, type_str="volt", pulse=True)
        assert writes == [-.4, .4]
        writes.clear()
    assert writes == pytest.approx([.3, .2, .1, 0])
    assert s.smu.output == "off"
    assert c.result(d.id).commands[1]["arguments"]["pulse"] is True
    assert not c.preflight(plan(.4, pulse=True)).ok
    writes.clear()
    finish(c, c.start(plan(.4), request_id="scan"))
    assert writes == pytest.approx([.1, .2, .3, .4, .3, .2, .1, 0])


def test_pulse_interrupted_write_ramps_down(start, meter, monkeypatch):
    cfg = limits()
    cfg["modes"]["volt"].update(allow_pulse=True)
    writes, original = [], meter.uni_output

    def interrupt(value, **kwargs):
        original(value, **kwargs)
        writes.append(value)
        if len(writes) == 1:
            s.reclaim(wait=False)

    monkeypatch.setattr(meter, "uni_output", interrupt)
    s, c = start(cfg)
    run = c.call("begin", dict(instrument="smu"))
    reply = c.call("source", dict(id=run.id, mode="volt", value=.4, pulse=True))
    assert reply.error == "revoked" and s.closed.wait(2)
    assert writes == pytest.approx([.4, .3, .2, .1, 0])
    assert not s.alerts and s.smu.output == "off"


def test_direct_no_hold_and_switch(start):
    config = limits()
    config["modes"]["curr"] = dict(lower=-0.01, upper=0.01, compliance=1, max_step=0.001)
    s, c = start(config)
    with c.direct("smu") as d:
        reply = d.ramp_output(0.1, type_str="volt")
        assert reply.source["setpoint"] == 0.1 and reply.status["output"] == "off"
        assert d.get_output_status()["output"] == "off"
        with pytest.raises(RequestError):
            d.sense("curr")
    assert c.result(d.id).data == []
    assert c.analysis(d.id).state == "skipped"
    p = plan(0.001, 0.002, mode="curr", unit="A")
    current = finish(c, c.start(p, request_id="i"))
    assert current.data[-1]["sense"] == 0.0002
    other = finish(c, c.start(plan(0), request_id="v"))
    assert other.mode == "volt"
    assert c.analysis(current.id).ylabel == "Measured voltage (V)"
    assert c.compare([current.id, other.id]).error == "incompatible_modes"


def test_gap_and_retry(start, meter):
    samples = iter([0.1]*10 + [None, 0.1, 0.1])
    def sense():
        value = next(samples)
        if value is None:
            raise SampleMissing("known acquisition gap")
        return value
    meter.set_sense_model(sense)
    s, c = start()
    for i in range(8):
        finish(c, c.start(plan(0), request_id=str(i)))
    original = finish(c, c.start(plan(0.1, 0.2, 0.1), request_id="9"))
    assert original.missing_ids == [3] and original.state == "incomplete"
    summary = c.analysis(original.id)
    assert summary.kind == "scatter" and summary.missing_ids == [3]
    assert summary.samples == 2 and summary.expected == 3
    path = s.folder / original.id / "metadata.json"
    raw = path.read_bytes()
    retry = plan(0.1, point_ids=[3], missing_ids=[3], retry_of=original.id, reason="isolated gap")
    assert not c.start(retry | {"points": [0.3]}, request_id="bad").ok
    assert finish(c, c.start(retry, request_id="retry")).data[0]["original_id"] == 3
    assert not c.start(retry, request_id="too_many").ok
    assert finish(c, c.start(plan(0), request_id="10")).ok
    assert c.capabilities().remaining == 0 and path.read_bytes() == raw


def test_movement():
    tracker = Movement(0, 1)
    assert not any(tracker.observe(x) for x in (-0.1, 0.2, 3, 0.1, 0.3, 0.6, 0.9, 1.1))
    assert tracker.observe(1.3)


@pytest.mark.parametrize("fault", ["disconnect", "stop", "reclaim", "nan", "trip", "storage"])
def test_stop_and_revoke(start, meter, fault, monkeypatch):
    if fault == "storage":
        from pyflexlab.ai.records import Run
        def fail(*args):
            raise OSError("disk full")
        monkeypatch.setattr(Run, "save", fail)
    if fault in ("nan", "trip"):
        def model():
            if fault == "trip":
                meter.info_dict["compliance_tripped"] = True
            return float("nan")
        meter.set_sense_model(model)
    s, c = start(limits(heartbeat_s=0.05, disconnect_s=0.25, max_wait_s=10))
    delay = 5 if fault in ("stop", "disconnect", "reclaim") else 0
    run = c.start(plan(0.1, wait_s=delay), request_id="run")
    if delay:
        until(lambda: s.smu.level == 0.1)
    if fault == "stop":
        assert c.stop(run.id).ok
    elif fault == "reclaim":
        s.reclaim()
    assert s.closed.wait(2)
    assert s.smu.output == "off" and not s.file.exists()
    assert not s.request(dict(action="heartbeat", data={}))["ok"]
    assert s.result(run.id)["state"] == "stopped"
    if fault == "trip":
        assert s.smu.trip and "compliance_tripped" in s.reason
    if fault == "storage":
        assert "disk full" in s.reason


def test_hold_deadlines(start):
    config = limits()
    config["modes"]["volt"].update(call_hold_s=0.22, hold_value=0.2, hold_s=0.25)
    s, c = start(config)
    assert c.preflight(plan(0, hold_value=.3)).error == "fixed_hold_value"
    with c.direct("smu") as d:
        d.ramp_output(0.1, type_str="volt", request_id="first")
        deadline = s.hold
        for _ in range(3):
            assert c.heartbeat().ok
            d.get_output_status()
            with pytest.raises(RequestError):
                d.uni_output(2, type_str="volt")
            d.ramp_output(0.1, type_str="volt", request_id="first")
            assert s.hold == deadline
        until(lambda: s.smu.output == "off" and not s.job)
        d.ramp_output(0.1, type_str="volt")
    assert s.smu.output == "on" and s.smu.level == 0.2
    assert c.result(d.id).final["output"] == "on"
    until(lambda: s.smu.output == "off")
    assert c.heartbeat().ok


def test_agent_selects_hold_within_source_limits(start):
    cfg = limits()
    cfg["modes"]["volt"].update(call_hold_s=2, hold_s=.3)
    s, c = start(cfg)
    for bad in (1.01, -1.01, True, None):
        assert not c.preflight(plan(.1, hold_value=bad)).ok
    assert not c.start(plan(.1, hold_value=.2, hold_s=60), request_id="bad").ok
    assert not s.runs
    result = finish(c, c.start(plan(.1, hold_value=-.3), request_id="hold"))
    assert result.final["output"] == "on" and result.final["setpoint"] == -.3
    until(lambda: s.smu.output == "off" and not s.job)
    with c.direct("smu") as d:
        d.ramp_output(.1, type_str="volt")
        with pytest.raises(RequestError, match="out_of_range"):
            d.end(hold_value=1.1)
        assert d.get_output_status()["setpoint"] == .1
        assert d.end(hold_value=0).status["output"] == "on"
    assert s.smu.level == 0
    assert c.result(d.id).commands[-1]["arguments"]["hold_value"] == 0
    with c.direct("smu") as d:
        d.ramp_output(.2, type_str="volt")
    assert s.smu.output == "off"
    assert finish(c, c.start(plan(.1), request_id="default")).final["output"] == "off"


def test_hold_cannot_reenable_or_bypass_grant(start):
    cfg = limits()
    cfg["modes"]["volt"]["call_hold_s"] = 2
    s, c = start(cfg)
    assert c.preflight(plan(.1, hold_value=0)).error == "hold_not_allowed"
    with c.direct("smu") as d:
        d.ramp_output(.1, type_str="volt")
        with pytest.raises(RequestError, match="hold_not_allowed"):
            d.end(hold_value=.1)
        d.output_switch("off")
        with pytest.raises(RequestError, match="hold_requires_active_source"):
            d.end(hold_value=0)
    assert s.smu.output == "off"


def test_stall_while_driver_blocked(start, meter):
    block, entered = Event(), Event()
    meter.set_sense_model(lambda: (entered.set(), block.wait(3), 0)[2])
    s, c = start(limits(stall_s=0.15))
    run = c.start(plan(0.1, 0.2), request_id="r")
    try:
        assert entered.wait(1)
        assert c.heartbeat().ok and c.status(run.id).state == "running"
        until(lambda: s.reason == "no_progress")
        assert not s.closed.is_set()
    finally:
        block.set()
    assert s.closed.wait(2)
    assert s.smu.output == "off" and not s.result(run.id)["data"]


def test_planned_wait_and_stable_samples(start):
    s, c = start(limits(stall_s=0.1, max_wait_s=1))
    run = c.start(plan(0.1, 0.1, wait_s=0.18), request_id="r")
    assert finish(c, run).points == 2


def test_special_permission(start):
    config = limits()
    unsupported = dict(volt="simulation without a trip register")
    with pytest.raises(Rejected, match="unknown_protection"):
        start(config, unsupported=unsupported)
    config["modes"]["volt"]["allow_unknown_trip"] = True
    s, c = start(config, unsupported=unsupported)
    assert finish(c, c.start(plan(0.1), request_id="test")).data[0]["tripped"] is None


def test_unknown_output(start, meter, monkeypatch):
    original = meter.output_switch
    def fail_off(value):
        if not value:
            raise OSError("disconnected")
        original(value)
    monkeypatch.setattr(meter, "output_switch", fail_off)
    s, c = start()
    run = c.start(plan(0.1), request_id="trip")
    assert s.closed.wait(2)
    assert s.alerts and s.result(run.id)["final"]["output"] == "unknown"


class FakeDriver:
    """Strict fake. Any unexpected driver command fails the test."""
    def __init__(self, model, mode):
        self.model = model
        self.quantity = mode
        self.other = {"volt": "curr", "curr": "volt"}[mode]
        self.level, self.limit, self.on = 0., 0.5, False
        self.events = []
        self.source = SimpleNamespace(voltage=self.source_value, current=self.source_value,
                                      limit=self.protection, limit_tripped=self.trip,
                                      read_back_enabled=lambda: False)
        if model == "2450":
            self.sense = SimpleNamespace(_measure=self.read)
        self.fail_trip = False

    def IDN(self):
        return {"model": "MODEL " + self.model}

    def timeout(self):
        return 1

    def output(self, *args):
        if args:
            self.on = args[0]
            self.events.append(("output", self.on))
        return self.on

    output_enabled = output

    def mode(self):
        return self.quantity.upper()

    source_mode = mode

    def sense(self):
        return self.other.upper() + ":DC"

    sense_mode = sense

    def source_function(self):
        return "voltage" if self.quantity == "volt" else "current"

    def sense_function(self):
        return "current" if self.quantity == "volt" else "voltage"

    def trip(self):
        if self.fail_trip:
            raise OSError("trip read failed")
        return False

    def protection(self, *args):
        if args:
            self.limit = args[0]
            self.events.append(("limit", self.limit))
        return self.limit

    def source_value(self, *args):
        if args:
            assert self.on
            self.level = args[0]
            self.events.append(("source", self.level))
        return self.level

    def read(self):
        assert self.on
        self.events.append(("sample", self.level))
        return self.level / 10

    volt = curr = sense_current = sense_voltage = read

    def ask(self, query):
        source, sense = ":SOUR:" + self.mode(), ":SENS:" + self.other.upper()
        if query == sense + ":PROT:TRIP?":
            return str(int(self.trip()))
        return {source + ":RANG:AUTO?": "0", source + ":RANG?": "1",
                sense + ":RANG:AUTO?": "0", sense + ":PROT:RSYN?": "0",
                source + ":MODE?": "FIX", source + ":LEV?": str(self.level),
                sense + ":PROT?": str(self.limit)}[query]

    def write(self, cmd):
        name, value = cmd.split()
        {":SOUR:" + self.mode() + ":LEV": self.source_value,
         ":SENS:" + self.other.upper() + ":PROT": self.protection}[name](float(value))


def fake(model, mode):
    cls = {"2400": Wrapper2400, "2450": Wrapper2450, "6430": Wrapper6430}[model]
    obj = object.__new__(cls)
    obj._pylab_resource = "GPIB0::24::INSTR"
    obj.meter = FakeDriver(model, mode)
    obj.safe_step = {"volt": 0.1, "curr": 1e-6}
    obj.info_dict = {}
    return obj


@pytest.mark.parametrize("mode", ["volt", "curr"])
@pytest.mark.parametrize("model", ["6430", "2400", "2450"])
def test_driver_contract(tmp_path, start, model, mode):
    obj = fake(model, mode)
    d = obj.meter
    unit = "V" if mode == "volt" else "A"
    spec = dict(lower=-1, upper=1, max_step=0.1, compliance=0.3,
                change_threshold=0.01, call_hold_s=1)
    config = limits(modes={mode: spec})
    s, c = start(config, device=obj)
    assert "acceptance" not in c.capabilities().limits["modes"][mode]
    with c.direct("smu") as smu:
        with pytest.raises(RequestError):
            smu.sense(d.other)
        assert not d.events
        smu.ramp_output(0.2, type_str=mode)
        assert smu.sense(d.other) == 0.02
    assert d.events == [("limit", 0.3), ("output", True), ("source", 0.1),
                        ("source", 0.2), ("sample", 0.2), ("source", 0.1),
                        ("source", 0.0), ("output", False)]
    result = finish(c, c.start(plan(0.2, mode=mode, unit=unit), request_id="r"))
    assert result.data[0]["actual"] is None and result.data[0]["readback"] == "setpoint"
    assert c.analysis(result.id).x_col == "setpoint"
    assert result.final["output"] == "off" and not d.on
    d.fail_trip = True
    assert c.start(plan(0.2, mode=mode, unit=unit), request_id="fail").ok
    assert s.closed.wait(2)
    assert "trip read failed" in s.reason and s.smu.trip is None and not d.on


def test_supervised(tmp_path):
    obj = fake("2400", "volt")
    host = Host(project=tmp_path, instrument=obj)
    config = limits()
    with pytest.raises(Rejected, match="confirm_threshold"):
        host.preview(config)
    config["modes"]["volt"]["change_threshold"] = 0.1
    s = host.authorize(host.preview(config, supervised=True))
    try:
        assert not s.file and not s.server
        c = Client.operator(s)
        assert finish(c, c.start(plan(0.2), request_id="test")).points == 1
    finally:
        s.reclaim()
    assert host.preview(config)["supervised"] is False


@pytest.mark.parametrize("outcome", ["normal", "reclaim", "trip"])
def test_parallel_manual_recording(start, tmp_path, outcome, monkeypatch):
    from pyflexlab.file_organizer import FastCSVWriter
    from pyflexlab.equip_wrapper import meters
    smu = fake("2400", "volt")
    manager = object.__new__(MeasureManager)
    manager.instrs = {"2400": [smu]}
    temperature = SimMeter(sense_model=lambda: 4.2)
    path = tmp_path / "temperature.csv"
    writer = manager._csv_fast_writer = FastCSVWriter(path)
    writer.write_rows(("time", "T"))
    cache = manager.df_cache = object()
    def record(t):
        assert manager._csv_fast_writer is writer and manager.df_cache is cache
        manager.record_update(path, 2, (t, temperature.sense("volt")), force_write=True)
    monkeypatch.setattr(meters, "Keithley2400", lambda *a: pytest.fail("opened VISA"))
    try:
        record("before")
        cfg = limits(max_wait_s=1)
        cfg["modes"]["volt"]["change_threshold"] = 0.01
        s, c = start(cfg, device=smu, acceptance={("2400", "volt"): "offline fake"})
        assert not c.preflight(plan(2)).ok
        record("rejected")
        run = c.start(plan(0.1, wait_s=0.3), request_id="r")
        until(lambda: smu.meter.on)
        before = list(smu.meter.events)
        with pytest.raises(InstrumentBusy):
            manager.load_meter("2400", "GPIB::24::INSTR")
        with pytest.raises(InstrumentBusy):
            Wrapper2400("GPIB0::24::INSTR")
        with pytest.raises(InstrumentBusy):
            smu.output_switch("off")
        assert before == smu.meter.events
        record("during")
        if outcome == "trip":
            smu.meter.fail_trip = True
            assert s.closed.wait(2)
        elif outcome == "normal":
            assert finish(c, run).state == "complete"
            with pytest.raises(InstrumentBusy):
                smu.shutdown()
        s.reclaim()
        assert not smu.meter.on
        record("after")
    finally:
        manager.record_finalize()
    assert [row.split(",")[0] for row in path.read_text().splitlines()] == [
        "time", "before", "rejected", "during", "after"]


def test_external_process(start, tmp_path, monkeypatch):
    import subprocess
    import sys
    import os
    monkeypatch.setattr("pyflexlab.ai.policy._process_limits", {})
    cfg = limits()
    cfg["modes"]["volt"].update(call_hold_s=60, hold_s=3, allow_pulse=True)
    s, c = start(cfg)
    env = dict(os.environ, PYFLEXLAB_AI_SESSION=str(s.file))
    def external(*args):
        return subprocess.run([sys.executable, *args], capture_output=True, text=True,
                              env=env, timeout=90, check=True).stdout
    out = external("-m", "pyflexlab_ai", "direct", "begin", "smu", "--request-id", "cli")
    run_id = json.loads(out)["id"]
    assert c.capabilities().active == run_id
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan(0.2)))
    external("-c", """
import json, sys, time, io, threading, os
from contextlib import redirect_stdout
from pyflexlab_ai.cli import main
from pyflexlab_ai import Client
assert "pyflexlab" not in sys.modules
run, path = sys.argv[1:]
c = Client.connect(os.environ["PYFLEXLAB_AI_SESSION"])
stop = threading.Event()
def heartbeat():
    while not stop.is_set():
        assert c.heartbeat().ok
        stop.wait(60)
threading.Thread(target=heartbeat, daemon=True).start()
def cli(*args):
    f = io.StringIO()
    with redirect_stdout(f):
        code = main(args)
    reply = json.loads(f.getvalue())
    assert not code and reply["ok"], reply
    return reply
assert cli("capabilities")["active"] == run
assert c.set_session_limits({"max_points": 6000}, user_approved=True).error == "busy"
cli("direct", "ramp", run, "volt", "0.1", "--request-id", "ramp")
assert cli("direct", "sense", run, "curr", "--request-id", "first")["reading"] == 0.01
cli("direct", "source", run, "volt", "0.2", "--request-id", "next")
assert cli("direct", "source", run, "volt", "-0.5", "--pulse", "--request-id", "edge")["status"]["setpoint"] == -.5
assert cli("direct", "end", run, "--hold-value", "-0.1")["status"]["setpoint"] == -.1
with c.direct("smu") as smu:
    smu.ramp_output(0.1, type_str="volt")
    assert smu.sense("curr") == 0.01
    smu.uni_output(0.2, type_str="volt")
    smu.output_switch("off")
assert not c.preflight(dict(mode="volt", unit="V", points=[2])).ok
cli("preflight", path)
r = cli("start", path, "--request-id", "recipe")["id"]
while cli("status", r)["state"] == "running":
    time.sleep(0.01)
assert cli("result", r)["points"] == 1
assert cli("set-session-limits", "--max-points", "6000", "--user-approved")["ok"]
assert c.capabilities().limits["max_points"] == 6000
assert cli("analysis", r)["samples"] == 1
assert len(cli("compare", run, r)["series"]) == 2
stop.set()
cli("end-session")
""", run_id, str(path))
    assert s.closed.wait(2) and s.rounds == 3


def test_reclaim_during_write_preserves_spacing(start, meter, monkeypatch):
    sent, finish_write = Event(), Event()
    original, writes = meter.uni_output, []
    def write(value, **kwargs):
        original(value, **kwargs)
        writes.append((value, time.monotonic()))
        if len(writes) == 1:
            sent.set()
            assert finish_write.wait(3)
    monkeypatch.setattr(meter, "uni_output", write)
    s, c = start(limits(min_interval_s=0.08))
    run = c.start(plan(0.2, 0.3), request_id="race")
    assert sent.wait(1)
    s.reclaim(wait=False)
    finish_write.set()
    assert s.closed.wait(2)
    assert [v for v, t in writes] == [0.1, 0.0]
    assert writes[1][1] - writes[0][1] >= 0.08
    assert s.result(run.id)["points"] == 0 and s.smu.output == "off"


def test_idle_heartbeat_expiry_during_ramp(start, meter, monkeypatch):
    original, writes = meter.uni_output, []
    def write(value, **kwargs):
        original(value, **kwargs)
        writes.append(value)
    monkeypatch.setattr(meter, "uni_output", write)
    config = limits(heartbeat_s=0.05, disconnect_s=0.24, min_interval_s=0.05)
    s, c = start(config)
    run = c.start(plan(1), request_id="r")
    assert s.closed.wait(3)
    assert s.reason == "heartbeat_timeout" and 0 < max(writes) < 1
    assert s.result(run.id)["state"] == "stopped" and writes[-1] == 0


def test_nonfinite_and_invalid_session(start, tmp_path):
    s, c = start()
    assert not s.request(dict(action="start", request_id="invalid", data=plan(float("nan"))))["ok"]
    endpoint = json.loads(s.file.read_text())
    endpoint["token"] = "invalid"
    bad = tmp_path / "invalid.json"
    bad.write_text(json.dumps(endpoint))
    assert Client.connect(bad).heartbeat().error == "unauthorized"
    assert c.call("authorize", {"modes": {}}, request_id="forged").error == "unknown_action"
    assert c.capabilities().remaining == 10
    with pytest.raises(RequestError):
        with c.direct("smu") as smu:
            smu.ramp_output(2, type_str="volt")
    assert c.preflight(plan(0)).ok
    assert not list(s.folder.glob("*/metadata.json"))


def test_refuse_implicit_range_change(start, monkeypatch):
    obj = fake("2400", "volt")
    cfg = limits()
    cfg["modes"]["volt"]["change_threshold"] = 0.01
    ask = obj.meter.ask
    monkeypatch.setattr(obj.meter, "ask", lambda q: "1" if q.endswith(":RSYN?") else ask(q))
    with pytest.raises(Rejected, match="disable_compliance_range_sync"):
        start(cfg, device=obj)
    assert obj.meter.events == []


def test_pyomnix_report_and_comparison_preserve_manual_canvas(start):
    import matplotlib.pyplot as plt
    from PIL import Image
    from pyomnix.pltconfig.static_style import PLOT_DPI
    manual, ax = plt.subplots()
    ax.plot([0, 1], [2, 3])
    old_style = plt.rcParams.copy()
    try:
        s, c = start()
        a = finish(c, c.start(plan(-0.1, 0, 0.1, 0, -0.1), request_id="a"))
        b = finish(c, c.start(plan(-0.2, 0, 0.2), request_id="b"))
        report = c.analysis(a.id)
        assert report.ok and report.state == "ready"
        assert report.repeated_targets == 2 and report.samples == 5
        assert report.branches == [[1, 3, 1], [3, 5, -1]]
        assert report.x_col == "actual" and report.ylabel == "Measured current (A)"
        assert report.quality["numeric"]["actual"]["range"] == [-0.1, 0.1]
        assert report.quality["numeric"]["sense"]["range"] == [-0.01, 0.01]
        assert report.quality["valid_rows"] == 5 and report.quality["excluded_rows"] == 0
        assert c.result(a.id).analysis == report
        assert c.status(a.id).analysis_state == "ready"
        assert c.compare([a.id, a.id]).error == "duplicate_run"
        assert c.compare([a.id, "../x"]).error == "unknown_run"
        assert not c.call("analysis", {"id": a.id, "output_path": "x"}).ok
        combined = c.compare([a.id, b.id])
        assert combined.ok and [item["samples"] for item in combined.series] == [5, 3]
        assert {"metadata.json", "processed_data.csv", "analysis.py", "figure.png",
                "figure.pdf"} <= {p.name for p in Path(combined.replay).iterdir()}
        assert c.compare([a.id, b.id]) == combined
        assert c.capabilities().remaining == 8
        for item in (report, combined):
            assert Path(item.report).is_relative_to(s.folder)
            assert json.loads(Path(item.report).read_text()) == item
            with Image.open(item.plot) as image:
                assert image.info["dpi"][0] == pytest.approx(PLOT_DPI, abs=0.1)
                assert image.width > 500 and image.height > 500
                image.verify()
        assert plt.gcf() is manual and plt.gca() is ax
        assert len(ax.lines) == 1 and plt.rcParams == old_style
    finally:
        plt.close(manual)


def test_analysis_never_blocks_instrument_or_reclaim(start, monkeypatch):
    from pyflexlab.ai import analysis
    entered, release = Event(), Event()
    original = analysis._single
    def slow(run):
        entered.set()
        assert release.wait(10)
        return original(run)
    monkeypatch.setattr(analysis, "_single", slow)
    cfg = limits()
    cfg["modes"]["volt"].update(hold_s=0.15, hold_value=0.1)
    s, c = start(cfg)
    try:
        a = finish(c, c.start(plan(0.1), request_id="a"))
        assert entered.wait(5)
        assert c.status(a.id).analysis_state == "pending"
        assert c.heartbeat().ok
        until(lambda: s.smu.output == "off" and not s.job)
        assert finish(c, c.start(plan(0.2), request_id="b")).state == "complete"
        s.reclaim(wait=False)
        assert s.closed.wait(2) and s.smu.output == "off"
    finally:
        release.set()
    assert s.analysis(a.id)["state"] == "ready"


def test_plot_error_is_separate_from_measurement(start, monkeypatch):
    from pyomnix import mcp
    def fail(*args, **kwargs):
        raise OSError("plot unavailable")
    s, c = start()
    with monkeypatch.context() as patch:
        patch.setattr(mcp, "render_scientific_plot", fail)
        run = finish(c, c.start(plan(0, 0.1), request_id="scan"))
        report = c.analysis(run.id)
        assert report.error == "analysis_failed" and "plot unavailable" in report.reason
        assert c.result(run.id).state == "complete"
        assert s.smu.output == "off" and not s.reason
        s.runs[run.id].verify()
    run = finish(c, c.start(plan(0.1), request_id="next"))
    assert c.analysis(run.id).ok


def test_compare_separates_known_gaps_without_rewriting_data(start, meter):
    values = iter([0.01, None, 0.03, 0.01, 0.02, 0.03])

    def sense():
        value = next(values)
        if value is None:
            raise SampleMissing("one skipped conversion")
        return value

    meter.set_sense_model(sense)
    s, c = start()
    a, b = [finish(c, c.start(plan(0.1, 0.2, 0.3), request_id=k)) for k in ("one", "two")]
    original = s.folder / a.id / "data.csv"
    raw = original.read_bytes()
    comparison = c.compare([a.id, b.id])
    assert comparison.ok and comparison.series[0]["segments"] == 2
    assert comparison.series[0]["missing_ids"] == [2]
    assert comparison.series[1]["segments"] == 1
    assert original.read_bytes() == raw and b"_plot_segment" not in raw
    assert c.result(a.id).state == "incomplete"
    assert c.capabilities().remaining == 8


def test_report_rejects_active_run_and_zero_sample_comparison(start):
    s, c = start()
    with c.direct("smu") as d:
        assert c.analysis(d.id).error == "run_not_finished"
        d.ramp_output(0.1, type_str="volt")
    r = finish(c, c.start(plan(0.1), request_id="one"))
    assert c.compare([r.id, d.id]).error == "no_samples"
    assert c.analysis(d.id).state == "skipped"
    assert not (s.folder / d.id / "iv.png").exists()


def test_stopped_run_reports_only_saved_samples(start, meter):
    values = iter([0.01, float("nan")])
    meter.set_sense_model(lambda: next(values))
    s, c = start()
    run = c.start(plan(0.1, 0.2), request_id="aborted")
    assert s.closed.wait(3)
    report = s.analysis(run.id)
    assert report["state"] == "ready" and report["measurement_state"] == "stopped"
    assert report["samples"] == 1 and report["missing_ids"] == [2]
    assert report["stop_reason"] == s.reason and report["final"]["output"] == "off"


def test_analysis_queue_shutdown_preserves_measurement_and_archive(start, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from pyflexlab.ai import analysis

    pool = ThreadPoolExecutor(max_workers=1)
    pool.shutdown()
    monkeypatch.setattr(analysis, "_reports", pool)
    s, c = start()
    run = finish(c, c.start(plan(0.1), request_id="scan"))
    assert c.analysis(run.id).error == "analysis_unavailable"
    assert c.result(run.id).state == "complete"
    assert s.reclaim()["output"] == "off"
    assert json.loads((s.folder / "session.json").read_text())["runs"][0]["state"] == "complete"
