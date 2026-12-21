"""Offline only. Real wrappers use doubles in place of their I/O drivers."""
import json
from types import SimpleNamespace as NS

import pytest

from pyflexlab.ai import Client, GroupHost, Host, InstrumentBusy, Rejected, RequestError
from pyflexlab.ai.devices import (ITCLakeshore, ITCMercury, ITCs, RotatorProbe, SimITC,
                                  SimMag, WrapperIPS, Wrapper2182, Wrapper6221,
                                  WrapperB2902Bchannel, WrapperSR830, WrapperSR830Aux,
                                  WrapperSR860, WrapperSR860Aux)
from pyflexlab.ai.records import Run
from pyflexlab.equip_wrapper.simulated import SimMeter


def host(root, name, device):
    return Host(project=root, instrument=device, instrument_id=name)


def smu():
    meter = SimMeter()
    meter.setup(source_type="volt")
    meter.set_sense_model(lambda: meter.get_output_status()[0]/1000)
    return meter


def limits(**kw):
    return dict(modes={"volt": dict(lower=0, upper=1, compliance=0.002, max_step=0.1,
                                    call_hold_s=3)}, min_interval_s=.001, **kw)


def test_group_direct_no_recipe(tmp_path, monkeypatch):
    monkeypatch.setattr(Run, "recipe", lambda *a: pytest.fail("unexpected Recipe"))
    gate, drain, temp, mag = smu(), smu(), SimITC(instant=True), SimMag(instant=True)
    h = GroupHost(*(host(tmp_path, n, d) for n, d in
                    zip(("g", "d", "t", "b"), (gate, drain, temp, mag))))
    cfg = limits(max_wait_s=.1, max_points=2)
    del cfg["modes"]["volt"]["call_hold_s"]
    review = h.preview(dict(g=limits(), d=cfg, b=dict(modes={}), t=dict(modes={})))
    with pytest.raises(Rejected):
        h.authorize(dict(review, heartbeat_s=23))
    s = h.authorize(review)
    try:
        c = Client.connect(s.file)
        assert c.capabilities().instruments["b"]["limits"]["read"] == "field"
        assert c.heartbeat().ok
        with pytest.raises(InstrumentBusy):
            temp.temperature_set = 299
        with pytest.raises(InstrumentBusy):
            gate.output_switch(False)
        with c.direct("g") as g, c.direct("d") as d, c.direct("t") as t, c.direct("b") as b:
            g.ramp_output(.2, type_str="volt")
            with pytest.raises(RequestError, match="read_only"):
                b.ramp_output(.2, type_str="volt")
            assert t.read("temperature").reading == 300 and b.sense("field") == 0
            with pytest.raises(RequestError, match="wait_not_allowed"):
                d.sample_at(.3, type_str="volt", wait_s=.2)
            reply = d.sample_at(.3, type_str="volt", wait_s=.01, request_id="a")
            assert reply == d.sample_at(.3, type_str="volt", wait_s=.01, request_id="a")
            assert reply.status["output"] == "off" and reply.sample["actual"] == .3
            if reply.reading < .0004:
                assert d.sample_at(.3, type_str="volt").reading == .0003
            with pytest.raises(RequestError, match="point_count"):
                d.sample_at(.3, type_str="volt")
            assert g.get_output_status()["output"] == "on"
            g.output_switch("off")
        assert c.status(d.id).analysis_state == "on_request"
        assert not list(s.folder.rglob("*.png"))
        assert c.result(d.id).points == 2 and c.result(d.id).instrument == "d"
        assert c.analysis(d.id).chart == "I-t"
        assert c.analysis(t.id).statistics["mean"] == 300
        assert c.result(t.id).data[0]["timestamp"] > 0
        assert not c.analysis("../other").ok
        assert c.end_session().ok and s.closed.wait(3)
        assert len(json.loads((s.folder / "group.json").read_text())["members"]) == 4
        assert not s.file.exists()
    finally:
        s.reclaim()
    assert gate.get_output_status()[0] == 0
    temp.temperature_set = 299


@pytest.mark.parametrize("cause", ["read", "reclaim", "heartbeat", "stop"])
def test_group_stop(tmp_path, cause):
    a, b = smu(), smu()
    b.set_sense_model(lambda: float("nan"))
    h = GroupHost(host(tmp_path, "a", a), host(tmp_path, "b", b))
    cfg = limits(heartbeat_s=.1, disconnect_s=.6) if cause == "heartbeat" else limits()
    s = h.authorize(h.preview(dict(a=cfg, b=cfg)))
    try:
        c = Client.connect(s.file)
        x = c.direct("a").__enter__()
        y = c.direct("b").__enter__()
        x.ramp_output(.1, type_str="volt")
        y.ramp_output(.1, type_str="volt")
        if cause == "read":
            with pytest.raises(RequestError):
                y.read("curr")
        elif cause == "reclaim":
            s.reclaim(wait=False)
        elif cause == "stop":
            assert c.stop(x.id).ok
        assert s.closed.wait(3) and not s.file.exists()
        assert s.result(x.id)["state"] == s.result(y.id)["state"] == "stopped"
        assert all(obj["output"] == "off" for obj in s.status()["instruments"].values())
        assert not s.request(dict(action="heartbeat", data={}))["ok"]
    finally:
        s.reclaim()


def test_partial_handoff_releases_earlier_devices(tmp_path):
    a, b = smu(), smu()
    b.output_switch(True)
    h = GroupHost(host(tmp_path, "a", a), host(tmp_path, "b", b))
    with pytest.raises(Rejected):
        h.authorize(h.preview(dict(a=limits(), b=limits())))
    assert a.get_output_status()[0] == 0 and b.info_dict["output_status"]
    b.output_switch(False)


def wrapper(cls, driver, **kwargs):
    obj = object.__new__(cls)
    obj.meter = driver
    obj.info_dict = {"output_status": False}
    vars(obj).update(kwargs)
    return obj


def supervised(tmp_path, meter, cfg):
    h = host(tmp_path, "dev", meter)
    with pytest.raises(Rejected, match="not_verified"):
        h.preview(cfg)
    s = h.authorize(h.preview(cfg, supervised=True))
    assert s.file is None
    return s, Client.operator(s)


@pytest.mark.parametrize("cls,quantity,expected", [
    (ITCLakeshore, "temperature", 5), (ITCMercury, "temperature", 6),
    (ITCs, "temperature", 7), (WrapperIPS, "field", .3), (Wrapper2182, "volt", .001),
    (WrapperSR830Aux, "volt", .01), (WrapperSR860Aux, "volt", .01),
    (RotatorProbe, "angle", 90)])
def test_read_only(tmp_path, cls, quantity, expected):
    def ask(cmd):
        assert cmd == "OAUX? 1"
        return ".01"

    def pulses(axis, pulse):
        pulse._obj.value = 12500
        return 0

    obj = wrapper(cls, NS(ask=ask, voltage=.001), in_channel=1)
    if cls is ITCLakeshore:
        obj.sample = NS(temperature=lambda: 5)
    if cls is ITCMercury:
        obj.mercury = NS(probe_temp=lambda: 6)
    if cls is ITCs:
        obj.itc_up = NS(temperature_1=1, temperature_2=2)
        obj.itc_down = NS(temperature_1=1, temperature_2=2, temperature_3=7)
    if cls is WrapperIPS:
        obj.ips = NS(z_measured=lambda: .3)
    if cls is RotatorProbe:
        obj.axis_num, obj._pulse_ratio = 1, 50000
        obj._lower_limit, obj._upper_limit = -5, 365
        obj.wj_api = NS(WJ_Get_Axis_Pulses=pulses)
        obj.exit = lambda: None
    s, c = supervised(tmp_path, obj, dict(modes={}))
    try:
        with c.direct("dev") as d:
            assert d.read(quantity).reading == expected
            for op in (lambda: d.output_switch("off"),
                       lambda: d.ramp_output(.1, type_str="volt")):
                with pytest.raises(RequestError, match="read_only"):
                    op()
        assert c.result(d.id).final["output"] == "read_only"
    finally:
        s.reclaim()


class Param:
    def __init__(self, value):
        self.value = value

    def __call__(self, *args):
        if args:
            self.value, = args
        return self.value


def bchannel(parent, ch, mode):
    driver = NS(channel=str(ch), output=Param(False), source_mode=Param(mode.upper()),
                auto_output_on_status=Param(False), auto_output_off_status=Param(False),
                source_voltage=Param(0), source_current=Param(0),
                source_voltage_autorange=Param(False), source_current_autorange=Param(False),
                source_voltage_range=Param(1), source_current_range=Param(.01),
                source_current_compliance=Param(.002), source_voltage_compliance=Param(1),
                source_current_compliance_tripped=Param(False),
                source_voltage_compliance_tripped=Param(False),
                sense_current=Param(.0002), sense_voltage=Param(.02))
    return wrapper(WrapperB2902Bchannel, driver, meter_all=parent)


def test_two_channels_and_trip(tmp_path):
    parent = NS(IDN=lambda: dict(model="B2902B"), timeout=lambda: 5)
    a, b = bchannel(parent, 1, "volt"), bchannel(parent, 2, "curr")
    h = GroupHost(host(tmp_path, "a", a), host(tmp_path, "b", b))
    cfg = dict(a=limits(), b=dict(modes={"curr": dict(lower=-.01, upper=.01, max_step=.001,
                                                     compliance=1, call_hold_s=2)}, min_interval_s=.001))
    s = h.authorize(h.preview(cfg, supervised=True))
    try:
        c = Client.operator(s)
        assert s.members["a"].smu.bus is s.members["b"].smu.bus
        d1, d2 = c.direct("a").__enter__(), c.direct("b").__enter__()
        assert d1.sample_at(.4, type_str="volt").reading == .0002
        assert d2.sample_at(.002, type_str="curr").reading == .02
        assert a.meter.output() and b.meter.output()
        b.meter.source_voltage_compliance_tripped(True)
        assert s.closed.wait(2) and "compliance_tripped" in s.reason
        assert not a.meter.output() and not b.meter.output()
        assert a.meter.source_voltage() == b.meter.source_current() == 0
    finally:
        s.reclaim()


class Sine:
    def __init__(self, floor):
        self.adapter = NS(connection=NS(timeout=3000))
        self.frequency, self.sine_dc_level = 173, 0
        self.floor = self.level = floor
        self.commands = []

    def ask(self, cmd):
        if cmd == "*IDN?":
            return "SRS,SR830,1,2" if self.floor == .004 else "SRS,SR860,1,2"
        if cmd in ("IVMD?", "ISRC?"):
            return "0"
        assert cmd.startswith("CDSP? ")
        return cmd[-1]

    @property
    def sine_voltage(self):
        return self.level

    @sine_voltage.setter
    def sine_voltage(self, value):
        self.commands.append(value)
        self.level = max(value, self.floor)

    def snap(self, *args):
        assert args == ("X", "Y", "R", "THETA")
        return [3, 4, 5, 53]

    def snap_all(self):
        return (3, 4, 5, 53)


@pytest.mark.parametrize("cls,floor", [(WrapperSR830, .004), (WrapperSR860, 1e-9)])
def test_lockin_rms_and_logical_off(tmp_path, cls, floor):
    driver = Sine(floor)
    meter = wrapper(cls, driver)
    spec = dict(lower=0, upper=.1, frequency=173, max_step=.02, call_hold_s=1,
                allow_residual=True, allow_no_compliance=True)
    if cls is WrapperSR860:
        spec.update(offset=0)
    cfg = dict(modes={"volt": spec}, min_interval_s=.001, input_unit="V")
    s, c = supervised(tmp_path, meter, cfg)
    try:
        with c.direct("dev") as d:
            with pytest.raises(RequestError, match="wrong_amplitude_basis"):
                d.ramp_output(.02, type_str="volt", amplitude="peak")
            assert not driver.commands
            point = d.sample_at(.04, type_str="volt", amplitude="rms")
            assert point.reading["R"] == 5 and point.sample["setpoint"] == .04
            assert point.status["rms_V"] == .04
            status = d.output_switch("off").status
            assert driver.commands[-1] == 0 and status["output"] == "logical_off"
            assert status["rms_V"] == floor
        assert c.analysis(d.id).statistics["X"]["mean"] == 3
    finally:
        s.reclaim()


@pytest.mark.parametrize("component,limit", [("X", 3), ("Y", 4), ("R", 5), ("theta", 53)])
def test_lockin_capture_component(tmp_path, component, limit):
    from pyflexlab_ai.capture import Capture

    meter = wrapper(WrapperSR830, Sine(.004))
    s, c = supervised(tmp_path, meter, dict(modes={}, input_unit="V"))
    try:
        rule = dict(kind="below", value=limit, window=2)
        with pytest.raises(ValueError, match="component"):
            Capture(c, "dev", "lockin", 3, .01, until=rule)
        job = Capture(c, "dev", "lockin", 3, .01, until=dict(rule, component=component))
        job.start(lambda run_id: None, lambda capture: None)
        result = job.wait(3)
        assert result["trigger"]["statistic"] == limit
        assert result["trigger"]["component"] == component
        assert result["cursor"] == 2 and result["goal_met"]
        assert c.analysis(job.id).capture["stop_reason"] == "below"
    finally:
        s.reclaim()


class Current:
    source_current, source_range, source_compliance = 0, .001, 2
    waveform_offset, waveform_frequency, waveform_dutycycle = 0, 137, 50
    waveform_external_trigger = source_auto_range = source_enabled = running = False
    waveform_ranging, _pulse_stage = "fixed", "unconfigured"
    status = 0

    def __init__(self, wave):
        self.adapter = NS(connection=NS(timeout=3000))
        self.waveform_function = wave
        self.waveform_amplitude = 0

    @property
    def waveform_amplitude(self):
        return self.peak

    @waveform_amplitude.setter
    def waveform_amplitude(self, value):
        self.peak = max(2e-12, float(f"{value:g}"))

    def ask(self, command):
        return {"*IDN?": "KEITHLEY,MODEL 6221,1,2", ":STAT:MEAS:COND?": str(self.status),
                ":STAT:OPER:COND?": "16" if self.running else "0"}[command]

    def waveform_arm(self):
        self.armed = True

    def waveform_start(self):
        assert self.armed
        self.running = True

    def waveform_abort(self):
        self.running = self.armed = False

    def enable_source(self):
        self.source_enabled = True

    def disable_source(self):
        self.source_enabled = False


@pytest.mark.parametrize("wave", ["sine", "square", "ramp", "dc"])
def test_6221_amplitude_and_compliance(tmp_path, wave):
    driver = Current(wave)
    m = wrapper(Wrapper6221, driver, mea_mode="normal")
    m.info_dict["ac_dc"] = "dc" if wave == "dc" else "ac"
    spec = dict(lower=0, upper=.001, compliance=2, waveform=wave,
                max_step=.0001, call_hold_s=3)
    options = {}
    if wave != "dc":
        spec.update(frequency=137)
        options["amplitude"] = "peak"
        if wave != "sine":
            spec.update(duty=50)
    s, c = supervised(tmp_path, m, dict(modes={"curr": spec}, min_interval_s=.001))
    try:
        d = c.direct("dev").__enter__()
        with pytest.raises(RequestError, match="wrong_amplitude_basis"):
            d.ramp_output(.0002, type_str="curr", amplitude="rms")
        assert not driver.source_enabled
        reply = d.ramp_output(.0002, type_str="curr", **options)
        assert driver.source_enabled and reply.source["setpoint"] == .0002
        if wave != "dc":
            assert driver.peak == .0002 and reply.status["peak_to_peak_A"] == .0004
            factor = dict(sine=2**.5, ramp=3**.5, square=1)[wave]
            assert reply.status["rms_A"] == pytest.approx(.0002/factor)
        else:
            assert driver.source_current == .0002
        d.output_switch("off")
        assert not driver.source_enabled and not driver.running
        d.ramp_output(.0001, type_str="curr", **options)
        driver.status = 8
        assert s.closed.wait(2) and "compliance_tripped" in s.reason
        assert not driver.source_enabled and not driver.running
    finally:
        s.reclaim()


def test_lockin_read_refuses_mislabeled_data(tmp_path):
    driver = Sine(1e-9)
    driver.ask = lambda cmd: "0"
    h = host(tmp_path, "lia", wrapper(WrapperSR860, driver))
    with pytest.raises(Rejected, match="configure_xy_r_theta"):
        h.authorize(h.preview(dict(modes={}, input_unit="V"), supervised=True))
    assert driver.commands == []


def test_group_cli(tmp_path, capsys, monkeypatch):
    from pyflexlab_ai.cli import main
    h = GroupHost(host(tmp_path, "t", SimITC(instant=True)), host(tmp_path, "s", smu()))
    s = h.authorize(h.preview({"t": dict(modes={}), "s": limits()}))
    monkeypatch.setenv("PYFLEXLAB_AI_SESSION", str(s.file))

    def cli(*args):
        assert main(args) == 0
        return json.loads(capsys.readouterr().out)

    try:
        capsys.readouterr()
        assert cli("capabilities")["instruments"]["t"]["reads"] == ["temperature"]
        t = cli("direct", "begin", "t", "--request-id", "temperature")["id"]
        assert cli("direct", "sense", t, "temperature", "--request-id", "read")["reading"] == 300
        cli("direct", "end", t)
        r = cli("direct", "begin", "s", "--request-id", "start")["id"]
        reply = cli("direct", "sample-at", r, "volt", "0.1", "--request-id", "first")
        assert reply["sample"]["sense"] == .0001
        cli("direct", "end", r)
        path = tmp_path / "plan.json"
        path.write_text(json.dumps(dict(mode="volt", unit="V", points=[0])))
        assert cli("preflight", str(path), "--instrument", "s")["points"] == 1
    finally:
        s.reclaim()


def test_6221_scpi_peak_not_peak_to_peak(tmp_path):
    from pymeasure.adapters import Adapter
    from pyflexlab.drivers.keithley6221 import Keithley6221

    class Bus(Adapter):
        def __init__(self):
            super().__init__()
            self.connection = NS(timeout=5000, close=lambda: None)
            self.writes = []
            self.running = self.enabled = False
            self.amp = 2e-12

        def _write(self, command, **kwargs):
            self.command = command
            if command.endswith("?"):
                return
            self.writes.append(command)
            if command.startswith(":SOUR:WAVE:AMPL "):
                self.amp = float(command.split()[1])
            elif command == ":SOUR:WAVE:INIT":
                self.running = True
            elif command == ":SOUR:WAVE:ABOR":
                self.running = False
            elif command in ("OUTPUT ON", "OUTPUT OFF"):
                self.enabled = command.endswith("ON")
            else:
                assert command == ":SOUR:WAVE:ARM"

        def _read(self, **kwargs):
            return {"*IDN?": "KEITHLEY INSTRUMENTS INC.,MODEL 6221,0,0",
                    ":SOUR:CURR:RANG:AUTO?": "0", ":SOUR:CURR:RANG?": ".001",
                    ":SOUR:CURR?": "0", ":SOUR:CURR:COMP?": "2",
                    ":SOUR:WAVE:FUNC?": "SIN", ":SOUR:WAVE:FREQ?": "123",
                    ":SOUR:WAVE:OFFS?": "0", ":SOUR:WAVE:RANG?": "FIX",
                    ":SOUR:WAVE:EXTR?": "0", ":SOUR:WAVE:AMPL?": str(self.amp),
                    "OUTPut?": str(int(self.enabled)), ":STAT:MEAS:COND?": "0",
                    ":STAT:OPER:COND?": "16" if self.running else "0"}[self.command]

    bus = Bus()
    m = wrapper(Wrapper6221, Keithley6221(bus), mea_mode="normal")
    m.info_dict["ac_dc"] = "ac"
    spec = dict(lower=0, upper=.001, compliance=2, waveform="sine", frequency=123,
                max_step=.001, call_hold_s=3)
    s, c = supervised(tmp_path, m, dict(modes={"curr": spec}, min_interval_s=.001))
    try:
        with c.direct("dev") as d:
            d.ramp_output(.0005, type_str="curr", amplitude="peak")
            assert bus.writes[-1] == ":SOUR:WAVE:AMPL 0.0005"
        assert not bus.enabled and not bus.running
    finally:
        s.reclaim()


def test_agent_selects_reports_and_ids_are_group_wide(tmp_path):
    h = GroupHost(host(tmp_path, "s", smu()), host(tmp_path, "m", SimMag(instant=True)))
    s = h.authorize(h.preview(dict(s=limits(), m=dict(modes={}))))
    try:
        c = Client.connect(s.file)
        with c.direct("s", request_id="one", auto_analysis=False) as d:
            d.sample_at(.05, type_str="volt")
            with pytest.raises(RequestError, match="request_id_conflict"):
                with c.direct("m", request_id="one"):
                    pytest.fail("reused ID created another run")
        assert c.status(d.id).analysis_state == "on_request"
        with c.direct("m", auto_analysis=True) as mag:
            assert mag.sense("field") == 0
        assert c.analysis(mag.id).unit == "T"
        assert not list(s.members["s"].folder.rglob("*.png"))
    finally:
        s.reclaim()


def test_current_hold_uses_elapsed_time(tmp_path):
    meter = SimMeter()
    meter.setup(source_type="curr")
    meter.set_sense_model(lambda: meter.get_output_status()[0] * 100)
    h = host(tmp_path, "source", meter)
    cfg = dict(modes={"curr": dict(lower=0, upper=.001, max_step=.001, compliance=1)},
               min_interval_s=.001)
    s = h.authorize(h.preview(cfg))
    try:
        c = Client.connect(s.file)
        with c.direct("source", auto_analysis=False) as d:
            for _ in range(3):
                d.sample_at(.001, type_str="curr")
        assert c.status(d.id).analysis_state == "on_request"
        r = c.analysis(d.id)
        assert r.chart == "V-t" and r.x_col == "elapsed_s" and r.unit == "V"
        assert r.statistics["mean"] == .1 and r.statistics["sample_std"] == 0
    finally:
        s.reclaim()
