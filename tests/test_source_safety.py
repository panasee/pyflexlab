import numpy as np
import pytest

import pyflexlab.equip_wrapper.meters as meters
from pyflexlab.equip_wrapper.meters import (
    SourceMeter,
    Wrapper2400,
    Wrapper2450,
    Wrapper6221,
    Wrapper6430,
    WrapperB2902Bchannel,
)


class RecordingSource(SourceMeter):
    """Minimal source meter that records every value sent by ramp_output."""

    def __init__(self, start: float = 0.0):
        super().__init__()
        self.current = start
        self.values: list[float] = []

    def setup(self, *args, **kwargs):
        pass

    def info_sync(self):
        pass

    def sense(self, type_str):
        return 0.0

    @property
    def sense_range_volt(self):
        return 1.0

    @sense_range_volt.setter
    def sense_range_volt(self, fix_range):
        pass

    @property
    def sense_range_curr(self):
        return 1.0

    @sense_range_curr.setter
    def sense_range_curr(self, fix_range):
        pass

    @property
    def source_range(self):
        return 100.0

    @source_range.setter
    def source_range(self, fix_range):
        pass

    def output_switch(self, switch):
        pass

    def uni_output(self, value, *, freq=None, compliance=None, fix_range=None,
                   alter_range=False, type_str="volt"):
        self.current = float(value)
        self.values.append(self.current)
        return self.current

    def get_output_status(self):
        return (self.current, self.current)

    def shutdown(self):
        pass


@pytest.mark.parametrize(
    "start, target, interval, expected",
    [
        (0.0, 0.25, 0.1, [0.0, 0.1, 0.2, 0.25]),  # used to emit 0.3
        (0.25, -0.05, 0.1, [0.25, 0.15, 0.05, -0.05]),  # used to emit -0.15
        (0.0, 1.0, 0.25, [0.0, 0.25, 0.5, 0.75, 1.0]),  # divisible: unchanged
        (0.0, 0.3, 0.1, [0.0, 0.1, 0.2, 0.3]),  # float-inexact divisible
        (0.0, 0.05, 0.1, [0.0, 0.05]),  # span smaller than one step
        (0.0, 2.5, 1, [0.0, 1.0, 2.0, 2.5]),  # integer interval
    ],
)
def test_ramp_output_interval_never_overshoots(start, target, interval, expected):
    src = RecordingSource(start)
    src.ramp_output("volt", target, interval=interval, sleep=0, no_progress=True)
    values = np.array(src.values)
    assert values == pytest.approx(expected)
    assert values[-1] == target
    lo, hi = sorted((start, target))
    assert np.all((values >= lo - 1e-12) & (values <= hi + 1e-12))
    assert np.all(np.abs(np.diff(values)) <= interval + 1e-12)


@pytest.mark.parametrize("target", [20.5, 20.6, -20.6])
def test_ramp_output_large_span_default_never_overshoots_or_duplicates(target):
    src = RecordingSource(0.0)
    src.ramp_output("volt", target, interval=None, sleep=0, no_progress=True)
    values = np.array(src.values)
    assert values[0] == 0.0
    assert values[-1] == target
    lo, hi = sorted((0.0, target))
    assert np.all((values >= lo) & (values <= hi))
    diffs = np.abs(np.diff(values))
    assert np.all(diffs > 0)
    assert np.all(diffs <= 0.2 + 1e-12)


@pytest.mark.parametrize("bad_interval", [0.0, float("nan"), float("inf"), True])
def test_ramp_output_rejects_invalid_interval(bad_interval):
    src = RecordingSource(0.0)
    with pytest.raises(ValueError):
        src.ramp_output("volt", 1.0, interval=bad_interval, sleep=0, no_progress=True)


class FakeParamDriver:
    """Records parameter writes; parameter calls without args read back."""

    def __init__(self, state: dict[str, object]):
        self.state = dict(state)
        self.writes: list[tuple[str, object]] = []

    def __getattr__(self, name):
        if name not in self.__dict__.get("state", {}):
            raise AttributeError(name)

        def param(*args):
            if args:
                self.state[name] = args[0]
                self.writes.append((name, args[0]))
                return None
            return self.state[name]

        return param


def make_6430() -> Wrapper6430:
    wrapper = object.__new__(Wrapper6430)  # skip VISA connection
    wrapper.meter = FakeParamDriver(
        {
            "source_mode": "VOLT",
            "source_voltage": 0.0,
            "source_current": 0.0,
            "source_voltage_compliance": 21.0,
            "source_current_compliance": 1e-4,
            "source_voltage_range": 1.0,
            "source_current_range": 1e-3,
            "output_enabled": False,
        }
    )
    wrapper.output_target = 0
    wrapper.info_dict = {"output_type": "volt", "output_status": False, "source_range_set": None}
    return wrapper


def make_b2902b() -> WrapperB2902Bchannel:
    wrapper = object.__new__(WrapperB2902Bchannel)
    wrapper.meter = FakeParamDriver(
        {
            "source_mode": "VOLT",
            "source_voltage": 0.0,
            "source_current": 0.0,
            "source_voltage_compliance": 21.0,
            "source_current_compliance": 1e-4,
            "source_voltage_range": 1.0,
            "source_current_range": 1e-3,
            "output": False,
        }
    )
    wrapper.output_target = 0
    wrapper.info_dict = {"output_type": "volt", "output_status": False, "source_range_set": None}
    return wrapper


def make_2400() -> Wrapper2400:
    wrapper = object.__new__(Wrapper2400)
    wrapper.meter = FakeParamDriver(
        {
            "mode": "VOLT",
            "volt": 0.0,
            "curr": 0.0,
            "compliancev": 21.0,
            "compliancei": 1e-4,
            "rangev": 1.0,
            "rangei": 1e-3,
            "output": False,
        }
    )
    wrapper.output_target = 0
    wrapper.info_dict = {"output_type": "volt", "output_status": False, "source_range_set": None}
    return wrapper


def make_2450() -> Wrapper2450:
    wrapper = object.__new__(Wrapper2450)
    source = FakeParamDriver(
        {
            "function": "voltage",
            "voltage": 0.0,
            "current": 0.0,
            "limit": 1e-4,
            "range": 1.0,
        }
    )
    meter = FakeParamDriver({"output_enabled": False})
    meter.source = source
    wrapper.meter = meter
    wrapper.output_target = 0
    wrapper.info_dict = {"output_type": "volt", "output_status": False, "source_range_set": None}
    return wrapper


class Fake6221Driver:
    def __init__(self):
        self.source_range = 0.01
        self.source_current = 0.0
        self.source_compliance = 10.0
        self.waveform_amplitude = 0.0
        self.waveform_frequency = 17.0
        self.waveform_offset = 0.0
        self.delta_high_source = 0.0
        self.compliance_writes: list[float] = []
        self.pulse_configs: list[dict] = []
        self.enabled = False
        self.delta_armed = False

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "source_compliance" and hasattr(self, "compliance_writes"):
            self.compliance_writes.append(value)

    def enable_source(self):
        self.enabled = True

    def disable_source(self):
        self.enabled = False

    def waveform_arm(self):
        pass

    def waveform_start(self):
        self.enabled = True

    def waveform_abort(self):
        self.enabled = False

    def delta_arm(self):
        self.delta_armed = True

    def delta_start(self):
        self.enabled = True

    def configure_waveform_pulse(self, **kwargs):
        self.pulse_configs.append(kwargs)


def make_6221(ac_dc: str = "ac", mea_mode: str = "normal") -> Wrapper6221:
    wrapper = object.__new__(Wrapper6221)
    wrapper.meter = Fake6221Driver()
    wrapper.output_target = 0
    wrapper.safe_step = 1e-6
    wrapper.mea_mode = mea_mode
    wrapper.info_dict = {
        "output_type": "curr",
        "ac_dc": ac_dc,
        "output_status": False,
        "output_value": 0,
        "source_range_set": 0.01,
        "source_compliance_set": 0,
    }
    return wrapper


def compliance_writes(wrapper):
    return [w for w in wrapper.meter.writes if w[0].endswith("_compliance")]


def test_missing_compliance_keeps_legacy_behaviour_with_one_warning(monkeypatch):
    warnings = []
    monkeypatch.setattr(meters.logger, "warning", lambda msg, *a, **k: warnings.append(msg % a))
    wrapper = make_6430()
    wrapper.uni_output(0.5, type_str="volt")
    wrapper.uni_output(0.6, type_str="volt")
    assert compliance_writes(wrapper) == []
    assert wrapper.meter.state["source_voltage"] == 0.6
    assert sum("without compliance" in w for w in warnings) == 1


def test_explicit_compliance_is_applied():
    wrapper = make_6430()
    wrapper.uni_output(0.5, type_str="volt", compliance="1uA")
    assert compliance_writes(wrapper) == [("source_current_compliance", pytest.approx(1e-6))]


def test_default_compliance_used_when_missing():
    wrapper = make_6430()
    wrapper.default_compliance = {"volt": 1e-6, "curr": 2}
    wrapper.uni_output(0.5, type_str="volt")
    assert compliance_writes(wrapper) == [("source_current_compliance", pytest.approx(1e-6))]


def test_default_compliance_accepts_short_aliases():
    wrapper = make_6430()
    wrapper.default_compliance = {"V": "2uA"}
    wrapper.uni_output(0.5, type_str="volt")
    assert compliance_writes(wrapper) == [("source_current_compliance", pytest.approx(2e-6))]


def test_require_compliance_blocks_nonzero_but_not_zero():
    wrapper = make_6430()
    wrapper.require_compliance = True
    with pytest.raises(ValueError):
        wrapper.uni_output(0.5, type_str="volt")
    assert wrapper.meter.state["source_voltage"] == 0.0
    wrapper.uni_output(0, type_str="volt")  # zeroing is always allowed
    wrapper.output_switch("off")
    assert wrapper.meter.state["output_enabled"] is False


def test_policy_is_per_instance():
    a, b = make_6430(), make_6430()
    a.require_compliance = True
    a.default_compliance = {"volt": 1e-6}
    assert b.require_compliance is False
    assert b.default_compliance is None


def test_other_dc_smu_wrappers_respect_compliance_policy():
    for factory, comp_reader in [
        (make_b2902b, lambda w: w.meter.state["source_current_compliance"]),
        (make_2400, lambda w: w.meter.state["compliancei"]),
        (make_2450, lambda w: w.meter.source.state["limit"]),
    ]:
        w_req = factory()
        w_req.require_compliance = True
        with pytest.raises(ValueError):
            w_req.uni_output(0.5, type_str="volt")

        w_def = factory()
        w_def.default_compliance = {"volt": "5uA"}
        w_def.uni_output(0.5, type_str="volt")
        assert comp_reader(w_def) == pytest.approx(5e-6)


def test_6221_ac_compliance_enforced_even_across_ramp_and_active_output():
    w = make_6221(ac_dc="ac")
    w.require_compliance = True
    with pytest.raises(ValueError):
        w.ramp_output("curr", 2e-6, freq=17, interval=1e-6, sleep=0, no_progress=True)
    assert w.meter.waveform_amplitude == 0.0

    # Nonzero offset with zero amplitude also requires compliance
    w2 = make_6221(ac_dc="ac")
    w2.require_compliance = True
    with pytest.raises(ValueError):
        w2.rms_output(0, freq=17, offset=1e-6)
    assert w2.meter.waveform_offset == 0.0

    # Ramping from 0 with explicit compliance applies it before enabling output
    w3 = make_6221(ac_dc="ac")
    w3.meter.source_range = 1e-5
    w3.ramp_output("curr", 2e-6, freq=17, compliance="3V", interval=1e-6, sleep=0, no_progress=True)
    assert w3.meter.compliance_writes == [pytest.approx(3.0)]
    assert w3.meter.waveform_amplitude == pytest.approx(2e-6 * np.sqrt(2))


def test_6221_dc_delta_and_pulse_respect_compliance_policy():
    w_dc = make_6221(ac_dc="dc")
    w_dc.require_compliance = True
    with pytest.raises(ValueError):
        w_dc.dc_output(1e-4)
    assert w_dc.meter.source_current == 0.0

    w_delta = make_6221(ac_dc="dc", mea_mode="delta")
    w_delta.require_compliance = True
    with pytest.raises(ValueError):
        w_delta.uni_output(1e-4, type_str="curr")
    assert w_delta.meter.delta_high_source == 0.0
    assert w_delta.meter.delta_armed is False

    w_pulse = make_6221(ac_dc="ac")
    w_pulse.require_compliance = True
    with pytest.raises(ValueError):
        w_pulse.configure_waveform_pulse(
            bot_value=0, top_value="1mA", pulse_width="1ms", pulse_count=2, freq="10Hz"
        )
    assert w_pulse.meter.pulse_configs == []

    w_pulse.default_compliance = {"curr": "4V"}
    w_pulse.configure_waveform_pulse(
        bot_value=0, top_value="1mA", pulse_width="1ms", pulse_count=2, freq="10Hz"
    )
    assert w_pulse.meter.pulse_configs[-1]["compliance"] == pytest.approx(4.0)
