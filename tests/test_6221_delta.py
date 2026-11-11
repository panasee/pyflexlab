import pytest
from pymeasure.test import expected_protocol

from pyflexlab.drivers.keithley6221 import Keithley6221
from pyflexlab.equip_wrapper.meters import Wrapper6221


@pytest.mark.parametrize(("field", "value"), [
    ("delta_high_source", .2), ("delta_low_source", .01),
    ("delta_delay", -1), ("delta_delay", float("nan")),
    ("delta_cycles", 0), ("delta_cycles", 1.5), ("delta_cycles", True),
    ("delta_measurement_sets", 65537), ("delta_measurement_sets", 2.5),
    ("delta_buffer_points", 2.5), ("delta_buffer_points", 1000001),
])
def test_delta_invalid_value_raises_before_write(field, value):
    with expected_protocol(Keithley6221, []) as meter, pytest.raises(ValueError):
        setattr(meter, field, value)


@pytest.mark.parametrize(("field", "command"), [
    ("delta_compliance_abort", ":SOUR:DELT:CAB"),
    ("delta_cold_switch", ":SOUR:DELT:CSW"),
])
@pytest.mark.parametrize(("reply", "expected"), [
    ("0", False), ("1", True), ("OFF", False), ("ON", True),
])
def test_delta_switch_readback(field, command, reply, expected):
    with expected_protocol(Keithley6221, [(command + "?", reply)]) as meter:
        assert getattr(meter, field) is expected


def test_delta_unrecognized_switch_reply_raises():
    with expected_protocol(Keithley6221, [(":SOUR:DELT:CAB?", "2")]) as meter:
        with pytest.raises(KeyError):
            _ = meter.delta_compliance_abort


def test_delta_accepts_boundaries_and_infinite_settings():
    with expected_protocol(Keithley6221, [
        (":SOUR:DELT:HIGH 0.105", None), (":SOUR:DELT:LOW -0.105", None),
        (":SOUR:DELT:DELay INF", None), (":SOUR:DELT:COUN 65536", None),
        (":SOUR:SWEep:COUN INF", None), ("TRAC:POIN 1000000", None),
        (":SOUR:DELT:COUN INF", None),
    ]) as meter:
        meter.delta_high_source = .105
        meter.delta_low_source = -.105
        meter.delta_delay = "INF"
        meter.delta_cycles = 65536
        meter.delta_measurement_sets = "INF"
        meter.delta_buffer_points = 1000000
        meter.delta_cycles = "INF"


def test_failed_delta_setup_preserves_normal_output_mode():
    with expected_protocol(Keithley6221, [(":UNIT:VOLT:DC V", None)]) as meter:
        source = Wrapper6221.__new__(Wrapper6221)
        source.meter = meter
        source.mea_mode = "normal"
        with pytest.raises(ValueError):
            source.delta_setup(trace_pts=1.5)
        assert source.mea_mode == "normal"
