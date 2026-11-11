"""Command/state tests only: never open a VISA resource or touch an instrument."""

import pytest
from pymeasure.adapters import Adapter

from pyflexlab.drivers.keithley6221 import Keithley6221
from pyflexlab.equip_wrapper.meters import Wrapper6221


class PulseAdapter(Adapter):
    def __init__(self):
        super().__init__()
        self.commands = []
        self.errors = []
        self.fail_on = {}
        self.output = False
        self.range = .002
        self.events = 128  # an old stop event must not satisfy a new wait
        self.completion_events = 128
        self.wait_timeouts = []
        self.wait_error = None
        self.list_active = False
        self.marker_enabled = False
        self.marker_line = 3

    def _write(self, command, **kwargs):
        if self.list_active and "?" in command:
            raise AssertionError("Query issued while LIST trigger model is active")
        self.commands.append(command)
        if command in self.fail_on:
            self.errors.append(self.fail_on[command])
        if command == ":SOUR:WAVE:INIT":
            self.output = True
        elif command == ":SOUR:SWE:ARM":
            self.output = True
        elif command in (":SOUR:WAVE:ABOR", ":SOUR:SWE:ABOR", "OUTPUT OFF"):
            self.output = False
            self.list_active = False
        elif command == ":INIT":
            self.list_active = True

    def _read(self, **kwargs):
        command = self.commands[-1]
        if command == "SYST:ERR?":
            return self.errors.pop(0) if self.errors else '0,"No error"'
        if command == ":SOUR:CURR:RANG?":
            return str(self.range)
        if command == "OUTPut?":
            return str(int(self.output))
        if command == ":STAT:OPER?":
            events, self.events = self.events, 0
            return str(events)
        if command == ":SOUR:WAVE:PMAR:STAT?":
            return str(int(self.marker_enabled))
        if command == ":SOUR:WAVE:PMAR:OLIN?":
            return str(self.marker_line)
        raise AssertionError(f"Unexpected query {command}")

    def wait_for_srq(self, timeout):
        self.wait_timeouts.append(timeout)
        assert self.events == 0, "stale event was not cleared before starting"
        if self.wait_error is not None:
            raise self.wait_error
        self.events = self.completion_events
        if not self.list_active:
            self.output = False
        self.list_active = False

    @property
    def mutations(self):
        return [command for command in self.commands if "?" not in command]


@pytest.fixture
def meter():
    return Keithley6221(PulseAdapter())


WAVE = dict(bot_value=0, top_value=.001, pulse_width=.001, pulse_count=2, freq=10)
LIST = dict(base_current=0, pulse_current=-.001, pulse_width=.01, compliance=5)


def wrapper_for(meter):
    wrapper = Wrapper6221.__new__(Wrapper6221)
    wrapper.meter = meter
    wrapper.info_dict = {"ac_dc": "dc", "output_status": False}
    return wrapper


@pytest.mark.parametrize("overrides", [
    {"freq": 0}, {"freq": float("nan")}, {"freq": 1e6},
    {"pulse_width": 0}, {"pulse_width": -.001}, {"pulse_width": .101},
    {"pulse_count": 1.5}, {"pulse_count": 0}, {"pulse_count": True},
    {"pulse_count": "1.5"}, {"pulse_count": float("inf")},
    {"pulse_count": 10000000, "freq": 1},
    {"top_value": .106}, {"bot_value": -.106}, {"top_value": 0},
    {"top_value": -.001}, {"top_value": 2e-12},
    {"compliance": 106}, {"compliance": 0},
    {"inactive_value": float("nan")}, {"inactive_value": 2},
    {"trigger_line": 0}, {"trigger_line": 1.5},
    {"external_trigger": "yes"}, {"ignore_retrigger": 2},
    {"ranging": "auto"}, {"source_range": -1},
    {"source_range": .002, "ranging": "best"},
])
def test_invalid_wave_parameters_never_modify_instrument(meter, overrides):
    with pytest.raises(ValueError):
        meter.configure_waveform_pulse(**(WAVE | overrides))
    assert meter.adapter.mutations == []


def test_fixed_range_fails_before_any_write_but_best_is_opt_in(meter):
    meter.adapter.range = 2e-6
    with pytest.raises(ValueError, match="exceeds fixed range"):
        meter.configure_waveform_pulse(**WAVE)
    assert meter.adapter.mutations == []
    meter.configure_waveform_pulse(**WAVE, ranging="best")
    assert ":SOUR:WAVE:RANG BEST" in meter.adapter.mutations


def test_configuration_is_off_only_and_does_not_abort_live_output(meter):
    meter.adapter.output = True
    with pytest.raises(RuntimeError, match="output off"):
        meter.configure_waveform_pulse(**WAVE)
    assert meter.adapter.mutations == []


def test_wave_values_and_transition_order(meter):
    meter.configure_waveform_pulse(**WAVE, source_range=.002)
    commands = meter.adapter.mutations
    assert commands[:3] == [
        ":SOUR:WAVE:OFFS 0", ":SOUR:WAVE:AMPL 2e-12",
        ":SOUR:CURR:RANG:AUTO 0;:SOUR:CURR:RANG 0.002",
    ]
    assert ":SOUR:WAVE:DCYC 1" in commands
    assert ":SOUR:WAVE:AMPL 0.0005" in commands
    assert ":SOUR:WAVE:OFFS 0.0005" in commands
    assert not any("ARM" in c or "INIT" in c for c in commands)


def test_legacy_wrapper_units_return_and_repeated_bursts(meter):
    wrapper = wrapper_for(meter)
    for _ in range(2):
        result = wrapper.pulse_output(
            bot_value="0A", top_value="1mA", pulse_width="1ms",
            pulse_count="2", freq="10Hz", compliance="5V",
        )
        assert result is None
        assert wrapper.info_dict["output_status"] is False
    assert meter.adapter.commands.count(":SOUR:WAVE:INIT") == 2
    assert meter.adapter.wait_timeouts == [25, 25]


def test_legacy_nonblocking_burst_can_be_followed_after_hardware_stops(meter):
    wrapper = wrapper_for(meter)
    wrapper.pulse_output(**WAVE, wait_for_finish=False)
    assert wrapper.info_dict["output_status"] is True
    assert meter.adapter.wait_timeouts == []
    meter.adapter.output = False  # finite burst ended between Python calls
    wrapper.pulse_output(**WAVE)
    assert meter.adapter.commands.count(":SOUR:WAVE:INIT") == 2


def test_stop_ignores_stale_wrapper_cache(meter):
    wrapper = wrapper_for(meter)
    wrapper.pulse_output(**WAVE, wait_for_finish=False)
    wrapper.info_dict["output_status"] = False
    wrapper.output_switch("off")
    assert ":SOUR:WAVE:ABOR" in meter.adapter.commands
    assert meter.adapter.output is False


def test_shutdown_stops_pulse_even_if_start_reported_an_error(meter):
    wrapper = wrapper_for(meter)
    meter.adapter.fail_on[":SOUR:WAVE:INIT"] = '-221,"Settings conflict"'
    with pytest.raises(RuntimeError, match="Settings conflict"):
        wrapper.pulse_output(**WAVE)
    wrapper.shutdown()
    assert ":SOUR:WAVE:ABOR" in meter.adapter.commands
    assert meter.adapter.output is False


def test_timeout_propagates_without_restart_or_hidden_abort(meter):
    wrapper = wrapper_for(meter)
    meter.adapter.wait_error = TimeoutError("test timeout")
    with pytest.raises(TimeoutError, match="test timeout"):
        wrapper.pulse_output(**WAVE, timeout=.25)
    assert meter.adapter.wait_timeouts == [.25]
    assert meter.adapter.commands.count(":SOUR:WAVE:INIT") == 1
    assert ":SOUR:WAVE:ABOR" not in meter.adapter.commands
    wrapper.abort_waveform_pulse()
    assert meter.adapter.output is False


def test_unrelated_srq_is_not_reported_as_stopped(meter):
    meter.adapter.completion_events = 16
    with pytest.raises(RuntimeError, match="without Wave Stopped"):
        wrapper_for(meter).pulse_output(**WAVE)


def test_long_wave_gets_duration_aware_timeout(meter):
    wrapper_for(meter).pulse_output(**(WAVE | {"pulse_count": 400}))
    assert meter.adapter.wait_timeouts == [45]


def test_external_setup_and_start_once(meter):
    meter.configure_waveform_pulse(
        **WAVE, external_trigger=True, trigger_line=4, inactive_value=-1,
    )
    meter.arm_waveform_pulse()
    meter.start_waveform_pulse()
    commands = meter.adapter.mutations
    assert ":SOUR:WAVE:EXTR:ILIN 4" in commands
    assert ":SOUR:WAVE:EXTR:IVAL -1" in commands
    assert ":SOUR:WAVE:EXTR:IGN 1" in commands
    assert commands.count(":SOUR:WAVE:ARM") == 1
    assert commands.count(":SOUR:WAVE:INIT") == 1
    with pytest.raises(RuntimeError):
        meter.start_waveform_pulse()
    with pytest.raises(ValueError, match="explicit"):
        meter.wait_waveform_stopped()
    assert meter.adapter.wait_timeouts == []


def test_phase_marker_trigger_conflict_precedes_writes(meter):
    meter.adapter.marker_enabled = True
    with pytest.raises(ValueError, match="conflicts"):
        meter.configure_waveform_pulse(**WAVE, external_trigger=True, trigger_line=3)
    assert meter.adapter.mutations == []


@pytest.mark.parametrize("phase, sent", [(-90, 270), (270, 270), (360, 360), (0, 0)])
def test_phase_marker_supports_full_cycle_and_old_signed_angles(meter, phase, sent):
    meter.waveform_phasemarker_phase = phase
    assert meter.adapter.mutations == [f":SOUR:WAVE:PMAR {sent}"]


def test_preexisting_error_is_reported_not_cleared_silently(meter):
    meter.adapter.errors = ['407,"Wave ampl+offset range error"']
    with pytest.raises(RuntimeError, match="407"):
        meter.configure_waveform_pulse(**WAVE)
    assert meter.adapter.mutations == []


def test_config_command_error_prevents_arm(meter):
    meter.adapter.fail_on[":SOUR:WAVE:RANG FIX"] = '-222,"Out of range"'
    with pytest.raises(RuntimeError, match="Out of range"):
        meter.configure_waveform_pulse(**WAVE)
    with pytest.raises(RuntimeError, match="Expected"):
        meter.arm_waveform_pulse()
    assert ":SOUR:WAVE:ARM" not in meter.adapter.commands


def test_list_bus_triggers_do_not_rearm_reinit_or_query(meter):
    meter.configure_list_pulse(**LIST, pulse_count=2)
    assert meter.adapter.output is False
    assert ":SOUR:LIST:CURR 0,-0.001,0" in meter.adapter.commands
    assert ":SOUR:LIST:DEL 0.001,0.01,0.001" in meter.adapter.commands
    assert ":ARM:SOUR BUS;:TRIG:SOUR IMM;" in meter.adapter.commands
    meter.arm_list_pulse()
    assert meter.adapter.output is True
    meter.start_list_pulse()
    before = len(meter.adapter.commands)
    meter.trigger_list_pulse()
    meter.trigger_list_pulse()
    assert meter.adapter.commands[before:] == ["*TRG", "*TRG"]
    assert meter.adapter.commands.count(":SOUR:SWE:ARM") == 1
    assert meter.adapter.commands.count(":INIT") == 1
    meter.adapter.completion_events = 2
    meter.wait_list_pulse_sequence(timeout=10)
    assert meter.adapter.output is True  # completion is NOT output-off
    meter.abort_list_pulse()
    assert meter.adapter.output is False


def test_list_abort_is_not_completion(meter):
    meter.configure_list_pulse(**LIST)
    meter.arm_list_pulse()
    meter.start_list_pulse()
    meter.trigger_list_pulse()
    meter.adapter.completion_events = 4
    with pytest.raises(RuntimeError, match="aborted"):
        meter.wait_list_pulse_sequence()


def test_infinite_list_cannot_claim_sequence_completion(meter):
    meter.configure_list_pulse(**LIST, pulse_count="INF")
    meter.arm_list_pulse()
    meter.start_list_pulse()
    with pytest.raises(ValueError, match="infinite"):
        meter.wait_list_pulse_sequence()
    meter.abort_list_pulse()


@pytest.mark.parametrize("override", [
    {"pulse_width": .0001}, {"base_delay": 0}, {"pulse_count": 1.5},
    {"pulse_current": -.106}, {"compliance": 0},
])
def test_invalid_list_parameters_do_not_modify_device(meter, override):
    with pytest.raises(ValueError):
        meter.configure_list_pulse(**(LIST | override))
    assert meter.adapter.mutations == []


def test_existing_bus_helper_uses_supported_trigger_source(meter):
    meter.trigger_on_bus()
    assert meter.adapter.mutations == [":ARM:SOUR BUS;:TRIG:SOUR IMM;"]


def test_list_reconfiguration_rejected_before_blocking_query(meter):
    meter.configure_list_pulse(**LIST)
    meter.arm_list_pulse()
    meter.start_list_pulse()
    before = len(meter.adapter.commands)
    with pytest.raises(RuntimeError, match="Stop the existing"):
        meter.configure_waveform_pulse(**WAVE)
    with pytest.raises(RuntimeError, match="Stop the existing"):
        meter.configure_list_pulse(**LIST)
    assert len(meter.adapter.commands) == before


@pytest.mark.parametrize("stop", ["shutdown", "output_switch"])
def test_wrapper_stops_direct_driver_list_session_despite_stale_cache(meter, stop):
    wrapper = wrapper_for(meter)
    meter.configure_list_pulse(**LIST, pulse_count="INF")
    meter.arm_list_pulse()
    meter.start_list_pulse()
    if stop == "shutdown":
        wrapper.shutdown()
    else:
        wrapper.output_switch("off")
    assert meter.adapter.output is False
    assert ":SOUR:SWE:ABOR" in meter.adapter.commands


def test_nonpulse_output_switch_retains_cached_off_behavior(meter):
    wrapper_for(meter).output_switch("off")
    assert meter.adapter.commands == []


def test_completed_legacy_pulse_does_not_block_ordinary_output_switch(meter):
    wrapper = wrapper_for(meter)
    wrapper.pulse_output(**WAVE)
    wrapper.output_switch("on")
    assert meter.adapter.output is True
    wrapper.output_switch("off")
    assert meter.adapter.output is False
