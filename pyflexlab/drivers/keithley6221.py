#
# This file is modified from the PyMeasure package.
#
# Copyright (c) 2013-2025 PyMeasure Developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#

import logging
import math
import time
from warnings import warn

import numpy as np

from pymeasure.instruments import Instrument, SCPIMixin
from pymeasure.errors import RangeException
from pymeasure.instruments.validators import (
    truncated_range,
    strict_range,
    strict_discrete_set,
    joined_validators,
)

from pymeasure.instruments.keithley.buffer import KeithleyBuffer

log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())


def _pulse_number(name, value, lower, upper):
    """Validate new pulse APIs without the legacy setters' silent clipping."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a number, not a boolean")
    value = float(value)
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} must be finite and between {lower} and {upper}")
    return value


def _pulse_count(value, maximum):
    number = _pulse_number("pulse_count", value, 1, maximum)
    if not number.is_integer():
        raise ValueError("pulse_count must be an integer")
    return int(number)


def _marker_phase(value):
    # Accept the old signed-angle convention, but send the documented 0..360.
    value = _pulse_number("phase", value, -180, 360)
    return value + 360 if value < 0 else value


def _delta_count(value, limits):
    value = strict_range(value, limits)
    if isinstance(value, (bool, np.bool_)) or int(value) != value:
        raise ValueError(f"Expected an integer count, got {value!r}")
    return int(value)


def _delta_switch_reply(value):
    """Normalize numeric and textual replies for the ON/OFF property mapping."""
    return {0: "OFF", 1: "ON", "OFF": "OFF", "ON": "ON"}[value]


class Keithley6221(KeithleyBuffer, SCPIMixin, Instrument):
    """Represents the Keithley 6221 AC and DC current source and provides a
    high-level interface for interacting with the instrument.

    .. code-block:: python

        keithley = Keithley6221("GPIB::1")
        keithley.clear()

        # Use the keithley as an AC source
        keithley.waveform_function = "square"   # Set a square waveform
        keithley.waveform_amplitude = 0.05      # Set the amplitude in Amps
        keithley.waveform_offset = 0            # Set zero offset
        keithley.source_compliance = 10         # Set compliance (limit) in V
        keithley.waveform_dutycycle = 50        # Set duty cycle of wave in %
        keithley.waveform_frequency = 347       # Set the frequency in Hz
        keithley.waveform_ranging = "best"      # Set optimal output ranging
        keithley.waveform_duration_cycles = 100 # Set duration of the waveform

        # Link end of waveform to Service Request status bit
        keithley.operation_event_enabled = 128  # OSB listens to end of wave
        keithley.srq_event_enabled = 128        # SRQ listens to OSB

        keithley.waveform_arm()                 # Arm (load) the waveform

        keithley.waveform_start()               # Start the waveform

        keithley.adapter.wait_for_srq()         # Wait for the pulse to finish

        keithley.waveform_abort()               # Disarm (unload) the waveform

        keithley.shutdown()                     # Disables output

    """

    def __init__(self, adapter, name="Keithley 6221 SourceMeter", **kwargs):
        super().__init__(adapter, name, **kwargs)
        self._pulse_kind = None
        self._pulse_stage = "unconfigured"

    ##########
    # OUTPUT #
    ##########

    source_enabled = Instrument.control(
        "OUTPut?",
        "OUTPut %d",
        """A boolean property that controls whether the source is enabled, takes
        values True or False. The convenience methods :meth:`~.Keithley6221.enable_source` and
        :meth:`~.Keithley6221.disable_source` can also be used.""",
        validator=strict_discrete_set,
        values={True: 1, False: 0},
        map_values=True,
    )

    shield_connection = Instrument.control(
        ":OUTPut:ISHield?",
        ":OUTPut:ISHield %s",
        """ A string property that controls to whom the shield is connected, default to 'output-low'.
        Valid values are 'guard' and 'output-low'. """,
        validator=strict_discrete_set,
        values={"guard": "GUAR", "output-low": "OLOW"},
        map_values=True,
    )

    source_delay = Instrument.control(
        ":SOUR:DEL?",
        ":SOUR:DEL %g",
        """ A floating point property that sets a manual delay for the source
        after the output is turned on before a measurement is taken. When this
        property is set, the auto delay is turned off. Valid values are
        between 1e-3 [seconds] and 999999.999 [seconds].""",
        validator=truncated_range,
        values=[1e-3, 999999.999],
    )

    output_low_grounded = Instrument.control(
        ":OUTP:LTE?",
        "OUTP:LTE %d",
        """ A boolean property that controls whether the low output of the triax
        connection is connected to earth ground (True) or is floating (False). """,
        validator=strict_discrete_set,
        values={True: 1, False: 0},
        map_values=True,
    )

    ##########
    # SOURCE #
    ##########

    source_current = Instrument.control(
        ":SOUR:CURR?",
        ":SOUR:CURR %g",
        """ A floating point property that controls the source current
        in Amps. """,
        validator=truncated_range,
        values=[-0.105, 0.105],
    )
    source_compliance = Instrument.control(
        ":SOUR:CURR:COMP?",
        ":SOUR:CURR:COMP %g",
        """A floating point property that controls the compliance of the current
        source in Volts. valid values are in range 0.1 [V] to 105 [V].""",
        validator=truncated_range,
        values=[0.1, 105],
    )
    source_range = Instrument.control(
        ":SOUR:CURR:RANG?",
        ":SOUR:CURR:RANG:AUTO 0;:SOUR:CURR:RANG %g",
        """ A floating point property that controls the source current
        range in Amps, which can take values between -0.105 A and +0.105 A.
        Auto-range is disabled when this property is set. """,
        validator=truncated_range,
        values=[-0.105, 0.105],
    )
    source_auto_range = Instrument.control(
        ":SOUR:CURR:RANG:AUTO?",
        ":SOUR:CURR:RANG:AUTO %d",
        """ A boolean property that controls the auto range of the current source.
        Valid values are True or False. """,
        values={True: 1, False: 0},
        map_values=True,
    )

    ##############
    # DELTA MODE #
    ##############

    delta_unit = Instrument.control(
        ":UNIT:VOLT:DC?",
        ":UNIT:VOLT:DC %s",
        """ A string property that controls the reading unit. Valid values are 'V', 'Ohms', 'W' and 'Siemens' """,
        validator=strict_discrete_set,
        values={"V": "V", "Ohms": "OHMS", "W": "W", "Siemens": "SIEM"},
        map_values=True,
    )

    delta_high_source = Instrument.control(
        ":SOUR:DELT:HIGH?",
        ":SOUR:DELT:HIGH %g",
        """ A floating point property that controls the delta high source value in Amps. """,
        validator=strict_range,
        values=[0, 0.105],
    )

    delta_low_source = Instrument.control(
        ":SOUR:DELT:LOW?",
        ":SOUR:DELT:LOW %g",
        """ A floating point property that controls the delta low source value in Amps. By default, the low source value is minus the high source value.""",
        validator=strict_range,
        values=[-0.105, 0],
    )

    delta_delay = Instrument.control(
        ":SOUR:DELT:DELay?",
        ":SOUR:DELT:DELay %s",
        """ A floating point property that controls the delta delay in seconds. Can be a value between 0 and 9999.999, or "INF" for infinite delay.""",
        validator=joined_validators(strict_range, strict_discrete_set),
        values=([0, 9999.999], ["INF"]),
    )

    delta_cycles = Instrument.control(
        ":SOUR:DELT:COUN?",
        ":SOUR:DELT:COUN %s",
        """ An integer property that controls the number of cycles to run for the delta measurements. Can be a value between 1 and 65536, or "INF" for infinite cycles.""",
        validator=joined_validators(_delta_count, strict_discrete_set),
        values=([1, 65536], ["INF"]),
    )

    delta_measurement_sets = Instrument.control(
        ":SOUR:SWEep:COUN?",
        ":SOUR:SWEep:COUN %s",
        """ An integer property that controls the number of measurement sets to repeat for the delta measurements. Can be a value between 1 and 65536, or "INF" for infinite sets.""",
        validator=joined_validators(_delta_count, strict_discrete_set),
        values=([1, 65536], ["INF"]),
    )

    delta_compliance_abort = Instrument.control(
        ":SOUR:DELT:CAB?",
        ":SOUR:DELT:CAB %s",
        """ A boolean property that controls whether the compliance abort is turned on or off. Valid values True (on) or False (off). """,
        values={True: "ON", False: "OFF"},
        map_values=True,
        get_process=_delta_switch_reply,
    )

    delta_cold_switch = Instrument.control(
        ":SOUR:DELT:CSW?",
        ":SOUR:DELT:CSW %s",
        """ A boolean property that controls whether the cold switching mode is turned on or off. Valid values True (on) or False (off). """,
        values={True: "ON", False: "OFF"},
        map_values=True,
        get_process=_delta_switch_reply,
    )

    delta_buffer_points = Instrument.control(
        "TRAC:POIN?",
        "TRAC:POIN %d",
        """ A integer property that controls the size of the buffer. (Buffer size should be the same value as Delta count.) Can be a value between 1 and 1000000. """,
        validator=_delta_count,
        values=[1, 1000000],
    )

    def delta_arm(self):
        """Arms delta."""
        self.write(":SOUR:DELT:ARM")

    def delta_start(self):
        """Starts delta measurements."""
        self.write(":INIT:IMM")

    def delta_abort(self):
        """Stops Delta and places the Model 2182A in the local mode."""
        self.write(":SOUR:SWE:ABOR")

    delta_sense = Instrument.measurement(
        ":SENS:DATA?",
        """ Gets the latest delta results.(Model 2182/2182A Delta reading) """,
    )

    delta_recall = Instrument.measurement(
        ":TRAC:DATA?", """ Read Delta readings stored in 622x buffer."""
    )

    delta_verify = Instrument.measurement(
        ":SOUR:DELT:NVPR?",
        """ Queries connection to 2182A. """,
        cast=bool,
    )

    delta_arm_status = Instrument.measurement(
        ":SOUR:DELT:ARM?",
        """ Queries the arm status of the delta measurement. """,
        cast=bool,
    )

    ##################
    # WAVE FUNCTIONS #
    ##################

    waveform_function = Instrument.control(
        ":SOUR:WAVE:FUNC?",
        ":SOUR:WAVE:FUNC %s",
        """ A string property that controls the selected wave function. Valid
        values are "sine", "ramp", "square", "arbitrary1", "arbitrary2",
        "arbitrary3" and "arbitrary4". """,
        values={
            "sine": "SIN",
            "ramp": "RAMP",
            "square": "SQU",
            "arbitrary1": "ARB1",
            "arbitrary2": "ARB2",
            "arbitrary3": "ARB3",
            "arbitrary4": "ARB4",
        },
        map_values=True,
    )

    waveform_frequency = Instrument.control(
        ":SOUR:WAVE:FREQ?",
        ":SOUR:WAVE:FREQ %g",
        """A floating point property that controls the frequency of the
        waveform in Hertz. Valid values are in range 1e-3 to 1e5. """,
        validator=truncated_range,
        values=[1e-3, 1e5],
    )
    waveform_amplitude = Instrument.control(
        ":SOUR:WAVE:AMPL?",
        ":SOUR:WAVE:AMPL %g",
        """A floating point property that controls the (peak) amplitude of the
        waveform in Amps. Valid values are in range 2e-12 to 0.105. """,
        validator=truncated_range,
        values=[2e-12, 0.105],
    )
    waveform_offset = Instrument.control(
        ":SOUR:WAVE:OFFS?",
        ":SOUR:WAVE:OFFS %g",
        """A floating point property that controls the offset of the waveform
        in Amps. Valid values are in range -0.105 to 0.105. """,
        validator=truncated_range,
        values=[-0.105, 0.105],
    )
    waveform_dutycycle = Instrument.control(
        ":SOUR:WAVE:DCYC?",
        ":SOUR:WAVE:DCYC %g",
        """A floating point property that controls the duty-cycle of the
        waveform in percent for the square and ramp waves. Valid values are in
        range 0 to 100. """,
        validator=truncated_range,
        values=[0, 100],
    )
    waveform_duration_time = Instrument.control(
        ":SOUR:WAVE:DUR:TIME?",
        ":SOUR:WAVE:DUR:TIME %g",
        """A floating point property that controls the duration of the
        waveform in seconds. Valid values are in range 100e-9 to 999999.999.
        """,
        validator=truncated_range,
        values=[100e-9, 999999.999],
    )
    waveform_duration_cycles = Instrument.control(
        ":SOUR:WAVE:DUR:CYCL?",
        ":SOUR:WAVE:DUR:CYCL %g",
        """A floating point property that controls the duration of the
        waveform in cycles. Valid values are in range 1e-3 to 99999999900.
        """,
        validator=truncated_range,
        values=[1e-3, 99999999900],
    )

    def waveform_duration_set_infinity(self):
        """Set the waveform duration to infinity."""
        self.write(":SOUR:WAVE:DUR:TIME INF")

    waveform_ranging = Instrument.control(
        ":SOUR:WAVE:RANG?",
        ":SOUR:WAVE:RANG %s",
        """ A string property that controls the source ranging of the
        waveform. Valid values are "best" and "fixed". """,
        values={"best": "BEST", "fixed": "FIX"},
        map_values=True,
    )
    waveform_use_phasemarker = Instrument.control(
        ":SOUR:WAVE:PMAR:STAT?",
        ":SOUR:WAVE:PMAR:STAT %s",
        """ A boolean property that controls whether the phase marker option
        is turned on or of. Valid values True (on) or False (off). Other
        settings for the phase marker have not yet been implemented.""",
        values={True: 1, False: 0},
        map_values=True,
    )
    waveform_phasemarker_phase = Instrument.control(
        ":SOUR:WAVE:PMAR?",
        ":SOUR:WAVE:PMAR %g",
        """Phase in degrees (0..360); legacy -180..0 angles are normalized.""",
        set_process=_marker_phase,
    )
    waveform_phasemarker_line = Instrument.control(
        ":SOUR:WAVE:PMAR:OLIN?",
        ":SOUR:WAVE:PMAR:OLIN %d",
        """ A numerical property that controls the line of the phase marker.""",
        validator=truncated_range,
        values=[1, 6],
    )
    waveform_external_trigger = Instrument.control(
        ":SOUR:WAVE:EXTR?",
        ":SOUR:WAVE:EXTR %d",
        """ A boolean property that controls whether the waveform 
        generator is triggered externally or internally. 
        Valid values are True (external) and False (internal). """,
        validator=strict_discrete_set,
        values={True: 1, False: 0},
        map_values=True,
    )

    waveform_trigger_line = Instrument.control(
        ":SOUR:WAVE:EXTR:ILIN?", ":SOUR:WAVE:EXTR:ILIN %d",
        """External WAVE trigger line, 1..6, or 0 to disconnect the input.""",
        validator=strict_discrete_set, values=list(range(7)), cast=int,
    )
    waveform_ignore_retrigger = Instrument.control(
        ":SOUR:WAVE:EXTR:IGN?", ":SOUR:WAVE:EXTR:IGN %d",
        """Ignore incoming hardware triggers while a waveform is running.""",
        validator=strict_discrete_set, values={True: 1, False: 0}, map_values=True,
    )
    waveform_inactive_value = Instrument.control(
        ":SOUR:WAVE:EXTR:IVAL?", ":SOUR:WAVE:EXTR:IVAL %g",
        """Normalized external-trigger idle level (-1..1), NOT amperes.

        Its physical current depends on the waveform amplitude and offset.
        """,
        set_process=lambda value: _pulse_number("inactive_value", value, -1, 1),
    )

    def waveform_arm(self):
        """Arm the current waveform function."""
        self.write(":SOUR:WAVE:ARM")

    def waveform_start(self):
        """Start the waveform output. Must already be armed"""
        self.write(":SOUR:WAVE:INIT")

    def waveform_abort(self):
        """Abort the waveform output and disarm the waveform function."""
        self.write(":SOUR:WAVE:ABOR")

    def _check_pulse_errors(self):
        errors = self.check_errors()
        if errors:
            raise RuntimeError(f"6221 pulse command error(s): {errors}")

    def _require_pulse_stage(self, kind, *stages):
        if self._pulse_kind != kind or self._pulse_stage not in stages:
            raise RuntimeError(
                f"Expected {kind} pulse state {stages}, got "
                f"{self._pulse_kind}/{self._pulse_stage}"
            )

    def _require_pulse_output_off(self):
        if self._pulse_stage in ("armed", "arming", "starting") or (
            self._pulse_kind == "list" and self._pulse_stage == "started"
        ):
            raise RuntimeError("Stop the existing pulse session before reconfiguring")
        self._check_pulse_errors()
        if self.source_enabled:
            raise RuntimeError("Turn the 6221 output off before configuring pulses")

    def _validate_pulse_range(self, peak, ranging, source_range):
        if ranging not in ("fixed", "best"):
            raise ValueError("ranging must be 'fixed' or 'best'")
        if source_range is not None:
            source_range = _pulse_number("source_range", source_range, 2e-9, .105)
            if ranging != "fixed":
                raise ValueError("source_range requires ranging='fixed'")
        if ranging == "fixed":
            selected = self.source_range if source_range is None else source_range
            if peak > 1.05 * selected:
                raise ValueError(
                    f"Pulse peak {peak:g} A exceeds fixed range {selected:g} A; "
                    "select a sufficient source_range or ranging='best'"
                )
        return source_range

    def configure_waveform_pulse(
        self, *, bot_value, top_value, pulse_width, pulse_count, freq,
        compliance=None, ranging="fixed", source_range=None,
        external_trigger=False, trigger_line=1, inactive_value=0.0,
        ignore_retrigger=True,
    ):
        """Configure a square-wave burst without arming or enabling output.

        Values use SI units. ``pulse_width`` is time at ``top_value`` and
        ``pulse_count`` counts full periods, including the low portion.
        The output must already be off. Fixed ranging remains the default.
        In external mode, ARM/INIT is needed once, then Trigger Link pulses
        repeat the burst. ``inactive_value`` is normalized, not amperes.
        This API owns the operation-event/SRQ masks during the pulse session.
        """
        bottom = _pulse_number("bot_value", bot_value, -.105, .105)
        top = _pulse_number("top_value", top_value, -.105, .105)
        frequency = _pulse_number("freq", freq, 1e-3, 1e5)
        width = _pulse_number("pulse_width", pulse_width, 0, 1 / frequency)
        if width == 0:
            raise ValueError("pulse_width must be positive")
        count = _pulse_count(pulse_count, 99999999900)
        duration = count / frequency
        if duration > 999999.999:
            raise ValueError("pulse duration exceeds 999999.999 seconds")
        amplitude = (top - bottom) / 2
        if amplitude < 2e-12:
            raise ValueError("top_value must exceed bot_value by at least 4e-12 A")
        if compliance is not None:
            compliance = _pulse_number("compliance", compliance, .1, 105)
        if not isinstance(external_trigger, bool) or not isinstance(ignore_retrigger, bool):
            raise ValueError("external_trigger and ignore_retrigger must be booleans")
        if isinstance(trigger_line, bool) or trigger_line not in range(1, 7):
            raise ValueError("trigger_line must be an integer from 1 to 6")
        inactive = _pulse_number("inactive_value", inactive_value, -1, 1)
        self._require_pulse_output_off()
        source_range = self._validate_pulse_range(
            max(abs(bottom), abs(top)), ranging, source_range,
        )
        if external_trigger and self.waveform_use_phasemarker:
            if trigger_line == self.waveform_phasemarker_line:
                raise ValueError("External trigger line conflicts with phase marker output")

        self._pulse_kind, self._pulse_stage = "waveform", "configuring"
        # Clear the previous offset/amplitude while OFF before reducing range.
        # Otherwise intermediate old-offset/new-amplitude combinations can fail.
        self.waveform_offset = 0
        self.waveform_amplitude = 2e-12
        if source_range is not None:
            self.source_range = source_range
        self.waveform_ranging = ranging
        if compliance is not None:
            self.source_compliance = compliance
        self.waveform_function = "square"
        self.waveform_frequency = frequency
        self.waveform_dutycycle = width * frequency * 100
        self.waveform_amplitude = amplitude
        self.waveform_offset = (bottom + top) / 2
        self.waveform_duration_cycles = count
        self.waveform_external_trigger = external_trigger
        if external_trigger:
            self.waveform_trigger_line = trigger_line
            self.waveform_inactive_value = inactive
            self.waveform_ignore_retrigger = ignore_retrigger
        self._check_pulse_errors()
        self._pulse_duration = duration
        self._pulse_external = external_trigger
        self._pulse_stage = "configured"

    def _prepare_pulse_events(self, mask):
        self._check_pulse_errors()
        # Read-to-clear; do not use *CLS, which would discard error evidence.
        self.operation_events
        self.operation_event_enabled = mask
        self.srq_event_enabled = 128

    def arm_waveform_pulse(self):
        """Arm a configured burst. Does not send WAVE:INIT."""
        self._require_pulse_stage("waveform", "configured")
        self._prepare_pulse_events(128)  # WStop, not a per-cycle event
        self._pulse_stage = "arming"
        self.waveform_arm()
        self._check_pulse_errors()
        self._pulse_stage = "armed"

    def start_waveform_pulse(self):
        """Start once; in external mode this enables waiting for hardware triggers."""
        self._require_pulse_stage("waveform", "armed")
        self._check_pulse_errors()
        self.operation_events  # discard events predating this start
        self._pulse_stage = "starting"
        self.waveform_start()
        self._check_pulse_errors()
        self._pulse_stage = "started"

    def wait_waveform_stopped(self, timeout=None):
        """Wait for WStop using VISA SRQ; timeout is in seconds.

        WStop does NOT distinguish natural expiry from a front-panel abort.
        It is not an end-of-burst notification in external retrigger mode.
        A timeout or communication error propagates and does not stop output;
        use abort_waveform_pulse explicitly (normally in a finally block).
        """
        self._require_pulse_stage("waveform", "started")
        if timeout is None:
            if self._pulse_external:
                raise ValueError("External mode requires an explicit stop-wait timeout")
            timeout = max(25, self._pulse_duration + 5)
        timeout = _pulse_number("timeout", timeout, 1e-6, 1e9)
        self.adapter.wait_for_srq(timeout=timeout)
        events = self.operation_events
        self._check_pulse_errors()
        if not events & 128:
            raise RuntimeError(f"SRQ without Wave Stopped event (events={events})")
        if self.source_enabled:
            raise RuntimeError("Wave Stopped event received but output is still enabled")
        self._pulse_stage = "stopped"

    def abort_waveform_pulse(self):
        """Explicitly abort/disarm WAVE and turn output off, even after a timeout."""
        self.waveform_abort()
        self._pulse_stage = "aborted"
        self._check_pulse_errors()

    def configure_list_pulse(
        self, *, base_current, pulse_current, pulse_width, compliance,
        base_delay=.001, pulse_count=1, ranging="fixed", source_range=None,
    ):
        """Configure an opt-in BUS-triggered three-point LIST sweep (SI units).

        Each BUS trigger runs base -> pulse -> base with the specified delays.
        Delays must be >=1 ms; actual dwell includes instrument overhead.
        ``pulse_count`` is the number of BUS-triggered sweeps, or 'INF'.
        Final sequence completion leaves output ON at ZERO, even for a nonzero
        base_current. Between-sweep bias and timing require device validation.
        No output is enabled here; arm_list_pulse WILL enable the output.
        """
        base = _pulse_number("base_current", base_current, -.105, .105)
        pulse = _pulse_number("pulse_current", pulse_current, -.105, .105)
        width = _pulse_number("pulse_width", pulse_width, .001, 999.9999)
        delay = _pulse_number("base_delay", base_delay, .001, 999.9999)
        compliance = _pulse_number("compliance", compliance, .1, 105)
        count = "INF" if pulse_count == "INF" else _pulse_count(pulse_count, 9999)
        self._require_pulse_output_off()
        source_range = self._validate_pulse_range(
            max(abs(base), abs(pulse)), ranging, source_range,
        )
        self._pulse_kind, self._pulse_stage = "list", "configuring"
        if source_range is not None:
            self.source_range = source_range
        self.source_compliance = compliance
        self.source_current = base
        self.write(":SOUR:SWE:SPAC LIST")
        self.write(f":SOUR:SWE:RANG {ranging.upper()}")
        self.write(f":SOUR:LIST:CURR {base:g},{pulse:g},{base:g}")
        self.write(f":SOUR:LIST:DEL {delay:g},{width:g},{delay:g}")
        self.write(":SOUR:LIST:COMP " + ",".join([f"{compliance:g}"] * 3))
        self.write(f":SOUR:SWE:COUN {count}")
        self.write(":SOUR:SWE:CAB ON")
        self.trigger_on_bus()
        self._check_pulse_errors()
        self._list_pulse_count = count
        self._pulse_stage = "configured"

    def arm_list_pulse(self):
        """Arm the LIST sweep and ENABLE output; call only once per session."""
        self._require_pulse_stage("list", "configured")
        self._prepare_pulse_events(6)  # sweep done or aborted
        self._pulse_stage = "arming"
        self.write(":SOUR:SWE:ARM")
        self._check_pulse_errors()
        self._pulse_stage = "armed"

    def start_list_pulse(self):
        """Enter the trigger model once, waiting for the first BUS trigger."""
        self._require_pulse_stage("list", "armed")
        self._check_pulse_errors()
        self.operation_events
        self._pulse_stage = "starting"
        self.write(":INIT")
        # Do not issue queries while the sweep trigger model is active: the
        # manual warns most commands are deferred until returning to idle.
        self._pulse_stage = "started"

    def trigger_list_pulse(self):
        """Send only *TRG, without ARM/INIT or output switching.

        Caller must ensure the previous sweep finished before retriggering.
        This method does not acknowledge completion of an individual pulse.
        """
        self._require_pulse_stage("list", "started")
        self.trigger()

    def wait_list_pulse_sequence(self, timeout=25):
        """Wait for ALL configured sweeps, not one pulse; timeout in seconds.

        Requires a VISA backend supporting SRQ. A stopped-on-compliance or
        aborted sweep raises; no automatic retry or output shutdown is made.
        Per-pulse completion during a repeating BUS sequence is deliberately
        not inferred from Sweep Done, which refers to the full sweep count.
        """
        self._require_pulse_stage("list", "started")
        if self._list_pulse_count == "INF":
            raise ValueError("An infinite sequence has no sequence-complete event")
        timeout = _pulse_number("timeout", timeout, 1e-6, 1e9)
        self.adapter.wait_for_srq(timeout=timeout)
        events = self.operation_events
        self._check_pulse_errors()
        if events & 4:
            self._pulse_stage = "aborted"
            raise RuntimeError("6221 list pulse sweep aborted")
        if not events & 2:
            raise RuntimeError(f"SRQ without Sweep Done event (events={events})")
        self._pulse_stage = "stopped"

    def abort_list_pulse(self):
        """Abort/disarm the LIST sequence, set zero current and turn output off."""
        self.write(":SOUR:SWE:ABOR")
        self._pulse_stage = "aborted"
        self._check_pulse_errors()

    def define_arbitary_waveform(self, datapoints, location=1):
        """Define the data points for the arbitrary waveform and copy the
        defined waveform into the given storage location.

        :param datapoints: a list (or numpy array) of the data points; all
            values have to be between -1 and 1; 100 points maximum.
        :param location: integer storage location to store the waveform in.
            Value must be in range 1 to 4.
        """

        # Check validity of parameters
        if not isinstance(datapoints, (list, np.ndarray)):
            raise ValueError("datapoints must be a list or numpy array")
        elif len(datapoints) > 100:
            raise ValueError("datapoints cannot be longer than 100 points")
        elif not all([x >= -1 and x <= 1 for x in datapoints]):
            raise ValueError("all data points must be between -1 and 1")

        if location not in [1, 2, 3, 4]:
            raise ValueError("location must be in [1, 2, 3, 4]")

        # Make list of strings
        datapoints = [str(x) for x in datapoints]
        data = ", ".join(datapoints)

        # Write the data points to the Keithley 6221
        self.write(":SOUR:WAVE:ARB:DATA %s" % data)

        # Copy the written data to the specified location
        self.write(":SOUR:WAVE:ARB:COPY %d" % location)

        # Select the newly made arbitrary waveform as waveform function
        self.waveform_function = "arbitrary%d" % location

    def enable_source(self):
        """Enables the source of current or voltage depending on the
        configuration of the instrument."""
        self.write("OUTPUT ON")

    def disable_source(self):
        """Disables the source of current or voltage depending on the
        configuration of the instrument."""
        self.write("OUTPUT OFF")

    def beep(self, frequency, duration):
        """Sounds a system beep.

        :param frequency: A frequency in Hz between 65 Hz and 2 MHz
        :param duration: A time in seconds between 0 and 7.9 seconds
        """
        self.write(f":SYST:BEEP {frequency:g}, {duration:g}")

    def triad(self, base_frequency, duration):
        """Sounds a musical triad using the system beep.

        :param base_frequency: A frequency in Hz between 65 Hz and 1.3 MHz
        :param duration: A time in seconds between 0 and 7.9 seconds
        """
        self.beep(base_frequency, duration)
        time.sleep(duration)
        self.beep(base_frequency * 5.0 / 4.0, duration)
        time.sleep(duration)
        self.beep(base_frequency * 6.0 / 4.0, duration)

    display_enabled = Instrument.control(
        ":DISP:ENAB?",
        ":DISP:ENAB %d",
        """ A boolean property that controls whether or not the display of the
        sourcemeter is enabled. Valid values are True and False. """,
        values={True: 1, False: 0},
        map_values=True,
    )

    @property
    def error(self):
        warn("Deprecated to use `error`, use `next_error` instead.", FutureWarning)
        return self.next_error

    def reset(self):
        """Resets the instrument and clears the queue."""
        self.write("status:queue:clear;*RST;:stat:pres;:*CLS;")

    def trigger(self):
        """Executes a bus trigger, which can be used when
        :meth:`~.trigger_on_bus` is configured.
        """
        return self.write("*TRG")

    def trigger_immediately(self):
        """Configures measurements to be taken with the internal
        trigger at the maximum sampling rate.
        """
        self.write(":ARM:SOUR IMM;:TRIG:SOUR IMM;")

    def trigger_on_bus(self):
        """Configures the trigger to detect events based on the bus
        trigger, which can be activated by :meth:`~.trigger`.
        """
        # BUS is an ARM-layer source. The trigger layer accepts only IMM/TLIN.
        self.write(":ARM:SOUR BUS;:TRIG:SOUR IMM;")

    def set_timed_arm(self, interval):
        """Sets up the measurement to be taken with the internal
        trigger at a variable sampling rate defined by the interval
        in seconds between sampling points
        """
        if interval > 99999.99 or interval < 0.001:
            raise RangeException(
                "Keithley 6221 can only be time triggered between 1 mS and 1 Ms"
            )
        self.write(":ARM:SOUR TIM;:ARM:TIM %.3f" % interval)

    def trigger_on_external(self, line=1):
        """Configures the measurement trigger to be taken from a
        specific line of an external trigger

        :param line: A trigger line from 1 to 4
        """
        cmd = ":ARM:SOUR TLIN;:TRIG:SOUR TLIN;"
        cmd += ":ARM:ILIN %d;:TRIG:ILIN %d;" % (line, line)
        self.write(cmd)

    def output_trigger_on_external(self, line=1, after="DEL"):
        """Configures the output trigger on the specified trigger link
        line number, with the option of supplying the part of the
        measurement after which the trigger should be generated
        (default to delay, which is right before the measurement)

        :param line: A trigger line from 1 to 4
        :param after: An event string that determines when to trigger
        """
        self.write(":TRIG:OUTP %s;:TRIG:OLIN %d;" % (after, line))

    def disable_output_trigger(self):
        """Disables the output trigger for the Trigger layer"""
        self.write(":TRIG:OUTP NONE")

    def shutdown(self):
        """Disables the output."""
        log.info("Shutting down %s." % self.name)
        if self._pulse_stage in ("arming", "armed", "starting", "started", "stopped"):
            if self._pulse_kind == "list":
                self.abort_list_pulse()
            elif self._pulse_kind == "waveform":
                self.abort_waveform_pulse()
        self.disable_source()
        super().shutdown()

    ###############
    # Status bits #
    ###############

    measurement_event_enabled = Instrument.control(
        ":STAT:MEAS:ENAB?",
        ":STAT:MEAS:ENAB %d",
        """ An integer value that controls which measurement events are
        registered in the Measurement Summary Bit (MSB) status bit. Refer to
        the Model 6220/6221 Reference Manual for more information about
        programming the status bits.
        """,
        cast=int,
        validator=truncated_range,
        values=[0, 65535],
    )

    operation_event_enabled = Instrument.control(
        ":STAT:OPER:ENAB?",
        ":STAT:OPER:ENAB %d",
        """ An integer value that controls which operation events are
        registered in the Operation Summary Bit (OSB) status bit. Refer to
        the Model 6220/6221 Reference Manual for more information about
        programming the status bits.
        """,
        cast=int,
        validator=truncated_range,
        values=[0, 65535],
    )

    questionable_event_enabled = Instrument.control(
        ":STAT:QUES:ENAB?",
        ":STAT:QUES:ENAB %d",
        """ An integer value that controls which questionable events are
        registered in the Questionable Summary Bit (QSB) status bit. Refer to
        the Model 6220/6221 Reference Manual for more information about
        programming the status bits.
        """,
        cast=int,
        validator=truncated_range,
        values=[0, 65535],
    )

    standard_event_enabled = Instrument.control(
        "ESE?",
        "ESE %d",
        """ An integer value that controls which standard events are
        registered in the Event Summary Bit (ESB) status bit. Refer to
        the Model 6220/6221 Reference Manual for more information about
        programming the status bits.
        """,
        cast=int,
        validator=truncated_range,
        values=[0, 65535],
    )

    srq_event_enabled = Instrument.control(
        "*SRE?",
        "*SRE %d",
        """ An integer value that controls which event registers trigger the
        Service Request (SRQ) status bit. Refer to the Model 6220/6221
        Reference Manual for more information about programming the status
        bits.
        """,
        cast=int,
        validator=truncated_range,
        values=[0, 255],
    )

    measurement_events = Instrument.measurement(
        ":STAT:MEAS?",
        """ An integer value that reads which measurement events have been
        registered in the Measurement event registers. Refer to the Model
        6220/6221 Reference Manual for more information about programming
        the status bits. Reading this value clears the register.
        """,
        cast=int,
    )

    operation_events = Instrument.measurement(
        ":STAT:OPER?",
        """ An integer value that reads which operation events have been
        registered in the Operation event registers. Refer to the Model
        6220/6221 Reference Manual for more information about programming
        the status bits. Reading this value clears the register.
        """,
        cast=int,
    )

    questionable_events = Instrument.measurement(
        ":STAT:QUES?",
        """ An integer value that reads which questionable events have been
        registered in the Questionable event registers. Refer to the Model
        6220/6221 Reference Manual for more information about programming
        the status bits. Reading this value clears the register.
        """,
        cast=int,
    )

    standard_events = Instrument.measurement(
        "*ESR?",
        """ An integer value that reads which standard events have been
        registered in the Standard event registers. Refer to the Model
        6220/6221 Reference Manual for more information about programming
        the status bits. Reading this value clears the register.
        """,
        cast=int,
    )
