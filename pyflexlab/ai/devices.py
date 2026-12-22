"""Explicit operation profiles for direct measurements. No dynamic driver dispatch."""
import ctypes
import math

from ..drivers.probe_rotator import RotatorProbe
from ..equip_wrapper.itcs import ITCLakeshore, ITCMercury, ITCs
from ..equip_wrapper.magnets import WrapperIPS
from ..equip_wrapper.meters import (
    Wrapper2182, Wrapper6221, WrapperB2902Bchannel,
    WrapperSR830, WrapperSR830Aux, WrapperSR860, WrapperSR860Aux,
)
from ..equip_wrapper.simulated import SimITC, SimMag
from .iv import LONG, SMU, finite, flag
from .policy import OTHER, UNIT, common_limits, fields, label, number, require, within_step

# Model, readable quantity, unit. A 6221 setpoint is not a measurement.
PROFILES = {
    Wrapper2182: ("2182", "volt", "V"),
    ITCLakeshore: ("Lakeshore", "temperature", "K"),
    ITCMercury: ("MercuryITC", "temperature", "K"),
    ITCs: ("ITC503", "temperature", "K"),
    SimITC: ("SimITC", "temperature", "K"),
    SimMag: ("SimMag", "field", "T"),
    WrapperIPS: ("IPS", "field", "T"),
    RotatorProbe: ("RotatorProbe", "angle", "deg"),
    WrapperSR830Aux: ("SR830Aux", "volt", "V"),
    WrapperSR860Aux: ("SR860Aux", "volt", "V"),
    WrapperSR830: ("SR830", "lockin", None),
    WrapperSR860: ("SR860", "lockin", None),
    Wrapper6221: ("6221", None, None),
    WrapperB2902Bchannel: ("B2902B", None, None),
}
SINE = {"SR830": (0.004, 5), "SR860": (1e-9, 2)}
WAVES = {"sine": math.sqrt(2), "square": 1., "ramp": math.sqrt(3)}
# Ranges accepted by the instrument drivers, which otherwise silently clamp.
MAX_HZ = {"SR830": 102000, "SR860": 500000, "6221": 100000}
AC_KEYS = ("frequency", "waveform", "duty", "offset")


def _offset_grid(value):
    # SR860 DC resolution: three digits or 0.1 mV, whichever is coarser.
    # Express increments in integer units of 0.1 mV.
    return 100 if abs(value) > 1 else 10 if abs(value) > .1 else 1


def _check_peak(limits, rms, offset):
    require(abs(offset) <= 5 and abs(offset) + math.sqrt(2)*rms <= limits["max_peak"],
            "peak_limit_exceeded")


def check_ac_request(device, data):
    """Validate runtime settings without touching hardware on the request thread."""
    model, limits = device.model, device.limits
    require(model in MAX_HZ and limits.get("amplitude"), "ac_source_required")
    if "offset" in data:
        require(model == "SR860" and "max_peak" in limits, "dynamic_offset_required")
    if "max_peak" in limits:
        offset = number(data.get("offset", device.offset), "offset")
        _check_peak(limits, number(data["value"], "value"), offset)
        grid = _offset_grid(offset)
        require(offset == round(offset * 10000 / grid) * grid / 10000, "invalid_offset_resolution")
        require(limits["max_offset_step"] >= grid / 10000, "offset_step_below_resolution")
    if "frequency" in data:
        hz = number(data["frequency"], "frequency", positive=True)
        require(.001 <= hz <= MAX_HZ[model], "invalid_frequency")
        require("frequency" not in limits, "fixed_frequency")
    if "waveform" in data or "duty" in data:
        require(model == "6221" and limits["waveform"] == "ac", "ac_waveform_required")
        wave = data.get("waveform", device.waveform)
        require(isinstance(wave, str) and wave in device.config["waveforms"],
                "invalid_waveform")
        if "duty" in data:
            require(wave in ("square", "ramp") and 0 < number(data["duty"], "duty") < 100,
                    "invalid_duty")


def channel(meter):
    if type(meter) is WrapperB2902Bchannel:
        return int(meter.meter.channel)
    if type(meter) in (WrapperSR830Aux, WrapperSR860Aux):
        return meter.in_channel
    return None


def bus_for(meter):
    bus = getattr(meter, "meter_all", getattr(meter, "meter", None))
    return meter if bus is None else bus


def profile(meter, limits, acceptance):
    model, read, unit = PROFILES[type(meter)]
    require(isinstance(limits, dict))
    limits = limits.copy()
    if model in SINE:
        u = limits.pop("input_unit", None)
        require(u in ("V", "A"), "confirm_input_unit")
        unit = dict(X=u, Y=u, R=u, theta="deg")
    options = common_limits(limits)
    modes = options["modes"]
    require(isinstance(modes, dict) and len(modes) <= 1, "one_configured_mode")
    capability = "read"
    if modes:
        mode, spec = next(iter(modes.items()))
        require(isinstance(spec, dict) and isinstance(mode, str))
        require(model in (*SINE, "6221", "B2902B"), "read_only")
        require(mode in OTHER, "invalid_modes")
        optional = ["call_hold_s", "transition", "allow_pulse"]
        keys = ["lower", "upper", "max_step"]
        if model in SINE:
            keys += ["allow_no_compliance", "allow_residual"]
            optional.append("frequency")
            if model == "SR860":
                keys += ["offset"] if "offset" in spec else ["max_peak", "max_offset_step"]
        else:
            keys += ["compliance"]
        if model == "6221":
            keys += ["waveform"]
            if spec.get("waveform") != "dc":
                optional.append("frequency")
                if spec.get("waveform") in ("square", "ramp"):
                    keys += ["duty"]
        fields(spec, keys, optional)
        spec = spec.copy()
        lo, hi = number(spec["lower"], "lower"), number(spec["upper"], "upper")
        step = number(spec["max_step"], "max_step", positive=True)
        require(lo < hi and math.isfinite(hi-lo) and step >= max(math.ulp(lo), math.ulp(hi)),
                "invalid_bounds")
        require(type(spec.get("transition", False)) is bool, "invalid_flag")
        require(type(spec.get("allow_pulse", False)) is bool, "invalid_flag", field="allow_pulse")
        require(lo <= 0 <= hi or spec.get("transition"), "confirm_zero_transition")
        if "call_hold_s" in spec:
            number(spec["call_hold_s"], "call_hold_s", positive=True)
        if "frequency" in spec:
            number(spec["frequency"], "frequency", positive=True)
        if "compliance" in spec:
            number(spec["compliance"], "compliance", positive=True)
        if model == "B2902B":
            capability = mode
            read = OTHER[mode]
            unit = UNIT[read]
        elif model == "6221":
            capability = spec["waveform"]
            require(mode == "curr" and 0.1 <= spec["compliance"] <= 105 and
                    -0.105 <= lo < hi <= 0.105, "invalid_6221_limits")
            if capability != "dc":
                require(isinstance(capability, str) and capability in ("ac", *WAVES) and lo >= 0,
                        "invalid_waveform")
                if "frequency" in spec:
                    require(0.001 <= spec["frequency"] <= 1e5, "invalid_waveform")
                if "duty" in spec:
                    require(0 < number(spec["duty"], "duty") < 100, "invalid_duty")
                require(hi >= 2e-12, "below_driver_floor")
                spec.update(amplitude="peak", offset=0, floor=2e-12)
        else:
            capability = "sine"
            floor, ceiling = SINE[model]
            require(mode == "volt" and 0 <= lo < hi <= ceiling and hi >= floor and
                    step >= (0.002 if model == "SR830" else floor), "invalid_sine_limits")
            require(spec["allow_no_compliance"] is True and spec["allow_residual"] is True,
                    "confirm_lockin_output")
            if "max_peak" in spec:
                peak = number(spec["max_peak"], "max_peak", positive=True)
                require(math.sqrt(2)*max(lo, floor) <= peak <= 6, "invalid_peak_limit")
                require(number(spec["max_offset_step"], "max_offset_step") >= .0001,
                        "offset_step_below_resolution")
            else:
                offset = number(spec.get("offset", 0), "offset")
                require(abs(offset) <= 5 and (model != "SR860" or abs(offset)+math.sqrt(2)*hi <= 6),
                        "invalid_offset")
                spec["offset"] = offset
            spec.update(amplitude="rms", floor=floor)
            if model == "SR830":
                require(math.isclose(round(step*500)/500, step), "step_requires_2mV_grid")
        spec.update(unit=UNIT[mode], transition_bounds=[min(0, lo), max(0, hi)])
        options["modes"] = {mode: spec}
    else:
        require(read is not None, "source_mode_required")
    key = (model, capability)
    if model == "6221" and capability == "ac":
        # Preserve narrower AC grants from notebooks that supplied a waveform subset.
        records = {wave: label(acceptance[model, wave])
                   for wave in WAVES if (model, wave) in acceptance}
        options["waveforms"] = list(records or WAVES)
        if records:
            options["acceptance"] = records
    elif key in acceptance:
        options["acceptance"] = label(acceptance[key])
    return dict(options, model=model, direct_only=True, read=read, read_unit=unit,
                channel=channel(meter), capability=capability)


def angle(probe):
    # curr_angle() can reconnect and issue emergency_stop(). The read-only
    # grant allows one pulse query and a range check, with no actuator calls.
    pulse = ctypes.c_int32()
    ret = probe.wj_api.WJ_Get_Axis_Pulses(ctypes.c_int32(probe.axis_num), ctypes.byref(pulse))
    probe._check_status(ret, "WJ_Get_Axis_Pulses")
    value = pulse.value / probe._pulse_ratio * 360
    if not probe._lower_limit <= value <= probe._upper_limit:
        raise RuntimeError("Angle out of range, operator intervention required")
    return value


class Device(SMU):
    """Direct-only device. Share the existing worker's I/O checks and ramp timing."""
    @property
    def limits(self):
        return self.config["modes"].get(self.mode, {})

    def handoff(self):
        self.mode = next(iter(self.config["modes"]), None)
        require(channel(self.meter) == self.config["channel"], "channel_changed")
        if self.mode:
            if self.model == "B2902B":
                parent = self.meter.meter_all
                require(finite(self.io(parent.timeout)) > 0, "bounded_timeout_required")
                model = self.io(parent.IDN)["model"]
            else:
                require(finite(self.driver.adapter.connection.timeout) > 0, "bounded_timeout_required")
                model = self.io(self.driver.ask, "*IDN?").split(",")[1]
            require(model.strip().upper().removeprefix("MODEL ") == self.model, "wrong_model")
        if self.model in SINE:
            self.io(self._check_input)
        if self.mode is None:
            self.output = "read_only"
            return
        self._check_setup()
        self._verify_idle()

    def _check_input(self):
        if self.model == "SR860":
            source = int(self.driver.ask("IVMD?"))
            require(source in (0, 1), "invalid_input")
            # SNAPD? returns the four configurable display channels.
            for i in range(4):
                require(int(self.driver.ask(f"CDSP? {i}")) == i, "configure_xy_r_theta")
        else:
            value = int(self.driver.ask("ISRC?"))
            require(value in (0, 1, 2, 3), "invalid_input")
            source = value >= 2
        require(self.config["read_unit"]["X"] == ("A" if source else "V"), "input_unit_changed")

    def sample(self):
        self.monitor()
        m, quantity = self.meter, self.config["read"]
        if quantity == "temperature":
            result = self.io(m.get_temperature)
        elif quantity == "field":
            result = self.io(lambda: m.field)
        elif quantity == "angle":
            result = self.io(angle, m)
        elif quantity == "lockin":
            self.io(self._check_input)
            values = self.io(m.sense)
            result = dict(zip(("X", "Y", "R", "theta"), map(finite, values), strict=True))
        elif self.model == "B2902B":
            result = self.io(getattr(self.driver, "sense_" + LONG[quantity]))
            if abs(finite(result)) > self.limits["compliance"]:
                raise RuntimeError("Reading exceeds authorized compliance")
        elif self.model == "2182":
            result = self.io(m.sense, "volt")
        elif self.model in ("SR830Aux", "SR860Aux"):
            result = self.io(m.get_aux_input)
        else:
            raise RuntimeError("No authorized sensor")
        self.monitor()
        self.progress()
        return result if quantity == "lockin" else finite(result)

    def report(self):
        result = dict(output=self.output, mode=self.mode, tripped=self.trip, actual=None,
                      setpoint=self.level if self.mode else None, readback="setpoint" if self.mode else None)
        if self.limits.get("amplitude"):
            result["amplitude"] = self.limits["amplitude"]
            result["frequency"] = self.frequency
            if self.model == "6221":
                result.update(waveform=self.waveform, peak_A=self.level, peak_to_peak_A=2*self.level,
                              rms_A=self.level / WAVES[self.waveform])
                if self.waveform in ("square", "ramp"):
                    result["duty"] = self.duty
            else:
                result.update(rms_V=self.level, offset_V=self.offset)
        return result

    def monitor(self):
        if channel(self.meter) != self.config["channel"]:
            raise RuntimeError("Channel changed")
        if self.mode:
            if self.output == "on":
                self._verify_on(self.level)
            else:
                self._check_setup()
                self._verify_idle()
        return self.report()

    def observe(self):
        self.protection()

    def protection(self):
        if self.mode:
            self.io(self._protection)

    def _check_setup(self):
        self.io(self._settings)
        self.protection()

    def _verify_on(self, target):
        self._check_setup()
        if not self.io(self._enabled):
            raise RuntimeError("Output not enabled")
        level = finite(self.io(self._level))
        if not math.isclose(level, target, rel_tol=1e-9):
            raise RuntimeError(f"Setpoint mismatch: {target} vs {level}")
        self.level = level

    def _verify_idle(self):
        level = finite(self.io(self._level))
        if self.io(self._enabled) or level != self.limits.get("floor", 0):
            raise RuntimeError(f"Idle state unconfirmed: {level}")
        self.level = level
        self.output = "logical_off" if self.model in SINE else "off"

    def move(self, mode, goal, *, pulse=False, **settings):
        self.monitor()
        if settings:
            check_ac_request(self, dict(settings, value=goal))
            self._apply_ac(settings)
            self.monitor()
            for key, expected in settings.items():
                actual = self.report()[key]
                if key == "waveform":
                    require(actual == expected, "waveform_unconfirmed")
                else:
                    require(math.isclose(actual, expected, rel_tol=1e-9), "setting_unconfirmed",
                            field=key, expected=expected, actual=actual)
        if self.output != "on":
            self.output = "unknown"
            self.io(self._enable)
            self._verify_on(self.level)
            self.output = "on"
        self._ramp(goal, pulse=pulse)
        return self.report()

    def confirm_step(self, value):
        self._verify_on(value)
        if not self.cleaning:
            self.progress()

    def _ramp(self, goal, *, pulse=False):
        for value in self._output_steps(goal, pulse):
            # SR830 uses a 2 mV grid. Do not issue unrepresentable steps.
            if self.model == "SR830":
                value = round(value * 500) / 500
            elif self.model == "SR860":
                value = float(f"{value:.3g}")
            elif self.model == "6221":
                value = float(f"{value:.6g}")
            rounding = math.ulp(value) + math.ulp(self.level)
            if not pulse and not within_step(value - self.level, self.limits["max_step"] + rounding):
                raise RuntimeError("Step exceeds authorization")
            if "max_peak" in self.limits:
                _check_peak(self.limits, value, self.offset)
            self._write_step(value, pulse)

    def _write_level(self, value):
        self.io(self._set, value)

    def off(self, *, emergency=False):
        if self.mode is None:
            return
        self.cleaning = emergency
        try:
            try:
                if self.output == "on" and self.io(self._enabled):
                    if self._pulse_target is not None and self.io(self._level) == self._pulse_target:
                        self.level = self._pulse_target
                    self._verify_on(self.level)
                    self._ramp(self.limits.get("floor", 0))
            finally:
                self.cleaning = True
                self.output = "unknown"
                self.io(self._disable)
                self._verify_idle()
        finally:
            self.cleaning = False


class B2902(Device):
    def _settings(self):
        d = self.driver
        require(d.source_mode().lower() == self.mode, "mode_changed")
        require(not flag(d.auto_output_on_status()) and not flag(d.auto_output_off_status()),
                "disable_automatic_output")
        self.source = "source_" + LONG[self.mode]
        self.limit = "source_" + LONG[OTHER[self.mode]] + "_compliance"
        require(not flag(getattr(d, self.source + "_autorange")()), "fixed_range_required")
        extent = finite(getattr(d, self.source + "_range")())
        require(extent >= max(abs(self.limits[k]) for k in ("lower", "upper")),
                "configured_range_exceeded")

    def _protection(self):
        self.trip = flag(getattr(self.driver, self.limit + "_tripped")())
        require(not self.trip, "compliance_tripped")
        require(finite(getattr(self.driver, self.limit)()) == self.limits["compliance"],
                "compliance_changed")

    def _enabled(self):
        return flag(self.driver.output())

    def _level(self):
        return getattr(self.driver, self.source)()

    def _set(self, value):
        getattr(self.driver, self.source)(value)

    def _enable(self):
        self.driver.output(True)
        self.meter.info_dict["output_status"] = True

    def _disable(self):
        self.driver.output(False)
        self.meter.info_dict["output_status"] = self._enabled()
        if not self.meter.info_dict["output_status"]:
            self._set(0)
            self.meter.output_target = 0


class Lockin(Device):
    offset = 0.

    def _settings(self):
        self.frequency = finite(self.driver.frequency)
        if "frequency" in self.limits:
            require(self.frequency == self.limits["frequency"], "frequency_changed")
        if self.model == "SR860":
            expected = self.limits.get("offset", self.offset)
            require(finite(self.driver.sine_dc_level) == expected, "offset_changed")
            self.offset = expected

    def _set_offset(self, value):
        def write_and_verify():
            # Keep the confirmed level available to shutdown even if stopped during a write.
            self.driver.sine_dc_level = value
            require(finite(self.driver.sine_dc_level) == value, "offset_unconfirmed")
            self.offset = self.meter.info_dict["sine_dc_level"] = value
        self.io(write_and_verify)

    def _ramp_offset(self, goal):
        grid = max(_offset_grid(self.offset), _offset_grid(goal))
        step = self.limits["max_offset_step"]
        stride = int(min(step, 10) * 10000 / grid) * grid
        require(stride > 0, "offset_step_below_resolution")
        pos, end = round(self.offset * 10000), round(goal * 10000)
        direction = 1 if end > pos else -1
        while pos != end:
            # Align intermediate values toward the starting point, never past the step.
            pos = (end if abs(end-pos) <= stride else
                   direction * ((direction*pos + stride) // grid * grid))
            value = pos / 10000
            if not self.cleaning:
                _check_peak(self.limits, self.level, value)
            self._timed_write(self._set_offset, value)
            if not self.cleaning:
                self._verify_on(self.level)
                self.progress()

    def move(self, mode, goal, *, pulse=False, **settings):
        if "max_peak" not in self.limits:
            return super().move(mode, goal, pulse=pulse, **settings)
        check_ac_request(self, dict(settings, value=goal))
        offset = settings.pop("offset", self.offset)
        # Reduce AC before increasing DC, and reduce DC before increasing AC.
        super().move(mode, min(self.level, goal), pulse=pulse, **settings)
        self._ramp_offset(offset)
        self._ramp(goal, pulse=pulse)
        return self.report()

    def _apply_ac(self, settings):
        internal = "Internal" if self.model == "SR830" else "INT"
        require(self.io(lambda: self.driver.reference_source) == internal, "internal_reference_required")
        self.io(setattr, self.driver, "frequency", settings["frequency"])

    def _protection(self):
        # Neither sine output supports a current compliance setting.
        self.trip = None

    def _enabled(self):
        return flag(self.meter.info_dict["output_status"])

    def _level(self):
        return self.driver.sine_voltage

    def _set(self, value):
        self.driver.sine_voltage = value

    def _enable(self):
        self.meter.output_switch("on")

    def _disable(self):
        # Both wrappers request zero. Read back the residual, never claim isolation.
        try:
            self.meter.output_switch("off")
            self.meter.output_target = 0
        finally:
            if "max_peak" in self.limits:
                # A stop may have interrupted a write before its readback.
                self.offset = finite(self.driver.sine_dc_level)
                self._ramp_offset(0)
                require(finite(self.driver.sine_dc_level) == 0, "offset_unconfirmed")


class CurrentSource(Device):
    @property
    def ac(self):
        return self.limits["waveform"] != "dc"

    def _settings(self):
        d = self.driver
        require(self.meter.mea_mode == "normal" and
                self.meter.info_dict["ac_dc"] == ("ac" if self.ac else "dc"),
                "configure_ordinary_source")
        require(d._pulse_stage == "unconfigured", "pulse_session")
        require(not flag(d.source_auto_range), "fixed_range_required")
        require(abs(finite(d.source_range)) >= max(abs(self.limits[k]) for k in ("lower", "upper")),
                "configured_range_exceeded")
        if self.ac:
            require(finite(d.source_current) == 0, "zero_dc_required")
            wave = d.waveform_function
            if self.limits["waveform"] == "ac":
                require(wave in self.config["waveforms"], "invalid_waveform")
            else:
                require(wave == self.limits["waveform"], "waveform_changed")
            require(d.waveform_offset == 0 and d.waveform_ranging == "fixed" and
                    not flag(d.waveform_external_trigger), "waveform_changed")
            self.frequency = finite(d.waveform_frequency)
            if "frequency" in self.limits:
                require(self.frequency == self.limits["frequency"], "frequency_changed")
            if wave in ("square", "ramp"):
                duty = finite(d.waveform_dutycycle)
                require(0 < duty < 100, "invalid_duty")
                if "duty" in self.limits:
                    require(duty == self.limits["duty"], "duty_changed")
                self.duty = duty
            self.waveform = wave

    def _apply_ac(self, settings):
        if "waveform" in settings and self.waveform != settings["waveform"]:
            self.io(setattr, self.driver, "waveform_function", settings["waveform"])
        if "duty" in settings:
            self.io(setattr, self.driver, "waveform_dutycycle", settings["duty"])
        if "frequency" in settings:
            self.io(setattr, self.driver, "waveform_frequency", settings["frequency"])

    def _condition(self, name):
        status = int(self.driver.ask(f":STAT:{name}:COND?"))
        require(0 <= status <= 65535, "invalid_condition_register")
        return status

    def _protection(self):
        require(finite(self.driver.source_compliance) == self.limits["compliance"],
                "compliance_changed")
        status = self._condition("MEAS")
        self.trip = bool(status & 8)
        require(not self.trip, "compliance_tripped")
        require(not status & 4, "over_temperature")

    def _enabled(self):
        enabled = flag(self.driver.source_enabled)
        status = self._condition("OPER")
        require(not status & 8 and bool(status & 16) == (enabled and self.ac),
                "unexpected_wave_or_sweep")
        return enabled

    def _level(self):
        if self.ac:
            return self.driver.waveform_amplitude
        return self.driver.source_current

    def _set(self, value):
        if self.ac:
            self.driver.waveform_amplitude = value
        else:
            self.driver.source_current = value

    def _enable(self):
        if self.ac:
            self.driver.waveform_arm()
            self.driver.waveform_start()
        self.driver.enable_source()
        self.meter.info_dict["output_status"] = True

    def _disable(self):
        try:
            if self.ac:
                self.driver.waveform_abort()
        finally:
            self.driver.disable_source()
        self.meter.info_dict["output_status"] = flag(self.driver.source_enabled)
        if not self.meter.info_dict["output_status"]:
            self._set(0)
            self.meter.output_target = 0


def adapter(config):
    if not config.get("direct_only"):
        return SMU
    if not config["modes"]:
        return Device
    return {"6221": CurrentSource, "B2902B": B2902, "SR830": Lockin, "SR860": Lockin}[config["model"]]
