"""Narrow SMU operations. Only the session worker may access the handed-off object."""
import math
from threading import RLock
from time import monotonic, sleep

from ..equip_wrapper.meters import Wrapper2400, Wrapper2450, Wrapper6430
from ..equip_wrapper.simulated import SimMeter
from .policy import OTHER, require, within_step

MODELS = {SimMeter: "SimMeter", Wrapper2400: "2400", Wrapper2450: "2450", Wrapper6430: "6430"}
LONG = {"volt": "voltage", "curr": "current"}


class SampleMissing(Exception):
    """Explicit acquisition gap reported by a trusted model, never an I/O failure."""


def finite(value):
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise RuntimeError(f"Invalid instrument reading {value!r}")
    return float(value)


def flag(value):
    if value in (True, 1, "1"):
        return True
    if value in (False, 0, "0"):
        return False
    raise RuntimeError(f"Invalid instrument flag {value!r}")


def steps(start, end, maximum):
    distance = end - start
    count = max(1, math.ceil(abs(distance) / maximum))
    for i in range(1, count):
        yield start + distance * (i / count)
    if start != end:
        yield end


class Movement:
    """Confirm cumulative movement twice in the same direction, ignoring single spikes."""
    def __init__(self, baseline, threshold):
        self.baseline = baseline
        self.threshold = threshold
        self.pending = 0

    def observe(self, value):
        delta = value - self.baseline
        direction = 0 if abs(delta) < self.threshold or delta == 0 else (1 if delta > 0 else -1)
        if direction and direction == self.pending:
            self.baseline, self.pending = value, 0
            return True
        self.pending = direction
        return False


class SMU:
    def __init__(self, meter, config, check, progress, wait):
        self.meter = meter
        self.config = config
        self.model = config["model"]
        self.sim = self.model == "SimMeter"
        self.driver = getattr(meter, "meter", None)
        self.bus = RLock()
        self.check, self.progress, self.wait = check, progress, wait
        self.last_step = -math.inf
        self.output = "unknown"
        self.level = 0.0
        self._pulse_target = None
        self.actual = None
        self.trip = None
        self.cleaning = False
        self.movement = None

    def io(self, fn, *args):
        if not self.cleaning:
            self.check()
        with self.bus:
            if not self.cleaning:
                self.check()
            value = fn(*args)
        if not self.cleaning:
            self.check()
        return value

    def enabled(self, *args):
        if self.sim:
            if args:
                self.io(self.meter.output_switch, *args)
            return flag(self.meter.info_dict["output_status"])
        param = self.driver.output if self.model == "2400" else self.driver.output_enabled
        if args:
            self.io(param, *args)
        return flag(self.io(param))

    def functions(self):
        d = self.driver
        if self.sim:
            info = self.meter.info_dict
            require(info["ac_dc"] == info["sense_ac_dc"] == "dc", "dc_required")
            mode = info["output_type"]
            return mode, OTHER[mode]
        if self.model == "2450":
            source, sense = self.io(d.source_function), self.io(d.sense_function)
            names = {v: k for k, v in LONG.items()}
            return names[source], names[sense]
        source, sense = ((d.mode, d.sense) if self.model == "2400"
                         else (d.source_mode, d.sense_mode))
        return (self.io(source).strip('"').lower(),
                self.io(sense).strip('"').lower().removesuffix(":dc"))

    def handoff(self):
        if not self.sim:
            d = self.driver
            require(finite(self.io(d.timeout)) > 0, "bounded_timeout_required")
            model = self.io(d.IDN)["model"].upper().removeprefix("MODEL ").strip()
            require(model == self.model, "wrong_model")
        require(not self.enabled(), "output_must_be_off")
        self.mode, sense = self.functions()
        require(self.mode in self.config["modes"] and sense == OTHER[self.mode],
                "configure_source_and_sense")
        for mode, limits in self.config["modes"].items():
            if self.sim:
                extent = self.meter.source_range
            else:
                prefix = f":SOUR:{mode.upper()}"
                sense_prefix = f":SENS:{OTHER[mode].upper()}"
                require(not flag(self.io(self.driver.ask, prefix + ":RANG:AUTO?").strip()),
                        "fixed_source_range_required")
                require(not flag(self.io(self.driver.ask, sense_prefix + ":RANG:AUTO?").strip()),
                        "fixed_sense_range_required")
                if self.model == "2400":
                    require(not flag(self.io(self.driver.ask, sense_prefix + ":PROT:RSYN?").strip()),
                            "disable_compliance_range_sync")
                extent = self.io(self.driver.ask, prefix + ":RANG?")
                if mode != self.mode:
                    query = prefix + ("?" if self.model == "2450" else ":LEV?")
                    require(finite(self.io(self.driver.ask, query)) == 0,
                            "zero_setpoint_required", mode=mode)
                if self.model != "2450":
                    require(self.io(self.driver.ask, prefix + ":MODE?").strip().startswith("FIX"),
                            "fixed_source_mode_required")
            require(finite(extent) >= max(abs(limits["lower"]), abs(limits["upper"])),
                    "configured_range_exceeded", mode=mode)
        require(self.read_level() == 0, "zero_setpoint_required")
        self.output = "off"
        self.protection()

    @property
    def limits(self):
        return self.config["modes"][self.mode]

    def read_level(self):
        if self.sim:
            return finite(self.io(self.meter.get_output_status)[1])
        if self.model == "2450":
            return finite(self.io(getattr(self.driver.source, LONG[self.mode])))
        return finite(self.io(self.driver.ask, f":SOUR:{self.mode.upper()}:LEV?"))

    def compliance(self, *args):
        if self.sim:
            if args:
                self.meter.compliance = args[0]
            return finite(self.meter.compliance)
        if self.model == "2450":
            param = self.driver.source.limit
            if args:
                self.io(param, *args)
            return finite(self.io(param))
        prefix = f":SENS:{OTHER[self.mode].upper()}:PROT"
        if args:
            self.io(self.driver.write, f"{prefix} {args[0]:.17g}")
        return finite(self.io(self.driver.ask, prefix + "?"))

    def protection(self):
        self.trip = None
        if self.limits["trip_query"]:
            if self.sim:
                self.trip = flag(self.meter.info_dict.get("compliance_tripped", False))
            elif self.model == "2450":
                self.trip = flag(self.io(self.driver.source.limit_tripped))
            else:
                query = f":SENS:{OTHER[self.mode].upper()}:PROT:TRIP?"
                self.trip = flag(self.io(self.driver.ask, query).strip())
            if self.trip:
                raise RuntimeError("compliance_tripped")

    def select(self, mode):
        if mode == self.mode:
            return
        if self.output != "off" or self.enabled() or self.read_level() != 0:
            raise RuntimeError("Cannot switch while sourcing")
        d = self.driver
        if self.sim:
            self.meter.info_dict["output_type"] = mode
        elif self.model == "2450":
            self.io(d.source_function, LONG[mode])
            self.io(d.sense_function, LONG[OTHER[mode]])
        elif self.model == "6430":
            self.io(d.source_mode, mode.upper())
            self.io(d.sense_mode, OTHER[mode].upper() + ":DC")
        else:
            self.io(d.mode, mode.upper())  # QCoDeS sets the complementary sense function
        if self.functions() != (mode, OTHER[mode]) or self.enabled():
            raise RuntimeError("Mode switch unconfirmed")
        self.mode = mode
        if self.read_level() != 0:
            raise RuntimeError("New mode has nonzero setpoint")
        self.meter.info_dict.update(output_type=mode, sense_type=OTHER[mode])

    def verify(self):
        if not self.enabled() or self.functions() != (self.mode, OTHER[self.mode]):
            raise RuntimeError("Output or function changed")
        self.protection()
        if self.compliance() != self.limits["compliance"]:
            raise RuntimeError("Compliance changed")
        return self.read_level()

    def report(self):
        return dict(output=self.output, setpoint=self.level, actual=self.actual,
                    mode=self.mode, tripped=self.trip,
                    readback="actual" if self.actual is not None else "setpoint")

    def monitor(self):
        if self.output == "on":
            if not math.isclose(self.verify(), self.level, rel_tol=1e-9):
                raise RuntimeError("Setpoint changed")
        elif self.enabled():
            raise RuntimeError("Unexpected output")
        return self.report()

    def write(self, value):
        self._timed_write(self._write_level, value)
        self.meter.output_target = value

    def _timed_write(self, setter, value):
        delay = self.last_step + self.config["min_interval_s"] - monotonic()
        if delay > 0:
            if self.cleaning:
                sleep(delay)
            else:
                self.wait(delay, ramp=True)
        try:
            setter(value)
        finally:
            # A stop can arrive during the write, before io() returns to us.
            # The first shutdown step must still respect the minimum interval.
            self.last_step = monotonic()

    def _write_level(self, value):
        if self.sim:
            self.io(lambda: self.meter.uni_output(value, type_str=self.mode,
                                                  compliance=self.limits["compliance"]))
        elif self.model == "2450":
            self.io(getattr(self.driver.source, LONG[self.mode]), value)
        else:
            self.io(self.driver.write, f":SOUR:{self.mode.upper()}:LEV {value:.17g}")

    def read_actual(self):
        if self.sim:
            return finite(self.io(self.meter.get_output_status)[0])
        if self.model == "2450" and flag(self.io(self.driver.source.read_back_enabled)):
            return finite(self.io(self.driver.ask, ':READ? "defbuffer1", SOUR'))
        return None

    def observe(self):
        actual = self.read_actual()
        if (actual is None) != (self.actual is None):
            raise RuntimeError("Output readback capability changed")
        self.actual = actual
        if actual is not None and self.movement.observe(actual):
            self.progress()
        self.protection()

    def confirm_step(self, value):
        confirmed = self.verify()
        if not math.isclose(confirmed, value, rel_tol=1e-9):
            raise RuntimeError("Setpoint unconfirmed")
        self.observe()
        if self.actual is None and confirmed != self.level:
            self.progress()
        self.level = confirmed

    def _output_steps(self, goal, pulse):
        if pulse:
            require(self.limits.get("allow_pulse") is True, "pulse_not_allowed")
            if self.level != goal:
                yield goal
        else:
            yield from steps(self.level, goal, self.limits["max_step"])

    def _write_step(self, value, pulse):
        # A stop can interrupt the write before the normal readback. Only this
        # exact pending setpoint may explain a large jump during shutdown.
        if pulse:
            self._pulse_target = value
        self.write(value)
        self.confirm_step(value)
        self._pulse_target = None

    def move(self, mode, goal, *, pulse=False):
        if self.output == "on" and mode != self.mode:
            self.off()
        self.select(mode)
        if self.output == "off":
            if self.enabled() or self.read_level() != 0:
                raise RuntimeError("Unsafe initial output state")
            limit = self.limits["compliance"]
            if self.compliance(limit) != limit:
                raise RuntimeError("Unconfirmed compliance")
            self.meter.info_dict["source_compliance_set"] = limit
            self.protection()
            self.output = "unknown"
            if not self.enabled(True):
                raise RuntimeError("Output enable unconfirmed")
            self.output = "on"
            self.meter.info_dict["output_status"] = True
            self.actual = self.read_actual()
            self.movement = Movement(self.actual, self.limits.get("change_threshold", 0))
        self.monitor()
        for value in self._output_steps(goal, pulse):
            self._write_step(value, pulse)
        return self.report()

    def sample(self):
        self.monitor()
        self.observe()
        sense = OTHER[self.mode]
        if self.sim:
            value = self.io(self.meter.sense, sense)
        elif self.model == "2450":
            value = self.io(self.driver.sense._measure)
        elif self.model == "6430":
            value = self.io(getattr(self.driver, "sense_" + LONG[sense]))
        else:
            value = self.io(getattr(self.driver, sense))
        self.protection()
        value = finite(value)
        if abs(value) > self.limits["compliance"]:
            raise RuntimeError("Reading exceeds authorized compliance")
        self.progress()
        return value

    def _ramp_down(self):
        if not self.enabled():
            if self.output == "on":
                raise RuntimeError("Unexpected loss of output")
            return
        start = self.read_level()
        if self.functions() != (self.mode, OTHER[self.mode]):
            raise RuntimeError("Function changed during shutdown")
        if start != self._pulse_target and not within_step(start - self.level, self.limits["max_step"]):
            raise RuntimeError("Unsafe shutdown ramp start")
        for value in steps(start, 0, self.limits["max_step"]):
            self.write(value)
            if self.cleaning:
                self.level = self.read_level()
                if not math.isclose(self.level, value, rel_tol=1e-9):
                    raise RuntimeError("Shutdown step unconfirmed")
            else:
                self.confirm_step(value)

    def _disable(self):
        self.output = "unknown"
        try:
            if self.sim:
                self.meter.output_switch(False)
            elif self.model == "2400":
                self.driver.output(False)
            else:
                self.driver.output_enabled(False)
        finally:
            if self.enabled():
                raise RuntimeError("Output still on")
            self.output = "off"
            self.meter.info_dict["output_status"] = False
            self.actual = None

    def off(self, *, emergency=False):
        """If interrupted, Session._shutdown continues from the fresh setpoint."""
        if not emergency:
            self._ramp_down()
        self.cleaning = True
        try:
            try:
                if emergency:
                    self._ramp_down()
            finally:
                self._disable()
        finally:
            self.cleaning = False
