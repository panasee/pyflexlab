from typing import Literal
import threading
import numpy as np
import time
from .._ownership import guarded_meter
from . import ACSourceMeter, DCSourceMeter, ITC, Magnet
from pyomnix.omnix_logger import get_logger
from pyomnix.utils.math import SWITCH_DICT
from pyomnix.utils import CacheArray, convert_unit, print_progress_bar

logger = get_logger(__name__)


@guarded_meter
class SimMeter(ACSourceMeter, DCSourceMeter):
    """Offline source and reader. A model returns a DC scalar or AC (X, Y).

    For example, reader.set_sense_model(lambda: source.get_output_status()[0] / 1e6)
    simulates a 1 MOhm load. Noise is Gaussian in SI units, independent per
    component. With no noise_std, random readings use unit noise and models
    are noiseless. A seed selects a private reproducible random stream.
    """

    def __init__(self, *args, seed=None, sense_model=None, noise_std=None, **kwargs):
        super().__init__()
        self.safe_step = {"curr": 2e-3, "volt": 1e-1}
        self._rng = np.random.default_rng(seed) if seed is not None else np.random
        if noise_std is not None and (not np.isfinite(noise_std) or noise_std < 0):
            raise ValueError("noise_std must be finite and nonnegative")
        self.noise_std = noise_std
        self.set_sense_model(sense_model)
        self._reset()

    def _reset(self):
        self.output_target = 0.0
        self._source_range = 1.0
        self.sense_range = {"curr": 1.0, "volt": 1.0}
        self.comp = 1.0
        self.harmonics = 1
        self.info_dict = {
            "output_status": False, "ac_dc": "dc", "sense_ac_dc": "dc",
            "output_type": "curr", "sense_type": None,
            "output": {"voltage": 0.0, "current": 0.0, "frequency": None, "offset": None},
        }
        self.info_sync()

    @property
    def sense_range_curr(self):
        return self.sense_range["curr"]

    @sense_range_curr.setter
    def sense_range_curr(self, value: float):
        self.sense_range["curr"] = value

    @property
    def sense_range_volt(self):
        return self.sense_range["volt"]

    @sense_range_volt.setter
    def sense_range_volt(self, value: float):
        self.sense_range["volt"] = value

    @property
    def source_range(self):
        return self._source_range

    @source_range.setter
    def source_range(self, value: float):
        self._source_range = abs(value)

    @property
    def compliance(self):
        return self.comp

    @compliance.setter
    def compliance(self, value):
        self.comp = abs(self._number(value))

    @staticmethod
    def _number(value):
        number = float(convert_unit(value, "")[0])
        if not np.isfinite(number):
            raise ValueError("simulated instrument settings must be finite")
        return number

    @staticmethod
    def _quantity(value):
        value = {"V": "volt", "I": "curr"}.get(value, value)
        if value not in ("volt", "curr"):
            raise ValueError(f"Invalid quantity: {value}")
        return value

    def info_sync(self):
        self.info_dict.update(compliance=self.comp, source_range=self.source_range,
                              actual_output=self.get_output_status()[0])

    def reference_set(self, harmonic: int) -> None:
        self.harmonics = harmonic

    def setup(self, *args, ac_dc=None, function=None, source_type=None,
              sense_type=None, reset=False, **kwargs):
        # Accept both the legacy setup("ac") and Meter.setup("sense", ...).
        if args:
            if args[0] in ("source", "sense") and function is None:
                function = args[0]
            elif args[0] in ("ac", "dc", None) and ac_dc is None:
                ac_dc = args[0]
            else:
                raise ValueError(f"Invalid or duplicate setup argument: {args[0]}")
        if function not in (None, "source", "sense") or ac_dc not in (None, "ac", "dc"):
            raise ValueError(f"Invalid function or mode: {function}, {ac_dc}")
        if reset:
            self._reset()
        if source_type is not None:
            self.info_dict["output_type"] = self._quantity(source_type)
        if sense_type is not None:
            self.info_dict["sense_type"] = self._quantity(sense_type)
        if ac_dc is not None:
            if function != "sense":
                self.info_dict["ac_dc"] = ac_dc
            if function != "source":
                self.info_dict["sense_ac_dc"] = ac_dc

    def output_switch(self, switch):
        if isinstance(switch, str):
            switch = SWITCH_DICT.get(switch)
        if not isinstance(switch, bool):
            raise ValueError(f"Invalid switch value: {switch}")
        self.info_dict["output_status"] = switch
        self.info_sync()

    def get_output_status(self):
        actual = self.output_target if self.info_dict["output_status"] else 0.0
        return actual, self.output_target, self.source_range

    def set_sense_model(self, model):
        """Set a zero-argument callable. Pass None to restore random readings."""
        if model is not None and not callable(model):
            raise TypeError("sense_model must be callable or None")
        self._sense_model = model

    def sense(self, type_str):
        self._quantity(type_str)
        ac = self.info_dict["sense_ac_dc"] == "ac"
        std = self.noise_std
        if self._sense_model is None:
            reading = np.zeros(2) if ac else 0.0
            if std is None:
                std = 1.0
        else:
            try:
                reading = self._sense_model()
            except StopIteration as exc:
                raise RuntimeError("SimMeter sense model exhausted") from exc
            if reading is None:
                raise ValueError("sense_model returned None")
            reading = np.asarray(reading, dtype=float)
            if reading.shape != ((2,) if ac else ()):
                raise ValueError("sense_model must return a DC scalar or AC (X, Y)")
        if std:
            reading = reading + self._rng.normal(0, std, size=2 if ac else None)
        if not ac:
            if self._sense_model is None:
                reading = np.clip(reading, -self.comp, self.comp)
            return float(reading)
        x, y = reading
        return x, y, np.hypot(x, y), np.degrees(np.arctan2(y, x))

    def uni_output(self, value, *, freq=None, offset=None, compliance=None,
                   fix_range=None, type_str, alter_range=False):
        if (freq is not None) != (self.info_dict["ac_dc"] == "ac"):
            raise ValueError("freq must be provided for AC output and omitted for DC output")
        if offset is not None and freq is None:
            raise ValueError("offset requires an AC frequency")
        return self._write_output(value, type_str, freq, offset, compliance, fix_range, alter_range)

    def _write_output(self, value, type_str, freq, offset, compliance, fix_range, alter_range):
        quantity = self._quantity(type_str)
        value = self._number(value)
        if freq is not None:
            freq = self._number(freq)
            if freq <= 0:
                raise ValueError("frequency must be positive")
        if offset is not None:
            offset = self._number(offset)
        span = abs(value) + abs(offset or 0)
        new_range = self.source_range
        if fix_range is not None:
            new_range = abs(self._number(fix_range))
            if not new_range or span > new_range:
                raise ValueError("output exceeds fixed range or range is zero")
        elif alter_range or span > new_range:
            new_range = span or new_range
        limit = self._resolve_compliance(compliance, span, quantity)
        if limit is not None:
            self.compliance = limit
        self.source_range = new_range
        self.output_target = value
        self.info_dict["ac_dc"] = "ac" if freq is not None else "dc"
        self.info_dict["output_type"] = quantity
        self.info_dict["output"].update(
            current=value if quantity == "curr" else 0.0,
            voltage=value if quantity == "volt" else 0.0,
            frequency=freq, offset=offset,
        )
        self.output_switch(True)
        return value if offset is None else (value, offset)

    def rms_output(self, value, *, freq=None, compliance=None, fix_range=None, type_str):
        if freq is None:
            raise ValueError("freq must be provided for AC output")
        return self._write_output(value, type_str, freq, None, compliance, fix_range, False)

    def dc_output(self, value, *, type_str, compliance=None, fix_range=None):
        return self._write_output(value, type_str, None, None, compliance, fix_range, False)

    def shutdown(self):
        self.output_switch(False)


@guarded_meter
class SimITC(ITC):
    """Use instant=True for synchronous, zero-delay temperature steps."""

    def __init__(self, *args, instant=False, **kwargs):
        self.instant = instant
        self._pid = [1, 1, 1]
        self.ramp_rate = None
        self.temp = 300
        self.cache = CacheArray(10)
        self.temp_set = 300

    def begin_vary(self, vary_spd: float = 3):
        """
        The temperature will gradually approach the set point
        to simulate real-world behavior.
        """

        def _vary_temp():
            t = 0
            temp_ini = self.temp
            while t < 100:
                self.temp = self.temp_set + (temp_ini - self.temp_set) * np.exp(
                    -t / vary_spd
                )
                time.sleep(1)
                t += 1
            self.temp = self.temp_set

        # Start temperature variation in a separate thread
        threading.Thread(target=_vary_temp, daemon=True).start()

    def get_temperature(self) -> float:
        return self.temp

    @property
    def temperature_set(self) -> float:
        return self.temp_set

    @temperature_set.setter
    def temperature_set(self, temp: float):
        self.temp_set = temp
        if self.instant:
            self.temp = temp
        else:
            self.begin_vary()

    def wait_for_temperature(self, temp, **kwargs):
        if self.instant and self.temp == temp:
            return
        return super().wait_for_temperature(temp, **kwargs)

    @property
    def status(self):
        if self.instant:
            return "HOLD"
        status = self.cache.get_status()
        return "HOLD" if status and status["if_stable"] else "VARYING"

    @property
    def pid(self):
        return self._pid

    def set_pid(self, pid_dict):
        self.pid[0] = pid_dict.get("p", 1)
        self.pid[1] = pid_dict.get("i", 1)
        self.pid[2] = pid_dict.get("d", 1)

    def set_temperature_ramp_rate(self, ramp_rate: float) -> None:
        self.ramp_rate = ramp_rate

    def correction_ramping(
        self,
        temp: float,
        trend: Literal["up"]
        | Literal["down"]
        | Literal["up-huge"]
        | Literal["down-huge"],
    ):
        pass


@guarded_meter
class SimMag(Magnet):
    """Use instant=True for synchronous, zero-delay field steps."""

    def __init__(self, *args, instant=False, **kwargs):
        self.instant = instant
        self.f = 0
        self.f_set = 0
        self.cache = CacheArray(30)

    def begin_vary(self):
        """
        The temperature will gradually approach the set point
        to simulate real-world behavior.
        """

        def _vary_field():
            t = 0
            field_ini = self.f
            while t < 30:
                self.f = self.f_set + (field_ini - self.f_set) * np.exp(-t / 10)
                time.sleep(1)
                t += 1
            self.f = self.f_set

        # Start temperature variation in a separate thread
        threading.Thread(target=_vary_field, daemon=True).start()

    # make field an alias of temperature for convenience
    @property
    def field(self) -> float:
        self.cache.update_cache(self.f)
        return self.f

    @property
    def field_set(self) -> float:
        return self.f_set

    @field_set.setter
    def field_set(self, value: float) -> None:
        self.f_set = value

    @property
    def status(self) -> Literal["TO SET", "HOLD"]:
        """return the varying status of the ITC"""
        if self.instant:
            return "HOLD" if self.f == self.f_set else "TO SET"
        status_return = self.cache.get_status()
        if status_return is None:
            return "TO SET"
        return "HOLD" if status_return["if_stable"] else "TO SET"

    def if_reach_target(self, tolerance: float = 3e-3):
        """
        check if the magnet has reached the target field

        Args:
            tolerance (float): the tolerance of the field (T)
        """
        return abs(self.field - self.field_set) < tolerance

    def ramp_to_field(
        self,
        field: float | int | tuple[float] | list[float],
        *,
        rate: float | tuple[float] = (0.2,) * 3,
        wait: bool = True,
        tolerance: float = 1e-3,
    ) -> None:
        """
        ramp the magnetic field to the target value with the rate, current the field is only in Z direction limited by the actual instrument setting
        (currently only B_z can be ramped)

        Args:
            field (tuple[float]): the target field coor
            rate (float): the rate of the field change (T/min)
            wait (bool): whether to wait for the ramping to finish
            tolerance (float): the tolerance of the field (T)
        """
        field = convert_unit(field, "T")[0]
        if not self.instant and abs(self.field - field) < tolerance:
            return
        if isinstance(rate, (float, int)):
            assert rate <= 0.2, "The rate is too high, the maximum rate is 0.2 T/min"
        else:
            assert max(rate) <= 0.2, (
                "The rate is too high, the maximum rate is 0.2 T/min"
            )
        ini_field = self.field
        self.field_set = field
        if self.instant:
            self.f = field
            return
        self.begin_vary()

        if wait:
            while (
                self.status == "TO SET" or abs(self.field - self.field_set) > tolerance
            ):
                print_progress_bar(
                    self.field - ini_field,
                    field - ini_field,
                    prefix="Stablizing",
                    suffix=f"B: {self.field} T",
                )
                time.sleep(1)
            logger.info("ramping finished")

SimMagnet = SimMag
FakeITC = SimITC
FakeMag = SimMag
