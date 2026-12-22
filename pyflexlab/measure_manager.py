#!/usr/bin/env python

"""This module is responsible for managing the measure-related folders and data Note each instrument better be
initialzed right before the measurement, as there may be a long time between loading and measuremnt, leading to
possibilities of parameter changing"""

import copy
import math
from dataclasses import dataclass
import shutil
from pathlib import Path
from itertools import product
from typing import Any, Iterable, Literal, Generator, Optional, Sequence, Callable
import numpy as np
from numpy.typing import ArrayLike, NDArray
import pyvisa
import pandas as pd
import re
from functools import partial
import time
from pyomnix.data_process import DataManipulator
from pyomnix.utils import (
    GridData,
    convert_unit,
    gen_seq,
    constant_generator,
    combined_generator_list,
    rename_duplicates,
    time_generator,
)
from pyomnix.omnix_logger import get_logger
from pyflexlab._ownership import guard_inputs, guard_load
from pyflexlab.file_organizer import print_help_if_needed, FastCSVWriter, FileOrganizer
from pyflexlab.constants import SafePath, BoundedCounter, StableReadings, _validate_nonnegative
from pyflexlab.drivers.probe_rotator import RotatorProbe
from pyflexlab.equip_wrapper import (
    ITCs,
    ITCMercury,
    WrapperSR830,
    WrapperSR860,
    Wrapper2400,
    Wrapper6430,
    Wrapper2182,
    Wrapper6221,
    Wrapper2450,
    Meter,
    SourceMeter,
    ACSourceMeter,
    DCSourceMeter,
    WrapperIPS,
    WrapperB2902Bchannel,
    ITCLakeshore,
    LaserSys,
)
from pyflexlab.equip_wrapper.simulated import SimMeter, SimMag, SimITC, FakeMag, FakeITC

logger = get_logger(__name__)




@dataclass(frozen=True)
class WaitResult:
    value: float  # Last reading that satisfied the wait condition
    samples: int  # Total readings taken while waiting
    elapsed_s: float  # Seconds from wait start to success


@dataclass(frozen=True)
class ReadWindow:
    """Choose exactly one of samples, duration_s or until_stable.

    Stability mode also requires timeout_s. interval_s is a delay between
    completed reads, not a promised sample period. Times come from the clock.
    Set on_timeout="stop" in stability mode to log a warning and stop cleanly
    instead of raising TimeoutError when the deadline expires.
    """

    samples: int | None = None  # Fixed number of readings
    duration_s: float | None = None  # Time window for starting reads, in seconds
    until_stable: bool = False  # Stop after enough consecutive stable comparisons
    timeout_s: float | None = None  # Required time limit for stability mode
    interval_s: float = 0.1  # Extra delay between reads, not the sampling period
    consecutive: int = 5  # Required consecutive passing comparisons
    min_samples: int = 1  # Minimum total readings before declaring stability
    atol: float = 0.0  # Absolute tolerance in the measured quantity's units
    rtol: float = 0.01  # Relative tolerance against the previous reading
    on_timeout: Literal["raise", "stop"] = "raise"  # Stability-window deadline policy

    def __post_init__(self):
        if sum((self.samples is not None, self.duration_s is not None, self.until_stable)) != 1:
            logger.raise_error("choose exactly one read-window mode", ValueError, include_traceback=False)
        for name in ("interval_s", "atol", "rtol"):
            _validate_nonnegative(getattr(self, name), name)
        for name in ("duration_s", "timeout_s"):
            value = getattr(self, name)  # Optional time limit being validated
            if value is not None:
                _validate_nonnegative(value, name)
                if value == 0:
                    logger.raise_error(f"{name} must be positive", ValueError, include_traceback=False)
        if self.until_stable and self.timeout_s is None:
            logger.raise_error("stability windows require timeout_s", ValueError, include_traceback=False)
        if not self.until_stable and self.timeout_s is not None:
            logger.raise_error("timeout_s is only used for stability windows", ValueError, include_traceback=False)
        if self.on_timeout not in ("raise", "stop"):
            logger.raise_error("on_timeout must be 'raise' or 'stop'", ValueError, include_traceback=False)
        if not self.until_stable and self.on_timeout != "raise":
            logger.raise_error("on_timeout is only used for stability windows", ValueError, include_traceback=False)
        for name in ("samples", "consecutive", "min_samples"):
            value = getattr(self, name)  # Sample or comparison count being validated
            if value is not None and (not isinstance(value, int) or value < 1):
                logger.raise_error(f"{name} must be a positive integer", ValueError, include_traceback=False)


@dataclass
class ScanPlan:
    """Indexed path produced by MeasureManager.create_scan_plan.

    rows/columns of valid follow y/x, matching PyOmnix GridData. Each scan_id is
    one row visit; cycle_id distinguishes repeats of the whole grid. Source
    columns contain requested setpoints, never instrument readbacks.
    """

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    valid: NDArray[np.bool_]
    points: pd.DataFrame
    source_names: tuple[str, str]
    metadata: dict[str, Any]  # In-memory planning parameters and omission report; not written to disk

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.points.columns)

    @property
    def sweep_tables(self) -> tuple[list[float], list[float]]:
        """Paired columns for the existing manual combined-source generators."""
        first, second = self.source_names
        return self.points[first].tolist(), self.points[second].tolist()

    def grid(self, *, coordinates: tuple[ArrayLike, ArrayLike] | None = None) -> GridData:
        """Allocate per cycle/branch; optional X/Y matrices have shape (len(y), len(x))."""
        return GridData(self.x, self.y, valid=self.valid, coordinates=coordinates)


class MeasureManager(FileOrganizer):
    """This class is a subclass of FileOrganizer and is responsible for managing the measure-related folders and data
    During the measurement, the data will be recorded in self.df_cache, which will be overwritten after each measurement
    """

    _record_only = False

    def __init__(self, proj_name: str, *, connect_visa: bool = True, **kwargs) -> None:
        """Note that the FileOrganizer.out_database_init method should be called to assign the correct path to the
        out_database attribute. This method should be called before the MeasureManager object is created."""
        super().__init__(proj_name, **kwargs)  # Call the constructor of the parent class
        self._init_measurement(connect_visa=connect_visa)

    def _init_measurement(self, *, connect_visa: bool) -> None:
        self.meter_wrapper_dict = {
            "6430": Wrapper6430,
            "2182": Wrapper2182,
            "2400": Wrapper2400,
            "2450": Wrapper2450,
            "6221": Wrapper6221,
            "sr830": WrapperSR830,
            "sr860": WrapperSR860,
            "b2902ch": WrapperB2902Bchannel,
            "tests": SimMeter
        }
        self.instrs: dict[str, list[Meter] | ITCs | WrapperIPS | RotatorProbe] = {}
        # load params for plotting in measurement
        DataManipulator.load_settings(False, False)
        self._csv_fast_writer: FastCSVWriter | None = None  # Fast CSV writer instance
        # Custom RecordSource and simulated workflows can run without a VISA backend.
        self._rm = pyvisa.ResourceManager() if connect_visa else None
        self.df_cache: pd.DataFrame | None = None
        self._active_plotobj: DataManipulator | None = None  # currently running plot/save object

    def list_visa_resources(self) -> dict:
        if self._rm is None:
            logger.raise_error("VISA discovery was disabled with connect_visa=False", RuntimeError, include_traceback=False)
        return self._rm.list_resources_info()

    @property
    def proj_path(self) -> SafePath:
        """
        return the project path for manual use
        """
        return self._out_database_dir_proj

    @guard_load
    def load_meter(
        self,
        meter_no: Literal[
            "sr830", "6221", "2182", "2182a", "2400", "2401", "6430", "2450",
            "b2902ch", "b2902", "b2902b", "tests", "sr860"
        ],
        *address: str,
        channel: int | str = 1,
        setup: bool = True,
    ) -> None:
        """
        load the instrument according to the address, store it in self.instrs[meter]
        for tests, use "tests" will load test meters as well as ITC and Magnet

        Args:
            meter_no (str): the name of the instrument
            address (str): the address of the instrument
        """
        # some meters can not be loaded twice, so del old one first
        meter_no = meter_no.lower()
        meter_no = (
            meter_no.replace("2401", "2400")
            .replace("2182a", "2182")
            .replace("b2902", "b2902ch")
            .replace("b2902b", "b2902ch")
        )

        if meter_no not in self.instrs:
            self.instrs[meter_no] = []
        for addr in address:
            if meter_no == "b2902ch":
                self.instrs[meter_no].append(
                    self.meter_wrapper_dict[meter_no](addr, channel=channel)
                )
            else:
                self.instrs[meter_no].append(self.meter_wrapper_dict[meter_no](addr))
            if setup:
                try:
                    self.instrs[meter_no][-1].setup(function="source", reset=True)
                except Exception:
                    self.instrs[meter_no][-1].setup(function="sense", reset=True)
        
        if meter_no == "tests":
            self.instrs["itc"] = SimITC()
            self.instrs["ips"] = SimMag()

    def load_rotator(self) -> None:
        """
        load the rotator instrument, store it in self.instrs["rotator"]
        """
        self.instrs["rotator"] = RotatorProbe()
        logger.info("Rotator loaded, please check the status:")
        logger.info("Curr Angle: %s", self.instrs["rotator"].curr_angle())
        logger.info("Curr Velocity: %s", self.instrs["rotator"].spd())

    def load_ITC503(self, gpib_up: str, gpib_down: str, 
                    cache_length: int = 60, var_crit: float = 5e-3, **kwargs) -> None:
        """
        load ITC503 instruments according to the addresses, store them in self.instrs["itc503"] in corresponding order. Also store the ITC503 instruments in self.instrs["itc"] for convenience to call

        Args:
            gpib_up (str): the address of the upper ITC503
            gpib_down (str): the address of the lower ITC503
        """
        self.instrs["itc503"] = ITCs(gpib_up, gpib_down, cache_length=cache_length, var_crit=var_crit, **kwargs)
        self.instrs["itc"] = self.instrs["itc503"]

    def load_mercury_ips(
        self,
        address: str = "TCPIP0::10.0.0.0::7020::SOCKET",
        if_print: bool = False,
        limit_sphere: float = 11,
    ) -> None:
        """
        load Mercury iPS instrument according to the address, store it in self.instrs["ips"]

        Args:
            address (str): the address of the instrument
            if_print (bool): whether to print the snapshot of the instrument
            limit_sphere (float): the limit of the field
        """
        self.instrs["ips"] = WrapperIPS(
            address, if_print=if_print, limit_sphere=limit_sphere
        )

    def load_laser(self) -> None:
        """
        load the laser instrument, store it in self.instrs["laser"]
        """
        self.instrs["laser"] = LaserSys()

    def load_mercury_itc(
        self,
        address: str = "TCPIP0::10.0.0.0::7020::SOCKET",
        cache_length: int = 60,
        var_crit: float = 5e-4,
        **kwargs,
    ) -> None:
        """
        load Mercury iPS instrument according to the address, store it in self.instrs["ips"]
        """
        # self.instrs["mercury_itc"] = MercuryITC(address)
        self.instrs["mercury_itc"] = ITCMercury(
            address, cache_length=cache_length, var_crit=var_crit, **kwargs
        )
        self.instrs["itc"] = self.instrs["mercury_itc"]
        # print(self.instrs["mercury_itc"].modules)
    
    def load_fakes(self, no_meters: int = 0) -> None:
        """
        load fake instruments if no real instruments are loaded
        """
        if "ips" not in self.instrs:
            self.instrs["ips"] = FakeMag()
        if "itc" not in self.instrs:
            self.instrs["itc"] = FakeITC()
        if no_meters > 0:
            self.instrs["fakes"] = []
            for i in range(no_meters):
                self.instrs["fakes"].append(SimMeter())

    def load_lakeshore(
        self,
        address: str = "GPIB0::12::INSTR",
        cache_length: int = 60,
        var_crit: float = 5e-4,
        **kwargs,
    ) -> None:
        """
        load Lakeshore instrument according to the address, store it in self.instrs["lakeshore"]
        """
        self.instrs["lakeshore"] = ITCLakeshore(
            address, cache_length=cache_length, var_crit=var_crit, **kwargs
        )
        self.instrs["itc"] = self.instrs["lakeshore"]

    @staticmethod
    def _validate_source_mode(
        meter: SourceMeter,
        ac_dc: Literal["ac", "dc"],
    ) -> None:
        if ac_dc == "ac":
            is_supported = isinstance(meter, ACSourceMeter)
        elif ac_dc == "dc":
            is_supported = isinstance(meter, DCSourceMeter)
        else:
            logger.raise_error(f"source mode should be ac or dc, got {ac_dc}", ValueError)
            return

        if not is_supported:
            logger.raise_error(
                f"{meter.__class__.__name__} does not support {ac_dc} source mode",
                ValueError,
            )

    def source_fixed_apply(self,
                           source_type: Literal["volt", "curr", "V", "I"],
                           value: float | str,
                           *,
                           meter: SourceMeter,
                           compliance: float | str = None,
                           freq: float | str = None,
                           ramp_interval: float | None = None,
                           source_wait: float = 0.1,
                           ) -> Generator[float, None, None]:
        """
        source a fixed value
        """
        #if isinstance(meter, Wrapper6430 | Wrapper2450):
        #    if source_type == "curr":
        #        meter.setup(function="sense", sense_type="volt")
        #    elif source_type == "volt":
        #        meter.setup(function="sense", sense_type="curr")
        self._validate_source_mode(meter, "ac" if freq is not None else "dc")
        if freq is not None:
            freq = convert_unit(freq, "Hz")[0]
        if compliance is not None:
            compliance = convert_unit(compliance, "")[0]
        value = convert_unit(value, "")[0]
        meter.ramp_output(
            source_type,
            value,
            freq=freq,
            compliance=compliance,
            interval=ramp_interval,
            )
        time.sleep(source_wait)
        while True:
            yield value


    def source_biased_apply(
        self,
        source_type: Literal["volt", "curr", "V", "I"],
        value: float | str,
        meter: str | SourceMeter,
        *,
        max_value: float | str,
        step_value: float | str,
        compliance: float | str,
        freq: float | str,
        sweepmode: Optional[
            Literal["0-max-0", "0--max-max-0", "0-max--max-max-0", "0-max", "manual"]
        ] = None,
        sweep_table: Optional[list[float | str, ...]] = None,
        source_wait: float = 0.1,
        allow_large_jump: bool = False,
    ) -> Generator[tuple[float, float], None, None]:
        """
        Source a fixed AC value while sweeping the source DC bias/offset.
        """
        source_type = source_type.replace("V", "volt").replace("I", "curr")
        instr = self.extract_meter_info(meter)
        self._validate_source_mode(instr, "ac")

        value = convert_unit(value, "")[0]
        max_value = convert_unit(max_value, "")[0]
        step_value = convert_unit(step_value, "")[0]
        if compliance is not None:
            compliance = convert_unit(compliance, "")[0]
        if freq is not None:
            freq = convert_unit(freq, "Hz")[0]

        if sweepmode == "0-max-0":
            bias_gen = self.sweep_values(
                0, max_value, step_value, mode="start-end-start"
            )
        elif sweepmode == "0--max-max-0":
            bias_gen = self.sweep_values(
                -max_value, max_value, step_value, mode="0-start-end-0"
            )
        elif sweepmode == "0-max--max-max-0":
            bias_gen = self.sweep_values(
                max_value, -max_value, step_value, mode="0-start-end-start-0"
            )
        elif sweepmode == "0-max":
            bias_gen = self.sweep_values(
                0, max_value, step_value, mode="start-end"
            )
        elif sweepmode == "manual":
            if not allow_large_jump:
                largest_jump = np.abs(np.diff(sweep_table)).max()
                if source_type == "volt":
                    logger.validate(largest_jump < 0.5, f"large jump {largest_jump} in sweep table, if want to force the sweep, set allow_large_jump to True")
                else:
                    logger.validate(largest_jump < 0.001, f"large jump {largest_jump} in sweep table, if want to force the sweep, set allow_large_jump to True")
            bias_gen = (i for i in convert_unit(sweep_table, "")[0])
        else:
            raise ValueError(f"sweepmode {sweepmode} not recognized")

        logger.info("Source Meter: %s", instr.meter)
        logger.info("Source Type: %s", source_type)
        logger.info("AC/DC: biased ac")
        logger.info("AC Value: %s %s", value, "A" if source_type == "curr" else "V")
        logger.info("Bias Max Value: %s %s", max_value, "A" if source_type == "curr" else "V")
        logger.info("Bias Step Value: %s %s", step_value, "A" if source_type == "curr" else "V")
        logger.info("Compliance: %s %s", compliance, "V" if source_type == "curr" else "A")
        logger.info("Freq: %s Hz", freq)
        logger.info("Bias Sweep Mode: %s", sweepmode)

        for bias_i in bias_gen:
            instr.uni_output(
                value,
                freq=freq,
                compliance=compliance,
                type_str=source_type,
                offset=bias_i,
            )
            time.sleep(source_wait)
            yield value, bias_i

    def source_fixpulse_apply(
        self,
        source_type: Literal["volt", "curr", "V", "I"],
        meter: str | SourceMeter,
        *,
        bot_value: float | str,
        top_value: float | str,
        pulse_width: float | str,
        pulse_count: int | str,
        compliance: float | str | None = None,
        freq: float | str,
    ) -> Generator[tuple[float, float, float, float, int], None, None]:
        """
        Source pulses with fixed amplitude and uniform duration. 
        Note that the measurements can only be done after the whole pulses sequence is finished (use pulse delta measure mode for real-time measurements).
        Currently only Keithley 6221 is supported for current pulses.

        Args:
            source_type (Literal["volt","curr"]): the type of the source
            meter (str | SourceMeter): the meter to be used
            bot_value (float): the minimum value to be sourced
            top_value (float): the maximum value to be sourced
            pulse_width (float): the width of each pulse
            pulse_count (int): the number of pulses to be sourced
            compliance (float): the compliance setting of the source meter
            freq (float): the frequency of the pulses 
        Records:
            tuple[float, float, float, float, int]: the tuple of (bot_value, top_value, pulse_width, frequency, pulse_count)
        """
        source_type = source_type.replace("V", "volt").replace("I", "curr")
        logger.validate(
            source_type == "curr",
            "voltage pulse is not supported yet",
        )
        instr = self.extract_meter_info(meter)
        logger.validate(
            isinstance(instr, Wrapper6221),
            "current pulse requires a 6221 current source wrapper",
        )

        logger.info("Source Meter: %s", instr.meter)
        logger.info("Source Type: %s", source_type)
        logger.info("Pulse Min Value: %s %s", bot_value, "A" if source_type == "curr" else "V")
        logger.info("Pulse Max Value: %s %s", top_value, "A" if source_type == "curr" else "V")
        logger.info("Pulse Width: %s s", pulse_width)
        logger.info("Pulse Count: %s", pulse_count)
        logger.info("Compliance: %s %s", compliance if compliance is not None else "None", "V" if source_type == "curr" else "A")
        logger.info("Freq: %s Hz", freq)
        while True:
            instr.pulse_output(
                bot_value=bot_value,
                top_value=top_value,
                pulse_width=pulse_width,
                pulse_count=pulse_count,
                compliance=compliance,
                freq=freq,
            )
            yield (*[convert_unit(value, "")[0] for value in
                     (bot_value, top_value, pulse_width, freq)], int(pulse_count))

    def source_sweeppulse_apply(
        self,
        source_type: Literal["volt", "curr", "V", "I"],
        meter: str | SourceMeter,
        *,
        top_min: float | str,
        top_max: float | str,
        step_value: float | str,
        pulse_width: float | str,
        pulse_count: int | str,
        compliance: float | str | None = None,
        freq: float | str,
        sweepmode: Literal["min-max-min", "min-max", "manual"],
        sweep_table: list[float | str] | pd.DataFrame | np.ndarray| None = None
    ) -> Generator[tuple[float, float, float, float, int], None, None]:
        """
        Source pulses with sweeped amplitude and uniform/varying other parameters. 
        Note that the measurements can only be done after the whole pulses sequence is finished (use pulse delta measure mode for real-time measurements).
        Currently only Keithley 6221 is supported for current pulses.

        Args:
            source_type (Literal["volt","curr"]): the type of the source
            meter (str | SourceMeter): the meter to be used
            bot_min (float | str): the minimum value of pulse bottom to be sourced
            bot_max (float | str): the maximum value of pulse bottom to be sourced
            top_min (float | str): the minimum value of pulse top to be sourced
            top_max (float | str): the maximum value of pulse top to be sourced
            step_value (float | str): the step of the pulse top sweep
            pulse_width (float | str): the width of each pulse
            pulse_count (int | str): the number of pulses to be sourced
            compliance (float | str | None): the compliance setting of the source meter
            freq (float | str): the frequency of the pulses 
            sweep_mode (Literal["min-max-min","min-max","manual"]): the mode of the pulse top sweep
            sweep_table (list[float | str] | None): the table for manual sweep, note the table should contain 5 columns: bot_value, top_value, pulse_width, frequency, pulse_count
        Records:
            tuple[float, float, float, float, int]: the tuple of (bot_value, top_value, pulse_width, frequency, pulse_count)
        """
        source_type = source_type.replace("V", "volt").replace("I", "curr")
        step_value = convert_unit(step_value, "")[0]
        top_min = convert_unit(top_min, "")[0]
        top_max = convert_unit(top_max, "")[0]
        logger.validate(
            source_type == "curr",
            "voltage pulse is not supported yet",
        )
        instr = self.extract_meter_info(meter)
        logger.validate(
            isinstance(instr, Wrapper6221),
            "current pulse requires a 6221 current source wrapper",
        )

        logger.info("Source Meter: %s", instr.meter)
        logger.info("Source Type: %s", source_type)
        logger.info("Sweep Mode: %s", sweepmode)
        logger.info("Pulse Top Value: [%s, %s] %s", top_min, top_max, "A" if source_type == "curr" else "V")
        logger.info("Pulse Width: %s s", pulse_width)
        logger.info("Pulse Count: %s", pulse_count)
        logger.info("Compliance: %s %s", compliance if compliance is not None else "None", "V" if source_type == "curr" else "A")
        logger.info("Freq: %s Hz", freq)
        if sweepmode != "manual":
            if sweepmode == "min-max-min":
                value_gen = self.sweep_values(
                    top_min, top_max, step_value, mode="start-end-start"
                )
            elif sweepmode == "min-max":
                value_gen = self.sweep_values(
                    top_min, top_max, step_value, mode="start-end"
                )
            else:
                logger.raise_error("sweepmode not recognized", ValueError)

            for value_i in value_gen:
                instr.pulse_output(
                    bot_value=0,
                    top_value=value_i,
                    pulse_width=pulse_width,
                    pulse_count=pulse_count,
                    compliance=compliance,
                    freq=freq,
                )
                yield (0, value_i, convert_unit(pulse_width, "")[0],
                       convert_unit(freq, "")[0], int(pulse_count))
        else:
            logger.info("Manual sweep mode, using provided sweep_table to override all other values")
            if isinstance(sweep_table, list):
                logger.validate(
                    len(sweep_table) > 0 and len(sweep_table[0]) == 5,
                    "sweep_table should contain 5 columns: bot_value, top_value, pulse_width, frequency, pulse_count"
                )
            elif isinstance(sweep_table, pd.DataFrame | np.ndarray):
                logger.validate(
                    sweep_table.shape[1] == 5,
                    "sweep_table should contain 5 columns: bot_value, top_value, pulse_width, frequency, pulse_count"
                )
                if isinstance(sweep_table, pd.DataFrame):
                    sweep_table = sweep_table.itertuples(index=False, name=None)
            else:
                logger.raise_error(
                    "sweep_table should be a list of lists, or a pandas DataFrame, or a numpy array",
                    ValueError
                )
            for bot_value, top_value, pulse_width, freq, pulse_count in sweep_table:
                instr.pulse_output(
                    bot_value=bot_value,
                    top_value=top_value,
                    pulse_width=pulse_width,
                    pulse_count=pulse_count,
                    compliance=compliance,
                    freq=freq,
                )
                yield (*[convert_unit(value, "")[0] for value in
                         (bot_value, top_value, pulse_width, freq)], int(pulse_count))


    def source_sweep_apply(
        self,
        source_type: Literal["volt", "curr", "V", "I"],
        ac_dc: Literal["ac", "dc"],
        meter: str | SourceMeter,
        *,
        max_value: float | str,
        step_value: float | str,
        compliance: float | str,
        freq: float | str = None,
        sweepmode: Optional[
            Literal["0-max-0", "0--max-max-0", "0-max--max-max-0", "0-max", "manual"]
        ] = None,
        sweep_table: Optional[list[float | str]] = None,
        ramp_step: bool = False,
        source_wait: float = 0.1,
        allow_large_jump: bool = False,
    ) -> Generator[float, None, None]:
        """
        source the current using the source meter, initializations will be done automatically

        Args:
            source_type (Literal["volt","curr"]): the type of the source
            ac_dc (Literal["ac","dc"]): the mode of the current
            meter (str | SourceMeter): the meter to be used, use "-0", "-1" to specify the meter if necessary
            max_value (float): the maximum current to be sourced
            step_value (float): the step of the current
            compliance (float): the compliance voltage of the source meter
            freq (float): the frequency of the ac current
            sweepmode (Literal["0-max-0","0--max-max-0","0-max--max-max-0","manual"]): the mode of the dc current sweep, note that the
                "manual" mode is for both ac and dc source, requiring the sweep_table to be provided
            sweep_table (list[float|str,...]): the table of the sweep values (only if sweepmode is "manual")
            ramp_step (bool): whether to ramp the step value, if true,
              the step value will be ramped to the next value with the interval set by safe_step of each meter
        """
        source_type = source_type.replace("V", "volt").replace("I", "curr")
        values = self._source_sweep_values(
            source_type, ac_dc, sweepmode=sweepmode, max_value=max_value, step_value=step_value,
            sweep_table=sweep_table, allow_large_jump=allow_large_jump,
        )
        instr = self.extract_meter_info(meter)
        self._validate_source_mode(instr, ac_dc)
        if meter == "6221" and source_type == "volt":
            raise ValueError("6221 cannot source voltage")
        if compliance is not None:
            compliance = convert_unit(compliance, "")[0]
        if freq is not None:
            freq = convert_unit(freq, "Hz")[0]
        logger.info("Source Meter: %s", instr.meter)
        logger.info("Source Type: %s", source_type)
        logger.info("AC/DC: %s", ac_dc)
        logger.info("Max Value: %s", max_value)
        logger.info("Step Value: %s", step_value)
        logger.info("Compliance: %s %s", compliance, "V" if source_type == "curr" else "A")
        logger.info("Freq: %s Hz", freq)
        logger.info("Sweep Mode: %s", sweepmode)
        yield from self._apply_source_values(
            instr, source_type, values, compliance=compliance,
            freq=freq if ac_dc == "ac" else None, source_wait=source_wait,
            ramp_step=ramp_step, first_point="manual" if sweepmode == "manual" else "direct",
        )

    @staticmethod
    def _source_sweep_values(
        source_type: str, ac_dc: str, *, sweepmode: str, max_value: float | str,
        step_value: float | str, sweep_table: Sequence[float | str] | None,
        allow_large_jump: bool,
    ) -> list[float] | Generator[float, None, None]:
        if ac_dc == "ac" and sweepmode not in ("0-max-0", "0-max", "manual"):
            raise ValueError(f"AC source does not support sweepmode {sweepmode!r}")
        values = MeasureManager._sweep_sequence(
            sweepmode=sweepmode, max_value=max_value, step_value=step_value, sweep_table=sweep_table,
        )
        if isinstance(values, list) and not allow_large_jump and len(values) > 1:
            largest_jump = np.abs(np.diff(values)).max()
            limit = 0.5 if source_type == "volt" else 0.001
            logger.validate(
                largest_jump < limit,
                f"large jump {largest_jump} in sweep table, if want to force the sweep, set allow_large_jump to True",
            )
        return values

    @staticmethod
    def _apply_source_values(
        instr: SourceMeter, source_type: str, values: Iterable[float], *,
        compliance: float | None, freq: float | None, source_wait: float,
        first_point: Literal["direct", "manual", "nested"], ramp_step: bool = False,
    ) -> Generator[float, None, None]:
        """Write one sweep. Nested restarts ramp without recording intermediate points."""
        safe_step = instr.safe_step
        if isinstance(safe_step, dict):
            safe_step = safe_step[source_type]
        kwargs = {"compliance": compliance}
        if freq is not None:
            kwargs["freq"] = freq

        def write(value: float) -> None:
            instr.uni_output(value, type_str=source_type, **kwargs)
            if source_wait:
                time.sleep(source_wait)

        for idx, value in enumerate(values):
            if idx == 0 and first_point == "manual":
                instr.ramp_output(source_type, value, interval=safe_step, **kwargs)
            elif idx == 0 and first_point == "nested":
                start = float(instr.get_output_status()[0])
                if not math.isfinite(start):
                    raise ValueError("initial source output must be finite")
                # Keep source_wait timing and avoid rewriting either endpoint.
                for intermediate in instr._ramp_steps(start, value, safe_step)[1:-1]:
                    write(intermediate)
            if ramp_step:
                instr.ramp_output(source_type, value, interval=safe_step, no_progress=True, **kwargs)
                time.sleep(source_wait)
            else:
                write(value)
            yield value

    def ext_sweep_apply(
        self,
        ext_type: Literal["temp", "mag", "B", "T", "angle", "Theta"],
        *,
        min_value: float | str = None,
        max_value: float | str,
        step_value: float | str,
        sweepmode: Literal["0-max-0", "0--max-max-0", "min-max", "manual"] = "0-max-0",
        sweep_table: Optional[tuple[float | str, ...]] = None,
        field_ramp_rate: float = 0.2,
        temperature_ramp_rate: float | None = None,
    ) -> Generator[float, None, None]:
        """
        sweep the external field (magnetic/temperature).
        Note that this sweep is the "discrete" sweep, waiting at every point till stabilization

        Args:
            ext_type (Literal["temp","mag"]): the type of the external field
            min_value (float | str): the minimum value of the field
            max_value (float | str): the maximum value of the field
            step_value (float | str): the step of the field
            sweepmode (Literal["0-max-0","0--max-max-0","min-max", "manual"]): the mode of the field sweep
            sweep_table (tuple[float,...]): the table of the sweep values (only if sweepmode is "manual")
            field_ramp_rate (float): the rate of the field ramp (T/min)
            temperature_ramp_rate (float | None): the temperature ramp rate (K/min)
        """
        ext_type = {
            "T": "temp",
            "B": "mag",
            "Theta": "angle",
            "a": "angle",
        }.get(ext_type, ext_type)
        if ext_type == "temp":
            instr = self.instrs["itc"]
        elif ext_type == "mag":
            instr = self.instrs["ips"]
        elif ext_type == "angle":
            instr = self.instrs["rotator"]
        else:
            raise ValueError("ext_type not recognized")
        logger.info(f"DISCRETE sweeping mode: {sweepmode}")
        logger.info(f"INSTR: {instr}")
        if sweepmode == "0-max":
            raise ValueError("sweepmode not recognized")
        value_gen = self._sweep_sequence(
            sweepmode=sweepmode, min_value=min_value, max_value=max_value,
            step_value=step_value, sweep_table=sweep_table,
        )

        for value_i in value_gen:
            if ext_type == "temp":
                if temperature_ramp_rate is not None:
                    instr.ramp_to_temperature(value_i, wait=True, ramp_rate=temperature_ramp_rate)
                else:
                    instr.ramp_to_temperature(value_i, wait=True)
            elif ext_type == "mag":
                instr.ramp_to_field(value_i, rate=field_ramp_rate, wait=True)
            elif ext_type == "angle":
                instr.ramp_angle(value_i)
            yield value_i

    def sense_apply(
        self,
        sense_type: Literal[
            "volt", "curr", "temp", "mag", "V", "I", "T", "B", "H", "angle", "Theta"
        ],
        meter: str | Meter = None,
        *,
        if_during_vary=False,
        vary_criteria: Optional[int | float] = None,
        trigger: Optional[tuple[float, Callable] | float] = None,
        wait_before_vary: int = 7,
    ) -> Generator[float, None, None]:
        """
        sense the current using the source meter, initializations will be done for volt/curr meters
        Currently trigger only supports for temp/mag

        Args:
            sense_type (Literal["volt","curr", "temp","mag"]): the type of the sense
            meter ("str") (applicable only for volt or curr): the meter to be used, use "-0", "-1" to specify the meter if necessary
            if_during_vary (bool): whether the sense is bonded with a varying temp/field, this will limit the generator,
                and the sense will be stopped when the temp/field is stable (not available for meters and rotator)
            vary_criteria (int | float): the criteria (cache variance | no of steps) to judge if the temperature/angle is stable
            trigger (tuple[float, Callable] | float): only applicable when if_during_vary is True, determine the stopping point for varying process. If it's a float, then no trigger function will be applied. If it's a tuple, then the Callable function will be applied when the sense value is stable AND reach the trigger value, the function will be called. Before the trigger, the sense will not be stopped.
        Returns:
            float | tuple[float]: the sensed value (tuple for sr830 ac sense)
        """
        LEAST_TIME_AFTER_TRIGGER = 5 * wait_before_vary if sense_type == "temp" else wait_before_vary # s, used to avoid misjudging right after the trigger
        timer_from_trigger = BoundedCounter(0, min_val=0, max_val=LEAST_TIME_AFTER_TRIGGER) # s, used to avoid misjudging right after the trigger
        timer_before_vary = BoundedCounter(wait_before_vary, min_val=0, max_val=wait_before_vary) # s, used to avoid misjudging before the vary
        if not if_during_vary:
            if trigger is not None:
                logger.warning("trigger is not applicable when if_during_vary is False")
                trigger = None
        else:
            logger.validate(
                trigger is not None,
                "trigger must be provided when if_during_vary is True",
            )
            if isinstance(trigger, tuple):
                trigger_val, trigger_func = trigger
                if_trigger = False
            elif isinstance(trigger, float | int):
                trigger_val = trigger
                if_trigger = True
            else:
                raise ValueError("trigger must be a tuple or a float")

        sense_type = {
            "V": "volt",
            "I": "curr",
            "T": "temp",
            "B": "mag",
            "H": "mag",
            "Theta": "angle",
            "a": "angle",
        }.get(sense_type, sense_type)
        logger.info("Sense Type: %s", sense_type)

        if vary_criteria is not None:
            if vary_criteria < 1:
                logger.info(
                    "variance criteria is set to %s, only suitable for ITC",
                    vary_criteria,
                )
            else:
                logger.warning(
                    "step criteria is deprecated, please use variance criteria instead"
                )
                if sense_type != "angle":
                    vary_criteria = None

        if sense_type in ["volt", "curr"] and meter is not None:
            instr = self.extract_meter_info(meter)
            logger.info("Sense Meter/Instr: %s", instr.meter)
            while True:
                yield instr.sense_delay(type_str=sense_type)

        elif sense_type == "temp":
            instr = self.instrs["itc"]
            logger.info("Sense Meter/Instr: %s", instr)
            if not if_during_vary:
                while True:
                    yield instr.temperature
            else:
                if vary_criteria is not None:
                    instr.set_cache(var_crit=vary_criteria)
                    for _ in range(instr.cache.cache_length):
                        yield instr.temperature
                while (
                    instr.status == "VARYING"
                    or not if_trigger
                    or abs(instr.temperature - trigger_val) > 0.03
                    or timer_from_trigger.count_down()
                    or timer_before_vary.count_down()
                ):
                    yield instr.temperature
                    if (
                        not if_trigger
                        and (abs(trigger_val - instr.temperature) < 0.03)
                        and (instr.status == "HOLD")
                    ):
                        trigger_func()
                        if_trigger = True
                        timer_from_trigger.reset_to_max()
        elif sense_type == "mag":
            instr = self.instrs["ips"]
            logger.info("Sense Meter/Instr: %s", instr)
            if not if_during_vary:
                while True:
                    yield instr.field
            else:
                while (
                    instr.status == "TO SET"
                    or not if_trigger
                    #or abs(instr.field - trigger_val) > 0.01
                    or timer_from_trigger.count_down()
                    or timer_before_vary.count_down()
                ):
                    # only z field is considered
                    yield instr.field
                    if (
                        not if_trigger
                        and (abs(trigger_val - instr.field) < 0.01)
                        and (instr.status == "HOLD")
                    ):
                        trigger_func()
                        if_trigger = True
                        timer_from_trigger.reset_to_max()
        elif sense_type == "angle":
            instr = self.instrs["rotator"]
            logger.info("Sense Meter/Instr: %s", instr)
            if not if_during_vary:
                while True:
                    yield instr.curr_angle()
            else:
                ##TODO: add angle status and trigger
                timer_i = 0
                while timer_i < vary_criteria:
                    # only z field is considered
                    if abs(instr.curr_angle() - instr.angle_set) < 0.03:
                        timer_i += 1
                    else:
                        timer_i = 0
                    yield instr.curr_angle()

    @staticmethod
    def wait_until(getter: Callable[[], float], predicate: Callable[[float], bool], *,
                   timeout: float, interval: float = 0.1, consecutive: int = 1,
                   min_samples: int = 1) -> WaitResult:
        """Wait for consecutive passing readings; timeout raises, never retries output.

        A blocking instrument call must have its own I/O timeout. The deadline is
        checked after each getter as well as before starting another sample.
        """
        _validate_nonnegative(timeout, "timeout")
        _validate_nonnegative(interval, "interval")
        if timeout == 0 or consecutive < 1 or min_samples < 1 or not isinstance(consecutive, int) or not isinstance(min_samples, int):
            logger.raise_error("timeout and sample counts must be positive", ValueError, include_traceback=False)
        start = time.monotonic()  # Wait start on the monotonic clock
        count = samples = 0  # Consecutive successes and total readings, respectively
        while time.monotonic() - start < timeout:
            value = float(getter())  # Latest reading used to evaluate the condition
            if not math.isfinite(value):
                logger.raise_error("nonfinite reading while waiting", ValueError, include_traceback=False)
            samples += 1
            count = count + 1 if predicate(value) else 0
            elapsed = time.monotonic() - start  # Wait duration including getter execution
            if elapsed >= timeout:
                break
            if count >= consecutive and samples >= min_samples:
                return WaitResult(value, samples, elapsed)
            time.sleep(min(interval, timeout - elapsed))
        logger.raise_error(f"condition did not settle within {timeout} seconds ({samples} samples)", TimeoutError, include_traceback=False)

    @staticmethod
    def read_window(read: Callable[[], float], window: ReadWindow):
        """Yield (sample_id, elapsed_s, value) for any scalar measurement getter.

        Time starts at the first iteration and is sampled after each read finishes.
        This generator does not set outputs, create files or calculate derived data.
        An in-flight duration-mode read may finish past the deadline. Stability mode
        yields that final reading, then raises or stops cleanly (when
        window.on_timeout="stop") if its deadline has been exceeded.
        """
        read_start = time.monotonic()  # Start of this acquisition window
        criterion = StableReadings(window.atol, window.rtol)  # Fresh adjacent-reading comparison state
        passing = sample_id = 0  # Consecutive stable comparisons and zero-based sample index
        deadline = window.timeout_s if window.until_stable else window.duration_s  # Elapsed-time limit, or None
        while True:
            elapsed = time.monotonic() - read_start  # Time spent in this window so far
            if deadline is not None and elapsed >= deadline:
                if window.until_stable:
                    if window.on_timeout == "stop":
                        logger.warning(f"reading did not settle within {deadline} seconds; stopping window after {sample_id} samples")
                        break
                    logger.raise_error(f"reading did not settle within {deadline} seconds", TimeoutError, include_traceback=False)
                break
            value = float(read())  # Current scalar measurement
            now = time.monotonic()  # Timestamp after the read completes
            if not math.isfinite(value):
                logger.raise_error("nonfinite measurement reading", ValueError, include_traceback=False)
            yield sample_id, now - read_start, value
            sample_id += 1
            if window.until_stable:
                if now - read_start >= window.timeout_s:
                    if window.on_timeout == "stop":
                        logger.warning(f"reading did not settle within {window.timeout_s} seconds; stopping window after {sample_id} samples")
                        break
                    logger.raise_error("reading exceeded its stability deadline", TimeoutError, include_traceback=False)
                passing = passing + 1 if criterion(value) else 0
                if passing >= window.consecutive and sample_id >= window.min_samples:
                    break
            elif window.samples is not None and sample_id >= window.samples:
                break
            delay = window.interval_s  # Requested pause before the next read
            if deadline is not None:
                delay = min(delay, max(0, deadline - (time.monotonic() - read_start)))
            time.sleep(delay)

    def record_init(
        self,
        measure_mods: tuple[str],
        *var_tuple: float | str,
        manual_columns: Optional[list[str]] = None,
        extra_columns: Sequence[str] | None = None,
        return_df: bool = False,
        special_folder: str = "",
        measure_nickname: str = "",
        with_timer: bool = True,
        appendix_str: str = "",
        use_fast_writer: bool = True,
        buffer_size: int = 7,
        flush_interval: int = 14,
        file_path: str | Path | None = None,
        overwrite: bool = True,
        numeric_format: str = ".12f",
    ) -> tuple[SafePath, int, SafePath] | tuple[SafePath, int, pd.DataFrame, SafePath]:
        """
        initialize the record of the measurement and the csv file;
        Existing files are backed up and overwritten unless overwrite=False.

        Args:
            measure_mods (str): the full name of the measurement (put main source as the first source module term)
            var_tuple (tuple): the variables of the measurement, use "-h" to see the available options
            manual_columns (list[str]): manually appoint the columns (default to None, automatically generate columns)
            extra_columns (Sequence[str]): columns appended after automatic or manual record columns
            return_df (bool): if the final record dataframe will be returned (default not, and saved as a member)
            special_folder (str): the special folder to store the record file (last subfolder, parents[0])
            with_timer (bool): whether to contain time generator
            use_fast_writer (bool): use FastCSVWriter for better performance (default: True)
            buffer_size (int): number of records to buffer before writing (default: 50)
            flush_interval (int): number of records between disk syncs (default: 100)
            file_path: Explicit path for custom records; requires manual_columns and no modules.
            overwrite: If False, create exclusively and raise if the file exists.
            numeric_format: Fast writer numeric format; defaults to the legacy .12f.
        Returns:
            Path: the file path
            int: the number of columns of the record
        """
        if file_path is not None:
            if measure_mods or var_tuple or manual_columns is None:
                logger.raise_error("explicit file_path requires manual_columns and no measurement modules", ValueError, include_traceback=False)
            file_path = Path(file_path)
            tmp_plot_path = file_path.with_suffix(".png")
        else:
            file_path = self.get_filepath(
                measure_mods,
                *var_tuple,
                tmpfolder=special_folder,
                parent_folder=measure_nickname,
                appendix_str=appendix_str,
            )
            tmp_plot_path = self.get_filepath(
                measure_mods,
                *var_tuple,
                parent_folder=measure_nickname,
                tmpfolder=special_folder,
                plot=True,
                suffix=".png",
                appendix_str=appendix_str,
            )
        if manual_columns is not None:
            columns_lst = list(manual_columns)
        else:
            mainname_str, _, mod_detail_lst = FileOrganizer.name_fstr_gen(
                *measure_mods, require_detail=True
            )
            # combine the namestr
            pure_name_lst = list(mainname_str.replace("-", "").replace("_", ""))
            if len(pure_name_lst) != len(mod_detail_lst):
                logger.raise_error("length of modules doesn't correspond to detail list, check name_fstr_gen method for that", ValueError, include_traceback=False)

            columns_lst = ["time"] if with_timer else []
            for name, detail in zip(list(pure_name_lst), mod_detail_lst):
                if (
                    detail["source_sense"] == "source"
                    and detail["sweep_fix"] == "biased"
                ):
                    columns_lst += [f"{name}_ac_source", f"{name}_bias"]
                elif detail["source_sense"] == "source" and detail["ac_dc"] == "pulse":
                    columns_lst += [
                        f"{name}_pulse_bot", f"{name}_pulse_top", "pulse_width",
                        "pulse_frequency", "pulse_count",
                    ]
                elif detail["source_sense"] == "source":
                    columns_lst.append(f"{name}_source")
                elif (
                    detail["source_sense"] == "sense" and detail["ac_dc"] == "ac"
                ):  # note the "sense" is assumed here
                    columns_lst += ["X", "Y", "R", "Theta"]
                else:
                    columns_lst.append(name)

            columns_lst = rename_duplicates(columns_lst)

        if extra_columns is not None:
            columns_lst += list(extra_columns)

        data_df = pd.DataFrame(columns=columns_lst)
        
        # Agent recordings create and hold one exclusive handle. Reopening the
        # path for append would require consent to modify an existing file.
        if self._record_only:
            overwrite = False
            if self._csv_fast_writer is not None:
                raise RuntimeError("Finish the active Agent recording first")
        # Claim a new file before disturbing an existing recording. The exclusive
        # open is the authoritative check, including concurrent file creation.
        if not overwrite and file_path.exists():
            logger.raise_error(f"Recording file already exists: {file_path}", FileExistsError, include_traceback=False)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        if not overwrite and not self._record_only:
            try:
                with file_path.open("x", encoding="utf-8"):
                    pass
            except FileExistsError:
                logger.raise_error(f"Recording file already exists: {file_path}", FileExistsError)

        if self._csv_fast_writer is not None:
            self.record_finalize()
        if overwrite:
            if file_path.exists():
                logger.warning(f"{file_path} already exists, will be overwritten")
                bak_path = file_path.parent / f"{file_path.name}.bak"
                shutil.copy2(file_path, bak_path)
                logger.warning(f"{file_path} has been backed up to {bak_path}")
            with file_path.open("w", encoding="utf-8"):
                pass
        if measure_mods and not self._record_only:
            self.add_measurement(*measure_mods)
        logger.info(f"Filename is: {file_path.name}")

        # Initialize FastCSVWriter if enabled
        if use_fast_writer:
            # FastCSVWriter appends by design; record_init owns overwriting the file.
            
            # Create new fast writer (will be opened when first record is written)
            self._csv_fast_writer = FastCSVWriter(
                file_path,
                buffer_size=buffer_size,
                flush_interval=flush_interval,
                force_sync=True,  # Ensure non-volatile storage
                numeric_format=numeric_format,
                exclusive=self._record_only,
            )
            self._csv_fast_writer.write_rows(columns_lst)
        else:
            data_df.to_csv(
                file_path, sep=",", index=False, float_format="%.12f", mode="x" if self._record_only else "w"
            )
            self._csv_fast_writer = None
            self.df_cache = data_df
        
        if return_df:
            return file_path, len(columns_lst), data_df, tmp_plot_path
        return file_path, len(columns_lst), tmp_plot_path

    def record_update(
        self,
        file_path: SafePath,
        record_num: int,
        record_tuple: tuple[float],
        target_df: Optional[pd.DataFrame] = None,
        force_write: bool = False,
    ) -> None:
        """
        update the record of the measurement and also control the size of dataframe
        when the length of current_measure dataframe is larger than 7,

        Args:
            file_path (SafePath): the file path
            record_num (int): the number of columns of the record
            record_tuple (tuple): complete record, including time when enabled; length equals record_num
            target_df (pd.DataFrame): dataframe to be updated (default using the self.df_cache)
            force_write (bool): whether to force write the record
        """
        logger.validate(len(record_tuple) == record_num, "The number of columns does not match")
        if target_df is not None:
            target_df.loc[len(target_df)] = list(record_tuple)
        
        # Use FastCSVWriter if available (10-50x faster)
        if self._csv_fast_writer is not None:
            logger.validate(self._csv_fast_writer.file_path.samefile(file_path), "The file path does not match")
            self._csv_fast_writer.write_rows(record_tuple, force_flush=force_write)
            
        else:
            logger.validate(self.df_cache is not None, "The dataframe cache is not initialized")
            curr_df = self.df_cache
            length = len(curr_df)
            if (length % 7 == 0) or force_write:
                curr_df.to_csv(file_path, sep=",", index=False, float_format="%.12f")
    
    def record_finalize(self) -> None:
        """
        Finalize recording by flushing and closing the FastCSVWriter.
        Call this when measurement is complete to ensure all data is written.
        """
        if self._csv_fast_writer is not None:
            writer = self._csv_fast_writer
            try:
                # close() suppresses flush errors; expose them before closing.
                writer.flush(force=True)
            finally:
                try:
                    writer.__exit__(None, None, None)
                finally:
                    self._csv_fast_writer = None
            logger.info(f"Finalized CSV writing: {writer.get_record_count()} records written")

    @print_help_if_needed
    @guard_inputs
    def get_measure_dict(
        self,
        measure_mods: tuple[str],
        *var_tuple: float | str,
        wrapper_lst: list[Meter | SourceMeter] = None,
        compliance_lst: list[float | str],
        if_combine_gen: bool = True,
        sweep_tables: list[list[float | str, ...]]
        | tuple[tuple[float | str, ...]] = None,
        special_name: str = "",
        measure_nickname: str = "",
        with_timer: bool = True,
        no_start_vary: bool = False,
        ramp_intervals: list[float] | tuple[float] = None,
        vary_criteria: Optional[int | float] = None,
        field_ramp_rate: float = 0.2,
        temperature_ramp_rate: float | None = None,
        special_mea: Literal["normal", "delta"] = "normal",
        vary_loop: bool = False,
        continue_after_vary: bool = False,
        wait_before_vary: int = 7,
        source_wait: float = 0.05,
        manual_record_columns: Optional[list[str]] = None,
        extra_record_columns: Sequence[str] | None = None,
        appendix_str: str = "",
        allow_large_jump: bool = False,
    ) -> dict:
        """
        do the preset of measurements and return the generators, filepath and related info
        1. meter setup should be done before calling this method, they will be bound to generators
        2. the generators are listed in parallel, if there are more than one sweep,
            do manual Cartesian product using itertools.product(gen1,gen2) -> (gen1.1,gen2.all), (gen1.2,gen2.all)...
        3. about the varying of T/B, they will be ramped to the start value first, and then the start_vary functions
            will be returned, call the function to start the varying; and the generator for varying is a sense_apply
        4. no need to appoint sense for ext modules, they will be automatically sensed as long as the module is included

        sweep mode: for I,V-dc: "0-max-0", "0--max-max-0", "manual"
        sweep mode: for I,V-ac: "0-max-0", "0-max", "manual"
        sweep mode: for T,B: "0-max-0", "0--max-max-0", "min-max", "manual"

        Args:
            measure_mods (tuple[str]): the modules of measurement
            var_tuple (tuple): the variables of the measurement, use "-h" to see the variables' list
            wrapper_lst (list[Meter]): the list of the wrappers to be used (only for source and sense)
            compliance_lst (list[float]): the list of the compliance to be used (sources)
            if_combine_gen (bool): whether to combine the generators as a whole list generator,
                                if False, return the list of generators for further operations
                                (useful for combination of VARY and SWEEP)
            sweep_tables (list[list[float | str, ...]]): the list of the sweep tables for manual sweep,
                                the table will be fetched and used according to the order from left to right(0->1->2...)
                                For I_source_sweep_pulse, one table has five columns:
                                bottom current, top current, width, frequency, count.
                                Pass sweep_tables=[pulse_table], including for a DataFrame.
            special_name (str): the special name used for subfolder to avoid mixing under the same measurement name
            with_timer (bool): whether to contain time generator
            no_start_vary (bool): vary without starting from a fixed start
            ramp_intervals (list[float]): the intervals for ramping the source, used with care, note the correspondence
            vary_criteria (deprecated): the criteria (no of steps) to judge if the field/temperature is stable
            field_ramp_rate (float): the rate of the field ramp (T/min)
            temperature_ramp_rate (float | None): the temperature ramp rate for T_vary and T_sweep in K/min
                                None keeps the controller's existing non-limited ramp behavior
            special_mea (Literal["normal", "delta"]): whether to do the special measurement, "delta" means the delta current-reversal measurement
            vary_loop (bool): whether to loop the varying, if True, the varying will be looped
            continue_after_vary (bool): if True, run the vary once and keep reading real values after the endpoint until manually interrupted (cannot be combined with vary_loop=True; if paired with a finite sweep, the finite sweep still ends the run when exhausted)
            wait_before_vary (int): the wait time before varying
            source_wait (float): the wait time after source changes
            manual_record_columns (list[str]): the columns to be manually recorded, used for special measurement
            extra_record_columns (Sequence[str]): columns appended after automatic or manual record columns

        Returns:
            dict: a dictionary containing the list of generators, dataframe csv filepath and record number
                keys: "gen_lst"(combined list generator), "swp_idx" (indexes for sweeping generator, not including vary),
                "file_path"(csv file), "record_num"(total columns, including time when enabled),
                "tmp_vary", "mag_vary", "angle_vary"
                (the function used to begin the varying of T/B/Theta,
                    e.g. start magnetic field varying by calling mag_vary(),
                    add reverse=True to reverse the varying direction, used to do circular varying)
        """
        if continue_after_vary and vary_loop:
            logger.raise_error(
                "continue_after_vary cannot be combined with vary_loop",
                ValueError,
                include_traceback=False,
            )

        if special_mea == "delta":
            logger.info(
                "use instance.instrs['6221'][0].delta_setup(**kwargs) to set customized parameters if needed AFTER this method"
            )
            logger.info(
                "delta measurement should use a fixed current, make sure the 6221 source is fixed"
            )

        if sweep_tables is not None:
            if isinstance(sweep_tables, list):
                if isinstance(sweep_tables[0], list):
                    pass
                elif isinstance(sweep_tables[0], pd.DataFrame):
                    sweep_tables = [i.values.tolist() for i in sweep_tables]
                elif isinstance(sweep_tables[0], np.ndarray):
                    sweep_tables = [i.tolist() for i in sweep_tables]
                elif isinstance(sweep_tables[0], tuple):
                    sweep_tables = [list(i) for i in sweep_tables]
                elif sweep_tables[0] is None:
                    sweep_tables = None
                else:
                    raise TypeError("unsupported sweep_tables type")
            elif isinstance(sweep_tables, tuple):
                return self.get_measure_dict(
                    measure_mods,
                    *var_tuple,
                    wrapper_lst=wrapper_lst,
                    compliance_lst=compliance_lst,
                    if_combine_gen=if_combine_gen,
                    sweep_tables=list(sweep_tables),
                    special_name=special_name,
                    with_timer=with_timer,
                    no_start_vary=no_start_vary,
                    ramp_intervals=ramp_intervals,
                    vary_criteria=vary_criteria,
                    field_ramp_rate=field_ramp_rate,
                    temperature_ramp_rate=temperature_ramp_rate,
                    special_mea=special_mea,
                    vary_loop=vary_loop,
                    continue_after_vary=continue_after_vary,
                    measure_nickname=measure_nickname,
                    wait_before_vary=wait_before_vary,
                    source_wait=source_wait,
                    manual_record_columns=manual_record_columns,
                    extra_record_columns=extra_record_columns,
                    appendix_str=appendix_str,
                    allow_large_jump=allow_large_jump,
                )
            elif isinstance(sweep_tables, np.ndarray):
                return self.get_measure_dict(
                    measure_mods,
                    *var_tuple,
                    wrapper_lst=wrapper_lst,
                    compliance_lst=compliance_lst,
                    if_combine_gen=if_combine_gen,
                    sweep_tables=sweep_tables.tolist(),
                    special_name=special_name,
                    with_timer=with_timer,
                    no_start_vary=no_start_vary,
                    ramp_intervals=ramp_intervals,
                    vary_criteria=vary_criteria,
                    field_ramp_rate=field_ramp_rate,
                    temperature_ramp_rate=temperature_ramp_rate,
                    special_mea=special_mea,
                    vary_loop=vary_loop,
                    continue_after_vary=continue_after_vary,
                    measure_nickname=measure_nickname,
                    wait_before_vary=wait_before_vary,
                    source_wait=source_wait,
                    manual_record_columns=manual_record_columns,
                    extra_record_columns=extra_record_columns,
                    appendix_str=appendix_str,
                    allow_large_jump=allow_large_jump,
                )
            else:
                raise TypeError("unsupported sweep_tables type")

        if ramp_intervals is not None:
            ramp_intervals = list(ramp_intervals)
        src_lst, sense_lst, oth_lst = self.extract_info_mods(measure_mods, *var_tuple)
        assert len(src_lst) + len(sense_lst) == len(wrapper_lst), (
            "The number of modules and meters should be the same"
        )
        assert len(src_lst) == len(compliance_lst), (
            "The number of sources and compliance should be the same"
        )

        # init record dataframe
        file_path, record_num, record_plot_path = self.record_init(
            measure_mods,
            *var_tuple,
            special_folder=special_name,
            measure_nickname=measure_nickname,
            manual_columns=manual_record_columns,
            extra_columns=extra_record_columns,
            with_timer=with_timer,
            appendix_str=appendix_str,
        )
        rec_lst = [time_generator()] if with_timer else []

        # =============assemble the record generators into one list==============
        # note multiple sweeps result in multidimensional mapping
        sweep_idx = []
        record_col_idx = 1 if with_timer else 0
        vary_mod = []  # T, B, angle
        # source part
        mod_i: Literal["I", "V"]
        for idx, src_mod in enumerate(src_lst):

            if src_mod["I"]["sweep_fix"] is not None:
                mod_i = "I"
            elif src_mod["V"]["sweep_fix"] is not None:
                mod_i = "V"
            else:
                raise ValueError(f"No source is specified for source {idx}")

            if src_mod[mod_i]["ac_dc"] == "pulse":
                if not isinstance(wrapper_lst[idx], Wrapper6221) or mod_i != "I":
                    logger.raise_error("current pulse requires a 6221 current source wrapper", ValueError)
                if special_mea != "normal":
                    logger.raise_error("pulse source cannot be combined with special_mea", ValueError)
                pulse = src_mod[mod_i]
                pulse_kwargs = dict(
                    pulse_width=pulse["pulse_width"], pulse_count=pulse["pulse_count"],
                    freq=pulse["freq"], compliance=compliance_lst[idx],
                )
                if pulse["sweep_fix"] == "fixed":
                    rec_lst.append(self.source_fixpulse_apply(
                        mod_i, wrapper_lst[idx], bot_value=pulse["bot_value"],
                        top_value=pulse["top_value"], **pulse_kwargs,
                    ))
                elif pulse["sweep_fix"] == "sweep":
                    if pulse["mode"] == "manual" and not sweep_tables:
                        logger.raise_error("manual pulse sweep requires a five-column sweep table", ValueError)
                    rec_lst.append(self.source_sweeppulse_apply(
                        mod_i, wrapper_lst[idx], top_min=pulse["top_min"],
                        top_max=pulse["top_max"], step_value=pulse["step"],
                        sweepmode=pulse["mode"],
                        sweep_table=sweep_tables.pop(0) if pulse["mode"] == "manual" else None,
                        **pulse_kwargs,
                    ))
                    # The swept top current is the second of the five pulse columns.
                    sweep_idx.append(record_col_idx + 1)
                else:
                    raise ValueError("unsupported pulse source mode")
                record_col_idx += 5
                continue

            if isinstance(wrapper_lst[idx], Wrapper6221):
                wrapper_lst[idx].setup(
                    function="source", mea_mode=special_mea
                )  # here assume only one 6221
            else:
                meter = wrapper_lst[idx]
                mode = {"ac_dc": src_mod[mod_i]["ac_dc"]} if isinstance(meter, SimMeter) else {}
                meter.setup(function="source", source_type=mod_i, **mode)

            if src_mod[mod_i]["sweep_fix"] == "fixed":
                if ramp_intervals is not None:
                    interval = ramp_intervals.pop(0)
                else:
                    interval = None
                rec_lst.append(self.source_fixed_apply(
                    mod_i,
                    src_mod[mod_i]["fix"],
                    meter=wrapper_lst[idx],
                    compliance=compliance_lst[idx],
                    freq=src_mod[mod_i]["freq"],
                    source_wait=source_wait,
                    ramp_interval=interval,
                ))
                record_col_idx += 1
            elif src_mod[mod_i]["sweep_fix"] == "sweep":
                if src_mod[mod_i]["mode"] == "manual":
                    sweep_table = sweep_tables.pop(0)
                else:
                    sweep_table = None
                rec_lst.append(
                    self.source_sweep_apply(
                        mod_i,
                        src_mod[mod_i]["ac_dc"],
                        wrapper_lst[idx],
                        max_value=src_mod[mod_i]["max"],
                        step_value=src_mod[mod_i]["step"],
                        compliance=compliance_lst[idx],
                        freq=src_mod[mod_i]["freq"],
                        sweepmode=src_mod[mod_i]["mode"],
                        sweep_table=sweep_table,
                        source_wait=source_wait,
                        allow_large_jump=allow_large_jump,
                    )
                )
                sweep_idx.append(record_col_idx)
                record_col_idx += 1
            elif src_mod[mod_i]["sweep_fix"] == "biased":
                if src_mod[mod_i]["mode"] == "manual":
                    sweep_table = sweep_tables.pop(0)
                else:
                    sweep_table = None
                rec_lst.append(
                    self.source_biased_apply(
                        mod_i,
                        src_mod[mod_i]["fix"],
                        wrapper_lst[idx],
                        max_value=src_mod[mod_i]["max"],
                        step_value=src_mod[mod_i]["step"],
                        compliance=compliance_lst[idx],
                        freq=src_mod[mod_i]["freq"],
                        sweepmode=src_mod[mod_i]["mode"],
                        sweep_table=sweep_table,
                        source_wait=source_wait,
                        allow_large_jump=allow_large_jump,
                    )
                )
                sweep_idx.append(record_col_idx + 1)
                record_col_idx += 2
        # sense part
        for idx, sense_mod in enumerate(sense_lst):
            if isinstance(wrapper_lst[idx + len(src_lst)], WrapperSR830) and sense_mod["type"] == "curr":
                wrapper_lst[idx + len(src_lst)].setup(
                    function="sense",
                    input_config="I (1 MOhm)",
                    input_grounding="Ground",
                )
            else:
                sense_type = sense_mod["type"].replace("I", "curr").replace("V", "volt")
                meter = wrapper_lst[idx + len(src_lst)]
                mode = {"ac_dc": sense_mod["ac_dc"]} if isinstance(meter, SimMeter) else {}
                meter.setup(function="sense", sense_type=sense_type, **mode)

            rec_lst.append(
                self.sense_apply(sense_mod["type"], wrapper_lst[idx + len(src_lst)])
            )
            record_col_idx += 4 if sense_mod["ac_dc"] == "ac" else 1
        # others part
        for idx, oth_mod in enumerate(oth_lst):
            if oth_mod["sweep_fix"] == "fixed":
                if oth_mod["name"] == "T":
                    self.instrs["itc"].ramp_to_temperature(oth_mod["fix"], wait=True)
                elif oth_mod["name"] == "B":
                    self.instrs["ips"].ramp_to_field(
                        oth_mod["fix"], rate=field_ramp_rate, wait=True
                    )
                elif oth_mod["name"] == "a":
                    self.instrs["rotator"].ramp_angle(oth_mod["fix"], wait=True)
                rec_lst.append(self.sense_apply(oth_mod["name"]))
                record_col_idx += 1
            elif oth_mod["sweep_fix"] == "vary":
                if oth_mod["name"] == "T":
                    vary_mod.append("T")
                    vary_bound_T = (oth_mod["start"], oth_mod["stop"])
                    if not no_start_vary:
                        self.instrs["itc"].ramp_to_temperature(
                            oth_mod["start"],
                            wait=True,
                            ramp_rate=temperature_ramp_rate,
                        )

                        def temp_vary(reverse: bool = False, oth_mod=oth_mod):
                            target = oth_mod["start"] if reverse else oth_mod["stop"]
                            ini = oth_mod["stop"] if reverse else oth_mod["start"]
                            while abs(self.instrs["itc"].temperature - ini) > 0.1:
                                self.instrs["itc"].ramp_to_temperature(
                                    ini,
                                    wait=True,
                                    ramp_rate=temperature_ramp_rate,
                                )
                            self.instrs["itc"].ramp_to_temperature(
                                target,
                                wait=False,
                                ramp_rate=temperature_ramp_rate,
                            )

                    # define a function instead of directly calling the ramp_to_temperature method
                    # to avoid possible interruption or delay
                    else:
                        def temp_vary(reverse: bool = False, oth_mod=oth_mod):
                            target = oth_mod["start"] if reverse else oth_mod["stop"]
                            self.instrs["itc"].ramp_to_temperature(
                                target,
                                wait=False,
                                ramp_rate=temperature_ramp_rate,
                            )

                    if vary_loop:
                        trigger_tuple = (
                            oth_mod["stop"],
                            partial(temp_vary, reverse=True),
                        )
                    else:
                        trigger_tuple = oth_mod["stop"]

                elif oth_mod["name"] == "B":
                    vary_mod.append("B")
                    self.instrs["ips"].ramp_to_field(
                        oth_mod["start"], rate=field_ramp_rate, wait=True
                    )
                    vary_bound_B = (oth_mod["start"], oth_mod["stop"])

                    def mag_vary(reverse: bool = False, oth_mod=oth_mod):
                        target = oth_mod["start"] if reverse else oth_mod["stop"]
                        ini = oth_mod["stop"] if reverse else oth_mod["start"]
                        while abs(float(self.instrs["ips"].field) - ini) > 0.01:
                            self.instrs["ips"].ramp_to_field(
                                ini, rate=field_ramp_rate, wait=True
                            )
                        self.instrs["ips"].ramp_to_field(
                            target, rate=field_ramp_rate, wait=False
                        )

                    if vary_loop:
                        trigger_tuple = (
                            oth_mod["stop"],
                            partial(mag_vary, reverse=True),
                        )
                    else:
                        trigger_tuple = oth_mod["stop"]

                elif oth_mod["name"] == "a":
                    vary_mod.append("a")
                    self.instrs["rotator"].ramp_angle(oth_mod["start"], wait=True)
                    vary_bound_Theta = (oth_mod["start"], oth_mod["stop"])

                    def angle_vary(reverse: bool = False, oth_mod=oth_mod):
                        target = oth_mod["start"] if reverse else oth_mod["stop"]
                        ini = oth_mod["stop"] if reverse else oth_mod["start"]
                        while abs(self.instrs["rotator"].curr_angle() - ini) > 0.3:
                            self.instrs["rotator"].ramp_angle(ini, wait=True)
                        self.instrs["rotator"].ramp_angle(target, wait=False)

                    if vary_loop:
                        trigger_tuple = (
                            oth_mod["stop"],
                            partial(angle_vary, reverse=True),
                        )
                    else:
                        trigger_tuple = oth_mod["stop"]

                else:
                    raise ValueError("Vary module not recognized")

                if continue_after_vary:
                    rec_lst.append(
                        self.sense_apply(
                            oth_mod["name"],
                            if_during_vary=False,
                        )
                    )
                else:
                    rec_lst.append(
                        self.sense_apply(
                            oth_mod["name"],
                            if_during_vary=True,
                            vary_criteria=vary_criteria,
                            trigger=trigger_tuple,
                            wait_before_vary=wait_before_vary,
                        )
                    )
                record_col_idx += 1
            elif oth_mod["sweep_fix"] == "sweep":
                if oth_mod["mode"] == "manual":
                    sweep_table = sweep_tables.pop(0)
                else:
                    sweep_table = None
                rec_lst.append(
                    self.ext_sweep_apply(
                        oth_mod["name"],
                        min_value=oth_mod["start"],
                        max_value=oth_mod["stop"],
                        step_value=oth_mod["step"],
                        sweepmode=oth_mod["mode"],
                        sweep_table=sweep_table,
                        field_ramp_rate=field_ramp_rate,
                        temperature_ramp_rate=temperature_ramp_rate,
                    )
                )
                sweep_idx.append(record_col_idx)
                record_col_idx += 1
        if if_combine_gen:
            total_gen = combined_generator_list(rec_lst)
        else:
            total_gen = rec_lst

        return {
            "gen_lst": total_gen,
            "swp_idx": sweep_idx,
            "file_path": file_path,
            "plot_record_path": record_plot_path,
            "record_num": record_num,
            "vary_mod": vary_mod,
            "tmp_vary": None
            if "T" not in vary_mod
            else (
                temp_vary,
                lambda: self.instrs["itc"].temperature,
                lambda: self.instrs["itc"].temperature_set,
                vary_bound_T,
            ),
            "mag_vary": None
            if "B" not in vary_mod
            else (
                mag_vary,
                lambda: self.instrs["ips"].field,
                lambda: self.instrs["ips"].field_set,
                vary_bound_B,
            ),
            "angle_vary": None
            if "a" not in vary_mod
            else (
                angle_vary,
                self.instrs["rotator"].curr_angle,
                lambda: self.instrs["rotator"].angle_set,
                vary_bound_Theta,
            ),
        }

    @guard_inputs
    def watch_sense(
        self,
        sense_mods: tuple[str],
        time_len: Optional[int] = None,
        time_step: int = 1,
        filename: str | SafePath = "tmp",
        wrapper_lst: list[Meter] = None,
    ) -> tuple[SafePath, int, Generator[tuple[float], None, None], list[str]]:
        """
        watch the sense values with time and record them into the csv file
        this function is basically a special case of get_measure_dict method
        with only sense modules and no other modules

        Args:
            sense_mods (tuple[str]): targeting modules (only main str needed,
                like T / temp, B / mag, V / volt, I / curr)
            time_len (int (s) | None): the time length of the measurement (None = Inf)
            time_step (int(s)): the time step of the measurement, default to 1s
            filename (str): the filename of the csv file (parent path will be project / watch)
            wrapper_lst (list[Meter]): the list of the wrappers to be used
        """
        # only need the main name of the sense module
        logger.validate(time_step > 0, "time_step must be positive")
        if time_len is not None:
            logger.validate(time_len > 0, "time_len must be positive")
        sense_mods = [
            sense_mods[i].split("_")[0].split("-")[0] for i in range(len(sense_mods))
        ]
        file_path = self.proj_path / "watch" / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        rec_lst = [time_generator()]
        cols = ["time"]
        for sense_mod in sense_mods:
            sense_mod = (
                sense_mod.replace("T", "temp")
                .replace("B", "mag")
                .replace("H", "mag")
                .replace("Theta", "angle")
            )
            if sense_mod not in ["mag", "temp", "angle"]:
                rec_lst.append(
                    self.sense_apply(sense_mod, tmp_wrapper := wrapper_lst.pop(0))
                )
            else:
                rec_lst.append(self.sense_apply(sense_mod))

            if sense_mod == "V" and isinstance(tmp_wrapper, WrapperSR830):
                cols += ["X", "Y", "R", "Theta"]
            else:
                cols.append(sense_mod)

        cols = rename_duplicates(cols)
        total_gen = combined_generator_list(rec_lst)

        self.df_cache = pd.DataFrame(columns=cols)
        self.df_cache.to_csv(
            file_path, sep=",", index=False, float_format="%.12f"
        )

        return file_path, len(cols), total_gen, cols

    def extract_meter_info(self, meter: str | Meter) -> Meter | SourceMeter:
        """
        convert the meter name to the meter object and print the name of object
        (directly return it if it is already a meter object)
        """
        if isinstance(meter, str):
            if len(meter.split("-")) == 1:
                instr = self.instrs[meter][0]
            elif len(meter_tuple := meter.split("-")) == 2:
                instr = self.instrs[meter_tuple[0]][int(meter_tuple[1])]
            else:
                raise ValueError("meter name is not in the correct format")
        elif isinstance(meter, Meter):
            instr = meter
        else:
            raise ValueError("meter name not recognized")
        return instr

    @staticmethod
    def _validate_source_limits(limits: ArrayLike) -> NDArray[np.float64]:
        """Normalize the two physical channels' (low, high) bounds in one place."""
        bounds = np.asarray(limits, dtype=float)
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            logger.raise_error("limits must contain two finite ordered (low, high) pairs", ValueError, include_traceback=False)
        return bounds

    @staticmethod
    def coordinate_transform(
        x: ArrayLike, y: ArrayLike, *, matrix: ArrayLike,
        offset: ArrayLike = (0., 0.), inverse: bool = False, limits: ArrayLike | None = None,
    ) -> tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Broadcast an explicit two-coordinate affine calibration.

        Forward: outputs = matrix @ [x, y] + offset. Inverse returns the input
        coordinates. limits, when supplied, always constrain the physical output
        channels. No implicit units, clipping, instrument access or coefficients.
        matrix has shape (2, 2), offset (2,), and limits (2, 2). Scalar inputs
        return two floats; array inputs return two arrays of the broadcast shape.
        """
        matrix, offset = np.asarray(matrix, dtype=float), np.asarray(offset, dtype=float)
        if (matrix.shape != (2, 2) or offset.shape != (2,)
                or not np.isfinite(matrix).all() or not np.isfinite(offset).all()):
            logger.raise_error("matrix and offset must be finite with shapes (2, 2) and (2,)", ValueError, include_traceback=False)
        # Validate reversibility for both directions of the same calibration.
        inverse_matrix = np.linalg.inv(matrix)
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        values = np.stack((x, y), axis=-1)
        if not np.isfinite(values).all():
            logger.raise_error("coordinates must be finite", ValueError, include_traceback=False)
        result = ((values - offset) @ inverse_matrix.T if inverse else values @ matrix.T + offset)
        if not np.isfinite(result).all():
            logger.raise_error("coordinate transform produced nonfinite values", ValueError, include_traceback=False)
        physical = values if inverse else result
        if limits is not None:
            bounds = MeasureManager._validate_source_limits(limits)
            if np.any((physical < bounds[:, 0]) | (physical > bounds[:, 1])):
                logger.raise_error("coordinates exceed source limits", ValueError, include_traceback=False)
        if result.ndim == 1:
            return float(result[0]), float(result[1])
        return result[..., 0], result[..., 1]

    @staticmethod
    def create_scan_plan(
        x: ArrayLike, y: ArrayLike, *, matrix: ArrayLike = ((1., 0.), (0., 1.)),
        offset: ArrayLike = (0., 0.), limits: ArrayLike | None = None,
        mode: Literal["forward", "roundtrip"] = "roundtrip", repeats: int = 1,
        start: Literal["low", "high"] = "low", out_of_bounds: Literal["raise", "omit"] = "raise",
        source_names: tuple[str, str] = ("V_top", "V_bottom"),
    ) -> ScanPlan:
        """Plan a constrained two-source scan, without configuring instruments.

        y is the slow axis, x the fast axis. roundtrip samples the far turning
        point once, on the outgoing branch. Each subsequent row/cycle has its
        own scan_id. Explicit omission reports skipped rows and excluded cells.
        """
        grid = GridData(x, y)
        if mode not in {"forward", "roundtrip"} or start not in {"low", "high"}:
            logger.raise_error("mode must be forward/roundtrip and start low/high", ValueError, include_traceback=False)
        if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
            logger.raise_error("repeats must be a positive integer", ValueError, include_traceback=False)
        if out_of_bounds not in {"raise", "omit"}:
            logger.raise_error("out_of_bounds must be raise or omit", ValueError, include_traceback=False)
        columns = ("point_id", "cycle_id", "scan_id", "ix", "iy", "x", "y", "direction")
        if (len(source_names) != 2 or len(set(source_names)) != 2
                or any(not isinstance(n, str) or not n or n in columns for n in source_names)):
            logger.raise_error("source_names must be two unique names distinct from scan columns", ValueError, include_traceback=False)
        xx, yy = np.meshgrid(grid.x, grid.y)
        a, b = MeasureManager.coordinate_transform(xx, yy, matrix=matrix, offset=offset)
        physical = np.stack((a, b), axis=-1)
        valid = np.ones(grid.shape, dtype=bool)
        bounds = None
        if limits is not None:
            bounds = MeasureManager._validate_source_limits(limits)
            valid = np.all((physical >= bounds[:, 0]) & (physical <= bounds[:, 1]), axis=-1)
            if not valid.all() and out_of_bounds == "raise":
                logger.raise_error("scan contains setpoints outside source limits; choose omit explicitly", ValueError, include_traceback=False)
        minimum = 2 if mode == "roundtrip" else 1
        skipped_rows = np.flatnonzero(valid.sum(axis=1) < minimum)
        if len(skipped_rows) and out_of_bounds == "raise":
            logger.raise_error("scan rows contain too few points for the requested mode", ValueError, include_traceback=False)
        valid[skipped_rows] = False
        if not valid.any():
            logger.raise_error("no scan points remain", ValueError, include_traceback=False)
        records, scan_id = [], 0
        for cycle_id in range(repeats):
            for iy in range(len(grid.y)):
                indices = np.flatnonzero(valid[iy])
                if not len(indices):
                    continue
                order = indices[np.argsort(grid.x[indices])]
                if start == "high":
                    order = order[::-1]
                direction = 1 if start == "low" else -1
                path = [(ix, direction) for ix in order]
                if mode == "roundtrip":
                    # The far turning point belongs to the outgoing branch only;
                    # reversing from the penultimate point avoids a duplicate read.
                    path += [(ix, -direction) for ix in order[-2::-1]]
                for ix, branch in path:
                    records.append((len(records), cycle_id, scan_id, ix, iy,
                                    grid.x[ix], grid.y[iy], branch, a[iy, ix], b[iy, ix]))
                scan_id += 1
        # Keep planning parameters and excluded cells available for inspection,
        # independently of the acquisition/recording pipeline.
        metadata = dict(x=grid.x.tolist(), y=grid.y.tolist(), matrix=np.asarray(matrix, dtype=float).tolist(),
                        offset=np.asarray(offset, dtype=float).tolist(), limits=None if bounds is None else bounds.tolist(),
                        mode=mode, repeats=int(repeats), start=start,
                        source_names=list(source_names), skipped_rows=skipped_rows.tolist(),
                        valid=valid.tolist(), planned_points=len(records))
        return ScanPlan(grid.x, grid.y, valid, pd.DataFrame(records, columns=(*columns, *source_names)),
                        tuple(source_names), metadata)

    @staticmethod
    def create_mapping(
        *lists: Sequence[float | str], idxs: Sequence[int] = None
    ) -> tuple[tuple[float | str, ...]]:
        """
        create the mapping of the lists, return the tuple of the mapping
        e.g.: create_mapping([1,2],[4,6], idx=(0,1)) runs mapping effectively ((1,4),(1,6),(2,4),(2,6)) (this is the final effect, not the returned value)

        Args:
            lists (Sequence): the lists to be mapped
            idxs (Sequence): (from 0) the indexes of the lists (the first index corresponds to the first list)
        Return:
            A transposed version convenient for appointing to meters,
            (e.g. [1,2]x[3,4]-->((1,1,2,2),(3,4,3,4)) 
        """
        if idxs is None:
            rearrange_lsts = lists
        else:
            rearrange_lsts = [[]] * len(lists)
            for n, idx in enumerate(idxs):
                rearrange_lsts[idx] = lists[n]
        mat = product(*rearrange_lsts)
        mat_cols = tuple(zip(*mat))
        if idxs is not None:
            restore_lsts = tuple([mat_cols[i] for i in idxs])
        else:
            restore_lsts = mat_cols
        return restore_lsts

    @staticmethod
    def get_visa_resources() -> tuple[str, ...]:
        """
        return a list of visa resources
        """
        return pyvisa.ResourceManager().list_resources()

    @staticmethod
    def write_header(file_path: SafePath, header: str) -> None:
        """
        write the header to the file

        Args:
            file_path (str): the file path
            header (str): the header to write
        """
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(header)

    @staticmethod
    def sweep_values(
        start_value: float,
        end_value: float,
        step: float,
        mode: Literal[
            "start-end", "start-end-start", "0-start-end-0", "0-start-end-start-0"
        ],
    ) -> Generator[float, None, None]:
        """
        generate sweeping sequence according to the mode
        NOTE: the values at ends will be repeated
        """
        if mode == "start-end":
            yield from gen_seq(start_value, end_value, step)
        elif mode == "start-end-start":
            yield from gen_seq(start_value, end_value, step)
            yield from gen_seq(end_value, start_value, -step)
        elif mode == "0-start-end-0":
            yield from gen_seq(0, start_value, step)
            yield from gen_seq(start_value, end_value, step)
            yield from gen_seq(end_value, 0, -step)

        elif mode == "0-start-end-start-0":
            yield from gen_seq(0, start_value, step)
            yield from gen_seq(start_value, end_value, step)
            yield from gen_seq(end_value, start_value, -step)
            yield from gen_seq(start_value, 0, -step)

    @staticmethod
    def resolve_sweep_values(
        *,
        sweepmode: Literal[
            "0-max-0", "0--max-max-0", "0-max--max-max-0", "0-max", "min-max", "manual"
        ],
        max_value: float | str | None = None,
        step_value: float | str | None = None,
        min_value: float | str | None = None,
        sweep_table: Sequence[float | str] | None = None,
    ) -> list[float]:
        """Expand a sweep mode and parameters into a concrete list of finite SI floats."""
        return list(MeasureManager._sweep_sequence(
            sweepmode=sweepmode, min_value=min_value, max_value=max_value,
            step_value=step_value, sweep_table=sweep_table,
        ))

    @staticmethod
    def _sweep_sequence(
        *, sweepmode: str, max_value: float | str | None, step_value: float | str | None,
        min_value: float | str | None = None, sweep_table: Sequence[float | str] | None = None,
    ) -> list[float] | Generator[float, None, None]:
        """Validate inputs eagerly, keeping calculated sweeps lazy."""
        if sweepmode == "manual":
            if sweep_table is None or len(sweep_table) == 0:
                logger.raise_error(
                    "manual sweep requires a nonempty sweep_table",
                    ValueError,
                    include_traceback=False,
                )
            values = [float(v) for v in convert_unit(list(sweep_table), "")[0]]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("sweep values must be finite")
            return values
        if max_value is None or step_value is None:
            raise ValueError("non-manual sweep requires max_value and step_value")
        maximum = float(convert_unit(max_value, "")[0])
        step = float(convert_unit(step_value, "")[0])
        if not math.isfinite(maximum):
            raise ValueError("max_value must be finite")
        if not math.isfinite(step) or step == 0:
            raise ValueError("step_value must be finite and nonzero")
        if sweepmode == "0-max-0":
            return MeasureManager.sweep_values(0.0, maximum, step, mode="start-end-start")
        if sweepmode == "0--max-max-0":
            return MeasureManager.sweep_values(-maximum, maximum, step, mode="0-start-end-0")
        if sweepmode == "0-max--max-max-0":
            return MeasureManager.sweep_values(maximum, -maximum, step, mode="0-start-end-start-0")
        if sweepmode == "0-max":
            return MeasureManager.sweep_values(0.0, maximum, step, mode="start-end")
        if sweepmode == "min-max":
            if min_value is None:
                raise ValueError("min-max sweep requires min_value")
            minimum = float(convert_unit(min_value, "")[0])
            if not math.isfinite(minimum):
                raise ValueError("min_value must be finite")
            return MeasureManager.sweep_values(minimum, maximum, step, mode="start-end")
        raise ValueError(f"sweepmode {sweepmode!r} not recognized")

    @staticmethod
    def extract_info_mods(
        measure_mods: tuple[str], *var_tuple: float | str
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """
        Extract the information from the measure_mods and var_tuple
        """
        main_mods, f_str, mod_detail_lst = FileOrganizer.name_fstr_gen(
            *measure_mods, require_detail=True
        )

        # ================= 1. Load parameters from name str and var_tuple =================
        # this step can be manually done by the user
        def find_positions(lst: list[str], search_term: str) -> int:
            """
            Find positions of elements in the list that contain the search term as a substring.

            Args:
                lst (list[str]): The list to search.
                search_term (str): The term to search for.

            Returns:
                list[int]: The list of positions where the search term is found.
            """
            return [i for i, element in enumerate(lst) if search_term in element][0]

        src_no, sense_no, oth_no = list(map(len, main_mods.split("-")))
        mods_lst = list(main_mods.replace("-", "").replace("_", ""))
        source_dict = {
            "I": {
                "sweep_fix": None,
                "ac_dc": None,
                "fix": None,
                "max": None,
                "step": None,
                "mode": None,
                "freq": None,
            },
            "V": {
                "sweep_fix": None,
                "ac_dc": None,
                "fix": None,
                "max": None,
                "step": None,
                "mode": None,
                "freq": None,
            },
        }
        sense_dict = {"type": None, "ac_dc": None}
        other_dict = {
            "name": None,
            "sweep_fix": None,
            "fix": None,
            "start": None,
            "stop": None,
            "step": None,
            "mode": None,
        }
        src_lst = [copy.deepcopy(source_dict) for _ in range(src_no)]
        sense_lst = [copy.deepcopy(sense_dict) for _ in range(sense_no)]
        other_lst = [copy.deepcopy(other_dict) for _ in range(oth_no)]
        # the index to retrieve the variables from var_tuple
        index_vars = 0
        for idx, (mod, detail) in enumerate(zip(mods_lst, mod_detail_lst)):
            if idx < src_no:
                vars_lst = re.findall(
                    r"{(\w+)}",
                    MeasureManager.measure_types_json[mod]["source"][
                        detail["sweep_fix"]
                    ][detail["ac_dc"]],
                )
                if detail["ac_dc"] == "pulse":
                    values = dict(zip(vars_lst, var_tuple[index_vars:index_vars + len(vars_lst)]))
                    pulse = src_lst[idx][mod]
                    pulse.update(
                        ac_dc="pulse", sweep_fix=detail["sweep_fix"],
                        pulse_width=values["twidth"], pulse_count=values["count"],
                        freq=values["freq"],
                    )
                    if detail["sweep_fix"] == "fixed":
                        pulse.update(bot_value=values["boti"], top_value=values["topi"])
                    elif detail["sweep_fix"] == "sweep":
                        pulse.update(top_min=values["topmini"], top_max=values["topmaxi"],
                                     step=values["stepi"], mode=values["swpmode"])
                    index_vars += len(vars_lst)
                    continue
                length = len(vars_lst)
                src_lst[idx][mod]["ac_dc"] = detail["ac_dc"]
                src_lst[idx][mod]["sweep_fix"] = detail["sweep_fix"]
                if detail["ac_dc"] == "ac":
                    src_lst[idx][mod]["freq"] = var_tuple[
                        index_vars + find_positions(vars_lst, "freq")
                    ]
                if detail["sweep_fix"] in ["sweep", "biased"]:
                    src_lst[idx][mod]["max"] = var_tuple[
                        index_vars + find_positions(vars_lst, "max")
                    ]
                    src_lst[idx][mod]["step"] = var_tuple[
                        index_vars + find_positions(vars_lst, "step")
                    ]
                    src_lst[idx][mod]["mode"] = var_tuple[
                        index_vars + find_positions(vars_lst, "mode")
                    ]
                if detail["sweep_fix"] in ["fixed", "biased"]:
                    src_lst[idx][mod]["fix"] = var_tuple[
                        index_vars + find_positions(vars_lst, "fix")
                    ]
            elif idx < src_no + sense_no:
                vars_lst = re.findall(
                    r"{(\w+)}", MeasureManager.measure_types_json[mod]["sense"][detail["ac_dc"]]
                )
                length = len(vars_lst)
                sense_lst[idx - src_no]["type"] = mod
                sense_lst[idx - src_no]["ac_dc"] = detail["ac_dc"]
            else:
                vars_lst = re.findall(
                    r"{(\w+)}",
                    MeasureManager.measure_types_json[mod][detail["sweep_fix"]],
                )
                length = len(vars_lst)
                other_lst[idx - src_no - sense_no]["name"] = mod
                other_lst[idx - src_no - sense_no]["sweep_fix"] = detail["sweep_fix"]
                if detail["sweep_fix"] == "sweep":
                    other_lst[idx - src_no - sense_no]["start"] = var_tuple[
                        index_vars + find_positions(vars_lst, "start")
                    ]
                    other_lst[idx - src_no - sense_no]["stop"] = var_tuple[
                        index_vars + find_positions(vars_lst, "stop")
                    ]
                    other_lst[idx - src_no - sense_no]["step"] = var_tuple[
                        index_vars + find_positions(vars_lst, "step")
                    ]
                    other_lst[idx - src_no - sense_no]["mode"] = var_tuple[
                        index_vars + find_positions(vars_lst, "mode")
                    ]
                elif detail["sweep_fix"] == "fixed":
                    other_lst[idx - src_no - sense_no]["fix"] = var_tuple[
                        index_vars + find_positions(vars_lst, "fix")
                    ]
                elif detail["sweep_fix"] == "vary":
                    other_lst[idx - src_no - sense_no]["start"] = var_tuple[
                        index_vars + find_positions(vars_lst, "start")
                    ]
                    other_lst[idx - src_no - sense_no]["stop"] = var_tuple[
                        index_vars + find_positions(vars_lst, "stop")
                    ]

            index_vars += length

        return src_lst, sense_lst, other_lst
