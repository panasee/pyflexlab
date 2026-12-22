"""
High-level measurement flow interface.

The legacy method collection lives in measure_flow_old.py. This module keeps
those public methods available while adding a smaller recipe/runner layer for
new measurement flows.

HOOKS:
after_prepare(PrepareHook)
on_measure(MeasureHook)
on_record(RecordHook)
shutdown(ShutdownTarget)

notes for Hooks:
1. `on_measure` and `on_record` hooks are similar, only difference is
    `on_measure` follows measurement(@`for i in mea_gen`, when activating generator)
    `record_update` follows record writing(record_update)
2. Use `on_measure` or `on_record` for changes during measurement (like start varying); use `after_prepare` for extra configuration before measurement (like change settings not in `get_measure_dict`)
"""

from __future__ import annotations

import time
import math
from contextlib import ExitStack, closing
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence
from functools import wraps

from pyomnix.data_process import DataManipulator
from pyomnix.omnix_logger import get_logger
from pyomnix.utils import combined_generator_list, convert_unit

from pyflexlab._ownership import guard_recipe
from pyflexlab.equip_wrapper import Meter, SourceMeter, WrapperSR830, WrapperSR860
from pyflexlab.constants import _validate_nonnegative
from pyflexlab.measure_manager import ReadWindow, ScanPlan
from pyflexlab.measure_flow_old import MeasureFlow as LegacyMeasureFlow

logger = get_logger(__name__)

RecordTuple = tuple[Any, ...]  # actual measured values tuple from the whole generator
PlotUpdate = Callable[[DataManipulator, RecordTuple], None]
PlotFlush = Callable[[DataManipulator], None]
PlotGetter = Callable[[], Any]
RecordGetter = Callable[[], Any]
RecordHook = Callable[[RecordTuple], None]
MeasureHook = Callable[[RecordTuple], None]
PrepareHook = Callable[[dict[str, Any]], None]
ShutdownTarget = SourceMeter | Callable[[], None]

def noop(*args, **kwargs):
    "used for None case"
    pass

def add_after(func: Callable | None, action: Callable):
    # decorator for add action to func, both return None
    base_func = func or noop
    @wraps(base_func)
    def wrapper(*args, **kwargs) -> None:
        base_func(*args, **kwargs)
        action(*args, **kwargs)
    return wrapper

def default_time_update(plotobj: DataManipulator, records: RecordTuple) -> None:
    """
    used when no manual appointed plot functions, plot only first two cols 
    """
    logger.validate(
        len(records) >= 2, "length of records is less than 2, cannot draw figures"
    )
    plotobj.live_plot_update(
        0,
        0,
        0,
        [records[0]],
        [records[1]],
        incremental=True,
    )


@dataclass(slots=True)
class PlotRecipe:
    """Plot configuration for a recipe runner.
    keep all default to get basic testing config"""

    enabled: bool = True
    plotobj: Optional[DataManipulator] = None
    # args & kwargs are all directly fed into live_plot_init
    init_args: tuple[Any, ...] = (1,1,1)
    init_kwargs: dict[str, Any] = field(default_factory=dict)

    update: PlotUpdate = default_time_update
    # Values appended only for plot.update; they are not recorded to CSV.
    extra_getters: Sequence[PlotGetter] = ()
    saving_interval: float | None = 7
    inline_jupyter: Optional[bool] = None
    # Flush pending display updates before stop_saving takes its final snapshot.
    flush: PlotFlush | None = None


@dataclass(frozen=True)
class PulseStep: # single pulse event
    value: float  # Write amplitude in the units expected by apply
    width_s: float  # Hold time in seconds after apply returns
    cycle_id: int = 0  # User-assigned cycle identifier
    settings: dict[str, float] = field(default_factory=dict)  # Named source setpoints appended on request

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            logger.raise_error("pulse value must be finite", ValueError, include_traceback=False)
        _validate_nonnegative(self.width_s, "width_s")
        if not isinstance(self.cycle_id, int) or self.cycle_id < 0:
            logger.raise_error("cycle_id must be a nonnegative integer", ValueError, include_traceback=False)
        if any(not isinstance(k, str) or not k or not math.isfinite(v) for k, v in self.settings.items()):
            logger.raise_error("pulse settings must have nonempty names and finite values", ValueError, include_traceback=False)
        object.__setattr__(self, "settings", dict(self.settings))


PULSE_COLUMNS = ("cycle_id", "pulse_id", "sample_id", "phase", "pulse_value",
                 "pulse_width_s", "read_bias", "elapsed_s", "time_since_pulse_s", "I_read")  # Ordered ten-column row schema
NESTED_SWEEP_INDEX_COLUMNS = ("point_id", "outer_idx", "inner_idx", "elapsed_s")


@dataclass(slots=True)
class RecordSource:
    """Custom row factory. Columns include time, if wanted; files must be new.

    The factory is called only after preparation and plot initialization. It
    must return an iterable of complete rows, without acquiring hardware early.
    """

    factory: Callable[[], Iterable[RecordTuple]]
    columns: Sequence[str]
    file_path: str | Path


@dataclass(slots=True)
class MeasurementRecipe:
    """
    Declarative description of a measurement.

    `measure_mods`, `args`, `wrapper_lst`, and `compliance_lst` map directly to
    `MeasureManager.get_measure_dict`. The remaining fields describe the common
    execution behavior shared by top-level measurement methods.
    """

    measure_mods: tuple[str, ...]
    args: tuple[Any, ...] = ()
    wrapper_lst: list[Any] = field(default_factory=list)
    compliance_lst: list[Any] = field(default_factory=list)
    measure_kwargs: dict[str, Any] = field(default_factory=dict)
    step_time: float = 0
    extra_record_columns: Sequence[str] = ()
    extra_record_getters: Sequence[RecordGetter] = ()
    plot: Optional[PlotRecipe] = None
    on_record: Optional[RecordHook] = None
    on_measure: Optional[MeasureHook] = None
    after_prepare: Optional[PrepareHook] = None
    shutdown: Sequence[ShutdownTarget] = ()
    record_source: RecordSource | None = None


class MeasureFlow(LegacyMeasureFlow):
    """
    User-facing measurement flow.

    Existing legacy measurement methods are inherited from `measure_flow_old.py`
    with `_legacy` suffixes. New flows should be implemented as thin public
    methods that build a `MeasurementRecipe` and pass it to `run_recipe`.
    """

    def launch_agent_gui(self, *, acceptance=None, unsupported=None):
        """Open the operator panel for loaded instruments. Keep this process alive.

        No validation records are required. Older calls may still pass acceptance.
        Unsupported trip-query evidence uses (model, mode) keys. Reopening
        returns the same live panel. Close it before changing evidence.
        """
        from .ai.panel import AgentPanel

        panel = getattr(self, "_agent_panel", None)
        if panel is not None and panel.is_open:
            panel.check_records(acceptance, unsupported)
            return panel
        self._agent_panel = AgentPanel(self, acceptance, unsupported)
        return self._agent_panel

    @staticmethod
    def pulse_columns(
        *, value_col: str = "I_read", setting_columns: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """Name the scalar readout and optional pulse setpoints; defaults stay unchanged."""
        columns = (*PULSE_COLUMNS[:-1], value_col, *setting_columns)
        if any(not isinstance(c, str) or not c for c in columns) or len(set(columns)) != len(columns):
            logger.raise_error("pulse column names must be nonempty and unique", ValueError, include_traceback=False)
        return columns

    def scan_recipe(
        self, plan: ScanPlan, recipe: MeasurementRecipe, *,
        reading_columns: Sequence[str],
        wait: Callable[[], None] | None = None,
        fixed_source_columns: Sequence[str] = (),
    ) -> MeasurementRecipe:
        """Adapt two manual I/V sweeps, optional fixed sources/externals, and senses to an indexed scan.

        Build the ordinary recipe with MeasureModules/RecipeBuilder, ordering
        the manual sweep sources like plan.source_names, then pass this result to
        run_recipe. Optional fixed I/V sources (e.g. fixed V_ds / I_ds) are named
        in fixed_source_columns (in module order) and placed right before
        elapsed_s. Optional fixed external modules (B_fixed, T_fixed, a_fixed)
        are appended at the end of reading_columns. This adapter owns sweep_tables,
        if_combine_gen, with_timer and manual_record_columns. All instrument,
        naming, plot and shutdown options stay on the ordinary recipe. AC senses
        require four reading column names.

        wait runs after all source generators advance and before any sensing;
        source_wait still controls each source's own delay. after_prepare sees
        the recombined rows and their corrected sweep-column indices.
        """
        if recipe.record_source is not None:
            logger.raise_error("scan recipes require measurement modules", ValueError, include_traceback=False)
        sources, senses, externals = self.extract_info_mods(recipe.measure_mods, *recipe.args)

        def _active_source_cfg(source: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
            active = [cfg for cfg in source.values() if cfg["sweep_fix"] is not None]
            return active[0] if len(active) == 1 else None

        sweep_positions: list[int] = []
        fixed_positions: list[int] = []
        for idx, source in enumerate(sources):
            cfg = _active_source_cfg(source)
            if cfg is not None and cfg["sweep_fix"] == "sweep" and cfg["mode"] == "manual" and cfg["ac_dc"] in ("ac", "dc"):
                sweep_positions.append(idx)
            elif cfg is not None and cfg["sweep_fix"] == "fixed" and cfg["ac_dc"] in ("ac", "dc"):
                fixed_positions.append(idx)
            else:
                logger.raise_error(
                    "scan recipes require two manual I/V sweeps, optional fixed I/V sources, and sense modules",
                    ValueError, include_traceback=False,
                )

        if len(sweep_positions) != 2 or not senses or any(ext["sweep_fix"] != "fixed" for ext in externals):
            logger.raise_error(
                "scan recipes require two manual I/V sweeps, optional fixed I/V sources/externals, and sense modules",
                ValueError, include_traceback=False,
            )
        if len(fixed_source_columns) != len(fixed_positions):
            logger.raise_error("fixed_source_columns must match the fixed source count", ValueError, include_traceback=False)
        expected_readings = sum(4 if sense["ac_dc"] == "ac" else 1 for sense in senses) + len(externals)
        if len(reading_columns) != expected_readings:
            logger.raise_error("reading_columns must match the sense and fixed-external output width", ValueError, include_traceback=False)
        columns = (*plan.columns, *fixed_source_columns, "elapsed_s", *reading_columns)
        all_columns = (*columns, *recipe.extra_record_columns)
        if any(not isinstance(c, str) or not c for c in all_columns) or len(set(all_columns)) != len(all_columns):
            logger.raise_error("scan column names must be nonempty and unique", ValueError, include_traceback=False)

        sweep_pos_tuple = tuple(sweep_positions)
        source_count = len(sources)

        def prepare_scan(mea_dict: dict[str, Any]) -> None:
            mea_dict["gen_lst"] = self.scan_records(
                plan, mea_dict["gen_lst"], wait=wait,
                source_count=source_count, sweep_positions=sweep_pos_tuple,
            )
            # Plan indices precede the sources in scan rows, unlike ordinary rows.
            mea_dict["swp_idx"] = [columns.index(name) for name in plan.source_names]

        return replace(
            recipe,
            measure_kwargs={
                **recipe.measure_kwargs,
                # get_measure_dict consumes the outer list; a tuple gives each
                # preparation a fresh list so this recipe can be run again.
                "sweep_tables": tuple(plan.sweep_tables),
                "if_combine_gen": False, "with_timer": False,
                "manual_record_columns": list(columns),
            },
            after_prepare=add_after(prepare_scan, recipe.after_prepare or noop),
        )

    def scan_records(
        self, plan: ScanPlan, generators: Sequence[Iterator[Any]], *,
        wait: Callable[[], None] | None = None,
        source_count: int = 2,
        sweep_positions: Sequence[int] = (0, 1),
    ) -> Iterator[RecordTuple]:
        """Compose get_measure_dict's split generators; normally use scan_recipe.

        The first source_count generators are manual/fixed sources (two manual
        sources at sweep_positions using plan.sweep_tables), followed by sense
        and optional fixed-external generators, with no timer. The shared
        combiner flattens multi-value readings (e.g. lock-in X/Y/R/phase) just
        as in ordinary runs.
        """
        sweep_positions = tuple(sweep_positions)
        if (
            len(sweep_positions) != 2
            or len(set(sweep_positions)) != 2
            or any(idx < 0 or idx >= source_count for idx in sweep_positions)
            or len(generators) <= source_count
        ):
            logger.raise_error("invalid source generator layout for scan_records", ValueError, include_traceback=False)
        fixed_positions = tuple(i for i in range(source_count) if i not in sweep_positions)
        source_rows = combined_generator_list(list(generators[:source_count]))
        read_rows = combined_generator_list(list(generators[source_count:]))
        with ExitStack() as cleanup:
            for generator in (*generators, source_rows, read_rows):
                if hasattr(generator, "close"):
                    cleanup.callback(generator.close)
            start = time.monotonic()
            for values in plan.points.itertuples(index=False, name=None):
                try:
                    outputs = next(source_rows)
                    swept = [outputs[i] for i in sweep_positions]
                    if swept != list(values[-2:]):
                        logger.raise_error("source generators do not match the scan plan",
                                           ValueError, include_traceback=False)
                    fixed_values = tuple(outputs[i] for i in fixed_positions)
                    if not all(math.isfinite(v) for v in fixed_values):
                        logger.raise_error("fixed source outputs must be finite", ValueError, include_traceback=False)
                    if wait is not None:
                        wait()
                    readings = next(read_rows)
                except StopIteration:
                    # A scan has a known point count; early exhaustion is a
                    # failed run, not successful completion of a partial scan.
                    logger.raise_error(f"scan generator ended before point {values[0]}",
                                       RuntimeError, include_traceback=False)
                if not all(math.isfinite(v) for v in readings):
                    logger.raise_error("scan readings must be finite", ValueError, include_traceback=False)
                yield (*values, *fixed_values, time.monotonic() - start, *readings)

    def nested_sweep_recipe(
        self,
        recipe: MeasurementRecipe,
        *,
        outer_column: str,
        inner_column: str,
        reading_columns: Sequence[str],
        fixed_source_columns: Sequence[str] = (),
        outer_readback_column: str | None = None,
        outer_source_index: int | None = None,
        wait_outer: Callable[[], None] | None = None,
        wait_inner: Callable[[], None] | None = None,
    ) -> MeasurementRecipe:
        """Adapt a recipe into a discrete outer x inner sweep saved to one unified CSV.

        Supports two discrete outer layouts:
        1. External outer sweep (T_sweep / B_sweep / a_sweep) + one I/V inner sweep;
        2. Two I/V sweeps (default: first sweep is outer, second is inner; override via outer_source_index).

        outer_source_index counts only sweeping sources, excluding fixed sources.
        The inner source holds its last setpoint while the outer axis moves and
        wait_outer runs, then ramps back to the first point of the next sweep.

        Optional fixed I/V sources (e.g. fixed gate(s)) and fixed externals (T/B/a)
        are preserved. The outer axis advances once per outer step while the inner
        source executes its full sequence (discrete points or sweep mode) at every
        outer step. Output rows begin with NESTED_SWEEP_INDEX_COLUMNS followed by
        outer_column, optional outer_readback_column, inner_column,
        fixed_source_columns, and reading_columns.
        """
        if recipe.record_source is not None:
            logger.raise_error("nested sweep recipes require measurement modules", ValueError, include_traceback=False)
        sources, senses, externals = self.extract_info_mods(recipe.measure_mods, *recipe.args)
        if not senses:
            logger.raise_error("nested sweep recipes require at least one sense module", ValueError, include_traceback=False)
        if any(ext["sweep_fix"] == "vary" for ext in externals):
            logger.raise_error(
                "nested sweep recipes only support discrete outer sweeps (not vary)",
                ValueError, include_traceback=False,
            )

        sweep_sources: list[tuple[int, str, dict[str, Any]]] = []
        fixed_source_positions: list[int] = []
        for idx, source in enumerate(sources):
            active = [(k, cfg) for k, cfg in source.items() if cfg["sweep_fix"] is not None]
            if len(active) != 1:
                logger.raise_error("each source module must specify exactly one I/V channel", ValueError, include_traceback=False)
            mod_key, cfg = active[0]
            if cfg["sweep_fix"] == "sweep" and cfg["ac_dc"] in ("ac", "dc"):
                sweep_sources.append((idx, mod_key, cfg))
            elif cfg["sweep_fix"] == "fixed" and cfg["ac_dc"] in ("ac", "dc"):
                fixed_source_positions.append(idx)
            else:
                logger.raise_error(
                    "nested sweep recipes support I/V sweep and fixed sources only",
                    ValueError, include_traceback=False,
                )
            self._validate_source_mode(self.extract_meter_info(recipe.wrapper_lst[idx]), cfg["ac_dc"])

        sweep_externals = [(idx, ext) for idx, ext in enumerate(externals) if ext["sweep_fix"] == "sweep"]
        fixed_externals = [(idx, ext) for idx, ext in enumerate(externals) if ext["sweep_fix"] == "fixed"]

        if len(sweep_externals) == 1 and len(sweep_sources) == 1:
            if outer_source_index is not None:
                logger.raise_error(
                    "outer_source_index is only valid when both outer and inner sweeps are sources",
                    ValueError, include_traceback=False,
                )
            ext_idx, ext_cfg = sweep_externals[0]
            outer_gen_pos = len(sources) + len(senses) + ext_idx
            outer_ext_name: str | None = ext_cfg["name"]
            inner_pos, inner_mod_key, inner_cfg = sweep_sources[0]
        elif len(sweep_externals) == 0 and len(sweep_sources) == 2:
            if outer_readback_column is not None:
                logger.raise_error(
                    "outer_readback_column is only supported for external outer sweeps",
                    ValueError, include_traceback=False,
                )
            sel = 0 if outer_source_index is None else outer_source_index
            if isinstance(sel, bool) or not isinstance(sel, int) or sel not in (0, 1):
                logger.raise_error("outer_source_index must be 0 or 1", ValueError, include_traceback=False)
            outer_gen_pos = sweep_sources[sel][0]
            outer_ext_name = None
            inner_pos, inner_mod_key, inner_cfg = sweep_sources[1 - sel]
        else:
            logger.raise_error(
                "nested sweep recipes require either one external sweep + one source sweep, or two source sweeps",
                ValueError, include_traceback=False,
            )

        if len(fixed_source_columns) != len(fixed_source_positions):
            logger.raise_error("fixed_source_columns must match the fixed source count", ValueError, include_traceback=False)
        expected_readings = sum(4 if sense["ac_dc"] == "ac" else 1 for sense in senses) + len(fixed_externals)
        if len(reading_columns) != expected_readings:
            logger.raise_error("reading_columns must match the sense and fixed-external output width", ValueError, include_traceback=False)

        outer_cols = (outer_column,) if outer_readback_column is None else (outer_column, outer_readback_column)
        columns = (*NESTED_SWEEP_INDEX_COLUMNS, *outer_cols, inner_column, *fixed_source_columns, *reading_columns)
        all_columns = (*columns, *recipe.extra_record_columns)
        if any(not isinstance(c, str) or not c for c in all_columns) or len(set(all_columns)) != len(all_columns):
            logger.raise_error("nested sweep column names must be nonempty and unique", ValueError, include_traceback=False)

        raw_tables = recipe.measure_kwargs.get("sweep_tables")
        tables = tuple(tuple(t) for t in raw_tables) if raw_tables is not None else ()
        manual_count = sum(cfg["mode"] == "manual" for _, _, cfg in sweep_sources)
        manual_count += sum(ext["mode"] == "manual" for _, ext in sweep_externals)
        if len(tables) < manual_count:
            raise ValueError(f"nested sweep requires {manual_count} sweep_tables for manual sweeps")

        # Match get_measure_dict's table order, independent of which axis is outer.
        table_iter = iter(tables)
        allow_large_jump = recipe.measure_kwargs.get("allow_large_jump", False)
        for idx, key, cfg in sweep_sources:
            values = self._source_sweep_values(
                "curr" if key == "I" else "volt", cfg["ac_dc"], sweepmode=cfg["mode"],
                max_value=cfg["max"], step_value=cfg["step"],
                sweep_table=next(table_iter) if cfg["mode"] == "manual" else None,
                allow_large_jump=allow_large_jump,
            )
            if idx == inner_pos:
                inner_values = tuple(values)
        for _, ext in sweep_externals:
            if ext["mode"] == "0-max":
                raise ValueError("external sweep does not support sweepmode '0-max'")
            self._sweep_sequence(
                sweepmode=ext["mode"], min_value=ext["start"], max_value=ext["stop"],
                step_value=ext["step"], sweep_table=next(table_iter) if ext["mode"] == "manual" else None,
            )

        inner_source_type = "curr" if inner_mod_key == "I" else "volt"
        inner_compliance = (
            None
            if recipe.compliance_lst[inner_pos] is None
            else float(convert_unit(recipe.compliance_lst[inner_pos], "")[0])
        )
        inner_freq = (
            None
            if inner_cfg["freq"] is None
            else float(convert_unit(inner_cfg["freq"], "Hz")[0])
        )
        source_wait = float(recipe.measure_kwargs.get("source_wait", 0.05))
        _validate_nonnegative(source_wait, "source_wait")

        source_count = len(sources)
        sense_count = len(senses)
        fixed_src_tuple = tuple(fixed_source_positions)
        fixed_ext_tuple = tuple(idx for idx, _ in fixed_externals)
        inner_mode = inner_cfg["mode"]

        def prepare_nested(mea_dict: dict[str, Any]) -> None:
            all_gens = mea_dict["gen_lst"]
            outer_gen = all_gens[outer_gen_pos]
            unused_inner_gen = all_gens[inner_pos]
            fixed_source_gens = [all_gens[i] for i in fixed_src_tuple]
            read_gens = [all_gens[source_count + i] for i in range(sense_count)] + [
                all_gens[source_count + sense_count + i] for i in fixed_ext_tuple
            ]
            outer_readback_gen = (
                self.sense_apply(outer_ext_name, if_during_vary=False)
                if outer_readback_column is not None and outer_ext_name is not None
                else None
            )
            inner_meter = self.extract_meter_info(recipe.wrapper_lst[inner_pos])
            mea_dict["gen_lst"] = self.nested_sweep_records(
                outer_gen=outer_gen,
                unused_inner_gen=unused_inner_gen,
                inner_meter=inner_meter,
                inner_values=inner_values,
                inner_source_type=inner_source_type,
                inner_compliance=inner_compliance,
                inner_freq=inner_freq,
                inner_mode=inner_mode,
                source_wait=source_wait,
                fixed_source_gens=fixed_source_gens,
                read_gens=read_gens,
                outer_readback_gen=outer_readback_gen,
                wait_outer=wait_outer,
                wait_inner=wait_inner,
            )
            mea_dict["swp_idx"] = [columns.index(outer_column), columns.index(inner_column)]

        next_kwargs = {
            **recipe.measure_kwargs,
            "if_combine_gen": False,
            "with_timer": False,
            "manual_record_columns": list(columns),
        }
        if tables:
            next_kwargs["sweep_tables"] = tables
        else:
            next_kwargs.pop("sweep_tables", None)
        return replace(
            recipe,
            measure_kwargs=next_kwargs,
            after_prepare=add_after(prepare_nested, recipe.after_prepare or noop),
        )

    def nested_sweep_records(
        self,
        *,
        outer_gen: Iterator[Any],
        unused_inner_gen: Iterator[Any] | None = None,
        inner_meter: SourceMeter,
        inner_values: Sequence[float],
        inner_source_type: str,
        inner_compliance: float | None,
        inner_freq: float | None,
        inner_mode: str,
        source_wait: float,
        fixed_source_gens: Sequence[Iterator[Any]] = (),
        read_gens: Sequence[Iterator[Any]],
        outer_readback_gen: Iterator[Any] | None = None,
        wait_outer: Callable[[], None] | None = None,
        wait_inner: Callable[[], None] | None = None,
    ) -> Iterator[RecordTuple]:
        """Execute a discrete outer sweep with a full inner source sweep at every outer point."""
        if not inner_values or not read_gens:
            logger.raise_error("nested_sweep_records requires nonempty inner_values and read_gens", ValueError, include_traceback=False)
        fixed_rows = combined_generator_list(list(fixed_source_gens)) if fixed_source_gens else None
        read_rows = combined_generator_list(list(read_gens))

        with ExitStack() as cleanup:
            for gen in (outer_gen, unused_inner_gen, outer_readback_gen, *fixed_source_gens, *read_gens, fixed_rows, read_rows):
                if gen is not None and hasattr(gen, "close"):
                    cleanup.callback(gen.close)
            if not all(math.isfinite(v) for v in inner_values):
                raise ValueError("inner sweep values must be finite")
            self._validate_source_mode(inner_meter, "ac" if inner_freq is not None else "dc")

            fixed_values: tuple[Any, ...] = ()
            if fixed_rows is not None:
                fixed_values = tuple(next(fixed_rows))
                if not all(math.isfinite(v) for v in fixed_values):
                    logger.raise_error("fixed source outputs must be finite", ValueError, include_traceback=False)

            start = time.monotonic()
            point_id = 0
            for outer_idx, outer_val in enumerate(outer_gen):
                outer_scalar = float(outer_val)
                if not math.isfinite(outer_scalar):
                    logger.raise_error("outer sweep setpoint must be finite", ValueError, include_traceback=False)
                if wait_outer is not None:
                    wait_outer()
                inner_gen = self._apply_source_values(
                    inner_meter, inner_source_type, inner_values, compliance=inner_compliance,
                    freq=inner_freq, source_wait=source_wait,
                    first_point="nested" if outer_idx > 0 or inner_mode == "manual" else "direct",
                )
                with closing(inner_gen):
                    for inner_idx, target in enumerate(inner_gen):
                        if wait_inner is not None:
                            wait_inner()
                        outer_tuple = (outer_scalar,)
                        try:
                            if outer_readback_gen is not None:
                                rb = float(next(outer_readback_gen))
                                if not math.isfinite(rb):
                                    raise ValueError("outer readback must be finite")
                                outer_tuple = (outer_scalar, rb)
                            readings = next(read_rows)
                        except StopIteration as exc:
                            raise RuntimeError(f"nested sweep reading ended before point {point_id}") from exc
                        if not all(math.isfinite(v) for v in readings):
                            raise ValueError("nested sweep readings must be finite")
                        yield (point_id, outer_idx, inner_idx, time.monotonic() - start,
                               *outer_tuple, target, *fixed_values, *readings)
                        point_id += 1

    def pulse_records(self, steps: Iterable[PulseStep], *, apply: Callable[[PulseStep], None],
                      restore_read: Callable[[], None], read: Callable[[], float],
                      read_bias: float, window: ReadWindow,
                      before_read: Callable[[], None] | None = None,
                      setting_columns: Sequence[str] = ()) -> Iterator[RecordTuple]:
        """Yield PULSE_COLUMNS rows, preserving repeated amplitudes as distinct events.

        apply configures the write output; restore_read returns all affected outputs
        to their read state, including after an apply failure. before_read can wait
        for gate leakage/temperature after restoration. Configure recipe.shutdown
        separately for final output-off behavior. No R is inferred from current.
        time_since_pulse_s is measured since the restore action completed.
        setting_columns appends explicit per-step settings without changing the
        default schema. For voltage sensing use pulse_columns(value_col='V_read')
        on RecordSource; read itself remains a scalar getter for either quantity.
        """
        if not math.isfinite(read_bias):
            logger.raise_error("read_bias must be finite", ValueError, include_traceback=False)
        self.pulse_columns(setting_columns=setting_columns)
        start = time.monotonic()  # Sequence start, including all write and read actions
        for pulse_id, step in enumerate(steps):  # Unique event index, even for repeated amplitudes
            settings = tuple(step.settings[name] for name in setting_columns)
            if not all(math.isfinite(value) for value in settings):
                logger.raise_error("pulse settings must remain finite", ValueError, include_traceback=False)
            try:
                apply(step)
                time.sleep(step.width_s)
            finally:
                restore_read()
            pulse_end = time.monotonic()  # Time when restoration to the read state completed
            if before_read is not None:
                before_read()
            for sample_id, _, value in self.read_window(read, window):  # Per-pulse index and measured current
                now = time.monotonic()  # Timestamp used for both output time columns
                yield (step.cycle_id, pulse_id, sample_id, "read", step.value,
                       step.width_s, read_bias, now - start, now - pulse_end, value, *settings)

    @guard_recipe
    def prepare_recipe(self, recipe: MeasurementRecipe) -> dict[str, Any]:
        """Create the measure dictionary for a recipe."""
        if recipe.record_source is not None:
            source = recipe.record_source
            if recipe.measure_mods or recipe.args or recipe.wrapper_lst or recipe.compliance_lst or recipe.measure_kwargs:
                logger.raise_error("record_source cannot be combined with measurement modules or options", ValueError, include_traceback=False)
            if len(recipe.extra_record_columns) != len(recipe.extra_record_getters):
                logger.raise_error("record_columns and record_getters must have the same length", ValueError, include_traceback=False)
            columns = [*source.columns, *recipe.extra_record_columns]
            if not source.columns or any(not isinstance(c, str) or not c for c in columns) or len(set(columns)) != len(columns):
                logger.raise_error("record columns must be nonempty, unique strings", ValueError, include_traceback=False)
            if not callable(source.factory):
                logger.raise_error("record source factory must be callable", TypeError, include_traceback=False)
            if getattr(self, "_csv_fast_writer", None) is not None:
                logger.raise_error("finish the active recording before starting a custom source", RuntimeError, include_traceback=False)
            path, record_num, plot_path = self.record_init(
                (), manual_columns=columns, file_path=source.file_path,
                with_timer=False, overwrite=False, numeric_format=".12f",
            )
            return dict(file_path=path, plot_record_path=plot_path,
                        record_num=record_num, vary_mod=[], gen_lst=source)
        measure_kwargs = dict(recipe.measure_kwargs)
        self._prepare_record_getters(recipe, measure_kwargs)
        return self.get_measure_dict(
            recipe.measure_mods,
            *recipe.args,
            wrapper_lst=recipe.wrapper_lst,
            compliance_lst=recipe.compliance_lst,
            **measure_kwargs,
        )

    @guard_recipe
    def run_recipe(self, recipe: MeasurementRecipe) -> dict[str, Any]:
        """
        Execute a measurement recipe end-to-end.

        The runner owns the repeated flow mechanics: prepare generators, record each row, update optional live plots, stop plot saving, and shut down requested source outputs.

        Hooks are used for do mea_dict or record_tuple treatment, for recipe treatment, place them in this function directly

        Return:
            Just for record, irrelevant to actual running
        """
        # A rejected custom run must not close or shut down an existing run.
        if recipe.record_source is not None and getattr(self, "_csv_fast_writer", None) is not None:
            logger.raise_error("finish the active recording before starting a custom source", RuntimeError, include_traceback=False)
        with ExitStack() as cleanup:
            for target in reversed(recipe.shutdown):
                cleanup.callback(self._shutdown_recipe_targets, (target,))
            cleanup.callback(self._finalize_recipe_record)
            # set up measurement configuration
            mea_dict = self.prepare_recipe(recipe)

            # HOOK: hook modification
            after_prepare_hook: PrepareHook = add_after(recipe.after_prepare, MeasureFlow.basic_info_meadict)
            on_measure_hook: MeasureHook = recipe.on_measure or noop
            on_record_hook: RecordHook = recipe.on_record or noop

            # print infos and register on_record hook for varying action
            if mea_dict["vary_mod"]:
                vary_infos = MeasureFlow._extract_vary(mea_dict)
                continue_after_vary = bool(recipe.measure_kwargs.get("continue_after_vary", False))
                if not continue_after_vary:
                    logger.validate("vary_loop" in recipe.measure_kwargs, "vary_loop setting not found")
                vary_loop = bool(recipe.measure_kwargs.get("vary_loop", False))
                logger.info(
                    f"bound: {vary_infos[-1]}, loop: {vary_loop}, continue_after_vary: {continue_after_vary}"
                )
                vary_flag = False   
                def start_varys(*args, **kwargs):
                    # only support one-start vary(all modules start at same time)
                    nonlocal vary_flag
                    if not vary_flag:
                        for funci in vary_infos[0]:
                            funci()
                        vary_flag = True
                on_record_hook: RecordHook = add_after(on_record_hook, start_varys)

            # execute after_prepare hook
            after_prepare_hook(mea_dict)

            # start plotting and periodic plot saving
            plotobj = self._init_recipe_plot(recipe.plot, mea_dict)
            if plotobj is not None:
                cleanup.callback(self._stop_recipe_plot, plotobj)
                if recipe.plot.flush is not None:
                    # ExitStack runs callbacks in reverse: flush the final grid
                    # before stopping the saver, which captures the final figure.
                    cleanup.callback(recipe.plot.flush, plotobj)
            rows = mea_dict["gen_lst"]
            if isinstance(rows, RecordSource):
                rows = rows.factory()
            rows = iter(rows)
            if hasattr(rows, "close"):
                cleanup.callback(rows.close)
            mea_iter = self._iter_records(rows, on_measure_hook)
            while True:
                t0 = time.perf_counter()
                try:
                    record_tuple = next(mea_iter)
                except StopIteration:
                    break
                record_tuple = self._with_record_getters(record_tuple, recipe)
                self.record_update(
                    mea_dict["file_path"],
                    mea_dict["record_num"],
                    record_tuple,
                )
                on_record_hook(record_tuple)
                if (
                    plotobj is not None
                    and recipe.plot is not None
                    and recipe.plot.update is not None
                ):
                    plot_records = self._with_plot_getters(record_tuple, recipe.plot)
                    recipe.plot.update(plotobj, plot_records)
                elapsed = time.perf_counter() - t0
                if recipe.step_time > 0:
                    time.sleep(max(0, recipe.step_time - elapsed))

        return mea_dict

    def _finalize_recipe_record(self) -> None:
        if getattr(self, "_csv_fast_writer", None) is not None:
            self.record_finalize()

    def _stop_recipe_plot(self, plotobj) -> None:
        try:
            plotobj.stop_saving()
        finally:
            self._active_plotobj = None

    _run_recipe = run_recipe

    @staticmethod
    def basic_info_meadict(mea_dict: dict)->None:
        logger.info("filepath: %s", mea_dict["file_path"])
        logger.info("no of columns(with time column): %d", mea_dict["record_num"])
        if mea_dict["vary_mod"]:
            logger.info(f"vary module: {mea_dict['vary_mod']}")

    @staticmethod
    def _iter_records(
        gen_lst: Iterable[RecordTuple], on_measure: MeasureHook = noop 
    ) -> Iterable[RecordTuple]:
        for record_tuple in gen_lst:
            # here can add steps for execution during measurement
            on_measure(record_tuple)
            yield record_tuple

    @staticmethod
    def _prepare_record_getters(
        recipe: MeasurementRecipe, measure_kwargs: dict[str, Any]
    ) -> None:
        """add extra records from recipe to measure_kwargs"""
        logger.validate(
            len(recipe.extra_record_columns) == len(recipe.extra_record_getters),
            "record_columns and record_getters must have the same length",
        )
        if not recipe.extra_record_getters:
            return
        logger.validate(
            "extra_record_columns" not in measure_kwargs,
            "extra_record_columns is managed by MeasurementRecipe.extra_record_columns, not manually",
        )
        measure_kwargs["extra_record_columns"] = tuple(recipe.extra_record_columns)

    @staticmethod
    def _with_record_getters(
        record_tuple: RecordTuple, recipe: MeasurementRecipe
    ) -> RecordTuple:
        if not recipe.extra_record_getters:
            return record_tuple
        return (*record_tuple, *(getter() for getter in recipe.extra_record_getters))

    @staticmethod
    def _with_plot_getters(
        record_tuple: RecordTuple, plotrec: PlotRecipe
    ) -> RecordTuple:
        if not plotrec.extra_getters:
            return record_tuple
        return (*record_tuple, *(getter() for getter in plotrec.extra_getters))

    def _init_recipe_plot(
        self, plotrec: Optional[PlotRecipe], mea_dict: dict[str, Any]
    ) -> Optional[DataManipulator]:
        if plotrec is None or not plotrec.enabled:
            return None

        plotobj = plotrec.plotobj if plotrec.plotobj is not None else DataManipulator(5)
        if plotrec.inline_jupyter is not None:
            plotrec.init_kwargs.setdefault("inline_jupyter", plotrec.inline_jupyter)
        with ExitStack() as cleanup:
            cleanup.callback(self._stop_recipe_plot, plotobj)
            if plotrec.init_args or plotrec.init_kwargs:
                plotobj.live_plot_init(*plotrec.init_args, **plotrec.init_kwargs)
            if plotrec.saving_interval is not None:
                plotobj.start_saving(mea_dict["plot_record_path"], plotrec.saving_interval)
            self._active_plotobj = plotobj
            cleanup.pop_all()
        return plotobj

    @staticmethod
    def _shutdown_recipe_targets(targets: Sequence[ShutdownTarget]) -> None:
        for target in targets:
            if callable(target) and not hasattr(target, "output_switch"):
                target()
            else:
                target.output_switch("off")

    
    @staticmethod
    def _extract_vary(
        mea_dict: dict
    ) -> tuple[list[Callable], list[Callable], list[Callable], list[Callable]]:
        """
        extract the vary functions, current value getters and set value getters for using in varying cases

        Currently the vary number is limited to 1
        """

        vary_lst = []
        curr_val_lst = []
        set_val_lst = []
        vary_bound_lst = []
        for i in mea_dict["vary_mod"]:
            match i:
                case "T":
                    vary_lst.append(mea_dict["tmp_vary"][0])
                    curr_val_lst.append(mea_dict["tmp_vary"][1])
                    set_val_lst.append(mea_dict["tmp_vary"][2])
                    vary_bound_lst.append(mea_dict["tmp_vary"][3])
                case "B":
                    vary_lst.append(mea_dict["mag_vary"][0])
                    curr_val_lst.append(mea_dict["mag_vary"][1])
                    set_val_lst.append(mea_dict["mag_vary"][2])
                    vary_bound_lst.append(mea_dict["mag_vary"][3])
                case "Theta" | "a" | "angle":
                    vary_lst.append(mea_dict["angle_vary"][0])
                    curr_val_lst.append(mea_dict["angle_vary"][1])
                    set_val_lst.append(mea_dict["angle_vary"][2])
                    vary_bound_lst.append(mea_dict["angle_vary"][3])

        logger.validate(
            min(len(vary_lst), len(curr_val_lst), len(set_val_lst), len(vary_bound_lst))
            == 1,
            "only one varying parameter is allowed",
        )

        return vary_lst, curr_val_lst, set_val_lst, vary_bound_lst
