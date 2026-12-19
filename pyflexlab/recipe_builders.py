"""Reusable recipe builders for common measurement workflows."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import time
from typing import Any, Callable, Literal, Optional, Sequence

from pyomnix.data_process import DataManipulator
from pyomnix.utils import GridData
from pyomnix.omnix_logger import get_logger
from pyflexlab.constants import _validate_nonnegative
from pyflexlab.equip_wrapper import (
    Meter,
    Wrapper6221,
)
from pyflexlab.measure_flow import (
    MeasurementRecipe,
    MeasureHook,
    PlotGetter,
    PlotFlush,
    PlotRecipe,
    PlotUpdate,
    PrepareHook,
    RecordGetter,
    RecordHook,
    RecordTuple,
)

logger = get_logger(__name__)

RecipeModuleCategory = Literal["source", "sense", "external"]
ResolvedPlotSeriesValue = int | Callable[[RecordTuple], Any]
PlotSeriesValue = ResolvedPlotSeriesValue | str


@dataclass(frozen=True, slots=True)
class RecipeModule:
    """One named fragment that maps to one MeasureManager measurement module."""

    module_id: str
    category: RecipeModuleCategory
    measure_mod: str
    args: tuple[Any, ...] = ()
    wrapper: Any = None
    compliance: Any = None


@dataclass(frozen=True, slots=True)
class PlotSeries:
    """Map columns by index, name or callable into a line or a GridData map.

    A grid uses x/y to locate a cell and z_col as its measured value. Use when
    to select a cycle/branch, and grid_update_kwargs for GridData.update options
    such as indices=True. Grid cells are recorded even between display refreshes.
    """
    row: int
    col: int
    line: int
    x_col: PlotSeriesValue
    y_col: PlotSeriesValue
    x_label: str = ""
    y_label: str = ""
    line_label: str | None = None
    z_col: PlotSeriesValue | None = None
    grid: GridData | None = None
    when: Callable[[RecordTuple], bool] | None = None
    grid_update_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RecipeOptions:
    """Common get_measure_dict options shared by assembled recipes."""
    special_name: str | None = None 
    measure_nickname: str | None = None
    if_combine_gen: bool | None = None
    sweep_tables: list[list[float | str, ...]]| tuple[tuple[float | str, ...]] | None = None
    no_start_vary: bool | None = None
    ramp_intervals: list[float] | tuple[float] | None = None
    vary_criteria: Optional[int | float] = None
    field_ramp_rate: float | None = None
    temperature_ramp_rate: float | None = None  # K/min, not SI base units.
    special_mea: Literal["normal", "delta"] | None = None
    manual_record_columns: Optional[list[str]] = None
    appendix_str: str | None = None
    allow_large_jump: bool | None = None
    with_timer: bool | None = None
    vary_loop: bool | None = None
    continue_after_vary: bool | None = None
    wait_before_vary: float | None = None
    source_wait: float | None = None
    extra_measure_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_measure_kwargs(self) -> dict[str, Any]:
        """output dataclass to dict for calling"""
        kwargs = dict(self.extra_measure_kwargs)
        for option_field in fields(self):
            key = option_field.name
            if key == "extra_measure_kwargs":
                continue
            value = getattr(self, key)
            if value is not None:
                kwargs[key] = value
        return kwargs


def _ordered_modules(
    modules: Sequence[RecipeModule],
) -> tuple[list[RecipeModule], list[RecipeModule], list[RecipeModule]]:
    sources = [module for module in modules if module.category == "source"]
    senses = [module for module in modules if module.category == "sense"]
    externals = [module for module in modules if module.category == "external"]
    logger.validate(
        len(sources) + len(senses) + len(externals) == len(modules),
        "unsupported recipe module category",
    )
    return sources, senses, externals


def assemble_recipe(
    *modules: RecipeModule,
    options: RecipeOptions | None = None,
    step_time: float = 0,
    plot: Optional[PlotRecipe] = None,
    after_prepare: Optional[PrepareHook] = None,
    on_measure: Optional[MeasureHook] = None,
    on_record: Optional[RecordHook] = None,
    shutdown: Sequence[Any] = (),
    extra_record_columns: Sequence[str] = (),
    extra_record_getters: Sequence[RecordGetter] = (),
) -> MeasurementRecipe:
    """Assemble named source/sense/external fragments into a MeasurementRecipe."""

    sources, senses, externals = _ordered_modules(modules)
    ordered_modules = [*sources, *senses, *externals]
    logger.validate(
        all(module.wrapper is not None for module in [*sources, *senses]),
        "source and sense recipe modules require wrapper meters",
    )
    return MeasurementRecipe(
        measure_mods=tuple(module.measure_mod for module in ordered_modules),
        args=tuple(arg for module in ordered_modules for arg in module.args),
        wrapper_lst=[module.wrapper for module in [*sources, *senses]],
        compliance_lst=[module.compliance for module in sources],
        measure_kwargs=(options or RecipeOptions()).to_measure_kwargs(),
        step_time=step_time,
        plot=plot,
        after_prepare=after_prepare,
        on_measure=on_measure,
        on_record=on_record,
        shutdown=shutdown,
        extra_record_columns=extra_record_columns,
        extra_record_getters=extra_record_getters,
    )


class RecipeBuilder:
    """Small mutable helper for interactive or GUI-style recipe assembly."""

    def __init__(self, *, options: RecipeOptions | None = None) -> None:
        self._modules: list[RecipeModule] = []
        self.options = options or RecipeOptions()

    def add(self, module: RecipeModule) -> "RecipeBuilder":
        self._modules.append(module)
        return self

    def build(
        self,
        *,
        step_time: float = 0,
        plot: Optional[PlotRecipe] = None,
        after_prepare: Optional[PrepareHook] = None,
        on_measure: Optional[MeasureHook] = None,
        on_record: Optional[RecordHook] = None,
        shutdown: Sequence[Any] = (),
        extra_record_columns: Sequence[str] = (),
        extra_record_getters: Sequence[RecordGetter] = (),
    ) -> MeasurementRecipe:
        return assemble_recipe(
            *self._modules,
            options=self.options,
            step_time=step_time,
            plot=plot,
            after_prepare=after_prepare,
            on_measure=on_measure,
            on_record=on_record,
            extra_record_columns=extra_record_columns,
            extra_record_getters=extra_record_getters,
            shutdown=shutdown,
        )


# ==================measure modules==============
class MeasureModules:
    @staticmethod
    def fixed_current_pulse(
        bot_value: float | str,
        top_value: float | str,
        *,
        meter: Meter,
        compliance: float | str,
        pulse_width: float | str,
        freq: float | str,
        pulse_count: int | str,
    ) -> RecipeModule:
        """Create current pulses with fixed amplitude and uniform duration."""
        logger.validate(
            isinstance(meter, Wrapper6221),
            "current pulse requires a 6221 current source wrapper",
        )
        return RecipeModule(
            module_id="source.fixed_current_pulse",
            category="source",
            measure_mod="I_source_fixed_pulse",
            args=(bot_value, top_value, pulse_width, freq, pulse_count),
            wrapper=meter,
            compliance=compliance,
        )

    @staticmethod
    def sweep_current_pulse(
        top_min: float | str,
        top_max: float | str,
        step_value: float | str,
        *,
        sweepmode: Literal["min-max-min", "min-max", "manual"],
        meter: Meter,
        compliance: float | str,
        pulse_width: float | str,
        freq: float | str,
        pulse_count: int | str,
    ) -> RecipeModule:
        """Sweep pulse tops, or use a five-column table via RecipeOptions.sweep_tables.

        For manual mode, pass sweep_tables=[table]; each row contains bottom
        current, top current, pulse width, frequency, and pulse count.
        """
        logger.validate(
            isinstance(meter, Wrapper6221),
            "current pulse requires a 6221 current source wrapper",
        )
        return RecipeModule(
            module_id="source.sweep_current_pulse",
            category="source",
            measure_mod="I_source_sweep_pulse",
            args=(top_min, top_max, step_value, sweepmode, pulse_width, freq, pulse_count),
            wrapper=meter,
            compliance=compliance,
        )

    @staticmethod
    def fixed_current_source(
        value: float | str,
        *,
        high: int | str,
        low: int | str,
        meter: Meter,
        compliance: float | str,
        freq: float | None = None,
    ) -> RecipeModule:
        if freq is None:
            return RecipeModule(
                module_id="source.fixed_current",
                category="source",
                measure_mod="I_source_fixed_dc",
                args=(value, high, low),
                wrapper=meter,
                compliance=compliance,
            )
        return RecipeModule(
            module_id="source.fixed_current",
            category="source",
            measure_mod="I_source_fixed_ac",
            args=(value, freq, high, low),
            wrapper=meter,
            compliance=compliance,
        )


    @staticmethod
    def fixed_voltage_source(
        value: float | str,
        *,
        high: int | str,
        low: int | str,
        meter: Meter,
        compliance: float | str,
        freq: float | None = None,
    ) -> RecipeModule:
        if freq is None:
            return RecipeModule(
                module_id="source.fixed_voltage",
                category="source",
                measure_mod="V_source_fixed_dc",
                args=(value, high, low),
                wrapper=meter,
                compliance=compliance,
            )
        return RecipeModule(
            module_id="source.fixed_voltage",
            category="source",
            measure_mod="V_source_fixed_ac",
            args=(value, freq, high, low),
            wrapper=meter,
            compliance=compliance,
        )


    @staticmethod
    def sweep_voltage_source(
        max_value: float | str,
        step_value: float | str,
        *,
        high: int | str,
        low: int | str,
        sweepmode: Literal[
            "0-max-0", "0--max-max-0", "0-max--max-max-0", "0-max", "manual"
        ],
        meter: Meter,
        compliance: float | str,
        freq: float | None = None,
    ) -> RecipeModule:
        if freq is None:
            return RecipeModule(
                module_id="source.sweep_voltage",
                category="source",
                measure_mod="V_source_sweep_dc",
                args=(max_value, step_value, high, low, sweepmode),
                wrapper=meter,
                compliance=compliance,
            )
        return RecipeModule(
            module_id="source.sweep_voltage",
            category="source",
            measure_mod="V_source_sweep_ac",
            args=(max_value, step_value, freq, high, low, sweepmode),
            wrapper=meter,
            compliance=compliance,
        )


    @staticmethod
    def biased_voltage_source(
        ac_value: float | str,
        bias_max: float | str,
        bias_step: float | str,
        *,
        freq: float | str,
        high: int | str,
        low: int | str,
        sweepmode: Literal[
            "0-max-0", "0--max-max-0", "0-max--max-max-0", "0-max", "manual"
        ],
        meter: Meter,
        compliance: float | str,
    ) -> RecipeModule:
        return RecipeModule(
            module_id="source.biased_voltage",
            category="source",
            measure_mod="V_source_biased_ac",
            args=(ac_value, freq, bias_max, bias_step, high, low, sweepmode),
            wrapper=meter,
            compliance=compliance,
        )


    @staticmethod
    def sweep_current_source(
        max_value: float | str,
        step_value: float | str,
        *,
        high: int | str,
        low: int | str,
        sweepmode: Literal[
            "0-max-0", "0--max-max-0", "0-max--max-max-0", "0-max", "manual"
        ],
        meter: Meter,
        compliance: float | str,
        freq: float | None = None,
    ) -> RecipeModule:
        if freq is None:
            return RecipeModule(
                module_id="source.sweep_current",
                category="source",
                measure_mod="I_source_sweep_dc",
                args=(max_value, step_value, high, low, sweepmode),
                wrapper=meter,
                compliance=compliance,
            )
        return RecipeModule(
            module_id="source.sweep_current",
            category="source",
            measure_mod="I_source_sweep_ac",
            args=(max_value, step_value, freq, high, low, sweepmode),
            wrapper=meter,
            compliance=compliance,
        )


    @staticmethod
    def biased_current_source(
        ac_value: float | str,
        bias_max: float | str,
        bias_step: float | str,
        *,
        freq: float | str,
        high: int | str,
        low: int | str,
        sweepmode: Literal[
            "0-max-0", "0--max-max-0", "0-max--max-max-0", "0-max", "manual"
        ],
        meter: Meter,
        compliance: float | str,
    ) -> RecipeModule:
        return RecipeModule(
            module_id="source.biased_current",
            category="source",
            measure_mod="I_source_biased_ac",
            args=(ac_value, freq, bias_max, bias_step, high, low, sweepmode),
            wrapper=meter,
            compliance=compliance,
        )


    @staticmethod
    def voltage_sense(
        *,
        high: int | str,
        low: int | str,
        comment: str = "",
        meter: Meter,
        ac_dc: Literal["ac", "dc"],
    ) -> RecipeModule:
        return RecipeModule(
            module_id="sense.voltage",
            category="sense",
            measure_mod=f"V_sense_{ac_dc}",
            args=(comment, high, low),
            wrapper=meter,
        )

    @staticmethod
    def current_sense(
        *,
        high: int | str,
        low: int | str,
        comment: str = "",
        meter: Meter,
        ac_dc: Literal["ac", "dc"],
    ) -> RecipeModule:
        return RecipeModule(
            module_id="sense.current",
            category="sense",
            measure_mod=f"I_sense_{ac_dc}",
            args=(comment, high, low),
            wrapper=meter,
        )


    @staticmethod
    def vary_magnetic_field(*, start: float | str, stop: float | str) -> RecipeModule:
        return RecipeModule(
            module_id="external.vary_magnetic_field",
            category="external",
            measure_mod="B_vary",
            args=(start, stop),
        )


    @staticmethod
    def sweep_magnetic_field(
        *, start: float | str, stop: float | str, step: float | str, 
        sweepmode: Literal["0-max-0", "0--max-max-0", "min-max", "manual"],
    ) -> RecipeModule:
        return RecipeModule(
            module_id="external.sweep_magnetic_field",
            category="external",
            measure_mod="B_sweep",
            args=(start, stop, step, sweepmode),
        )


    @staticmethod
    def fixed_magnetic_field(value: float | str) -> RecipeModule:
        return RecipeModule(
            module_id="external.fixed_magnetic_field",
            category="external",
            measure_mod="B_fixed",
            args=(value,),
        )

    @staticmethod
    def vary_temperature(*, start: float | str, stop: float | str) -> RecipeModule:
        return RecipeModule(
            module_id="external.vary_temperature",
            category="external",
            measure_mod="T_vary",
            args=(start, stop),
        )


    @staticmethod
    def sweep_temperature(
        *, start: float | str, stop: float | str, step: float | str, 
        sweepmode: Literal["0-max-0", "0--max-max-0", "min-max", "manual"],
    ) -> RecipeModule:
        return RecipeModule(
            module_id="external.sweep_temperature",
            category="external",
            measure_mod="T_sweep",
            args=(start, stop, step, sweepmode),
        )


    @staticmethod
    def fixed_temperature(value: float) -> RecipeModule:
        return RecipeModule(
            module_id="external.fixed_temperature",
            category="external",
            measure_mod="T_fixed",
            args=(value,),
        )

    @staticmethod
    def vary_angle(*, start: float | str, stop: float | str) -> RecipeModule:
        return RecipeModule(
            module_id="external.vary_angle",
            category="external",
            measure_mod="a_vary",
            args=(start, stop),
        )


    @staticmethod
    def sweep_angle(
        *, start: float | str, stop: float | str, step: float | str, 
        sweepmode: Literal["0-max-0", "0--max-max-0", "min-max", "manual"],
    ) -> RecipeModule:
        return RecipeModule(
            module_id="external.sweep_angle",
            category="external",
            measure_mod="a_sweep",
            args=(start, stop, step, sweepmode),
        )


    @staticmethod
    def fixed_angle(value: float) -> RecipeModule:
        return RecipeModule(
            module_id="external.fixed_angle",
            category="external",
            measure_mod="a_fixed",
            args=(value,),
        )

# ===========plot modules=============
class PlotModules:
    @staticmethod
    def overlay_series(
        row: int,
        col: int,
        x_col: PlotSeriesValue,
        y_col: PlotSeriesValue,
        *,
        group_col: str | int,
        group_values: Sequence[Any],
        record_columns: Sequence[str] | None = None,
        x_label: str = "",
        y_label: str = "",
        label_fmt: str | Callable[[Any, int], str] = "{value:g}",
        max_curves: int = 20,
    ) -> list[PlotSeries]:
        """Build up to max_curves overlaid PlotSeries grouped by integer index in group_col.

        Rows whose integer value in group_col exceeds max_curves - 1 are ignored
        in the live plot while still being recorded to CSV.
        """
        if isinstance(max_curves, bool) or not isinstance(max_curves, int) or max_curves < 1:
            logger.raise_error("max_curves must be a positive integer", ValueError, include_traceback=False)
        if not group_values:
            logger.raise_error("group_values must be nonempty", ValueError, include_traceback=False)
        if isinstance(group_col, int) and not isinstance(group_col, bool):
            group_idx_col = group_col
        elif isinstance(group_col, str):
            if record_columns is None or group_col not in record_columns:
                logger.raise_error(
                    f"group_col {group_col!r} requires record_columns containing it",
                    ValueError,
                    include_traceback=False,
                )
            group_idx_col = list(record_columns).index(group_col)
        else:
            logger.raise_error("group_col must be a column name or integer index", TypeError, include_traceback=False)

        count = min(len(group_values), max_curves)
        if len(group_values) > max_curves:
            logger.warning(
                "overlay_series capped at %d curves (%d groups requested); plotting first %d curves only",
                max_curves,
                len(group_values),
                max_curves,
            )

        series_list: list[PlotSeries] = []
        for idx in range(count):
            val = group_values[idx]
            label = label_fmt(val, idx) if callable(label_fmt) else label_fmt.format(value=val, index=idx)
            series_list.append(
                PlotSeries(
                    row,
                    col,
                    idx,
                    x_col,
                    y_col,
                    x_label,
                    y_label,
                    line_label=label,
                    when=lambda r, col_i=group_idx_col, target_i=idx: int(r[col_i]) == target_i,
                )
            )
        return series_list

    @staticmethod
    def mapped_plot(
        *,
        init_args: tuple[Any, ...],
        series: Sequence[PlotSeries],
        titles: list[list[str]] | None = None,
        saving_interval: float | None = 7,
        plotobj: Optional[DataManipulator] = None,
        use_dash: bool = False,
        extra_getters: Sequence[PlotGetter] = (),
        init_kwargs: dict[str, Any] | None = None,
        update_kwargs: dict[str, Any] | None = None,
        record_columns: Sequence[str] | None = None,
        refresh_interval_s: float = 0,
    ) -> PlotRecipe:
        """Build line/grid mappings using the shared live_plot_update interface.

        record_columns resolves named fields. refresh_interval_s throttles grid
        display only; line updates and grid acquisition still process every row.
        update_kwargs goes to live_plot_update for both kinds of plot, while each
        series' grid_update_kwargs goes to GridData.update. The runner flushes
        pending grid changes before stopping plot saving, including on failure.
        Unless with_str is explicitly set in update_kwargs, scalar line strings
        are converted to floats when possible; other strings enable with_str
        for that line update only. Recorded values are unchanged.
        """
        logger.validate(series, "mapped_plot requires at least one PlotSeries")
        plot_init_kwargs = dict(init_kwargs or {})
        if any(item.grid is not None for item in series):
            rows, cols = int(init_args[0]), int(init_args[1])
            types = [["scatter"] * cols for _ in range(rows)]
            for item in series:
                if item.grid is not None:
                    if item.line != 0 or item.z_col is None:
                        logger.raise_error("grid series require line=0 and z_col", ValueError, include_traceback=False)
                    types[item.row][item.col] = "heatmap"
            plot_init_kwargs.setdefault("plot_types", types)
        plot_init_kwargs["axes_labels"] = PlotModules._build_axes_labels(
            init_args=init_args,
            series=series,
        )
        if titles is not None:
            plot_init_kwargs["titles"] = titles
        line_labels = PlotModules._build_line_labels(
            init_args=init_args,
            series=series,
        )
        if any(label for row in line_labels for panel in row for label in panel):
            plot_init_kwargs["line_labels"] = line_labels

        update, flush = PlotModules._build_update(series, update_kwargs=update_kwargs,
                                                  record_columns=record_columns,
                                                  refresh_interval_s=refresh_interval_s)
        return PlotRecipe(
            plotobj=plotobj,
            init_args=init_args,
            init_kwargs=plot_init_kwargs,
            update=update,
            flush=flush,
            extra_getters=extra_getters,
            saving_interval=saving_interval,
            inline_jupyter=not use_dash,
        )

    @staticmethod
    def _build_axes_labels(
        *,
        init_args: tuple[Any, ...],
        series: Sequence[PlotSeries],
    ) -> list[list[list[str]]]:
        rows = int(init_args[0]) if len(init_args) >= 1 else 1
        cols = int(init_args[1]) if len(init_args) >= 1 else 1
        axes_labels = [[["", ""] for _ in range(cols)] for _ in range(rows)]
        for item in series:
            axes_labels[item.row][item.col] = [item.x_label, item.y_label]
        return axes_labels

    @staticmethod
    def _build_line_labels(
        *,
        init_args: tuple[Any, ...],
        series: Sequence[PlotSeries],
    ) -> list[list[list[str]]]:
        rows = int(init_args[0]) if len(init_args) >= 1 else 1
        cols = int(init_args[1]) if len(init_args) >= 1 else 1
        lines_per_fig = int(init_args[2]) if len(init_args) >= 3 else 2
        line_labels = [
            [["" for _ in range(lines_per_fig)] for _ in range(cols)]
            for _ in range(rows)
        ]
        for item in series:
            logger.validate(
                0 <= item.line < lines_per_fig,
                f"PlotSeries line index {item.line} is outside lines_per_fig={lines_per_fig}",
            )
            if item.line_label is None:
                continue
            panel_labels = line_labels[item.row][item.col]
            panel_labels[item.line] = item.line_label
        return line_labels

    @staticmethod
    def _build_update(
        series: Sequence[PlotSeries],
        *,
        update_kwargs: dict[str, Any] | None = None,
        record_columns: Sequence[str] | None = None,
        refresh_interval_s: float = 0,
    ) -> tuple[PlotUpdate, PlotFlush]:
        _validate_nonnegative(refresh_interval_s, "refresh_interval_s")
        columns = [] if record_columns is None else list(record_columns)
        if len(set(columns)) != len(columns):
            logger.raise_error("record_columns must be unique", ValueError, include_traceback=False)

        def resolve_column(value: PlotSeriesValue) -> ResolvedPlotSeriesValue:
            if isinstance(value, str):
                if value not in columns:
                    logger.raise_error(f"record column {value!r} is not in record_columns", ValueError, include_traceback=False)
                return columns.index(value)
            return value

        bindings = [(item, resolve_column(item.x_col), resolve_column(item.y_col),
                     None if item.z_col is None else resolve_column(item.z_col)) for item in series]
        max_col = max(
            (
                value
                for _, x, y, z in bindings
                for value in (x, y, z)
                if isinstance(value, int)
            ),
            default=None,
        )
        plot_update_kwargs = dict(update_kwargs or {})
        logger.validate(
            "incremental" not in plot_update_kwargs,
            "mapped_plot update_kwargs must not set incremental",
        )
        # Keep one pending grid per trace. Every sample updates GridData below;
        # only the expensive transfer to the live figure is throttled.
        dirty: dict[tuple[int, int, int], PlotSeries] = {}
        last_refresh: float | None = None

        def flush(plotobj: DataManipulator) -> None:
            nonlocal last_refresh
            if dirty:
                items = list(dirty.values())
                if len(items) == 1:
                    item = items[0]
                    plotobj.live_plot_update(item.row, item.col, item.line, item.grid,
                                             **plot_update_kwargs)
                else:
                    plotobj.live_plot_update(tuple(i.row for i in items), tuple(i.col for i in items),
                                             tuple(i.line for i in items), [i.grid for i in items],
                                             **plot_update_kwargs)
                # Clear only after the whole batch succeeds, so a failed update
                # cannot silently discard pending measurements.
                dirty.clear()
                last_refresh = time.monotonic()

        def update(plotobj: DataManipulator, records: RecordTuple) -> None:
            if max_col is not None:
                logger.validate(
                    len(records) > max_col,
                    f"plot mapping needs record column {max_col}, got {len(records)} columns",
                )
            for item, x, y, z in bindings:
                if item.when is not None and not item.when(records):
                    continue
                if item.grid is not None:
                    if z is None:
                        logger.raise_error("grid series require z_col", ValueError, include_traceback=False)
                    item.grid.update(PlotModules._resolve_series_value(x, records),
                                     PlotModules._resolve_series_value(y, records),
                                     PlotModules._resolve_series_value(z, records),
                                     **item.grid_update_kwargs)
                    dirty[item.row, item.col, item.line] = item
                    continue
                values = [PlotModules._resolve_series_value(x, records),
                          PlotModules._resolve_series_value(y, records)]
                line_kwargs = dict(plot_update_kwargs)
                if "with_str" not in line_kwargs:
                    for index, value in enumerate(values):
                        if isinstance(value, str):
                            try:
                                values[index] = float(value)
                            except ValueError:
                                # Time/category strings are valid line coordinates.
                                # Convert the other axis independently so numeric
                                # strings remain numeric even on a string-valued line.
                                line_kwargs["with_str"] = True
                plotobj.live_plot_update(
                    item.row,
                    item.col,
                    item.line,
                    values[0],
                    values[1],
                    incremental=True,
                    **line_kwargs,
                )
            if last_refresh is None or time.monotonic() - last_refresh >= refresh_interval_s:
                flush(plotobj)

        return update, flush

    @staticmethod
    def _resolve_series_value(
        value: ResolvedPlotSeriesValue,
        records: RecordTuple,
    ) -> Any:
        if callable(value):
            return value(records)
        return records[value]
