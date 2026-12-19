import json
from dataclasses import asdict
from inspect import GEN_CLOSED, getgeneratorstate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pandas as pd
import pytest

from pyomnix import DataManipulator
from pyflexlab.equip_wrapper import ACSourceMeter
from pyflexlab.equip_wrapper.simulated import SimITC, SimMag, SimMeter
from pyflexlab.file_organizer import FileOrganizer
from pyflexlab.measure_manager import MeasureManager, ReadWindow
from pyflexlab.measure_flow import MeasureFlow, MeasurementRecipe, RecordSource, PulseStep, PULSE_COLUMNS
from pyflexlab.recipe_builders import MeasureModules, RecipeOptions, assemble_recipe, PlotModules, PlotSeries


@pytest.fixture
def flow(instant_meter_io):
    # Offline runner; individual fixtures supply project paths and instruments.
    instance = object.__new__(MeasureFlow)
    instance._csv_fast_writer = None
    yield instance
    instance.record_finalize()


@pytest.fixture
def scan_hardware(flow, tmp_path, monkeypatch):
    """Exercise real preparation/source/sense/naming code with instrument I/O replaced."""
    template = Path(__file__).resolve().parents[1] / "pyflexlab/templates/measure_types.json"
    monkeypatch.setattr(FileOrganizer, "measure_types_json", json.loads(template.read_text()))
    flow._out_database_dir_proj = tmp_path
    monkeypatch.setattr(flow, "add_measurement", lambda *a: None)
    state, events = {}, []
    sources = [SimMeter(), SimMeter()]
    sense = SimMeter()
    for index, meter in enumerate(sources):
        def output(value, *, index=index, **kwargs):
            state[index] = value
            events.append(f"source{index}")
            assert kwargs["compliance"] == .001
            return value
        meter.setup = Mock()
        meter.uni_output = Mock(side_effect=output)
        meter.ramp_output = Mock()
        meter.output_switch = Mock()
    def read(type_str):
        events.append("read")
        return state[0] + 10 * state[1]
    sense.setup = Mock()
    sense.sense = Mock(side_effect=read)
    recipe = assemble_recipe(
        *(MeasureModules.sweep_voltage_source(.2, .1, high=1, low=0,
            sweepmode="manual", meter=meter, compliance="1mA") for meter in sources),
        MeasureModules.voltage_sense(high=1, low=0, meter=sense, ac_dc="dc"),
        options=RecipeOptions(source_wait=0, appendix_str="scan"), shutdown=sources,
    )
    return SimpleNamespace(recipe=recipe, sources=sources, sense=sense, events=events)


@pytest.fixture
def ordinary_recipe(flow, tmp_path, monkeypatch):
    """Use the real file/recipe pipeline, replacing only instrument operations."""
    template = Path(__file__).resolve().parents[1] / "pyflexlab/templates/measure_types.json"
    monkeypatch.setattr(FileOrganizer, "measure_types_json", json.loads(template.read_text()))
    monkeypatch.setattr(flow, "get_filepath", lambda *a, **kw: tmp_path / (
        "data.png" if kw.get("plot") else "data.csv"))
    monkeypatch.setattr(flow, "add_measurement", lambda *a: None)
    monkeypatch.setattr(flow, "sense_apply", lambda *a, **kw: iter([.25, .5]))
    return MeasurementRecipe(
        ("V_sense_dc",), args=("", 1, 0), wrapper_lst=[SimpleNamespace(setup=Mock())],
        measure_kwargs={"with_timer": False},
    )


def test_repeated_recipe_backs_up_csv_only(flow, ordinary_recipe, tmp_path, monkeypatch):
    csv_path = tmp_path / "data.csv"
    previous_csv = None
    for run in range(3):
        values = [run + .25, run + .5]
        monkeypatch.setattr(flow, "sense_apply", lambda *a, **kw: iter(values))
        flow.run_recipe(ordinary_recipe)
        assert pd.read_csv(csv_path).V.tolist() == values
        if run:
            assert (tmp_path / "data.csv.bak").read_bytes() == previous_csv
        previous_csv = csv_path.read_bytes()
    assert ordinary_recipe.wrapper_lst[0].setup.call_count == 3
    assert {p.name for p in tmp_path.iterdir()} == {"data.csv", "data.csv.bak"}


def test_custom_source_ignores_companion_json_and_preserves_existing_csv(flow, tmp_path):
    source = RecordSource(Mock(return_value=iter([(1.,)])), ("V",), tmp_path / "data.csv")
    companion = tmp_path / "data.metadata.json"
    companion.write_text('{"old": true}', encoding="utf-8")
    original = companion.read_bytes()
    recipe = MeasurementRecipe((), record_source=source)
    flow.run_recipe(recipe)
    csv_content = source.file_path.read_bytes()
    with pytest.raises(FileExistsError):
        flow.run_recipe(recipe)
    source.factory.assert_called_once_with()
    assert source.file_path.read_bytes() == csv_content
    assert companion.read_bytes() == original
    assert {p.name for p in tmp_path.iterdir()} == {"data.csv", "data.metadata.json"}


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_numpy_calibration_scan_records_csv_only(flow, tmp_path, dtype, scan_hardware):
    plan = MeasureManager.create_scan_plan([0, .1], [0], offset=np.array([1, 2], dtype=dtype))
    recipe = flow.scan_recipe(plan, scan_hardware.recipe, reading_columns=("V",))
    mea_dict = flow.run_recipe(recipe)
    frame = pd.read_csv(mea_dict["file_path"])
    np.testing.assert_allclose(frame.V_top, [1., 1.1, 1.])
    np.testing.assert_allclose(frame.V_bottom, [2., 2., 2.])
    assert len(frame) == len(plan.points)
    assert list(tmp_path.rglob("*.json")) == []
    assert list(tmp_path.rglob("*.csv")) == [mea_dict["file_path"]]


def test_affine_calibration_roundtrip_and_boundaries():
    matrix, offset = [[-1, 1], [17.57, 17.57]], [-.4, -18]
    x, y = np.meshgrid([-.5, 0, .5], [0, 1])
    a, b = MeasureManager.coordinate_transform(x, y, matrix=matrix, offset=offset)
    xx, yy = MeasureManager.coordinate_transform(a, b, matrix=matrix, offset=offset, inverse=True)
    np.testing.assert_allclose(xx, x, atol=1e-14)
    np.testing.assert_allclose(yy, y, atol=1e-14)
    with pytest.raises(ValueError, match="limits"):
        MeasureManager.coordinate_transform(10, 10, matrix=matrix, limits=[[-1, 1], [-2, 2]])
    with pytest.raises(np.linalg.LinAlgError):
        MeasureManager.coordinate_transform(0, 0, matrix=[[1, 1], [2, 2]])


@pytest.mark.parametrize("start,first,directions", [("low", [0, 1, 2, 1, 0], [1, 1, 1, -1, -1]),
                                                    ("high", [2, 1, 0, 1, 2], [-1, -1, -1, 1, 1])])
def test_scan_plan_roundtrip_repeats_and_manual_tables(start, first, directions):
    plan = MeasureManager.create_scan_plan([0, 1, 2], [10, 20], repeats=3, start=start)
    assert len(plan.points) == 30
    assert plan.points.scan_id.nunique() == 6
    assert plan.points.cycle_id.nunique() == 3
    assert list(plan.points.ix[:5]) == first
    assert list(plan.points.direction[:5]) == directions
    assert list(plan.points.point_id) == list(range(30))
    assert len(plan.sweep_tables) == 2 and len(plan.sweep_tables[0]) == 30
    assert plan.grid().shape == (2, 3)
    assert plan.metadata["planned_points"] == len(plan.points)


def test_constrained_scan_reports_omissions_without_clipping():
    with pytest.raises(ValueError, match="outside"):
        MeasureManager.create_scan_plan([-1, 0, 1], [0, 3], limits=[[-1, 1], [-1, 1]])
    plan = MeasureManager.create_scan_plan([-1, 0, 1], [0, 3], limits=[[-1, 1], [-1, 1]],
                                           out_of_bounds="omit")
    assert plan.metadata["skipped_rows"] == [1]
    assert not plan.valid[1].any()
    assert set(plan.points.iy) == {0}
    assert list(plan.points.V_top) == [-1, 0, 1, 0, -1]


def test_real_runner_records_scan_and_flushes_grid(flow, tmp_path, scan_hardware, monkeypatch):
    plan = MeasureManager.create_scan_plan([0, .1, .2], [0, .1])
    up, down = plan.grid(), plan.grid()
    columns = (*plan.columns, "elapsed_s", "V_read")
    direction_index = columns.index("direction")
    plot = PlotModules.mapped_plot(
        init_args=(1, 2, 1), record_columns=columns, saving_interval=None,
        refresh_interval_s=3600, init_kwargs={"show": False},
        series=tuple(PlotSeries(0, col, 0, "ix", "iy", z_col="V_read", grid=grid,
                                when=lambda record, sign=sign: record[direction_index] == sign,
                                grid_update_kwargs={"indices": True})
                     for col, (grid, sign) in enumerate([(up, 1), (down, -1)])))
    plot.plotobj = DataManipulator(1)
    scan_hardware.recipe.plot = plot
    recipe = flow.scan_recipe(plan, scan_hardware.recipe, reading_columns=("V_read",),
                              wait=lambda: scan_hardware.events.append("wait"))
    prepare = Mock(wraps=flow.get_measure_dict)
    monkeypatch.setattr(flow, "get_measure_dict", prepare)
    assert not scan_hardware.events
    assert recipe.record_source is None
    mea_dict = flow.run_recipe(recipe)
    assert prepare.called
    assert prepare.call_args_list[0].kwargs["if_combine_gen"] is False
    assert mea_dict["swp_idx"] == [columns.index(name) for name in plan.source_names]
    frame = pd.read_csv(mea_dict["file_path"])
    assert len(frame) == len(plan.points)
    np.testing.assert_allclose(frame[list(plan.columns)], plan.points)
    np.testing.assert_allclose(frame.V_read, plan.points.x + 10 * plan.points.y)
    assert scan_hardware.events == ["source0", "source1", "wait", "read"] * len(frame)
    for index, meter in enumerate(scan_hardware.sources):
        meter.setup.assert_called_once_with(function="source", source_type="V", ac_dc="dc")
        meter.ramp_output.assert_called_once()
        np.testing.assert_allclose([call.args[0] for call in meter.uni_output.call_args_list],
                                   plan.sweep_tables[index])
        meter.output_switch.assert_called_once_with("off")
    assert tuple(frame.columns) == columns
    assert up.complete
    assert np.isnan(down.z[:, -1]).all()  # The turnaround was sampled once, on up.
    np.testing.assert_allclose(plot.plotobj.go_f.data[0].z, up.z, equal_nan=True)
    np.testing.assert_allclose(plot.plotobj.go_f.data[1].z, down.z, equal_nan=True)
    assert "swpmodemanual" in mea_dict["file_path"].name
    assert mea_dict["file_path"].name.endswith("-scan.csv")
    assert list(tmp_path.rglob("*.json")) == []
    assert flow._csv_fast_writer is None


@pytest.mark.parametrize("mode,start", [("forward", "high"), ("roundtrip", "low")])
def test_scan_recipe_preserves_order_hooks_and_can_run_again(flow, scan_hardware, mode, start):
    plan = MeasureManager.create_scan_plan([0, .1, .2], [0, .1, 1], mode=mode,
        start=start, repeats=2, limits=[[-.1, .3], [-.1, .2]], out_of_bounds="omit")
    original = scan_hardware.recipe
    prepared, measured, recorded = [], [], []
    original.after_prepare = lambda mea: prepared.append(tuple(mea["swp_idx"]))
    original.on_measure = measured.append
    original.on_record = recorded.append
    original.extra_record_columns = ("temperature",)
    original.extra_record_getters = (lambda: 4.2,)
    recipe = flow.scan_recipe(plan, original, reading_columns=("V_read",))
    assert original.measure_kwargs == {"source_wait": 0, "appendix_str": "scan"}
    previous = None
    for _ in range(2):
        mea = flow.run_recipe(recipe)
        frame = pd.read_csv(mea["file_path"])
        np.testing.assert_allclose(frame[list(plan.columns)], plan.points)
        np.testing.assert_allclose(frame.temperature, 4.2)
        if previous is not None:
            assert mea["file_path"].with_suffix(".csv.bak").read_bytes() == previous
        previous = mea["file_path"].read_bytes()
    assert prepared == [(8, 9), (8, 9)]
    assert len(measured) == len(recorded) == 2 * len(plan.points)
    assert all(len(row) == len(plan.columns) + 2 for row in measured)
    assert all(len(row) == len(plan.columns) + 3 for row in recorded)


def test_scan_recipe_flattens_multiple_and_ac_senses(flow, scan_hardware):
    plan = MeasureManager.create_scan_plan([.1], [.2], mode="forward")
    recipe = scan_hardware.recipe
    ac_meter = SimMeter(sense_model=lambda: (-3., 4.))
    recipe.measure_mods += ("V_sense_ac",)
    recipe.args += ("lockin", 1, 0)
    recipe.wrapper_lst.append(ac_meter)
    columns = ("V_read", "X", "Y", "R", "phase")
    result = flow.run_recipe(flow.scan_recipe(plan, recipe, reading_columns=columns))
    frame = pd.read_csv(result["file_path"])
    assert tuple(frame.columns) == (*plan.columns, "elapsed_s", *columns)
    np.testing.assert_allclose(frame[list(columns)], [[2.1, -3., 4., 5., 126.86989765]])


@pytest.mark.parametrize("columns", [(), ("a", "b"), ("point_id",)])
def test_scan_recipe_rejects_invalid_columns_before_instrument_io(flow, scan_hardware, columns):
    plan = MeasureManager.create_scan_plan([0, .1], [0])
    with pytest.raises(ValueError, match="column"):
        flow.scan_recipe(plan, scan_hardware.recipe, reading_columns=columns)
    for meter in scan_hardware.sources:
        meter.setup.assert_not_called()
        meter.uni_output.assert_not_called()


@pytest.mark.parametrize("bad_generator", [0, 2])
def test_scan_records_rejects_short_generators_and_closes_children(flow, bad_generator):
    plan = MeasureManager.create_scan_plan([0, .1], [0])
    generators = [iter(values for values in table) for table in (*plan.sweep_tables, [1.] * 3)]
    generators[bad_generator] = (value for value in [0.])
    rows = flow.scan_records(plan, generators)
    next(rows)
    with pytest.raises(RuntimeError, match="ended before point 1"):
        next(rows)
    assert all(getgeneratorstate(generator) == GEN_CLOSED for generator in generators)


def test_scan_records_closes_children_on_manual_stop(flow):
    plan = MeasureManager.create_scan_plan([0, .1], [0])
    generators = [(value for value in table) for table in (*plan.sweep_tables, [1.] * 3)]
    rows = flow.scan_records(plan, generators)
    next(rows)
    rows.close()
    assert all(getgeneratorstate(generator) == GEN_CLOSED for generator in generators)


def test_scan_recipe_rejects_nonfinite_reads(flow, scan_hardware, tmp_path):
    plan = MeasureManager.create_scan_plan([0, .1], [0])
    scan_hardware.sense.sense.side_effect = [1., float("nan")]
    recipe = flow.scan_recipe(plan, scan_hardware.recipe, reading_columns=("V_read",))
    with pytest.raises(ValueError, match="finite"):
        flow.run_recipe(recipe)
    assert len(pd.read_csv(next(tmp_path.rglob("*.csv")))) == 1
    assert flow._csv_fast_writer is None


@pytest.mark.parametrize("ac_dc", ["ac", "dc"])
def test_manual_single_point_sweep_still_ramps(flow, scan_hardware, ac_dc):
    meter = scan_hardware.sources[0]
    rows = flow.source_sweep_apply("V", ac_dc, meter, max_value="100mV",
        step_value="10mV", compliance="1mA", freq=17 if ac_dc == "ac" else None,
        sweepmode="manual", sweep_table=["100mV"], source_wait=0)
    assert list(rows) == [.1]
    assert meter.ramp_output.call_args.args == ("volt", .1)
    meter.uni_output.assert_called_once()


@pytest.mark.parametrize("table,allow_large_jump", [(None, False), ([], False), ([], True)])
def test_manual_empty_table_is_rejected(flow, scan_hardware, table, allow_large_jump):
    meter = scan_hardware.sources[0]
    with pytest.raises(ValueError, match="nonempty"):
        list(flow.source_sweep_apply("V", "dc", meter, max_value=.1, step_value=.1,
            compliance="1mA", sweepmode="manual", sweep_table=table,
            allow_large_jump=allow_large_jump, source_wait=0))
    meter.ramp_output.assert_not_called()
    meter.uni_output.assert_not_called()


def test_scan_keeps_manual_jump_validation(flow, scan_hardware):
    plan = MeasureManager.create_scan_plan([0, 1], [0])
    recipe = flow.scan_recipe(plan, scan_hardware.recipe, reading_columns=("V_read",))
    with pytest.raises(ValueError, match="large jump"):
        flow.run_recipe(recipe)
    scan_hardware.sources[0].ramp_output.assert_not_called()
    scan_hardware.sources[0].uni_output.assert_not_called()


@pytest.mark.parametrize("panel_count", [1, 2])
def test_throttled_grid_updates_forward_options_and_flush_every_sample(monkeypatch, panel_count):
    import pyflexlab.recipe_builders as module
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    plan = MeasureManager.create_scan_plan([0, 1], [0])
    grids = [plan.grid() for _ in range(panel_count)]
    plot = PlotModules.mapped_plot(
        init_args=(1, panel_count, 1), saving_interval=None, refresh_interval_s=10,
        init_kwargs={"show": False}, update_kwargs={"with_str": False},
        series=[PlotSeries(0, col, 0, 0, 1, z_col=2, grid=grid,
                           grid_update_kwargs={"indices": True}) for col, grid in enumerate(grids)],
    )
    plotobj = DataManipulator(1)
    plotobj.live_plot_init(*plot.init_args, **plot.init_kwargs)
    update = Mock(wraps=plotobj.live_plot_update)
    monkeypatch.setattr(plotobj, "live_plot_update", update)
    plot.update(plotobj, (0, 0, 1.))
    clock.now = 1.
    plot.update(plotobj, (1, 0, 2.))
    assert update.call_count == 1
    assert all(grid.complete for grid in grids)
    assert np.isnan(plotobj.go_f.data[0].z[0][1])
    plot.flush(plotobj)
    assert update.call_count == 2
    assert all(call.kwargs == {"with_str": False} for call in update.call_args_list)
    for trace in plotobj.go_f.data:
        np.testing.assert_allclose(trace.z, [[1., 2.]])
    plot.flush(plotobj)
    assert update.call_count == 2  # Nothing pending after a successful flush.


def test_failed_scan_flushes_grid_before_stopping_plot(flow, tmp_path, monkeypatch):
    grid = MeasureManager.create_scan_plan([0, 1], [0]).grid()
    plotobj = DataManipulator(1)
    final_snapshots = []
    monkeypatch.setattr(plotobj, "stop_saving", lambda: final_snapshots.append(
        np.array(plotobj.go_f.data[0].z, dtype=float)))
    plot = PlotModules.mapped_plot(
        init_args=(1, 1, 1), plotobj=plotobj, saving_interval=None,
        refresh_interval_s=3600, init_kwargs={"show": False},
        series=[PlotSeries(0, 0, 0, 0, 1, z_col=2, grid=grid)],
    )
    def rows():
        yield 0., 0., 1.
        yield 1., 0., 2.
        raise RuntimeError("read failed")
    source = RecordSource(rows, ("x", "y", "V"), tmp_path / "failed.csv")
    shutdown = Mock(spec=lambda: None)
    with pytest.raises(RuntimeError, match="read failed"):
        flow.run_recipe(MeasurementRecipe((), record_source=source, plot=plot, shutdown=(shutdown,)))
    np.testing.assert_allclose(final_snapshots, [[[1., 2.]]])
    assert len(pd.read_csv(source.file_path)) == 2
    shutdown.assert_called_once_with()
    assert flow._csv_fast_writer is None


@pytest.mark.parametrize("use_grid", [False, True])
def test_plot_options_are_validated_by_the_shared_live_update(use_grid):
    grid = MeasureManager.create_scan_plan([0, 1], [0]).grid() if use_grid else None
    plot = PlotModules.mapped_plot(
        init_args=(1, 1, 1), init_kwargs={"show": False}, update_kwargs={"max_points": 0},
        series=[PlotSeries(0, 0, 0, 0, 1, z_col=2 if use_grid else None, grid=grid)],
    )
    plotobj = DataManipulator(1)
    plotobj.live_plot_init(*plot.init_args, **plot.init_kwargs)
    with pytest.raises(ValueError, match="max_points"):
        plot.update(plotobj, (0., 0., 1.))


@pytest.mark.parametrize("failure", ["source", "wait", "read"])
def test_runner_failure_closes_record_and_runs_shutdown(flow, tmp_path, scan_hardware, failure):
    plan = MeasureManager.create_scan_plan([0, .1], [0])
    wait = Mock()
    if failure == "source":
        scan_hardware.sources[0].uni_output.side_effect = [0., RuntimeError("source failed")]
        scan_hardware.sense.sense.side_effect = [1.]
    elif failure == "wait":
        wait.side_effect = [None, RuntimeError("wait failed")]
    else:
        scan_hardware.sense.sense.side_effect = [1., RuntimeError("read failed")]
    recipe = flow.scan_recipe(plan, scan_hardware.recipe, reading_columns=("V_read",), wait=wait)
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        flow.run_recipe(recipe)
    assert len(pd.read_csv(next(tmp_path.rglob("*.csv")))) == 1
    for meter in scan_hardware.sources:
        meter.output_switch.assert_called_once_with("off")
    assert flow._csv_fast_writer is None


def test_voltage_pulse_settings_are_recorded_without_changing_legacy_schema(flow):
    steps = [PulseStep(.5, 0, settings={"V_top": 1, "V_bottom": 2}) for _ in range(2)]
    actions = []
    rows = list(flow.pulse_records(steps, apply=lambda s: actions.append(dict(s.settings)),
                restore_read=lambda: actions.append("read"), read=lambda: .001,
                read_bias=1e-6, window=ReadWindow(samples=2, interval_s=0),
                setting_columns=("V_top", "V_bottom")))
    columns = flow.pulse_columns(value_col="V_read", setting_columns=("V_top", "V_bottom"))
    frame = pd.DataFrame(rows, columns=columns)
    assert list(frame.pulse_id) == [0, 0, 1, 1]
    assert list(frame.V_read) == [.001]*4
    assert list(frame.V_bottom) == [2]*4 and actions.count("read") == 2
    assert flow.pulse_columns() == PULSE_COLUMNS
    assert asdict(PulseStep(1, 0))["value"] == 1
    legacy = list(flow.pulse_records([PulseStep(1, 0)], apply=lambda s: None,
                  restore_read=lambda: None, read=lambda: 1e-9, read_bias=.003,
                  window=ReadWindow(samples=1, interval_s=0)))
    assert len(legacy[0]) == 10


def test_pulse_apply_failure_restores_read_state(flow):
    actions = []
    def fail(step):
        raise RuntimeError("write failed")
    with pytest.raises(RuntimeError, match="write failed"):
        list(flow.pulse_records([PulseStep(1, 0)], apply=fail,
             restore_read=lambda: actions.append("restored"), read=lambda: 0.,
             read_bias=.003, window=ReadWindow(samples=1)))
    assert actions == ["restored"]


def test_filename_index_preserves_repeated_parameter_values(tmp_path):
    files = [tmp_path / f"scan-n1-repeat{i}.csv" for i in range(2)]
    for file in files:
        file.write_text("V\n1\n")
    table = FileOrganizer.index_measurements(
        files, pattern=r"scan-n(?P<n>\d+)-repeat(?P<repeat>\d+)",
    )
    assert len(table) == 2 and list(table.n) == ["1", "1"]
    assert list(table.repeat) == ["0", "1"]
    assert list(table.columns) == ["path", "bytes", "n", "repeat"]


def test_wait_requires_consecutive_passing_readings_and_has_deadline(monkeypatch):
    import pyflexlab.measure_manager as module
    class Clock:
        now = 0.
        def monotonic(self):
            return self.now
        def sleep(self, seconds):
            self.now += seconds
    clock = Clock()
    monkeypatch.setattr(module, "time", clock)
    readings = iter([0, 0, 2, 0, 0, 0])
    result = MeasureManager.wait_until(lambda: next(readings), lambda x: x < 1,
                                       timeout=2, interval=.1, consecutive=3)
    assert result.samples == 6
    with pytest.raises(TimeoutError):
        MeasureManager.wait_until(lambda: 2, lambda x: x < 1, timeout=.15, interval=.1)


def test_stable_read_window_keeps_minimum_samples_and_rejects_nan():
    readings = iter([1, 1.1, 1.1, 1.1])
    rows = list(MeasureManager.read_window(lambda: next(readings),
                ReadWindow(until_stable=True, min_samples=4, consecutive=2,
                           atol=0, rtol=0, timeout_s=1, interval_s=0)))
    assert len(rows) == 4 and [row[0] for row in rows] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="nonfinite"):
        list(MeasureManager.read_window(lambda: float("nan"), ReadWindow(samples=1)))


def test_explicit_non_visa_initialization_keeps_default_behavior(monkeypatch):
    import pyflexlab.measure_manager as module
    monkeypatch.setattr(FileOrganizer, "__init__", lambda self, *a, **k: None)
    calls = []
    manager = object()
    monkeypatch.setattr(module.pyvisa, "ResourceManager", lambda: calls.append(True) or manager)
    offline = MeasureFlow("offline", connect_visa=False)
    assert not calls and offline._rm is None
    with pytest.raises(RuntimeError, match="disabled"):
        offline.list_visa_resources()
    default = MeasureFlow("default")
    assert calls == [True] and default._rm is manager


@pytest.mark.parametrize("fixed_first", [True, False])
def test_scan_recipe_supports_fixed_sources_and_fixed_externals(flow, tmp_path, monkeypatch, fixed_first):
    template = Path(__file__).resolve().parents[1] / "pyflexlab/templates/measure_types.json"
    monkeypatch.setattr(FileOrganizer, "measure_types_json", json.loads(template.read_text()))
    flow._out_database_dir_proj = tmp_path
    monkeypatch.setattr(flow, "add_measurement", lambda *a: None)

    itc = SimITC(instant=True)
    itc.ramp_to_temperature = Mock(wraps=itc.ramp_to_temperature)
    flow.instrs = {"itc": itc}

    ds_meter = SimMeter()
    tg_meter = SimMeter()
    bg_meter = SimMeter()
    ds_meter.set_sense_model(lambda: ds_meter.get_output_status()[0] * 1e-6)
    tg_meter.set_sense_model(lambda: tg_meter.get_output_status()[0] * 1e-10)
    bg_meter.set_sense_model(lambda: bg_meter.get_output_status()[0] * 1e-10)
    ds_meter.output_switch = Mock(wraps=ds_meter.output_switch)

    plan = MeasureManager.create_scan_plan([0.0, 0.1], [-0.2], mode="roundtrip", source_names=("V_top", "V_bottom"))
    fixed_mod = MeasureModules.fixed_voltage_source(-0.7, high=15, low=16, meter=ds_meter, compliance="2uA")
    sweep_tg = MeasureModules.sweep_voltage_source(0.5, 0.1, high=18, low=0, sweepmode="manual", meter=tg_meter, compliance="4nA")
    sweep_bg = MeasureModules.sweep_voltage_source(0.5, 0.1, high=12, low=0, sweepmode="manual", meter=bg_meter, compliance="4nA")
    source_mods = (fixed_mod, sweep_tg, sweep_bg) if fixed_first else (sweep_tg, sweep_bg, fixed_mod)

    base = assemble_recipe(
        *source_mods,
        MeasureModules.current_sense(high=15, low=16, meter=ds_meter, ac_dc="dc"),
        MeasureModules.current_sense(high=18, low=0, meter=tg_meter, ac_dc="dc"),
        MeasureModules.current_sense(high=12, low=0, meter=bg_meter, ac_dc="dc"),
        MeasureModules.fixed_temperature(295.0),
        options=RecipeOptions(source_wait=0, appendix_str="3src"),
        shutdown=(ds_meter,),
    )
    recipe = flow.scan_recipe(
        plan, base,
        fixed_source_columns=("V_ds_set",),
        reading_columns=("I_ds", "I_tg", "I_bg", "T"),
    )
    mea = flow.run_recipe(recipe)
    assert mea["swp_idx"] == [8, 9]
    frame = pd.read_csv(mea["file_path"])
    assert tuple(frame.columns) == (*plan.columns, "V_ds_set", "elapsed_s", "I_ds", "I_tg", "I_bg", "T")
    np.testing.assert_allclose(frame["V_top"], plan.points["V_top"])
    np.testing.assert_allclose(frame["V_bottom"], plan.points["V_bottom"])
    np.testing.assert_allclose(frame["V_ds_set"], -0.7)
    np.testing.assert_allclose(frame["I_ds"], -0.7e-6)
    np.testing.assert_allclose(frame["I_tg"], frame["V_top"] * 1e-10)
    np.testing.assert_allclose(frame["I_bg"], frame["V_bottom"] * 1e-10)
    np.testing.assert_allclose(frame["T"], 295.0)
    itc.ramp_to_temperature.assert_called_once_with(295.0, wait=True)
    assert ds_meter.output_switch.call_args_list.count(call("off")) == 1
    assert ds_meter.get_output_status()[:2] == pytest.approx((0, -0.7))


def test_scan_recipe_rejects_invalid_fixed_columns_and_nonfixed_externals(flow, scan_hardware):
    plan = MeasureManager.create_scan_plan([0.0, 0.1], [0.0])
    # Extra fixed_source_columns when no fixed source exists
    with pytest.raises(ValueError, match="fixed_source_columns"):
        flow.scan_recipe(plan, scan_hardware.recipe, fixed_source_columns=("V_ds",), reading_columns=("V",))

    # Fixed source present without matching fixed_source_columns
    extra_src = SimMeter()
    extra_src.setup = Mock()
    recipe_with_fixed = assemble_recipe(
        MeasureModules.fixed_voltage_source(-0.5, high=1, low=0, meter=extra_src, compliance="1mA"),
        *(MeasureModules.sweep_voltage_source(.2, .1, high=1, low=0,
            sweepmode="manual", meter=m, compliance="1mA") for m in scan_hardware.sources),
        MeasureModules.voltage_sense(high=1, low=0, meter=scan_hardware.sense, ac_dc="dc"),
        options=RecipeOptions(source_wait=0),
    )
    with pytest.raises(ValueError, match="fixed_source_columns"):
        flow.scan_recipe(plan, recipe_with_fixed, reading_columns=("V",))
    extra_src.setup.assert_not_called()

    # Fixed external requires its column name in reading_columns
    recipe_with_temp = assemble_recipe(
        *(MeasureModules.sweep_voltage_source(.2, .1, high=1, low=0,
            sweepmode="manual", meter=m, compliance="1mA") for m in scan_hardware.sources),
        MeasureModules.voltage_sense(high=1, low=0, meter=scan_hardware.sense, ac_dc="dc"),
        MeasureModules.fixed_temperature(300.0),
        options=RecipeOptions(source_wait=0),
    )
    with pytest.raises(ValueError, match="column"):
        flow.scan_recipe(plan, recipe_with_temp, reading_columns=("V",))

    # Vary external is rejected
    recipe_with_vary = assemble_recipe(
        *(MeasureModules.sweep_voltage_source(.2, .1, high=1, low=0,
            sweepmode="manual", meter=m, compliance="1mA") for m in scan_hardware.sources),
        MeasureModules.voltage_sense(high=1, low=0, meter=scan_hardware.sense, ac_dc="dc"),
        MeasureModules.vary_temperature(start=300.0, stop=2.0),
        options=RecipeOptions(source_wait=0),
    )
    with pytest.raises(ValueError, match="scan recipes require"):
        flow.scan_recipe(plan, recipe_with_vary, reading_columns=("V", "T"))


def test_read_window_on_timeout_stop_and_validation(flow, monkeypatch):
    import pyflexlab.measure_manager as module

    with pytest.raises(ValueError, match="on_timeout"):
        ReadWindow(until_stable=True, timeout_s=1.0, on_timeout="ignore")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="on_timeout"):
        ReadWindow(samples=3, on_timeout="stop")

    class Clock:
        def __init__(self) -> None:
            self.now = 0.0

        def monotonic(self) -> float:
            return self.now

        def sleep(self, seconds: float) -> None:
            self.now += seconds

    clock = Clock()
    monkeypatch.setattr(module, "time", clock)

    noisy = iter([1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(TimeoutError):
        list(MeasureManager.read_window(
            lambda: next(noisy),
            ReadWindow(until_stable=True, timeout_s=0.25, interval_s=0.1, consecutive=5, on_timeout="raise"),
        ))

    clock.now = 0.0
    noisy_stop = iter([1.0, 2.0, 3.0, 4.0])
    rows = list(MeasureManager.read_window(
        lambda: next(noisy_stop),
        ReadWindow(until_stable=True, timeout_s=0.25, interval_s=0.1, consecutive=5, on_timeout="stop"),
    ))
    assert [row[0] for row in rows] == [0, 1, 2]
    assert [row[2] for row in rows] == [1.0, 2.0, 3.0]

    # Verify pulse_records advances cleanly to the second pulse after on_timeout="stop"
    clock.now = 0.0
    pulse_readings = iter([1.0, 2.0, 3.0, 4.0, 4.0, 4.0])
    steps = [PulseStep(1.0, 0.0), PulseStep(-1.0, 0.0)]
    pulse_rows = list(flow.pulse_records(
        steps,
        apply=lambda s: None,
        restore_read=lambda: None,
        read=lambda: next(pulse_readings),
        read_bias=0.05,
        window=ReadWindow(until_stable=True, timeout_s=0.25, interval_s=0.1, consecutive=2, min_samples=2, on_timeout="stop"),
    ))
    assert [row[1] for row in pulse_rows] == [0, 0, 0, 1, 1, 1]
    assert [row[9] for row in pulse_rows] == [1.0, 2.0, 3.0, 4.0, 4.0, 4.0]


@pytest.mark.parametrize("step", [0, float("nan"), float("inf")])
def test_sweep_rejects_invalid_step_before_expansion(step):
    with pytest.raises(ValueError, match="step"):
        MeasureManager.resolve_sweep_values(sweepmode="0-max", max_value=1, step_value=step)


@pytest.mark.parametrize("low,high", [(0, float("inf")), (float("nan"), 1)])
def test_sweep_rejects_nonfinite_bounds_before_expansion(monkeypatch, low, high):
    expand = Mock(side_effect=AssertionError("expanded invalid sweep"))
    monkeypatch.setattr(MeasureManager, "sweep_values", expand)
    with pytest.raises(ValueError, match="finite"):
        MeasureManager.resolve_sweep_values(sweepmode="min-max", min_value=low, max_value=high, step_value=.1)
    expand.assert_not_called()


def test_nested_angle_with_ac_inner_and_unrecorded_return_steps(flow, scan_hardware):
    meter = SimMeter()
    meter.uni_output = Mock(wraps=meter.uni_output)
    sense = SimMeter(sense_model=lambda: meter.get_output_status()[0] * 2)
    rotator = SimpleNamespace(ramp_angle=Mock(), curr_angle=Mock(side_effect=[.01, .02, 5.01, 5.02]))
    flow.instrs = {"rotator": rotator}
    base = assemble_recipe(
        MeasureModules.sweep_voltage_source(.2, .2, high=1, low=0, meter=meter,
                                            freq=17, compliance="1mA", sweepmode="0-max"),
        MeasureModules.voltage_sense(high=1, low=0, meter=sense, ac_dc="dc"),
        MeasureModules.sweep_angle(start=0, stop=5, step=5, sweepmode="min-max"),
        options=RecipeOptions(source_wait=0),
    )
    recipe = flow.nested_sweep_recipe(base, outer_column="angle", outer_readback_column="actual",
                                     inner_column="Vac", reading_columns=("V",))
    df = pd.read_csv(flow.run_recipe(recipe)["file_path"])
    assert [c.args[0] for c in rotator.ramp_angle.call_args_list] == [0, 5]
    assert list(df["actual"]) == [.01, .02, 5.01, 5.02]
    assert list(df["Vac"]) == [0., .2, 0., .2]
    np.testing.assert_allclose(df["V"], [0., .4, 0., .4])
    assert [c.args[0] for c in meter.uni_output.call_args_list] == [0., .2, .1, 0., .2]
    for c in meter.uni_output.call_args_list:
        assert c.kwargs == {"type_str": "volt", "freq": 17, "compliance": .001}


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("table", [[], [0, float("nan")], [float("inf")]])
def test_nested_invalid_outer_table_before_io(flow, scan_hardware, external, table):
    hw = scan_hardware
    if external:
        recipe = assemble_recipe(
            MeasureModules.sweep_voltage_source(.1, .1, high=1, low=0, meter=hw.sources[0],
                                                compliance="1mA", sweepmode="0-max"),
            MeasureModules.voltage_sense(high=1, low=0, meter=hw.sense, ac_dc="dc"),
            MeasureModules.sweep_temperature(start=1, stop=2, step=1, sweepmode="manual"),
            options=RecipeOptions(sweep_tables=[table]),
        )
    else:
        recipe = hw.recipe
        recipe.measure_kwargs["sweep_tables"] = [table, [0]]
    with pytest.raises(ValueError, match="nonempty|finite"):
        flow.nested_sweep_recipe(recipe, outer_column="outer", inner_column="inner", reading_columns=("V",))
    for meter in hw.sources:
        meter.setup.assert_not_called()
        meter.uni_output.assert_not_called()


def test_nested_incompatible_inner_before_io(flow, scan_hardware):
    hw = scan_hardware
    hw.recipe.wrapper_lst[1] = Mock(spec=ACSourceMeter)
    hw.recipe.measure_kwargs["sweep_tables"] = [[0], [0]]
    with pytest.raises(ValueError, match="does not support dc"):
        flow.nested_sweep_recipe(hw.recipe, outer_column="outer", inner_column="inner", reading_columns=("V",))
    hw.sources[0].setup.assert_not_called()


@pytest.mark.parametrize("failure", [TimeoutError("status"), (float("nan"), 0, 0)])
def test_nested_status_failure_never_writes_inner(flow, scan_hardware, failure):
    hw = scan_hardware
    hw.recipe.measure_kwargs["sweep_tables"] = [[0], [.2]]
    inner = hw.sources[1]
    inner.get_output_status = Mock(side_effect=[failure])
    recipe = flow.nested_sweep_recipe(hw.recipe, outer_column="outer", inner_column="inner", reading_columns=("V",))
    with pytest.raises(TimeoutError if isinstance(failure, TimeoutError) else ValueError):
        flow.run_recipe(recipe)
    inner.uni_output.assert_not_called()
    inner.output_switch.assert_called_once_with("off")
    assert flow._csv_fast_writer is None


@pytest.mark.parametrize("failure", [KeyboardInterrupt(), RuntimeError("read failed")])
def test_nested_failed_read_preserves_rows_and_closes(flow, scan_hardware, tmp_path, failure):
    hw = scan_hardware
    hw.recipe.measure_kwargs["sweep_tables"] = [[.1, .2], [.3]]
    hw.sense.sense.side_effect = [1., failure]
    recipe = flow.nested_sweep_recipe(hw.recipe, outer_source_index=1, outer_column="outer",
                                     inner_column="inner", reading_columns=("V",))
    with pytest.raises(type(failure)):
        flow.run_recipe(recipe)
    df = pd.read_csv(next(tmp_path.rglob("*.csv")))
    assert df[["outer", "inner", "V"]].values.tolist() == [[.3, .1, 1.]]
    for meter in hw.sources:
        meter.output_switch.assert_called_once_with("off")
    assert flow._csv_fast_writer is None


@pytest.mark.parametrize("intervals", [[.05], (.05,)])
def test_nested_sweep_gate_outer_with_discrete_ds_and_fixed_second_gate(flow, tmp_path, monkeypatch, intervals):
    template = Path(__file__).resolve().parents[1] / "pyflexlab/templates/measure_types.json"
    monkeypatch.setattr(FileOrganizer, "measure_types_json", json.loads(template.read_text()))
    flow._out_database_dir_proj = tmp_path
    monkeypatch.setattr(flow, "add_measurement", lambda *a: None)

    bg, ds, tg = SimMeter(), SimMeter(), SimMeter()
    bg.uni_output = Mock(wraps=bg.uni_output)
    ds.uni_output = Mock(wraps=ds.uni_output)
    tg.ramp_output = Mock(wraps=tg.ramp_output)
    ds.set_sense_model(lambda: (ds.get_output_status()[0] * 2 + bg.get_output_status()[0] * .5) * 1e-6)
    bg.set_sense_model(lambda: bg.get_output_status()[0] * 1e-10)
    tg.set_sense_model(lambda: tg.get_output_status()[0] * 2e-10)
    flow.instrs = {"itc": SimITC(instant=True)}

    outer_vals = [-1.0, 0.0, 1.0]
    inner_vals = [-0.1, 0.0, 0.1]
    base = assemble_recipe(
        MeasureModules.sweep_voltage_source(1.0, 1.0, high=0, low=0, sweepmode="manual", meter=bg, compliance="4nA"),
        MeasureModules.sweep_voltage_source(0.1, 0.1, high=0, low=0, sweepmode="manual", meter=ds, compliance="10uA"),
        MeasureModules.fixed_voltage_source(0.5, high=0, low=0, meter=tg, compliance="4nA"),
        MeasureModules.current_sense(high=0, low=0, meter=ds, ac_dc="dc"),
        MeasureModules.current_sense(high=0, low=0, meter=bg, ac_dc="dc"),
        MeasureModules.current_sense(high=0, low=0, meter=tg, ac_dc="dc"),
        MeasureModules.fixed_temperature(295.0),
        options=RecipeOptions(
            source_wait=0,
            sweep_tables=[outer_vals, inner_vals],
            ramp_intervals=intervals,
            allow_large_jump=True,
            appendix_str="nested-gate",
        ),
        shutdown=(ds, bg, tg),
    )

    nested = flow.nested_sweep_recipe(
        base,
        outer_column="V_bgate_set",
        inner_column="V_ds_set",
        fixed_source_columns=("V_tgate_set",),
        reading_columns=("I_ds", "I_bgate", "I_tgate", "T"),
    )
    mea = flow.run_recipe(nested)
    df = pd.read_csv(mea["file_path"])

    assert list(df.columns) == [
        "point_id", "outer_idx", "inner_idx", "elapsed_s",
        "V_bgate_set", "V_ds_set", "V_tgate_set", "I_ds", "I_bgate", "I_tgate", "T",
    ]
    assert len(df) == 9
    assert list(df["outer_idx"]) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert list(df["inner_idx"]) == [0, 1, 2, 0, 1, 2, 0, 1, 2]
    # Initial manual ramp precedes one write per outer step.
    gate_calls = [c.args[0] for c in bg.uni_output.call_args_list]
    np.testing.assert_allclose(gate_calls, [*np.linspace(0, -1, 11), *outer_vals])
    assert [c.args[1] for c in tg.ramp_output.call_args_list] == [.5]
    ds_calls = [c.args[0] for c in ds.uni_output.call_args_list]
    # Smooth return from +0.1 to -0.1 (|delta| = 0.2 > safe_step = 0.1) adds 1 midpoint step (0.0) between outer rows
    assert ds_calls == [-0.1, 0.0, 0.1, 0.0, -0.1, 0.0, 0.1, 0.0, -0.1, 0.0, 0.1]
    np.testing.assert_allclose(df["I_ds"], (df["V_ds_set"] * 2 + df["V_bgate_set"] * .5) * 1e-6)
    np.testing.assert_allclose(df["I_bgate"], df["V_bgate_set"] * 1e-10)
    np.testing.assert_allclose(df["I_tgate"], 1e-10)
    np.testing.assert_allclose(df["T"], 295.)
    assert all(not m.info()["output_status"] for m in (bg, ds, tg))

    # Recipe is re-runnable without losing sweep_tables
    mea2 = flow.run_recipe(nested)
    assert len(pd.read_csv(mea2["file_path"])) == 9
    assert list(intervals) == [.05]
    assert [call.kwargs["interval"] for call in tg.ramp_output.call_args_list] == [.05, .05]


def test_nested_sweep_temp_and_field_outer_with_full_ds_sweep_and_readback(flow, tmp_path, monkeypatch):
    template = Path(__file__).resolve().parents[1] / "pyflexlab/templates/measure_types.json"
    monkeypatch.setattr(FileOrganizer, "measure_types_json", json.loads(template.read_text()))
    flow._out_database_dir_proj = tmp_path
    monkeypatch.setattr(flow, "add_measurement", lambda *a: None)

    class OffsetITC(SimITC):
        @property
        def temperature(self):
            return super().temperature + .05

    class OffsetMag(SimMag):
        @property
        def field(self):
            return super().field + .001

    itc, mag = OffsetITC(instant=True), OffsetMag(instant=True)
    itc.ramp_to_temperature = Mock(wraps=itc.ramp_to_temperature)
    mag.ramp_to_field = Mock(wraps=mag.ramp_to_field)
    flow.instrs = {"itc": itc, "ips": mag}
    ds = SimMeter()
    ds.set_sense_model(lambda: ds.get_output_status()[0] * itc.temperature)

    # 1. Discrete T_sweep outer + I_source_sweep ("0-max-0") inner, no gate meter
    t_recipe = assemble_recipe(
        MeasureModules.sweep_current_source("2uA", "1uA", high=0, low=0, sweepmode="0-max-0", meter=ds, compliance="0.1V"),
        MeasureModules.voltage_sense(high=0, low=0, meter=ds, ac_dc="dc"),
        MeasureModules.sweep_temperature(start=10.0, stop=20.0, step=10.0, sweepmode="manual"),
        options=RecipeOptions(
            source_wait=0,
            sweep_tables=[[10.0, 20.0]],
            temperature_ramp_rate=2.5,
            appendix_str="nested-temp",
        ),
        shutdown=(ds,),
    )
    outer_waits, inner_waits = [], []
    nested_t = flow.nested_sweep_recipe(
        t_recipe,
        outer_column="T_set",
        outer_readback_column="T",
        inner_column="I_ds_set",
        reading_columns=("V_ds",),
        wait_outer=lambda: outer_waits.append(1),
        wait_inner=lambda: inner_waits.append(1),
    )
    expected_inner_i = MeasureManager.resolve_sweep_values(sweepmode="0-max-0", max_value="2uA", step_value="1uA")
    mea_t = flow.run_recipe(nested_t)
    df_t = pd.read_csv(mea_t["file_path"])
    assert list(df_t.columns) == ["point_id", "outer_idx", "inner_idx", "elapsed_s", "T_set", "T", "I_ds_set", "V_ds"]
    assert len(df_t) == 2 * len(expected_inner_i)
    assert len(outer_waits) == 2
    assert len(inner_waits) == len(df_t)
    assert [c.kwargs["ramp_rate"] for c in itc.ramp_to_temperature.call_args_list] == [2.5, 2.5]
    np.testing.assert_allclose(df_t["I_ds_set"], np.tile(expected_inner_i, 2))
    np.testing.assert_allclose(df_t["V_ds"], df_t["I_ds_set"] * df_t["T"])
    np.testing.assert_allclose(df_t["T"], df_t["T_set"] + 0.05)

    # 2. Discrete B_sweep ("min-max") outer + V_source_sweep ("0--max-max-0") inner
    ds.set_sense_model(lambda: ds.get_output_status()[0] * (1 + mag.field) * 1e-6)
    b_recipe = assemble_recipe(
        MeasureModules.sweep_voltage_source("0.1V", "0.1V", high=0, low=0, sweepmode="0--max-max-0", meter=ds, compliance="1mA"),
        MeasureModules.current_sense(high=0, low=0, meter=ds, ac_dc="dc"),
        MeasureModules.sweep_magnetic_field(start=0.0, stop=0.2, step=0.1, sweepmode="min-max"),
        options=RecipeOptions(source_wait=0, field_ramp_rate=0.15, appendix_str="nested-field"),
        shutdown=(ds,),
    )
    nested_b = flow.nested_sweep_recipe(
        b_recipe,
        outer_column="B_set",
        outer_readback_column="B",
        inner_column="V_ds_set",
        reading_columns=("I_ds",),
    )
    expected_inner_v = MeasureManager.resolve_sweep_values(sweepmode="0--max-max-0", max_value="0.1V", step_value="0.1V")
    mea_b = flow.run_recipe(nested_b)
    df_b = pd.read_csv(mea_b["file_path"])
    assert list(df_b.columns) == ["point_id", "outer_idx", "inner_idx", "elapsed_s", "B_set", "B", "V_ds_set", "I_ds"]
    assert [c.kwargs["rate"] for c in mag.ramp_to_field.call_args_list] == [.15] * 3
    np.testing.assert_allclose(df_b["V_ds_set"], np.tile(expected_inner_v, 3))
    np.testing.assert_allclose(df_b["I_ds"], df_b["V_ds_set"] * (1 + df_b["B"]) * 1e-6)
    assert len(df_b) == 3 * len(expected_inner_v)
    np.testing.assert_allclose(df_b["B"], df_b["B_set"] + 0.001)


def test_nested_sweep_validation_and_overlay_series_cap_at_20(flow, tmp_path, monkeypatch):
    template = Path(__file__).resolve().parents[1] / "pyflexlab/templates/measure_types.json"
    monkeypatch.setattr(FileOrganizer, "measure_types_json", json.loads(template.read_text()))
    flow._out_database_dir_proj = tmp_path
    monkeypatch.setattr(flow, "add_measurement", lambda *a: None)

    ds = SimMeter()
    bg = SimMeter()
    ds.set_sense_model(lambda: (ds.get_output_status()[0] + bg.get_output_status()[0]) * 1e-6)

    # Rejects vary external (continuous outer not supported in discrete nested_sweep_recipe)
    vary_recipe = assemble_recipe(
        MeasureModules.sweep_voltage_source("0.1V", "0.1V", high=0, low=0, sweepmode="0-max", meter=ds, compliance="1mA"),
        MeasureModules.current_sense(high=0, low=0, meter=ds, ac_dc="dc"),
        MeasureModules.vary_temperature(start=300.0, stop=2.0),
        options=RecipeOptions(source_wait=0),
    )
    with pytest.raises(ValueError, match="discrete outer"):
        flow.nested_sweep_recipe(vary_recipe, outer_column="T_set", inner_column="V_ds_set", reading_columns=("I_ds",))

    # Rejects large jump in manual inner sweep when allow_large_jump=False
    jump_recipe = assemble_recipe(
        MeasureModules.sweep_voltage_source(1.0, 0.5, high=0, low=0, sweepmode="manual", meter=bg, compliance="4nA"),
        MeasureModules.sweep_voltage_source(1.0, 0.5, high=0, low=0, sweepmode="manual", meter=ds, compliance="1mA"),
        MeasureModules.current_sense(high=0, low=0, meter=ds, ac_dc="dc"),
        options=RecipeOptions(source_wait=0, sweep_tables=[[0.0, 0.1], [-1.0, 1.0]], allow_large_jump=False),
    )
    with pytest.raises(ValueError, match="large jump"):
        flow.nested_sweep_recipe(jump_recipe, outer_column="V_g", inner_column="V_ds", reading_columns=("I_ds",))

    # PlotModules.overlay_series caps at 20 curves when 25 inner groups exist, while CSV records all 25
    inner_25 = [round(-0.12 + 0.01 * i, 4) for i in range(25)]
    outer_2 = [0.0, 0.1]
    columns = ("point_id", "outer_idx", "inner_idx", "elapsed_s", "V_g", "V_ds", "I_ds")
    overlay = PlotModules.overlay_series(
        0, 0, "V_g", "I_ds",
        group_col="inner_idx",
        group_values=inner_25,
        record_columns=columns,
        x_label="Vg (V)",
        y_label="Ids (A)",
        label_fmt="Vds={value:g}V",
        max_curves=20,
    )
    assert len(overlay) == 20
    assert overlay[0].line == 0 and overlay[19].line == 19
    assert overlay[0].line_label == f"Vds={inner_25[0]:g}V"

    plotobj = DataManipulator(1, usetex=False)
    plot = PlotModules.mapped_plot(
        init_args=(1, 1, len(overlay)),
        record_columns=columns,
        series=overlay,
        titles=[["Overlay (max 20)"]],
        plotobj=plotobj,
        saving_interval=None,
        init_kwargs={"show": False},
    )
    rec_25 = assemble_recipe(
        MeasureModules.sweep_voltage_source(0.1, 0.1, high=0, low=0, sweepmode="manual", meter=bg, compliance="4nA"),
        MeasureModules.sweep_voltage_source(0.12, 0.01, high=0, low=0, sweepmode="manual", meter=ds, compliance="1mA"),
        MeasureModules.current_sense(high=0, low=0, meter=ds, ac_dc="dc"),
        options=RecipeOptions(source_wait=0, sweep_tables=[outer_2, inner_25], appendix_str="cap20"),
        plot=plot,
    )
    nested_25 = flow.nested_sweep_recipe(
        rec_25,
        outer_column="V_g",
        inner_column="V_ds",
        reading_columns=("I_ds",),
    )
    mea_25 = flow.run_recipe(nested_25)
    df_25 = pd.read_csv(mea_25["file_path"])
    np.testing.assert_allclose(df_25.I_ds, (df_25.V_ds + df_25.V_g) * 1e-6, atol=1e-20)
    assert len(df_25) == 50  # All 2 * 25 points saved in CSV
    assert len(plotobj.go_f.data) == 20  # Only first 20 curves plotted
    for trace in plotobj.go_f.data:
        assert len(trace.x) == 2  # Each of the first 20 curves received both outer points
