import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyflexlab.equip_wrapper.simulated import SimITC, SimMag, SimMeter
from pyflexlab.file_organizer import FileOrganizer
from pyflexlab.measure_flow import MeasureFlow
from pyflexlab.recipe_builders import MeasureModules, RecipeOptions, assemble_recipe


def test_output_state_and_compliance():
    meter = SimMeter()
    meter.require_compliance = True
    with pytest.raises(ValueError, match="compliance"):
        meter.dc_output(.1, type_str="V")
    assert meter.get_output_status() == (0, 0, 1)
    meter.default_compliance = {"volt": "1mA"}
    meter.dc_output("100mV", type_str="volt", fix_range="200mV")
    assert meter.get_output_status() == pytest.approx((.1, .1, .2))
    assert meter.compliance == .001
    meter.shutdown()
    assert meter.get_output_status() == pytest.approx((0, .1, .2))
    meter.output_switch("ON")
    assert meter.info()["actual_output"] == pytest.approx(.1)
    meter.default_compliance = None
    meter.uni_output(0, type_str="volt")
    assert meter.compliance == .001
    meter.setup("ac")
    with pytest.raises(ValueError, match="compliance"):
        meter.uni_output(0, type_str="volt", freq=17, offset=.1)
    meter.setup(reset=True)
    assert meter.get_output_status() == (0, 0, 1)
    assert not meter.info()["output_status"]


def test_ramp_and_invalid_write_preserve_state():
    meter = SimMeter()
    meter.ramp_output("V", -.2, interval=.05, compliance="1mA", sleep=0, no_progress=True)
    before = meter.get_output_status()
    assert before == (-.2, -.2, 1.)
    with pytest.raises(ValueError, match="fixed range"):
        meter.rms_output(.2, type_str="V", freq=17, fix_range=.1, compliance=.02)
    assert meter.get_output_status() == before
    assert meter.info()["ac_dc"] == "dc" and meter.compliance == .001
    with pytest.raises(ValueError, match="Invalid switch"):
        meter.output_switch("invalid")
    assert meter.get_output_status() == before


def test_biased_output_and_independent_sense_mode():
    meter = SimMeter(sense_model=lambda: (-3, 4))
    meter.setup("ac")
    assert meter.uni_output(.1, type_str="volt", freq="1kHz", offset="2mV",
                            compliance=.01) == pytest.approx((.1, .002))
    assert meter.info()["output"]["frequency"] == 1000
    meter.rms_output(.2, type_str="volt", freq=17, compliance=.01)
    assert meter.info()["output"]["offset"] is None
    meter.dc_output(.1, type_str="volt", compliance=.01)
    assert meter.sense("V") == pytest.approx((-3, 4, 5, 126.86989765))
    meter.setup(function="sense", ac_dc="dc")
    with pytest.raises(ValueError, match="DC scalar"):
        meter.sense("volt")


def test_model_sequence_and_reproducible_noise():
    a, b = (SimMeter(seed=8, noise_std=.01, sense_model=lambda: .1) for _ in range(2))
    values = [a.sense("curr") for _ in range(4)]
    assert values == [b.sense("curr") for _ in range(4)]
    assert len(set(values)) == 4
    meter = SimMeter()
    meter.set_sense_model(iter([.1, .2]).__next__)
    assert [meter.sense("I"), meter.sense("I")] == [.1, .2]
    with pytest.raises(RuntimeError, match="exhausted"):
        meter.sense("I")


def test_instant_externals():
    itc, mag = SimITC(instant=True), SimMag(instant=True)
    itc.ramp_to_temperature("295K", pid={"p": 2}, ramp_rate=3)
    mag.ramp_to_field("10mT")
    assert itc.temperature == 295 and itc.pid[0] == 2 and itc.ramp_rate == 3
    assert mag.field == pytest.approx(.01)
    assert itc.status == mag.status == "HOLD"


@pytest.mark.parametrize("nested", [False, True])
def test_simulated_scan_csv(tmp_path, monkeypatch, nested, instant_meter_io):
    # Only isolate the database. Exercise all source, read and shutdown methods.
    flow = object.__new__(MeasureFlow)
    flow._csv_fast_writer = None
    flow._out_database_dir_proj = tmp_path
    template = Path(__file__).resolve().parents[1] / "pyflexlab/templates/measure_types.json"
    monkeypatch.setattr(FileOrganizer, "measure_types_json", json.loads(template.read_text()))
    monkeypatch.setattr(flow, "add_measurement", lambda *args: None)
    gate, ds = SimMeter(), SimMeter()
    ds.set_sense_model(lambda: gate.get_output_status()[0] + 2 * ds.get_output_status()[0])
    lockin = SimMeter(sense_model=lambda: (-3., 4.))
    tables = [[0., .1], [0., .2]]
    recipe = assemble_recipe(
        *(MeasureModules.sweep_voltage_source(.2, .1, high=1, low=0, sweepmode="manual",
            meter=meter, compliance="1mA", freq=freq) for meter, freq in [(gate, None), (ds, 17)]),
        MeasureModules.current_sense(high=1, low=0, meter=ds, ac_dc="dc"),
        MeasureModules.voltage_sense(high=1, low=0, meter=lockin, ac_dc="ac"),
        options=RecipeOptions(source_wait=0, sweep_tables=tables if nested else None),
        shutdown=(gate, ds),
    )
    columns = ("signal", "X", "Y", "R", "phase")
    if nested:
        recipe = flow.nested_sweep_recipe(recipe, outer_column="gate", inner_column="drive",
                                          reading_columns=columns)
        expected = [0., .4, .1, .5]
    else:
        plan = flow.create_scan_plan(*tables, mode="forward")
        recipe = flow.scan_recipe(plan, recipe, reading_columns=columns)
        expected = plan.points.x + 2 * plan.points.y
    frame = pd.read_csv(flow.run_recipe(recipe)["file_path"])
    np.testing.assert_allclose(frame.signal, expected)
    np.testing.assert_allclose(frame.R, 5.)
    assert ds.info()["output"]["frequency"] == 17
    assert not gate.info()["output_status"] and not ds.info()["output_status"]

    ds.set_sense_model(iter([.1]).__next__)
    with pytest.raises(RuntimeError, match="exhausted"):
        flow.run_recipe(recipe)
    assert not gate.info()["output_status"] and not ds.info()["output_status"]
    assert flow._csv_fast_writer is None
