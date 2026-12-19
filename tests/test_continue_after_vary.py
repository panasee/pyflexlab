import json
from pathlib import Path
from itertools import count
from unittest.mock import Mock, call

import pandas as pd
import pytest

from pyflexlab.equip_wrapper.simulated import SimMeter
from pyflexlab.file_organizer import FileOrganizer
from pyflexlab.measure_flow import MeasureFlow
from pyflexlab.recipe_builders import MeasureModules, RecipeBuilder, RecipeOptions


class DeterministicVaryMagnet:
    """Offline magnet double with deterministic ramp and live post-endpoint readings."""

    def __init__(self) -> None:
        self._field = 0.0
        self.field_set = 0.0
        self._status = "HOLD"
        self._steps: list[float] = []
        self._post_reads = 0
        self.ramp_calls: list[tuple[float, bool]] = []
        self.read_count = 0

    @property
    def field(self) -> float:
        self.read_count += 1
        if self._steps:
            self._field = self._steps.pop(0)
            if not self._steps:
                self._status = "HOLD"
        elif self.ramp_calls and not self.ramp_calls[-1][1]:
            # After reaching the endpoint, return live-changing real readings
            # (tiny drift) rather than a frozen duplicate constant.
            self._post_reads += 1
            self._field = self.field_set + 1e-4 * self._post_reads
        return self._field

    @property
    def status(self) -> str:
        return self._status

    def ramp_to_field(self, target: float, *, rate: float = 0.2, wait: bool = True) -> None:
        target = float(target)
        self.ramp_calls.append((target, wait))
        self.field_set = target
        if wait:
            self._steps = []
            self._field = target
            self._status = "HOLD"
        else:
            start = self._field
            self._steps = [
                start + (target - start) * frac
                for frac in (0.25, 0.5, 0.75, 1.0)
            ]
            self._status = "TO SET"


@pytest.fixture
def offline_flow(tmp_path, monkeypatch, instant_meter_io):
    template = Path(__file__).resolve().parents[1] / "pyflexlab/templates/measure_types.json"
    monkeypatch.setattr(FileOrganizer, "measure_types_json", json.loads(template.read_text(encoding="utf-8")))
    flow = object.__new__(MeasureFlow)
    flow._csv_fast_writer = None
    flow._out_database_dir_proj = tmp_path
    flow.instrs = {}
    monkeypatch.setattr(flow, "add_measurement", lambda *a: None)
    monkeypatch.setattr(
        flow,
        "get_filepath",
        lambda *a, **kw: tmp_path / ("plot.png" if kw.get("plot") else "data.csv"),
    )
    yield flow
    flow.record_finalize()


def _make_source_and_sense():
    source = SimMeter()
    source.output_switch = Mock(wraps=source.output_switch)
    samples = count(1)
    sense = SimMeter(sense_model=lambda: source.get_output_status()[0] * 1000 * next(samples))
    return source, sense


def _assert_shutdown(source):
    assert source.output_switch.call_args_list.count(call("off")) == 1
    assert not source.info()["output_status"]
    assert source.get_output_status()[0] == 0
    assert source.compliance == 1


def test_default_vary_stops_after_reaching_endpoint(offline_flow):
    magnet = DeterministicVaryMagnet()
    offline_flow.instrs["ips"] = magnet
    source, sense = _make_source_and_sense()

    recipe = (
        RecipeBuilder(
            options=RecipeOptions(
                vary_loop=False,
                source_wait=0,
                wait_before_vary=1,
            )
        )
        .add(MeasureModules.fixed_current_source(1e-4, high=1, low=0, meter=source, compliance="1V"))
        .add(MeasureModules.voltage_sense(high=1, low=0, meter=sense, ac_dc="dc"))
        .add(MeasureModules.vary_magnetic_field(start=0.0, stop=0.5))
        .build(step_time=0, shutdown=(source,))
    )

    mea_dict = offline_flow.run_recipe(recipe)
    df = pd.read_csv(mea_dict["file_path"])

    assert list(df.columns) == ["time", "I_source", "V", "B"]
    assert magnet.ramp_calls == [(0.0, True), (0.5, False)]
    assert len(df) >= 5
    assert df["B"].iloc[-1] == pytest.approx(0.5, abs=1e-3)
    assert offline_flow._csv_fast_writer is None
    _assert_shutdown(source)


def test_continue_after_vary_rejects_vary_loop_true(offline_flow):
    offline_flow.instrs["ips"] = DeterministicVaryMagnet()
    source, sense = _make_source_and_sense()

    recipe = (
        RecipeBuilder(
            options=RecipeOptions(
                vary_loop=True,
                continue_after_vary=True,
                source_wait=0,
                wait_before_vary=0,
            )
        )
        .add(MeasureModules.fixed_current_source(1e-4, high=1, low=0, meter=source, compliance="1V"))
        .add(MeasureModules.voltage_sense(high=1, low=0, meter=sense, ac_dc="dc"))
        .add(MeasureModules.vary_magnetic_field(start=0.0, stop=0.5))
        .build(step_time=0, shutdown=(source,))
    )

    with pytest.raises(ValueError, match="continue_after_vary cannot be combined with vary_loop"):
        offline_flow.run_recipe(recipe)


def test_continue_after_vary_reads_real_values_after_endpoint_and_cleans_up_on_interrupt(
    offline_flow, tmp_path
):
    magnet = DeterministicVaryMagnet()
    offline_flow.instrs["ips"] = magnet
    source, sense = _make_source_and_sense()
    shutdown_events: list[str] = []

    def custom_shutdown() -> None:
        shutdown_events.append("shutdown")

    post_endpoint_rows = []
    all_rows = []

    def on_record(row):
        all_rows.append(row)
        # B is column index 3: (time, I_source, V, B)
        if row[3] >= 0.5:
            post_endpoint_rows.append(row)
            # Endpoint row itself plus 3 additional post-endpoint live readings
            if len(post_endpoint_rows) >= 4:
                raise KeyboardInterrupt("simulated manual stop")

    recipe = (
        RecipeBuilder(
            options=RecipeOptions(
                vary_loop=False,
                continue_after_vary=True,
                source_wait=0,
                wait_before_vary=0,
            )
        )
        .add(MeasureModules.fixed_current_source(1e-4, high=1, low=0, meter=source, compliance="1V"))
        .add(MeasureModules.voltage_sense(high=1, low=0, meter=sense, ac_dc="dc"))
        .add(MeasureModules.vary_magnetic_field(start=0.0, stop=0.5))
        .build(step_time=0, on_record=on_record, shutdown=(source, custom_shutdown))
    )

    with pytest.raises(KeyboardInterrupt, match="simulated manual stop"):
        offline_flow.run_recipe(recipe)

    # Vary was initialized once to start and launched once toward stop; never restarted/reversed.
    assert magnet.ramp_calls == [(0.0, True), (0.5, False)]
    # Endpoint + 3 subsequent live readings were captured after reaching 0.5 T.
    assert len(post_endpoint_rows) == 4
    post_b = [row[3] for row in post_endpoint_rows]
    post_v = [row[2] for row in post_endpoint_rows]
    assert post_b == pytest.approx([0.5, 0.5001, 0.5002, 0.5003])
    assert post_v == pytest.approx([.1 * i for i in range(len(all_rows) - 3, len(all_rows) + 1)])

    # Cleanup finalized the CSV and ran all shutdown targets.
    assert offline_flow._csv_fast_writer is None
    _assert_shutdown(source)
    assert shutdown_events == ["shutdown"]

    df = pd.read_csv(tmp_path / "data.csv")
    assert list(df.columns) == ["time", "I_source", "V", "B"]
    assert len(df) == len(all_rows)
    assert df["B"].iloc[-4:].tolist() == pytest.approx([0.5, 0.5001, 0.5002, 0.5003])


def test_continue_after_vary_with_finite_source_sweep_still_ends_on_sweep_exhaustion(offline_flow):
    magnet = DeterministicVaryMagnet()
    offline_flow.instrs["ips"] = magnet
    source, sense = _make_source_and_sense()

    recipe = (
        RecipeBuilder(
            options=RecipeOptions(
                vary_loop=False,
                continue_after_vary=True,
                source_wait=0,
                wait_before_vary=0,
            )
        )
        .add(
            MeasureModules.sweep_current_source(
                3e-4, 1e-4, high=1, low=0, sweepmode="0-max", meter=source, compliance="1V"
            )
        )
        .add(MeasureModules.voltage_sense(high=1, low=0, meter=sense, ac_dc="dc"))
        .add(MeasureModules.vary_magnetic_field(start=0.0, stop=0.5))
        .build(step_time=0, shutdown=(source,))
    )

    mea_dict = offline_flow.run_recipe(recipe)
    df = pd.read_csv(mea_dict["file_path"])

    assert list(df.columns) == ["time", "I_source", "V", "B"]
    assert len(df) == 4
    assert df["V"].tolist() == pytest.approx([0., .2, .6, 1.2])
    assert df["I_source"].tolist() == pytest.approx([0.0, 1e-4, 2e-4, 3e-4])
    assert magnet.ramp_calls == [(0.0, True), (0.5, False)]
    _assert_shutdown(source)
