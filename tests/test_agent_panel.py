"""Operator UI tests use Qt offscreen, simulated devices and temporary project folders."""
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from pyflexlab.ai import Client, InstrumentBusy, Rejected
from pyflexlab.ai.devices import (WrapperB2902Bchannel, WrapperSR830, WrapperSR860,
                                  Wrapper6221, Wrapper2182)
from pyflexlab.ai.panel import _Controller
from pyflexlab.equip_wrapper.simulated import SimMeter, SimITC
from pyflexlab.measure_flow import MeasureFlow


@pytest.fixture
def flow(tmp_path):
    meter = SimMeter()
    meter.setup(source_type="volt")
    meter.set_sense_model(lambda: meter.get_output_status()[0] / 1000)
    bath = SimITC(instant=True)
    obj = object.__new__(MeasureFlow)
    obj._out_database_dir_proj = tmp_path
    obj.instrs = dict(tests=[meter], bath=bath, itc=bath, laser=object())
    return obj


def selection():
    return dict(tests_1=dict(modes=dict(volt=dict(lower=0, upper=1, compliance=.002,
                                                  max_step=.1, call_hold_s=5))))


def test_inventory_preview_and_replacement(flow):
    control = _Controller(flow)
    rows = control.refresh()["devices"]
    assert [r["name"] for r in rows] == ["tests_1", "bath", "laser"]
    assert rows[-1]["kind"] == "unsupported"
    with pytest.raises(Rejected, match="unsupported_instrument"):
        control.preview({"laser": dict(modes={})})
    review = control.preview(selection())
    assert not (flow.proj_path / "AI").exists()
    with pytest.raises(Rejected, match="review_changed"):
        control.authorize(dict(review, max_points=9000))
    review = control.preview(selection())
    flow.instrs["tests"][0] = SimMeter()
    with pytest.raises(Rejected, match="instrument_changed"):
        control.authorize(review)
    with pytest.raises(Rejected, match="preview_required"):
        control.authorize(review)


def test_heartbeat_and_reclaim(flow):
    control = _Controller(flow)
    control.refresh()
    plan = selection()
    plan["bath"] = dict(modes={})
    file = Path(control.authorize(control.preview(plan)))
    try:
        assert file.is_file()
        assert control.status()["instruments"]["bath"]["heartbeat_age_s"] is None
        client = Client.connect(file)
        assert client.heartbeat().ok
        with pytest.raises(InstrumentBusy):
            flow.instrs["tests"][0].output_switch(False)
        with pytest.raises(Rejected, match="session_still_active"):
            control.refresh()
        run = client.direct("tests_1").__enter__()
        run.ramp_output(.1, type_str="volt")
        assert run.sense("curr") == .0001
        status = control.status()["instruments"]["tests_1"]
        assert status["run"] == run.id and status["output"] == "on"
        assert status["points"] == 1 and status["heartbeat_age_s"] >= 0
    finally:
        control.reclaim()
    assert not file.exists()
    state = control.status()
    assert state["closed"] and state["instruments"]["tests_1"]["output"] == "off"
    assert state["instruments"]["bath"]["output"] == "read_only"
    flow.instrs["tests"][0].output_switch(False)


def test_panel_cannot_renew_heartbeat(flow):
    control = _Controller(flow)
    control.refresh()
    limits = selection()
    limits["tests_1"].update(heartbeat_s=.05, disconnect_s=.25)
    control.authorize(control.preview(limits))
    try:
        deadline = monotonic() + 4
        while not control.status()["closed"] and monotonic() < deadline:
            sleep(.02)
        assert control.status()["reason"] == "heartbeat_timeout"
    finally:
        control.reclaim()


@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PyQt6", reason="optional operator GUI")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from pyflexlab.ai import _window

    app = _window.W.QApplication.instance() or _window.W.QApplication([])
    yield _window
    app.processEvents()


def device(cls, channel=1):
    obj = object.__new__(cls)
    obj.meter = SimpleNamespace(channel=channel)
    return obj


def test_panel_preview_without_validation_records(qt, flow):
    flow.instrs = {"meter": device(Wrapper2182)}
    control = _Controller(flow)
    form = qt.InstrumentForm(control.refresh()["devices"][0])
    review = control.preview({"meter": form.limits()})
    assert review["capability"] == "read" and "acceptance" not in review
    with pytest.raises(Rejected, match="invalid_fields"):
        control.preview({"meter": dict(modes={}, acceptance="injected")})
    control = _Controller(flow, {("2182", "read"): "verified-record"})
    form = qt.InstrumentForm(control.refresh()["devices"][0])
    assert control.preview({"meter": form.limits()})["acceptance"] == "verified-record"


@pytest.mark.parametrize("model,cls,choice,mode", [
    ("B2902B", WrapperB2902Bchannel, "curr", "curr"),
    ("B2902B", WrapperB2902Bchannel, "volt", "volt"),
    ("6221", Wrapper6221, "dc", "curr"),
    ("6221", Wrapper6221, "ac", "curr"),
    ("SR830", WrapperSR830, "sine", "volt"),
    ("SR860", WrapperSR860, "sine", "volt"),
])
def test_model_forms_use_host_policy(qt, flow, model, cls, choice, mode):
    flow.instrs = {"meter": device(cls, 2)}
    control = _Controller(flow)
    form = qt.InstrumentForm(control.refresh()["devices"][0])
    form.choice.setCurrentIndex(form.choice.findData(choice))
    if model.startswith("SR"):
        form.unit.setCurrentText("V")
    fields = form.fields[mode]
    assert not fields.flags["allow_pulse"].isChecked()
    fields.flags["allow_pulse"].setChecked(True)
    assert not {"frequency", "duty"} & fields.inputs.keys()
    if model == "6221":
        assert [form.choice.itemData(i) for i in range(form.choice.count())] == [None, "dc", "ac"]
    assert "offset" not in fields.inputs
    values = dict(lower=0, upper=.01, max_step=.002, compliance=1, max_peak=.05, max_offset_step=.01)
    for key, (edit, _, _) in fields.inputs.items():
        if key in values:
            edit.setText(str(values[key]))
    if model.startswith("SR"):
        with pytest.raises(Rejected, match="confirm_lockin_output"):
            control.preview({"meter": form.limits()})
        fields.flags["allow_residual"].setChecked(True)
        fields.flags["allow_no_compliance"].setChecked(True)
    review = control.preview({"meter": form.limits()})
    assert review["capability"] == choice
    assert review["modes"][mode]["allow_pulse"] is True
    if model == "B2902B":
        assert review["channel"] == 2
    if model == "SR860":
        assert review["modes"]["volt"]["max_peak"] == .05
        assert "offset" not in review["modes"]["volt"]
    if choice == "ac":
        assert review["waveforms"] == ["sine", "square", "ramp"]
    if choice in ("sine", "ac"):
        assert review["modes"][mode]["amplitude"] == ("peak" if model == "6221" else "rms")


def test_window_confirmation_and_stop(qt, flow, monkeypatch):
    requests = []
    win = qt.Window(lambda *args: requests.append(args))
    control = _Controller(flow)
    win.receive(dict(action="refresh", value=control.refresh()))
    assert requests.pop() == ("loaded",)
    win.show()
    assert set(win.inputs) == {"heartbeat_s", "disconnect_s", "min_interval_s"}
    win.devices.item(0).setCheckState(qt.C.Qt.CheckState.Checked)
    form = win.forms[0]
    form.choice.setCurrentIndex(form.choice.findData("volt"))
    assert not form.fields["volt"].flags["allow_pulse"].isChecked()
    form.fields["volt"].flags["allow_pulse"].setChecked(True)
    assert "hold_value" not in form.fields["volt"].inputs
    form.fields["volt"].inputs["hold_s"][0].setText("5")
    for key, value in selection()["tests_1"]["modes"]["volt"].items():
        form.fields["volt"].inputs[key][0].setText(str(value))
    win.grant.click()
    assert requests[-1][0] == "preview"
    review = control.preview(requests[-1][1])
    assert review["modes"]["volt"]["allow_pulse"] is True
    qt.C.QTimer.singleShot(0, lambda: qt.W.QApplication.activeModalWidget().reject())
    win.receive(dict(action="preview", value=review))
    assert len(requests) == 1 and not win.live
    win.grant.click()
    qt.C.QTimer.singleShot(0, lambda: qt.W.QApplication.activeModalWidget().accept())
    win.receive(dict(action="preview", value=review))
    assert requests[-1] == ("authorize", review)
    path = control.authorize(requests[-1][1])
    try:
        win.receive(dict(action="authorize", value=path))
        assert requests[-1] == ("status",) and not win.grant.isEnabled()
        box = qt.W.QMessageBox
        monkeypatch.setattr(box, "question", lambda *args: box.StandardButton.No)
        win.close()
        assert win.isVisible() and not win.closing and requests[-1] == ("status",)
        monkeypatch.setattr(box, "question", lambda *args: box.StandardButton.Yes)
        win.close()
        assert win.isVisible() and win.closing and requests[-1] == ("stop",)
    finally:
        control.reclaim()
    win.receive(dict(action="status", value=control.status()))
    assert not win.isVisible() and not win.file


def test_panel_process_exit_reclaims(flow, qt):
    panel = flow.launch_agent_gui()
    try:
        assert flow.launch_agent_gui() is panel
        control = panel._control
        control.authorize(control.preview(selection()))
        assert panel.status()["closed"] is False
    finally:
        panel._process.terminate()
    assert panel._done.wait(8)
    assert not panel.is_open
    assert panel.status()["reason"] == "human_reclaim"
    assert panel.status()["instruments"]["tests_1"]["output"] == "off"
