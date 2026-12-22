"""Integration checks with an isolated IPython process and simulated instruments only."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from threading import Event
from time import monotonic, sleep

import nbformat
import pytest

from pyflexlab.ai import Client, GroupHost, Host, SampleMissing
from pyflexlab.equip_wrapper.simulated import SimITC, SimMeter
from pyflexlab_ai.experiment import Experiment


@contextmanager
def grant(project, *, hold=2, between_rounds=None, sense=None, **options):
    meter = SimMeter()
    meter.setup(source_type="volt")
    meter.set_sense_model(sense or (lambda: meter.get_output_status()[0] / 1000))
    mode = dict(lower=0, upper=1, compliance=.002, max_step=.1)
    if hold is not None:
        mode["call_hold_s"] = hold
    if between_rounds is not None:
        mode["hold_s"] = between_rounds
    group = GroupHost(Host(project=project, instrument=meter),
                      Host(project=project, instrument=SimITC(instant=True), instrument_id="bath"))
    review = group.preview(dict(smu=dict(modes={"volt": mode}, min_interval_s=.001, **options),
                                bath=dict(modes={}, **options)))
    session = group.authorize(review)
    try:
        yield session
    finally:
        session.reclaim()
    assert meter.get_output_status()[0] == 0


def first_point(job):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        snapshot = job.snapshot()
        if snapshot["cursor"]:
            return snapshot
        sleep(.01)
    pytest.fail(str(job.snapshot()))


def test_capture_group_live_cursor_cancel_and_reuse(tmp_path):
    with grant(tmp_path) as session, Experiment(session.file) as lab:
        args = dict(instrument="smu", quantity="curr", mode="volt", value=1,
                    interval_s=.1, count=50, request_id="capture1")
        rid = lab.start_capture(**args)
        assert lab.start_capture(**args) == rid
        with pytest.raises(ValueError, match="conflict"):
            lab.start_capture(**dict(args, count=6))
        job = lab.capture(rid)
        live = first_point(job)
        assert live["state"] == "running"
        csv_path = session.members["smu"].folder / rid / "data.csv"
        assert Path(live["data_file"]) == csv_path and csv_path.is_file()
        assert Path(lab.client.status(rid).archive) == csv_path.parent
        assert live["samples"][0]["sample"]["sense"] == .001
        assert lab.client.result(rid).data[0]["target"] == 1
        bath = lab.start_capture("bath", "temperature", 3, .1)
        result = lab.capture(bath).wait(4)
        assert result["state"] == "complete"
        assert all(s["sample"]["sense"] == 300 for s in result["samples"])
        assert lab.client.heartbeat().ok
        job.cancel()
        done = job.wait(3)
        assert done["state"] == "cancelled" and done["final"]["output"] == "off"
        assert done["data_file"] == lab.client.result(rid).data_file == str(csv_path)
        recent = job.snapshot(live["cursor"])
        assert recent["samples"] and live["samples"] + recent["samples"] == done["samples"]
        assert lab.client.status(rid).points == done["cursor"]
        assert lab.client.capabilities().instruments["smu"]["remaining"] == 9
        assert "capture_result" in lab.notebook.path.read_text(encoding="utf-8")


def test_adjust_between_samples_across_clients(tmp_path):
    with grant(tmp_path) as s, Experiment(s.file) as lab:
        rid = lab.start_capture("smu", "curr", 4, .3, mode="volt", value=1)
        job = lab.capture(rid)
        assert first_point(job)["samples"][0]["sample"]["actual"] == 1
        c = Client.connect(s.file)
        change = dict(id=rid, mode="volt", value=.5)
        assert not c.call("ramp", dict(change, value=2)).ok
        response = c.call("ramp", change, request_id="adjust-1")
        assert response.capture["conditions_changed"]
        assert c.call("ramp", change, request_id="adjust-1") == response
        live = job.snapshot()
        assert live["changes"][0]["after_point"] == 1
        done = job.wait(4)
        assert done["state"] == "complete" and done["conditions_changed"]
        assert [p["sample"]["actual"] for p in done["samples"]] == [1, .5, .5, .5]
        assert [p["condition_index"] for p in done["samples"]] == [0, 1, 1, 1]
        assert len(done["changes"]) == 1 and done["changes"][0]["previous"] == 1
        assert done["final"]["output"] == "off"
        assert c.result(rid).capture["changes"] == done["changes"]
        path = s.members["smu"].folder / rid / "metadata.json"
        assert json.loads(path.read_text(encoding="utf-8"))["capture"]["changes"] == done["changes"]
        assert "conditions_changed" in lab.notebook.path.read_text(encoding="utf-8")


def test_adjustment_overlapping_read_does_not_block_group(tmp_path):
    entered, release = Event(), Event()

    def slow_read():
        entered.set()
        assert release.wait(5)
        return .0003

    with grant(tmp_path, sense=slow_read) as s, Experiment(s.file) as lab:
        job = lab.capture(lab.start_capture("smu", "curr", 3, .2, mode="volt", value=.2))
        assert entered.wait(3)
        with ThreadPoolExecutor(max_workers=1) as pool:
            adjust = pool.submit(lab.client.call, "ramp", dict(id=job.id, mode="volt", value=.3))
            try:
                assert lab.client.heartbeat().ok
                other = lab.start_capture("bath", "temperature", 1, .01)
                assert lab.capture(other).wait(2)["state"] == "complete"
                assert not adjust.done()
            finally:
                release.set()
            assert adjust.result(timeout=2).ok
        done = job.wait(3)
        assert done["state"] == "complete" and done["changes"][0]["after_point"] == 1
        assert done["samples"][-1]["sample"]["target"] == .3


def test_transient_adjustments_and_extra_read_preserve_window(tmp_path):
    with grant(tmp_path) as s, Experiment(s.file) as lab:
        rid = lab.start_capture("smu", "curr", 10, .45, mode="volt", value=.5,
                                until=dict(kind="above", window=3, value=.0005))
        job = lab.capture(rid)
        first_point(job)
        for v in (.6, .5, .7):
            assert lab.client.call("ramp", dict(id=rid, mode="volt", value=v)).ok
        assert lab.client.call("sense", dict(id=rid, quantity="curr")).ok
        done = job.wait(4)
        assert done["stop_reason"] == "above" and done["cursor"] == 3
        assert done["goal_met"] and done["trigger"]["first_point"] == 1
        assert [a["target"] for a in done["changes"]] == [.6, .5, .7]
        assert [a["after_point"] for a in done["changes"]] == [1, 1, 1]
        assert [a["condition_index"] for a in done["samples"]] == [0, 3, 3]
        assert lab.client.status(rid).points == 3


def test_conditions_reset_after_gap_and_population_std(tmp_path):
    values = iter([.001, None, .0005, .0015, .0005])

    def sense():
        value = next(values)
        if value is None:
            raise SampleMissing("known acquisition gap")
        return value

    with grant(tmp_path, sense=sense) as s, Experiment(s.file) as lab:
        rid = lab.start_capture("smu", "curr", 5, .01, mode="volt", value=1,
                                until=dict(kind="stable", window=2, value=.00051))
        done = lab.capture(rid).wait(3)
        assert done["stop_reason"] == "stable" and done["goal_met"]
        assert done["state"] == "incomplete" and done["samples"][1]["missing_id"] == 2
        assert done["trigger"]["statistic"] == pytest.approx(.0005)
        assert done["trigger"]["first_point"] == 3 and done["cursor"] == 4


def test_duration_gate_and_point_limit(tmp_path):
    with grant(tmp_path, max_points=12) as s, Experiment(s.file) as lab:
        def run(**kw):
            rid = lab.start_capture("bath", "temperature", interval_s=.05, **kw)
            return lab.capture(rid).wait(3)

        timed = run(duration_s=.13)
        assert timed["stop_reason"] == "duration" and timed["elapsed_s"] >= .13
        assert timed["goal_met"] and timed["cursor"] < 12
        rule = dict(kind="below", value=300, window=2)
        gated = run(until=rule, duration_s=.14)
        assert gated["stop_reason"] == "below" and gated["elapsed_s"] >= .14
        assert gated["cursor"] > 2 and gated["trigger"]["statistic"] == 300
        short = run(count=2, until=rule, duration_s=100)
        assert short["stop_reason"] == "count" and not short["goal_met"]
        assert short["state"] == "incomplete" and short["cursor"] == 2
        capped = run(until=dict(rule, value=299))
        assert capped["cursor"] == 12 and not capped["goal_met"]


def test_invalid_stopping_rule_does_not_start(tmp_path):
    with grant(tmp_path) as s, Experiment(s.file) as lab:
        for rule in (dict(kind="stable", value=-1, window=2),
                     dict(kind="above", value=1, window=True),
                     dict(kind="below", value=1, window=4),
                     dict(kind="stable", value=0, window=2, component="X")):
            with pytest.raises(ValueError):
                lab.start_capture("smu", "curr", 3, .05, mode="volt", value=1, until=rule)
        with pytest.raises(ValueError):
            lab.start_capture("smu", "curr", 3, .05, mode="volt", value=1, duration_s=0)
        assert not s.members["smu"].runs


def test_capture_limits_and_one_shot(tmp_path):
    with grant(tmp_path, hold=None, max_points=3) as s, Experiment(s.file) as lab:
        args = dict(instrument="smu", quantity="curr", mode="volt", value=.5, interval_s=.1)
        with pytest.raises(ValueError, match="call_hold_s"):
            lab.start_capture(**args, count=2)
        with pytest.raises(ValueError, match="limit"):
            lab.start_capture(**args, count=4)
        with pytest.raises(ValueError, match="quantity"):
            lab.start_capture(**dict(args, quantity="volt"), count=1)
        assert not s.members["smu"].runs
        rid = lab.start_capture(**args, count=1)
        assert lab.capture(rid).wait(3)["state"] == "complete"
        assert lab.client.status(rid).final["output"] == "off"
        bad = lab.start_capture(**dict(args, value=1.1), count=1)
        assert "out_of_range" in lab.capture(bad).wait(3)["error"]
        assert lab.client.result(bad).data_file is None
        assert [c["action"] for c in lab.client.result(bad).commands] == ["end"]
        assert lab.client.heartbeat().ok


def test_capture_does_not_send_heartbeats(tmp_path):
    with grant(tmp_path, heartbeat_s=.1, disconnect_s=1) as s, Experiment(s.file) as lab:
        assert lab.client.heartbeat().ok
        job = lab.capture(lab.start_capture("smu", "curr", 100, .05, mode="volt", value=.2))
        first_point(job)
        assert s.closed.wait(4) and "heartbeat_timeout" in s.reason
        assert job.wait(3)["state"] == "failed"
        assert all(v.closed.is_set() for v in s.members.values())


def test_snapshot_disconnect_during_worker_failure(tmp_path, monkeypatch):
    with grant(tmp_path) as session, Experiment(session.file) as lab:
        job = lab.capture(lab.start_capture("smu", "curr", 50, .1, mode="volt", value=.2))
        first_point(job)

        def disconnect(offset):
            session.reclaim()
            job._thread.join(10)
            assert not job._thread.is_alive()
            raise ConnectionRefusedError("live view lost")

        monkeypatch.setattr(job, "_data", disconnect)
        view = job.snapshot()
        assert view["state"] == "failed" and view["error"] and view["final"] is None
        assert view["samples"] and not view["goal_met"]


def test_capture_archiving_failure_precedes_output(tmp_path, monkeypatch):
    with grant(tmp_path) as s, Experiment(s.file) as lab:
        def reject_write(event):
            raise OSError("journal unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(lab.notebook, "record", reject_write)
            with pytest.raises(OSError, match="journal unavailable"):
                lab.start_capture("smu", "curr", 2, .05, mode="volt", value=.5)
        info = lab.client.capabilities().instruments["smu"]
        assert info["active"] is None and info["remaining"] == 10
        assert s.members["smu"].status()["output"] == "off"


def test_close_finishes_held_capture(tmp_path):
    with grant(tmp_path, hold=90) as s:
        with Experiment(s.file) as lab:
            job = lab.capture(lab.start_capture("smu", "curr", 4, 30, mode="volt", value=.5))
            assert first_point(job)["state"] == "running"
        assert job.snapshot()["state"] == "cancelled"
        assert job.snapshot()["final"]["output"] == "off"
        assert s.reason is None


def test_kernel_cells_archive_and_redaction(tmp_path):
    with grant(tmp_path) as s, Experiment(s.file) as lab:
        token = json.loads(s.file.read_text(encoding="utf-8"))["token"]
        path = Path(lab.start_kernel()["notebook"])
        assert lab.execute_cell("x = 17\nprint(x)")["outputs"][0]["text"].strip() == "17"
        assert lab.start_kernel()["notebook"] == str(path)
        failure = lab.execute_cell("x / 0")
        assert not failure["ok"] and failure["outputs"][0]["ename"] == "ZeroDivisionError"
        reply = lab.execute_cell(
            "with client.direct('bath') as bath:\n"
            "    t = bath.sense('temperature')\n"
            "print(t + x)")
        assert reply["ok"] and "317" in reply["outputs"][0]["text"]
        assert lab.execute_cell("import matplotlib.pyplot as plt\nplt.plot([x, t])")["ok"]
        hidden = lab.execute_cell(f"print({token!r})\nprint({str(s.file)!r})")
        assert "[redacted]" in str(hidden) and token not in str(hidden)
        raw = path.read_text(encoding="utf-8")
        assert token not in raw and s.file.name not in raw
        assert "cell_operations" in raw and "sense" in raw and "ZeroDivisionError" in raw
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        cells = [c for c in book.cells if c.cell_type == "code"]
        assert [c.execution_count for c in cells] == [1, 2, 3, 4, 5]
        assert any("image/png" in o.get("data", {}) for o in cells[3].outputs)
        lab.close_kernel()
        with pytest.raises(RuntimeError, match="first"):
            lab.execute_cell("x")


def test_agent_flow_ordinary_recipe(tmp_path, monkeypatch):
    import csv
    from itertools import islice
    from pyflexlab.ai import AgentFlow
    from pyflexlab.file_organizer import FileOrganizer
    from pyflexlab.measure_flow import MeasurementRecipe

    monkeypatch.setattr(FileOrganizer, "_local_database_dir", None)
    monkeypatch.setattr(FileOrganizer, "measure_types_json", None)
    with grant(tmp_path) as session:
        flow = AgentFlow(Client.connect(session.file))
        sense = flow.sense_apply
        monkeypatch.setattr(flow, "sense_apply", lambda *a, **kw: islice(sense(*a, **kw), 2))
        recipe = MeasurementRecipe(
            ("V_sense_dc",), args=("", 1, 0), wrapper_lst=[SimMeter(sense_model=lambda: .25)],
            measure_kwargs={"with_timer": False},
        )
        path = flow.run_recipe(recipe)["file_path"]
        assert path.is_relative_to(tmp_path / "AI" / "recipes")
        with path.open() as stream:
            assert [float(row["V"]) for row in csv.DictReader(stream)] == [.25, .25]
        with pytest.raises(FileExistsError):
            flow.run_recipe(recipe)
        assert not (tmp_path / "project_record.json").exists()


def test_kernel_native_visa_and_custom_data(tmp_path):
    """Real PyVISA-py transport to a loopback-only identity responder. No lab devices."""
    import csv
    from socketserver import StreamRequestHandler, TCPServer
    from threading import Thread

    received = []

    class Identity(StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(5)
            received.append(self.rfile.readline())
            self.wfile.write(b"PyFlexLab,SimMeter,offline,1\n")

    with TCPServer(("127.0.0.1", 0), Identity) as server:
        meter = SimMeter()
        meter.setup(source_type="volt")
        meter.set_sense_model(lambda: meter.get_output_status()[0] / 1000)
        meter._pylab_resource = f"TCPIP0::127.0.0.1::{server.server_address[1]}::SOCKET"
        host = Host(project=tmp_path, instrument=meter)
        mode = dict(lower=0, upper=1, compliance=.002, max_step=.1, allow_pulse=True, call_hold_s=5)
        session = host.authorize(host.preview(dict(modes={"volt": mode}, min_interval_s=.001)))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with Experiment(session.file) as lab:
                notebook = Path(lab.start_kernel()["notebook"])
                reply = lab.execute_cell("""
import pyvisa
caps = client.capabilities()
assert not caps.native['host_enforced'] and not caps.native['host_busy']
assert caps.limits['project'] == str(proj_path)
rm = pyvisa.ResourceManager('@py')
try:
    with rm.open_resource(caps.limits['resource'], open_timeout=2000, timeout=2000,
                          read_termination='\\n', write_termination='\\n') as inst:
        identity = inst.query('*IDN?')
        print(identity)
finally:
    rm.close()
""")
                assert reply["ok"] and "PyFlexLab,SimMeter,offline" in str(reply), reply
                assert received == [b"*IDN?\n"] and session.rounds == 0
                reply = lab.execute_cell("""
import csv
with client.direct("smu", auto_analysis=False) as smu:
    smu.uni_output(.8, type_str="volt", pulse=True)
    point = smu.sample_at(.1, type_str="volt", pulse=True)
    smu.output_switch("off")
resistance = point.sample["actual"] / point.reading
with (proj_path / "AI" / "manual.csv").open("x", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["V_read", "I_read", "R_ohm"])
    writer.writerow([point.sample["actual"], point.reading, resistance])
""")
                assert reply["ok"], reply
                with (tmp_path / "AI" / "manual.csv").open() as stream:
                    row, = csv.DictReader(stream)
                assert float(row["R_ohm"]) == pytest.approx(1000)
                assert session.rounds == 1 and session.smu.output == "off"
                assert "PyFlexLab,SimMeter,offline" in notebook.read_text(encoding="utf-8")
                recipe = lab.execute_cell("""
from pyflexlab.ai import AgentFlow
from pyflexlab.measure_flow import MeasurementRecipe, RecordSource
flow = AgentFlow(client)
def points():
    with client.direct("smu", auto_analysis=False) as meter:
        for voltage in (.1, .2):
            yield voltage, meter.sample_at(voltage, type_str="volt").reading
record = RecordSource(points, ("V", "A"), flow.proj_path / "curve.csv")
plan = MeasurementRecipe((), record_source=record)
flow.run_recipe(plan)
""")
                assert recipe["ok"], recipe
                curve, = (tmp_path / "AI" / "recipes").glob("*/curve.csv")
                with curve.open() as stream:
                    assert [float(r["A"]) for r in csv.DictReader(stream)] == [.0001, .0002]
                assert not (tmp_path / "project_record.json").exists()
                duplicate = lab.execute_cell("flow.run_recipe(plan)")
                assert not duplicate["ok"] and duplicate["outputs"][-1]["ename"] == "FileExistsError", duplicate
                assert session.rounds == 2 and not curve.with_suffix(".csv.bak").exists()
                delete = lab.execute_cell("(proj_path / 'AI' / 'manual.csv').unlink()")
                assert not delete["ok"] and delete["outputs"][-1]["ename"] == "PermissionError", delete
        finally:
            session.reclaim()
            server.shutdown()
            thread.join(5)


def test_guard_external_project_and_database(tmp_path):
    from pyflexlab_ai._project_guard import FileChanges

    database, project = tmp_path / "database", tmp_path / "external"
    database.mkdir()
    project.mkdir()
    guard = FileChanges(project, None, database)
    for root in (database, project):
        with pytest.raises(PermissionError):
            guard.audit("os.remove", (root / "raw.csv", -1))
        with pytest.raises(ValueError):
            guard.preview("delete", root)
    guard.audit("os.remove", (tmp_path / "unrelated.csv", -1))


def test_kernel_file_consent_is_exact_and_one_use(tmp_path, monkeypatch):
    from pyflexlab import constants

    monkeypatch.setattr(constants, "OUT_DB_PATH", tmp_path)
    monkeypatch.setenv("PYLAB_DB_OUT", str(tmp_path / "project"))
    sibling = tmp_path / "other" / "old.csv"
    sibling.parent.mkdir()
    sibling.write_text("sibling")
    project = tmp_path / "project"
    project.mkdir()
    data = project / "raw.csv"
    data.write_text("original")
    index = tmp_path / "project_record.json"
    index.write_text('{"project": {}}')
    with grant(project) as session, Experiment(session.file) as lab:
        notebook = Path(lab.start_kernel()["notebook"])

        def execute(code):
            reply = lab.execute_cell(code)
            assert reply["ok"], reply["outputs"]

        def blocked(code):
            reply = lab.execute_cell(code)
            assert not reply["ok"] and reply["outputs"][-1]["ename"] == "PermissionError", reply

        execute("import os, shutil\nfrom pathlib import Path\n"
                "root = Path.cwd().parents[1]\np = root / 'raw.csv'\n"
                "new = root / 'new.txt'\nnew.write_text(p.read_text())\n"
                "f = Path('draft.txt')\nf.write_text('test')\n"
                "assert p.read_text() == 'original'")
        for command in ("p.unlink()", "os.remove('../../raw.csv')", "shutil.rmtree(root)",
                        "p.write_text('lost')", "open(p, 'a')", "os.truncate(p, 0)",
                        "p.rename(root / 'gone')", "shutil.move(p, root / 'moved')",
                        "new.replace(p)", "shutil.copyfile(new, p)", "f.unlink()"):
            blocked(command)
        assert data.read_text() == "original" and (project / "new.txt").read_text() == "original"
        execute("other = root.parent / 'other' / 'old.csv'\n"
                "index = root.parent / 'project_record.json'\n"
                "assert other.read_text() == 'sibling'\n"
                "(root.parent / 'fresh.csv').write_text('new')")
        for command in ("other.unlink()", "other.write_text('lost')", "index.unlink()",
                        "open(index, 'a')", "shutil.rmtree(other.parent)",
                        "os.replace(root.parent / 'fresh.csv', other)"):
            blocked(command)
        assert sibling.read_text() == "sibling"
        execute("from pyflexlab import FileOrganizer\n"
                "FileOrganizer.proj_rec_json = {'project': {}}\n"
                "FileOrganizer._out_database_dir = root.parent")
        blocked("FileOrganizer.del_proj('project')")
        execute("assert 'project' in FileOrganizer.proj_rec_json")
        assert index.read_text() == '{"project": {}}'
        execute("request = file_changes.preview('modify', p)")
        modify = "with file_changes.confirmed(request['id'], user_approved=True):\n    "
        execute("other_request = file_changes.preview('modify', other)")
        approved = modify.replace("request[", "other_request[") + "other.write_text('approved')"
        execute(approved)
        blocked(approved)
        assert sibling.read_text() == "approved"
        blocked("same = file_changes.preview('modify', p)\n"
                + modify.replace("request[", "same[") + "p.write_text('too early')")
        blocked(modify + "p.unlink()")
        execute("request = file_changes.preview('modify', p)")
        blocked(modify + "new.write_text('other')")
        execute("request = file_changes.preview('modify', p)")
        data.write_text("updated by operator")
        blocked(modify + "p.write_text('stale')")
        assert data.read_text() == "updated by operator"
        execute("request = file_changes.preview('modify', p)")
        blocked(modify.replace("True", "False") + "p.write_text('denied')")
        execute("request = file_changes.preview('modify', p)")
        execute(modify + "p.write_text('approved')")
        blocked(modify + "p.write_text('replay')")
        assert data.read_text() == "approved"
        execute("request = file_changes.preview('move', new, root / 'renamed.txt')")
        execute(modify + "new.rename(root / 'renamed.txt')")
        execute("request = file_changes.preview('delete', f)")
        execute(modify + "f.unlink()")
        assert not (notebook.parent / "draft.txt").exists()
        assert (project / "renamed.txt").read_text() == "original"
        assert "PermissionError" in notebook.read_text(encoding="utf-8")
        assert lab.client.heartbeat().ok
        # The operator's Python process does not inherit the Kernel guard.
        (project / "renamed.txt").unlink()


def test_project_mcp_requires_explicit_handoff(tmp_path):
    mcp = pytest.importorskip("mcp", reason="Install the optional ai-mcp extra for stdio tests")
    from mcp.client.stdio import stdio_client

    async def check(first):
        env = {"PYTHONPATH": os.pathsep.join(sys.path), "PYTHONUTF8": "1",
               "PYFLEXLAB_AI_SESSION": str(first.file)}
        params = mcp.StdioServerParameters(
            command=sys.executable, args=["-B", "-m", "pyflexlab_ai.mcp", "--on-demand"], env=env)
        async with stdio_client(params) as (r, w), mcp.ClientSession(r, w) as c:
            await c.initialize()
            names = {t.name for t in (await c.list_tools()).tools}
            assert {"connect_session", "start_kernel", "start_capture"} <= names
            for name in ("capabilities", "heartbeat", "start_kernel", "end_session"):
                assert (await c.call_tool(name, {})).isError
            assert not (tmp_path / "AI" / "interactive").exists()
            bad = await c.call_tool("connect_session",
                                    {"session_file": str(tmp_path / "pyflexlab-expired.json")})
            assert bad.isError and "pyflexlab-expired" not in str(bad.content)
            assert not first.closed.is_set()
            auth = {"session_file": str(first.file)}
            assert not (await c.call_tool("connect_session", auth)).isError
            assert (await c.call_tool("connect_session", auth)).isError
            assert not (await c.call_tool("heartbeat", {})).isError
            assert not (await c.call_tool("end_session", {})).isError
            assert first.closed.wait(3)
            assert (await c.call_tool("execute_cell", {"code": "1"})).isError
            old = await c.call_tool("export_notebook", {})
            assert not old.isError
            with grant(tmp_path) as second:
                ready = await c.call_tool("connect_session", {"session_file": str(second.file)})
                assert not ready.isError
                assert not (await c.call_tool("capabilities", {})).isError
                new = await c.call_tool("export_notebook", {})
                assert new.content != old.content and not new.isError
                assert not (await c.call_tool("end_session", {})).isError

    with grant(tmp_path) as first:
        asyncio.run(check(first))


@pytest.mark.parametrize("structured", [True, False])
def test_mcp_stdio(tmp_path, structured, monkeypatch):
    monkeypatch.setattr("pyflexlab.ai.policy._process_limits", {})
    mcp = pytest.importorskip("mcp", reason="Install the optional ai-mcp extra for stdio tests")
    from mcp.client.stdio import stdio_client

    async def check(session):
        args = ["-B", "-m", "pyflexlab_ai.mcp", "--session", str(session.file)]
        if structured:
            args.append("--structured-only")
        # The stdio client forwards only selected environment variables to the Kernel host.
        env = {"PYTHONPATH": os.pathsep.join(sys.path), "PYTHONUTF8": "1",
               "PYTHONDONTWRITEBYTECODE": "1"}
        params = mcp.StdioServerParameters(command=sys.executable, args=args, env=env)
        async with stdio_client(params) as (r, w), mcp.ClientSession(r, w) as c:
            await c.initialize()
            names = {t.name for t in (await c.list_tools()).tools}
            code_tools = {"execute_cell", "start_kernel", "interrupt_kernel", "close_kernel"}
            assert (names & code_tools) == (set() if structured else code_tools)

            async def call(name, **kw):
                out = await c.call_tool(name, kw)
                assert not out.isError, out
                return json.loads(out.content[0].text)

            assert (await call("heartbeat"))["ok"]
            if structured:
                limits = dict(changes=dict(max_points=5200))
                denied = await call("set_session_limits", **limits, user_approved=False)
                assert denied["error"] == "user_approval_required"
                assert (await call("set_session_limits", **limits, user_approved=True))["ok"]
                members = (await call("capabilities"))["instruments"]
                assert all(v["limits"]["max_points"] == 5200 for v in members.values())
                rid = (await call("begin", instrument="smu", request_id="open"))["id"]
                args = dict(run_id=rid, action="sample-at", mode="volt", value=1.)
                denied = await call("source", **args, pulse=True, request_id="pulse")
                assert denied["error"] == "pulse_not_allowed"
                point = await call("source", **args, request_id="measure")
                assert point["reading"] == .001
                assert not (await call("source", **dict(args, value=2.), request_id="bad"))["ok"]
                held = await call("direct", run_id=rid, action="end", request_id="finish",
                                  hold_value=.2)
                assert held["ok"] and held["status"]["setpoint"] == .2
                cap = await call("start_capture", instrument="smu", quantity="curr",
                                 interval_s=.12, mode="volt", value=1, request_id="dynamic",
                                 duration_s=.35, until=dict(kind="below", window=2, value=.0006))
                rid = cap["id"]
                async with asyncio.timeout(5):
                    while not (await call("capture_data", run_id=rid))["cursor"]:
                        await asyncio.sleep(.01)
                    assert (await call("source", run_id=rid, mode="volt", action="ramp",
                                       value=.5, request_id="adjust"))["ok"]
                    while (view := await call("capture_data", run_id=rid))["state"] == "running":
                        await asyncio.sleep(.05)
                assert view["stop_reason"] == "below" and view["goal_met"]
                assert view["elapsed_s"] >= .35 and view["changes"][0]["target"] == .5
                assert view["final"]["output"] == "off"
                info = await call("result", run_id=rid)
                assert info["data_file"] == view["data_file"] and Path(view["data_file"]).is_file()
                assert Path(info["archive"]) == Path(cap["archive"]) == Path(view["data_file"]).parent
            else:
                await call("start_kernel")
                rid = (await call("start_capture", instrument="bath", quantity="temperature",
                                  count=50, interval_s=.2, request_id="temp"))["id"]
                await call("execute_cell", code=f"run = {rid!r}")
                reply = await call("execute_cell", code="print(client.status(run).state)")
                assert "running" in reply["outputs"][0]["text"]
                picture = await c.call_tool("execute_cell", {"code": "import matplotlib.pyplot as plt\nplt.plot([1,2])"})
                assert picture.content[-1].type == "image"
                assert (await call("capture_data", run_id=rid))["cursor"] > 0
                folder = Path((await call("export_notebook"))["path"]).parent
                running = asyncio.create_task(call("execute_cell", code=(
                    "import time, pathlib\npathlib.Path('busy').touch()\n"
                    "until = time.monotonic() + 10\n"
                    "while time.monotonic() < until: time.sleep(.02)")))
                async with asyncio.timeout(5):
                    while not (folder / "busy").exists():
                        await asyncio.sleep(.02)
                    assert (await call("heartbeat"))["ok"]
                    await call("interrupt_kernel")
                    assert (await running)["outputs"][-1]["ename"] == "KeyboardInterrupt"
                await call("cancel_capture", run_id=rid)
                await call("close_kernel")
            path = Path((await call("export_notebook"))["path"])
            assert rid in path.read_text(encoding="utf-8")

    with grant(tmp_path, between_rounds=2) as session:
        asyncio.run(check(session))
