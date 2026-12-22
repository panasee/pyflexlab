# Interactive Agent workflow

## Independent instrument access

Choose the method that fits the timing, readout and experiment. The operator's grant applies equally to a Recipe, Host commands, independent code and programs running on instruments. Use the same independent runner heartbeat throughout. A method change within the grant does not require another approval. Read-only devices remain read-only. Keep compliance, ranges, step limits, pulse permission, units, output durations and quotas intact. Keep the user's file rules for every method.

### What the Host can check

- The managed client validates requests, serializes managed I/O and records its commands. The Host checks the configured protections and attempts shutdown on stop, fault or heartbeat expiry.
- For a vendor driver, raw PyVISA, custom script or a downloaded program, **the Agent must check the boundaries**. The Host cannot inspect arbitrary instructions, reserve external connections, enforce timing or count external points, see every output, log every operation or guarantee stopping the program. A custom Recipe can mix both paths. Classify by how each instrument is actually accessed.
- Read current capabilities first. Match the exact address, model, channel and wiring to the grant. Check `native.host_busy`, `active`, held outputs, `native.shared_with` and all members sharing an address. These are snapshots. Coordinate ownership with other tasks, finish conflicting operations and verify idle before switching paths. Never force a lock, reset an instrument on connect, or guess a resource address. Stop if a necessary precondition cannot be established.
- Keep a record of method, parameters, executed program/version, timing, units, raw data, gaps and final readback. The Notebook captures executed cells and displayed outputs. It cannot see every bus transaction. Count independent operations against the same budgets and reconcile them with Host counters manually.

### PyVISA and device-side programs

For a communication check, use the instrument's documented, non-mutating identification query on the exact granted resource. Confirm the termination, backend and timeout. For example, in a Kernel with a single idle SCPI device that supports `*IDN?` and line-feed termination:

~~~python
import pyvisa
caps = client.capabilities()
if not caps.ok or caps.native["host_busy"] or not caps.limits["resource"]:
    raise RuntimeError("Check the active grant and resource")
rm = pyvisa.ResourceManager()
try:
    with rm.open_resource(caps.limits["resource"], timeout=2000,
                          read_termination="\n", write_termination="\n") as dev:
        print(dev.query("*IDN?"))
finally:
    rm.close()
~~~

For fast measurements use the model's internal trigger engine, list, buffer or programming language as appropriate. Check the actual firmware and manual. Verify every output and transition, including startup, repeated loops, exceptions and return to idle. Bound the run in the device itself, configure independent protection and prepare a tested abort path before starting. Verify completion, buffer length, timestamps, compliance flags and final physical state. Never infer completion from elapsed time or an idle Host. If communications fail, stop the group, attempt the documented safe abort and tell the operator which states remain unknown. Do not reconnect to repeat a write of uncertain outcome.

### Recipes, individual operations and files

The persistent Kernel exposes `client` and `proj_path`. You can use the regular `MeasurementRecipe` API with `flow = AgentFlow(client)` from `pyflexlab.ai`. Its default output directory is unique under `proj_path/AI/recipes`. It skips project registration. Its Python process has its own instruments. To reuse the Host's initialized instruments, use a `RecordSource` whose factory calls the managed client. Native wrappers participate in the Agent's own safety checks. The simple Host I–V plan is a separate convenience.

For example, with a simulated source named `smu` approved for the following voltages:

~~~python
from pyflexlab.ai import AgentFlow
from pyflexlab.measure_flow import MeasurementRecipe, RecordSource

flow = AgentFlow(client)
def points():
    with client.direct("smu", auto_analysis=False) as meter:
        for v in (0.1, 0.2):
            point = meter.sample_at(v, type_str="volt")
            yield v, point.reading

record = RecordSource(points, ("target_V", "current_A"), flow.proj_path / "curve.csv")
result = flow.run_recipe(MeasurementRecipe((), record_source=record))
print(result["file_path"])
~~~

For manual recording, keep one new file open across the readings or write a new file per batch. The following example assumes an authorized SimMeter with a pulse grant, sufficient hold time and measured voltage readback. Choose the actual readout method for the device. A voltage/current ratio is a static resistance estimate, not a differential measurement.

~~~python
import csv
from uuid import uuid4
with client.direct("smu", auto_analysis=False) as meter:
    meter.uni_output(0.8, type_str="volt", pulse=True)
    point = meter.sample_at(0.1, type_str="volt", pulse=True)
    meter.output_switch("off")
if "sample" not in point:
    raise RuntimeError(f"Missing readout {point.missing_id}")
v, i = point.sample["actual"], point.reading
resistance = v / i if v is not None and i not in (0, None) else None
path = proj_path / "AI" / f"readout-{uuid4().hex}.csv"
with path.open("x", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["run_id", "timestamp", "V", "A", "R_ohm"])
    writer.writerow([meter.id, point.sample["timestamp"], v, i, resistance])
print(path)
~~~

## File changes

The independent Kernel provides `file_changes`. New files need no approval. Prefer exclusive creation (`open(path, "x")`) and a new plot filename for each revision. Ask before editing a file that already exists, including one created earlier by the Agent. Keep the heartbeat running while waiting, without exceeding the output hold time.

1. In one cell preview only the proposed change. Use `modify` for writing or appending, `delete` for a file or empty subdirectory, and `move` for a rename or replacement with both paths.

~~~python
from pathlib import Path
target = Path("analysis-notes.txt")
proposal = file_changes.preview("modify", target)
print(proposal)
~~~

2. Show the user the path, proposed content change or deletion, and any move destination. Wait for explicit chat consent. Decline or no reply means stop. The library cannot read the conversation. Only after approval may you use the exact preview ID in another cell. Never combine the preview and approval into one execution.

~~~python
with file_changes.confirmed(proposal["id"], user_approved=True):
    target.write_text(approved_text, encoding="utf-8")
~~~

3. Each ID permits one matching operation. A changed file, wrong path, different action, or consumed ID requires a fresh review. For a batch preview every item and get approval of the exact list. Never retry a failed cell wholesale. Check the result before reporting success. Subprocesses and native libraries can operate outside the Python guard. The same consent rule still applies there.

## Connect once

Keep one local stdio connection for the entire experiment. In a project configured with `--on-demand`, first call **connect_session** with the operator's absolute `session_file` path. Discovery does not authorize instrument access. Never search for grants or persist credentials. A new experiment needs a new handoff. End the old grant before switching. If the host pre-attached a grant via `--session` or PYFLEXLAB_AI_SESSION, begin with **capabilities**.

If your tool list predates project registration, check `codex mcp get pyflexlab --json` in the project. A runner can use the configured Python interpreter and the MCP SDK's stdio client with exactly the registered command and arguments. Initialize one ClientSession, list tools, then use call_tool throughout. Use the same client for an independent, runner-owned heartbeat task. Shut it down in a finally block and surface heartbeat failures. Do not start another connection for each command or use a detached heartbeat process. If a registered server or its SDK is unavailable, report this explicitly. With `--structured-only`, stay within the advertised tools. Never open the operator's kernel.

1. Call **capabilities**. Select the instrument by exact name. For a group read instruments[name]. Check the model, quantity, SI units, source limits, compliance, call_hold_s, max_points, active round and remaining rounds. Never borrow one member's limits for another.
2. Confirm the external runtime schedules **heartbeat** at the granted heartbeat_s throughout reasoning, user pauses and plotting. The default is every 60 seconds. Disconnect after 180 seconds revokes the entire group by default. The MCP server, Kernel and background jobs never schedule heartbeats. A live process or an open chat alone is insufficient.
3. Treat an MCP error, an instrument reply with ok=false, a cell with ok=false and a job with state=failed as distinct failure signals. Read the returned error. Correct rejected plans within the grant. For a trip, revocation or uncertain output, stop and involve the operator.
4. Generate fresh request IDs for new actions. Repeat a transport request only with its identical payload and ID. Capture IDs are cached within this runtime. After server loss, reconcile the original run with the operator. Never replay a Python cell, background capture or source command merely because the response was lost.

## Choose the smallest suitable operation

| Intent | Local MCP tools |
|---|---|
| Attach a new operator grant on demand | connect_session with session_file |
| Measure a single authorized point | begin, source with action sample-at and optional wait_s, direct with action off if necessary, then end |
| Decide between individual readings | begin, source with action ramp or source, read, direct with action output-status, off and end |
| Record a stationary bias or read-only channel | start_capture, capture_data, cancel_capture if ending early |
| Sample two instruments | Separate capture or direct run per member, use each sample's own timestamp |
| Optional ordered I–V sweep | preflight then start, including instrument for groups |
| Inspect or compare | status, result, analysis or compare as needed |
| Manage Python state | start_kernel, execute_cell, interrupt_kernel, close_kernel |
| Deliver the record | export_notebook and the original run IDs |
| Emergency or user stop | stop with the active run_id immediately, confirm shutdown with the operator |
| Finish the handoff | end_session after collecting final data |

For direct operations, use the id returned by begin as run_id. For source, value is in V or A. For AC specify the approved amplitude basis. For read, quantity must be in reads. Direct end can apply an authorized between-round hold. To explicitly turn output off, call direct with action off before end. Never use output-status, heartbeat or retries to extend a hold.

## Example decision loop for a simulated unstable signal

Only use these numbers when the operator's simulated grant permits them. In this example smu is a SimMeter sourcing voltage and measuring current. The operator has granted 1 V, at least 60 points and a call_hold_s comfortably longer than one second.

1. Call **start_kernel**. An existing Kernel is reused. Execute one short cell to import the analysis libraries you need. There is no need to prepare a whole experiment script.
2. Call **start_capture** once with the following arguments. Replace the example request ID with a unique one.

~~~json
{"instrument":"smu","quantity":"curr","mode":"volt","value":1.0,"count":60,"interval_s":1.0,"request_id":"example-unique-id"}
~~~

3. Keep the returned id. Call **capture_data** with run_id and offset 0. Save cursor and use it as the next offset. Each attempt has a timestamped sample or a missing_id. Observing a missing sample does not authorize changing limits. A running job may initially return no points. Wait before polling again. For a constant-bias task keep the original target. For adaptive measurements follow [the change and window rules](capture.md). Additional reads count as samples.
4. Use **execute_cell** for each independent observation. The injected client can retrieve the same run. Replace the placeholder once.

~~~python
import numpy as np
run = "returned-run-id"
def observed():
    reply = client.result(run)
    if not reply.ok:
        raise RuntimeError(reply)
    return reply.data
rows = observed()
print(len(rows), rows[-1:])
~~~

5. Once data exists, inspect drift, individual excursions, sampling intervals and missing IDs. Refetch the rows on each update. Use PyOmnix's standard plotting style when available.

~~~python
from pyomnix.data_process import DataManipulator
rows = observed()
t = np.array([r["timestamp"] for r in rows])
i = np.array([r["sense"] for r in rows])
fig, ax, params = DataManipulator.init_canvas(1, 1, 14, 9)
ax.plot(t - t[0], i * 1e6, **dict(params[0, 0, 0], linestyle="none", marker="o"))
ax.set(xlabel="Elapsed time (s)", ylabel="Current (µA)")
DataManipulator.polish_axes(ax, grid=True)
~~~

6. Choose the next step from the observation. For example, compare two windows of measured current before proposing a new bias. Do not call a fixed number of points an exact duration. Count 60 at 1 s nominal spacing spans about 59 s from first to last. Report actual timestamps, the selected window, point count, gaps, units, simulation status and final output. Do not assign a physical cause from a single excursion.

## Pausing and recovery

- No bias is applied for a read-only capture. Single-point source capture uses sample-at. Multiple biased samples require an authorized cross-call hold longer than the requested interval including communication margin. A source-only device cannot sense its own response. Choose a separately authorized sensor.
- **cancel_capture** requests graceful completion after the current device operation. Poll until cancelled or complete and check final. For urgent stop use **stop**, which revokes the group. Kernel interruption only targets Python. Closing an idle Kernel clears variables but leaves server-managed captures running. Finishing a capture requests output off on its own source. For logical_off report the residual.
- A failed cell can leave earlier statements executed. Inspect capabilities, status and any active outputs before continuing. Keep successful variables in the same Kernel. No implicit rollback or automatic replay occurs.
- **export_notebook** returns the autosaved local path. Keep credentials and sensitive values out of all code and figures. Inspect the record before sharing. Only the operator can authorize a new grant. If the server disconnects, do not create a replacement heartbeat process.
