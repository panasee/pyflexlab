---
name: pyflexlab-measure
description: Use for operator-authorized PyFlexLab experiments, step-by-step Python cells, local MCP, background acquisition, live signal checks, direct multi-instrument measurements, custom Recipes, PyVISA, instrument programs, Notebook records and stopping a session.
---

# Compose authorized PyFlexLab measurements

## Choose the method

The operator grants devices, channels, operations and safety limits. Choose and combine any suitable methods within those boundaries. A task can use a standard Recipe, a custom Python loop, one-off instrument actions, a device-side program, vendor drivers, direct PyVISA, or independent data files. The available Host commands describe what the library implements. They do not exhaust the ways to perform an authorized experiment. There is no required Recipe, report format or plot.

Before working outside the Host, read [independent instrument access](references/interactive.md#independent-instrument-access). State which limits you will enforce yourself. Native I/O is outside Host command validation, automatic accounting, I/O serialization and reliable stop control. Never use another method to exceed the grant. If you cannot establish safe bounds, stop and resolve the uncertainty with the operator.

## Protect experiment files

Treat the entire output database (`PYLAB_DB_OUT`), sibling samples and the authorized project (including `proj_path/AI`) as shared. Read data and create new files with unique names. Before changing any existing file, appending to it, replacing it, moving it or deleting it, ask the user in the conversation. List exact paths, intended changes, destination and overwrite risk. For a batch, wait for explicit approval of the list. A measurement grant, a cleanup request or permission for another file is insufficient. Never treat silence as approval. Recheck if anything changed while waiting.

This rule covers the Kernel, CLI, shell, editors, external tools and file organization APIs. Do not bypass a denial via another tool. In an Agent Kernel use the [file approval procedure](references/interactive.md#file-changes) before acting. Never remove the project, recursively clean folders or edit an active acquisition, live Notebook or shared index. Automatic writes by the host to its own current experiment records continue normally.

## Connect and plan

The operator registers this Skill and MCP per user (`setup --global`) or per workspace (`setup --local`). Open the chosen workspace, not the user home or a special database folder. Check for duplicate registrations if the tools or instructions differ. Never change registration or upgrade packages without approval. See the [operator guide](references/operator.md#多台电脑与文件保护).

For installation, simulation practice, or a human handoff, consult the [operator guide](references/operator.md). The setup self-test uses its own temporary simulator. It never grants access to a real instrument. Leave the operator's initialization, device selection, and grant creation to the human. In a new workspace with no grant, check tool discovery, explain the planned heartbeat and stop procedure, then wait.

Use the registered PyFlexLab MCP server when available. If it advertises `connect_session`, supply the absolute `session_file` path handed over by the operator once per grant. Wait for that path if absent. Never search for session files, open the file yourself or print credentials. For fixed-session CLI or Python use `PYFLEXLAB_AI_SESSION` or `--session PATH`. Leave grant creation, electrical limits and watchdog heartbeat settings to the operator. Use the authorization throughout every method, including work outside the library.

1. Call MCP `capabilities` or run `pyflexlab-ai capabilities`. For groups inspect each entry in `instruments`. Check `reads`, `sources`, `recipe`, units, bounds, protection, hold permissions and remaining budgets. Report simulated data as simulated.
2. Require the external Agent runtime to schedule `heartbeat` independently at group `heartbeat_s` or single-device `limits.heartbeat_s`, including while waiting for results or thinking. Stop that task when the runtime exits. If the runtime cannot provide this, inform the operator before applying output. Never leave an independent heartbeat daemon running.
3. Choose or combine methods. For Host calls keep request IDs unique per execution. On uncertain delivery, check status and reuse the identical request ID and payload to retrieve the original response. Never issue a new ID to repeat an uncertain action.

## Interactive experiments

Read [instrument selection and composition](references/instruments.md) to map model names, channels, quantities and units to approved operations. For monitoring, adaptive changes, stopping rules or interpreting a time series, read [capture and analysis](references/capture.md). Inspect the actual session grant before choosing a device or an example.

Read [the interactive workflow](references/interactive.md) before using MCP, Python cells or a background capture. Choose a small, informative first observation. State what would justify continuing, changing the next measurement, or stopping. Use the actual result to make that decision. Respect requests to pause for human inspection. Always check remaining hold time before pausing with any output on.

When using MCP, keep the same server process for the experiment. For Host-managed live monitoring use `start_capture`, then `capture_data` with a cursor. Authorized changes to the active source are allowed. Check `conditions_changed`, `changes`, `stop_reason`, `goal_met`, missing IDs and final output before interpreting a capture. For persistent Python use `start_kernel`, then `execute_cell` with the injected `client` and `proj_path`. Sample directly in cells for stepwise work or use background capture for concurrent analysis. Use `export_notebook` for the current record. Treat the Notebook as an audit trail. Never run all its cells blindly.

## Temporary operating limits

Only after the user explicitly specifies the fields and new values, use MCP `set_session_limits` or `client.set_session_limits(changes, user_approved=True)` while all members are idle with no output held. Only `max_points`, `max_rounds`, `max_remeasures`, `max_wait_s` and `stall_s` are available. Explain that the change applies to this grant and subsequent grants in the same Host Python process until restart. Recheck capabilities. Never raise a limit just to get past a rejection.

## Direct composition

For the managed Python API, use a separate `with client.direct(name) as device` context per instrument. Nest them for coordinated work. Use ordinary Python loops, waits and decisions based on returned measurements. Record actual sample timestamps and IDs. Sequential reads have different acquisition times. Never assume one instrument's hold will continue while working with another.

Use `device.read(quantity)` for a timestamped sample or explicit missing ID. Read only granted quantities. Temperature, field, angle and AUX inputs have no authorized actuator commands. For a lock-in, read `lockin` and inspect X, Y, R, theta and units. In source mode, use `amplitude="rms"` for SR830/SR860 sine volts and `amplitude="peak"` for 6221 AC amperes. The 6221 peak is half the peak-to-peak span. Never infer physical isolation from `logical_off`. Report the residual and offset.

Treat panel limits as safety boundaries. Choose experimental settings from the user's objective and observations, consulting the user when needed. Use the existing source operations for AC `frequency` (Hz) and, for a 6221 AC grant, `waveform` and `duty` (%). For SR860 dynamic grants, pass `offset` in V within the combined peak limit. Check the advertised waveform list and read back the settings. Omitted parameters retain their current values. See [AC settings](references/instruments.md#ac-settings).

When the mode grants `hold_s`, choose an optional `hold_value` in its source units and range. Pass it to `device.end(hold_value=value)` as the last action with output still on, MCP `direct` with action `end`, or a Recipe plan. Zero is an energized setpoint. Omit the value for default shutdown. Check legacy grants for a fixed hold value. Background capture always requests shutdown.

Pulse permission is optional and per source mode. It never requests an experiment. For an intended pulse edge only, check `allow_pulse` and explicitly set `pulse=True` on `uni_output` or `sample_at`. Each edge needs its own flag. Plan the return to baseline and check hold times. Never use this flag to work around an ordinary step rejection. See [pulse edges](references/instruments.md#pulse-edges).

## Optional ordered Recipe

For a regular `MeasurementRecipe`, use [AgentFlow and independent recording](references/interactive.md#recipes-individual-operations-and-files). The `recipe` capability below applies only to the Host I–V executor.

For the built-in Host I–V executor, check that `recipe` is true and prepare a JSON file with `mode` (`volt` or `curr`), `unit` (`V` or `A`), and a nonempty ordered `points` array in SI units. For groups add `--instrument NAME` to preflight and start. Optional `wait_s` must fit `max_wait_s`. Retain repeated targets in order.

Run `pyflexlab-ai preflight plan.json`. For a validation error, correct the plan within the grant. Run `pyflexlab-ai start plan.json --request-id ID` and retain `id` and `archive`. Poll `pyflexlab-ai status RUN` and then `pyflexlab-ai result RUN`. A successful submission does not establish completion.

## Adaptive direct measurements

Run `pyflexlab-ai direct begin NAME --request-id ID`. Use its run ID in subsequent actions. Choose `--auto-analysis` or `--no-auto-analysis` to override the default. Python accepts `client.direct(name, auto_analysis=False)`. Use only quantities listed by capabilities.

- `direct ramp RUN MODE VALUE --request-id ID` ramps to a target.
- `direct source RUN MODE VALUE --request-id ID` permits one bounded step.
- `direct sense RUN QUANTITY --request-id ID` returns a fresh sample. Use the result to decide the next step.
- `direct status RUN` checks output. Only an explicit `call_hold_s` permits leaving it on between calls. Status, rejected actions, repeated IDs and heartbeats never extend it.
- `direct off RUN` requests zero and output off. Check the returned status. `direct end RUN` closes the round. End before changing mode.

Prefix each command with `pyflexlab-ai`. Do not count source commands or status as samples. Use `direct sample-at RUN MODE VALUE --wait-s SECONDS --request-id ID` or `device.sample_at(value, type_str=mode, wait_s=seconds)` to ramp and measure on one device without requiring cross-call hold. Add `--amplitude peak` or `--amplitude rms` to AC source commands. A source-only device requires a separately authorized hold for measurement on another device.

## Finish and recover

Choose analysis for the experiment. Use `result RUN` for samples and commands. With `analysis_state=on_request`, call `analysis RUN` only if a basic report helps. Select time windows and axes yourself. Keep the runner heartbeat active. A ready report may contain partial data. Report analysis failures. A skipped report has no samples. Stop, fault, heartbeat expiry or reclaim revokes the entire group. Check every member's final status and alerts before a new grant.

Use `pyflexlab-ai compare RUN1 RUN2 ...` only when needed, with distinct finished runs of the same source mode in this session. Inspect the axis labels, branches and missing IDs before interpreting the preview or replay bundle. Repeated targets can be intentional. Leave the raw files intact. Analysis never schedules another round.

Check point IDs, measured versus setpoint fields, gaps, trip status and final output. Never substitute setpoints for missing measurements. For `incomplete` with a known recoverable gap and valid grant, choose a single point, ordered subset, or full rescan according to history dependence. Include `retry_of` (original run), `point_ids` (original one-based IDs for the new targets), `missing_ids` (affected subset) and `reason`. Preflight again and preserve the original.

On stop, abort any independent device programs and verify outputs. Revoke the group immediately via `pyflexlab-ai stop RUN` for an active Host run or `pyflexlab-ai end-session` without one. Finish the grant with `pyflexlab-ai end-session`. On a revoked session, communication failure, protection trip or unknown output, stop submitting work and alert the operator. Check the archive and ask the operator to verify the final state. Never infer shutdown from loss of contact. Only a human may grant a new session.
