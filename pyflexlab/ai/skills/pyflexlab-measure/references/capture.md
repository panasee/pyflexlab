# Adaptive capture and analysis

## Turn an experimental question into a bounded measurement

First decide which physical quantity should change and which should stay fixed. Confirm the stimulus, detector, units, objective and acceptable decision criteria. Use the grant for the actual instrument. If the operator asks for observation at 1 V, changing voltage would change the experiment. Use the ability to adjust only when it serves the requested objective.

- One point at a specified bias can use `sample-at`. Multiple biased readings need `call_hold_s` longer than the interval with margin for communication. Keep the external runner heartbeat independent.
- A background capture owns one direct round. Separate instruments can have independent captures. Give each submission a unique request ID. Keep the original run ID for adjustments.
- Use a fixed count for an ordered number of attempts. Use `duration_s` alone for a timed observation. For a conditional experiment choose the actual measured component and a threshold or tolerance in the reported unit. Never infer a safety limit from the data.
- A user-requested stop takes priority. For immediate shutdown call `stop`. For a planned early finish call `cancel_capture` or Python `job.cancel()`. Check the final state after either action.

## Stopping rules

Call `start_capture` with instrument, quantity, interval_s, request_id and at least one of count, duration_s or until. Include mode and value for a biased capture. The three example rules below use illustrative numbers only. Supply values justified for the experiment.

| Example until object | Predicate on the latest N valid consecutive readings |
|---|---|
| `{"kind":"above","value":0.0001,"window":3}` | All three readings are greater than or equal to 0.0001 in the sensor unit. |
| `{"kind":"below","value":0.0001,"window":4}` | All four readings are less than or equal to 0.0001. |
| `{"kind":"stable","value":0.02,"window":10}` | Population standard deviation of the last ten readings is at most 0.02. Equivalent to NumPy std with ddof=0. |

For lock-in data add `"component":"X"`, `"Y"`, `"R"` or `"theta"`. Theta is evaluated numerically in degrees without phase unwrapping. For other readings omit component. Thresholds are signed. For stability choose at least two samples. Select an interval and window long enough to represent the relevant timescale. A small standard deviation in a short window does not rule out drift.

- Count is an upper bound on attempts, including missing points. Without count the approved max_points applies. Extra `read` or `sample-at` calls on the same run consume this budget and enter the same window. Use capture_data or result to observe passively.
- Time starts after initial bias setup, immediately before sampling. With only duration, acquisition ends at that duration, allowing in-flight I/O to finish. With until, duration is the earliest eligible trigger time. The window accumulates during this initial period. Check it on each new reading once eligible.
- A target change retains the window. A missing point clears it. If the qualifying window includes different bias settings, report that explicitly. Never claim stability at the last bias from a mixed window alone.
- Check stop_reason (count, duration, above, below, stable, cancelled, hold_expired or error) and goal_met independently of state. A reached count with an unmet condition or duration yields incomplete. A later valid trigger can coexist with missing data and an incomplete record.

## Make an intentional change

With Python, use the injected client and the same run ID. Supply a unique operation_id and an authorized next_voltage in V. For a current source use curr and amperes. For a sine output include the approved amplitude basis.

~~~python
reply = client.call("ramp", dict(id=run, mode="volt", value=next_voltage),
                    request_id=operation_id)
if not reply.ok:
    raise RuntimeError(reply)
print(reply.status, reply.capture)
~~~

The equivalent MCP call is `source` with `action="ramp"`, run_id, mode, value and request_id. Use `action="source"` only for one permitted step. All changes remain subject to the original grant and mode. A fresh mode requires a new round. Device I/O is serialized per member. Allow for a nonuniform sampling interval while ramping.

## Interpret the result

Read `capture_data` from offset zero for a complete live history, or use cursors and append each new batch once. Each attempt has a condition_index. Index zero is the initial state. Every accepted different target increments the index even when the target returns to its starting value before the next read. The full change list is repeated for context. Never append it a second time. Each entry gives the change time, previous and new targets, readback and after_point, the number of attempts already made. Check `status(run).capture` or `result(run).capture` after completion, and keep metadata.json and data.csv together.

For a capture with scalar readings, this cell groups measurements by condition without merging separated revisits to the same target.

~~~python
import numpy as np
reply = client.result(run)
if not reply.ok:
    raise RuntimeError(reply)
report = reply.capture
edges = [change["after_point"] for change in report["changes"]]
groups = {}
for row in reply.data:
    index = int(np.searchsorted(edges, row["point_id"], side="left"))
    groups.setdefault(index, []).append(row)
for index, rows in groups.items():
    values = np.array([r["sense"] for r in rows])
    print(index, rows[0]["target"], len(rows), values.mean(), values.std(ddof=0),
          rows[0]["sense_unit"])
print(report["stop_reason"], report["goal_met"], reply.missing_ids, reply.final)
~~~

For vector readings first extract the requested component and its matching unit. For drift, compare actual time windows within one condition. For sudden excursions inspect change timestamps, gaps, protection and nearby points before inferring a physical mechanism. For a scan preserve sweep direction and repeats. For periodic signals check irregular intervals and the sampling rate before using a spectrum. Keep raw data immutable. Use PyOmnix init_canvas for plots and distinguish measured output from a setpoint. Report missing readback and unresolved uncertainty.

Before ending the grant, retrieve the raw CSV from the capture's `data_file` and its directory from `archive` in `capture_data`, `status` or `result`. A null data_file means no CSV was created yet. Never guess the member directory or search other runs. Deliver the run IDs, actual span and point count, stimulus changes, stop reason, missing IDs, final output and a short observation that explains your next decision. If data suggest a useful follow-up outside the grant, request a new operator authorization.
