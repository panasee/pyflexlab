# Choose instruments and compose operations

## Read the actual grant first

Use `capabilities()` on the current session. In a group inspect `instruments[name]`. In a single session inspect the top-level reply. The operator selects the devices and confirms their wiring. Never guess which device is connected to which sample terminal from the instrument name alone.

| Field | What to check |
|---|---|
| `limits.instrument`, `limits.model`, `limits.channel` when present | Match the assigned device and channel. A group can contain several identical models. |
| `reads`, `sources`, `recipe` | Use only advertised operations. Empty sources means read-only. Empty reads means source-only. |
| `limits.modes[mode]` | Check lower and upper bounds, SI units, max_step, compliance or its explicit exception, amplitude basis and hold permissions. |
| `limits.read_unit` or the mode's `sense_unit` | Check the scalar or component units before setting thresholds or combining data. |
| `active`, `remaining`, `limits.max_points` | An active instrument already has a round. Reuse that ID for authorized adjustments or observations. A new round needs a remaining allowance. |
| `call_hold_s` within the selected mode | Between-call bias requires a separate grant. Leave margin for acquisition and communication. Status checks, other devices and heartbeats do not extend it. |

For the last row, the exact lookup is `caps["limits"]["modes"][mode].get("call_hold_s")`. A between-round hold uses separate `hold_value` and `hold_s`. Inspect the actual output after finishing. A missing actual reading, trip indication or compliance value is unknown. Never interpret a missing field as zero.

## Device map

Use this table to interpret the advertised operations. Grant contents take precedence. These are software profiles. A profile alone does not establish real-device acceptance.

| Model reported by the host | Operation and measurement | Particular checks |
|---|---|---|
| SimMeter, 2400, 2450, 6430 | Source `volt` in V and sense `curr` in A, or source `curr` in A and sense `volt` in V | Confirm complementary compliance. Finish the round before changing source mode. Use `sample-at` for one point without a separate holding grant. |
| B2902B | One authorized channel and fixed source mode per name | Read the complementary quantity. Check the channel's own range, protection and final output. |
| 6221 | Current source only, no local sample reading | DC in A. AC uses `amplitude="peak"` in A, with fixed waveform and frequency. Peak-to-peak is twice the peak. Use an independent authorized sensor. |
| SR830, SR860 | Read `lockin`, optionally source a sine voltage | X, Y and R follow the granted input unit, theta is in degrees. Sine output uses `amplitude="rms"` in V. Frequency and offset remain fixed. Report `logical_off`, residual and offset without claiming physical isolation. |
| SR830Aux, SR860Aux, 2182 | Read `volt` in V | AUX represents an input channel. The grant exposes no AUX writes. |
| Lakeshore, MercuryITC, ITC503, SimITC | Read `temperature` in K | A reading establishes the sampled temperature only. A stability statement needs a defined window and tolerance. |
| IPS, SimMag | Read `field` in T | You may observe an externally controlled ramp. Never issue magnet controls. |
| RotatorProbe | Read `angle` in degrees | Read the current angle only. Do not move, home or reconnect the stage. |

Never connect a laser or an unlisted driver from the Agent. Use the operator's confirmed waveform, units and channel. For a zero-offset 6221 waveform, ideal RMS is peak divided by √2 for a sine and by √3 for a linear ramp, or the absolute peak for a bipolar square. A non-symmetric square can have a DC component. These conversions describe the programmed waveform. Record sample readings separately.

## Compose a measurement

1. Identify stimulus, response and independent environmental readings. Confirm connections with the operator if ambiguous. Choose one source mode per round.
2. For one source meter with a complementary reading, request one authorized `sample_at`. For repeated observations at bias, use a capture with a holding grant. For a separate source and detector use two distinct authorized names.
3. Check timestamps per member. Sequential commands and shared buses can produce different times. Never describe readings as synchronous unless acquisition evidence supports that. Record an explicit time matching rule and report missed matches.
4. Finish sources explicitly, check their final states, then deliver the run IDs. One member's shutdown does not establish another's. A communication fault, operator reclaim or emergency stop revokes the group. Never reauthorize it yourself.

### Example with independent source and detector

Use the injected `client` in one cell only after the operator identifies the two names and grants a sufficient between-call hold. Supply `approved_current_A` from the chosen experiment. The example assumes a DC current source and a separate voltmeter. For AC require a suitable detector and explicitly specify the approved amplitude basis.

~~~python
with client.direct(source_name) as src, client.direct(sensor_name) as sensor:
    src.ramp_output(approved_current_A, type_str="curr")
    try:
        before = src.get_output_status()
        if before["output"] != "on":
            raise RuntimeError("Bias expired before reading")
        point = sensor.read("volt")
        after = src.get_output_status()
    finally:
        idle = src.output_switch("off").status
print(src.id, sensor.id, before, point, after, idle)
~~~

If either observed source state cannot confirm the intended bias, flag the corresponding interval and investigate before using it. Preserve an explicit missing_id. For long holds choose a measurement design supported by the grant. Do not synthesize activity to keep output on. Avoid leaving a context open across an indefinite user pause.
