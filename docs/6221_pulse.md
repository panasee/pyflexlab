# Keithley 6221 pulse APIs

Status: command/state tests use a fake adapter. Hardware timing, completion
events and output transients have **not** been validated on a real 6221.
Examples below operate on an already connected `Wrapper6221` named `source`;
they are not run automatically. Choose electrical settings for the actual load.

## Existing square-wave calls

`source.pulse_output(...)` keeps its keyword arguments, unit strings, `None`
return value, fixed-range default and blocking default. Existing recipe modules
and their five recorded pulse columns are unchanged.

New optional keywords:

- `source_range`: explicitly select a fixed current range, including unit strings.
- `ranging="best"`: explicitly let the instrument select a waveform range.
  Do not combine it with `source_range`.
- `timeout`: SRQ wait timeout in **seconds**. If omitted, it is the larger of
  25 seconds and the configured full burst duration plus 5 seconds.

```python
try:
    source.pulse_output(
        bot_value="0A", top_value="100uA",
        pulse_width="5ms", freq="10Hz", pulse_count=2,
        compliance="1V", source_range="2mA", timeout=5,
    )
finally:
    source.abort_waveform_pulse()
```

The source must already be off before configuration. The driver does not silently
stop another measurement, reset the instrument, retry, change ranges, or clip
requested pulses to make a request succeed. Invalid/nonfinite parameters,
fractional counts and insufficient fixed range now raise before configuration.
`top_value` must exceed `bot_value` by at least 4 pA (the WAVE minimum peak
amplitude is 2 pA). Equal levels, including a zero-amplitude point in a pulse
sweep, are rejected instead of silently generating a tiny nonzero waveform.
For a negative-going pulse with separately named baseline and pulse levels,
use the new LIST API below; WAVE retains its high/low-level convention.

`pulse_width` is the time at the upper level. The complete burst duration is
`pulse_count / freq`, including low-level portions. `wait_for_finish=False`
still returns after starting. You may subsequently call
`source.wait_waveform_stopped(timeout=...)` or stop explicitly.

## Separate WAVE configuration and startup

Both `source` and its driver `source.meter` expose:

1. `configure_waveform_pulse(...)`: configure only; driver values use SI units,
   wrapper values also accept unit strings.
2. `arm_waveform_pulse()`.
3. `start_waveform_pulse()`.
4. `wait_waveform_stopped(timeout=...)`, when waiting for WAVE to stop.
5. `abort_waveform_pulse()`: disarm, set zero and disable output.

With `external_trigger=True`, startup is performed once, then physical Trigger
Link input pulses retrigger the configured burst. The extra configuration fields
are `trigger_line` (1..6), `ignore_retrigger` (default True), and `inactive_value`.
`inactive_value` is a **dimensionless** -1..1 waveform coordinate, not amperes;
do not assume that 0 means zero physical current when an offset is configured.
External WAVE triggering requires firmware A03 or later and suitable wiring.
The selected input must not conflict with an enabled phase marker output.

The low-level driver also exposes `waveform_trigger_line`,
`waveform_ignore_retrigger`, and `waveform_inactive_value`. Existing
`waveform_external_trigger`, `waveform_arm/start/abort`, and ordinary AC/DC/Delta
entry points remain available. Use one control path per session; do not mix
raw SCPI changes with the new methods' tracked lifecycle.

The phase-marker property now accepts 0..360 degrees. Legacy negative angles
from -180..0 are converted to equivalent positive angles before transmission.

## BUS-triggered LIST pulses (opt-in, hardware validation pending)

These methods are on the driver, `k = source.meter`:

```python
k.configure_list_pulse(
    base_current=0, pulse_current=-100e-6,
    pulse_width=.01, base_delay=.01,
    pulse_count=1, compliance=1, source_range=.002,
)
try:
    k.arm_list_pulse()       # Enables output: observe this transition separately.
    k.start_list_pulse()     # INIT once; waits for BUS trigger.
    k.trigger_list_pulse()   # Sends only *TRG.
    k.wait_list_pulse_sequence(timeout=5)
finally:
    k.abort_list_pulse()
```

Each triggered sweep uses `base -> pulse -> base`, with delays
`base_delay, pulse_width, base_delay`. LIST delays are constrained to at least
1 ms; the actual dwell includes hardware overhead. The configuration explicitly
enables abort-on-compliance. All values are SI numbers, not unit strings.

For `pulse_count=N`, call ARM/INIT once and issue N BUS triggers, each only after
the preceding sweep has finished. `pulse_count="INF"` permits an indefinite
sequence. **There is currently no per-pulse completion API for this repeating
mode.** Do not issue triggers in a tight Python loop or treat `sleep()` as a
hardware completion acknowledgement. Verify the inter-pulse behavior on the
instrument before coordinating sample measurements.

`wait_list_pulse_sequence()` waits for the **entire finite count**, not the next
pulse. Infinite sequences reject this wait. The driver does not issue queries
between INIT and the completion SRQ because the manual warns that most commands
are deferred while the sweep trigger model is active. `trigger_on_bus()` now
uses the supported `ARM:SOUR BUS;TRIG:SOUR IMM` configuration.

On completing all sweeps, the instrument leaves the output **enabled at zero**,
even if `base_current` was nonzero. `abort_list_pulse()` disarms and turns output
off. Do not substitute plain `ABOR` for `SOUR:SWE:ABOR`: they have different
output/arming effects. Wrapper `output_switch("off")` and driver/wrapper
`shutdown()` handle sessions started through these new driver APIs even when
the wrapper's output cache has not been updated.

## Events, errors and validation

These APIs take ownership of the operation-event enable and SRQ enable masks,
and consume operation events. Do not share those masks/event reads with another
controller. Old events are drained before startup, without using `*CLS` to hide
instrument errors. Error-queue entries are reported as exceptions.

- WAVE waits observe **Wave Stopped (B7)** and verify output is off. That event
  is not proof of normal completion versus a front-panel abort, and is not a
  per-burst event in external retrigger mode.
- LIST waits require **Sweep Done (B1)**; Sweep Aborted (B2) raises.
- Timeouts and VISA errors propagate. No hidden retry, polling fallback, or
  automatic output-state change occurs on timeout. Always arrange an explicit
  abort/cleanup path. SRQ support is required from the VISA backend.

Before sample measurements, verify on a representative dummy load:

1. Legacy burst high/low levels, width, count and natural-stop SRQ behavior.
2. Initial ARM/INIT and final abort transients; fixed-range and offset changes.
3. External-trigger waiting current, retrigger-ignore behavior, and phase marker.
4. LIST ARM bias, per-trigger waveform, between-sweep current and final zero.
5. Manual abort, compliance abort and timeout/cleanup behavior.

No claim of glitch-free output follows from the command tests. Pulse Delta
(2182A-dependent) and longer ARB uploads are not changed by this implementation.

Reference: [6220/6221 Reference Manual](https://download.tek.com/manual/622x-901-01%20%28C%20-%20Oct%202008%29%28Ref%29.pdf),
sections 4-17..4-23, 7-26..7-32, 8-4..8-11 and 11-13.
