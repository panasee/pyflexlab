"""Post-run analysis only. No drivers, live plot objects or agent-supplied paths."""
from concurrent.futures import Future, ThreadPoolExecutor
import csv
import logging
from statistics import mean, stdev
from pathlib import Path
from uuid import uuid4

from .policy import OTHER, UNIT, require
from .records import COLUMNS, write_json

# A single queue also serializes Matplotlib work across concurrent AI sessions.
# The thread is created lazily, only after the first measurement.
_reports = ThreadPoolExecutor(max_workers=1, thread_name_prefix="iv-report")
log = logging.getLogger(__name__)
_QUANTITY = {"volt": "voltage", "curr": "current"}


def _axes(mode, x):
    source = _QUANTITY[mode]
    sense = OTHER[mode]
    label = f"Measured {source}" if x == "actual" else f"{source.title()} setpoint"
    return dict(xlabel=f"{label} ({UNIT[mode]})",
                ylabel=f"Measured {_QUANTITY[sense]} ({UNIT[sense]})")


def _branches(rows):
    """Inclusive point IDs. Share turning points, never join across absent samples."""
    branches = []
    start = previous = rows[0]
    direction = 0
    for row in rows[1:]:
        step = row["target"] - previous["target"]
        sign = (step > 0) - (step < 0)
        gap = row["point_id"] != previous["point_id"] + 1
        if gap or sign * direction < 0:
            branches.append((start["point_id"], previous["point_id"], direction))
            start = row if gap else previous
            direction = 0
        if not gap and sign:
            direction = sign
        previous = row
    branches.append((start["point_id"], previous["point_id"], direction))
    return branches


def _stats(values):
    return dict(mean=mean(values), minimum=min(values), maximum=max(values),
                peak_to_peak=max(values)-min(values),
                sample_std=stdev(values) if len(values) > 1 else None)


def _single(run):
    run.verify()
    count = len(run.rows)
    base = dict(id=run.id, mode=run.mode, model=run.model, samples=count,
                measurement_state=run.state, stop_reason=run.reason, final=run.final,
                expected=len(run.points), missing_ids=list(run.gaps),
                duration_s=run.rows[-1]["timestamp"]-run.rows[0]["timestamp"])
    if run.capture:
        base["capture"] = run.capture.report()
        base["stop_reason"] = run.reason or run.capture.reason
    if run.quantity:
        values = [r["sense"] for r in run.rows]
        stats = ({k: _stats([v[k] for v in values]) for k in values[0]}
                 if isinstance(values[0], dict) else _stats(values))
        return dict(base, quantity=run.quantity, unit=run.read_unit, statistics=stats)

    from pyomnix.mcp import inspect_dataset, render_scientific_plot
    from pyomnix.pltconfig.static_style import PLOT_DPI

    x = "actual" if all(r["actual"] is not None for r in run.rows) else "setpoint"
    source = run.path
    axes = _axes(run.mode, x)
    chart = "I-V"
    if count > 1 and len(set(run.points)) == 1:
        chart = "I-t" if run.mode == "volt" else "V-t"
        x = "elapsed_s"
        axes["xlabel"] = "Elapsed time (s)"
        source = run.folder / "time_series.csv"
        with source.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=(*COLUMNS, x))
            writer.writeheader()
            for row in run.rows:
                writer.writerow(dict(row, elapsed_s=row["timestamp"]-run.rows[0]["timestamp"]))
        base["statistics"] = _stats([r["sense"] for r in run.rows])
        base["unit"] = run.rows[0]["sense_unit"]
    info = inspect_dataset([source.name], root_dir=run.folder,
                           x_col=x, y_col="sense")["files"][0]
    if info["missing_columns"] or info["rows"] != count or info["valid_rows"] != count:
        raise ValueError("Persisted sample count or finite-pair check failed")
    kind = "scatter" if run.gaps or count == 1 else "line"
    title = f"{run.model}   /   {chart}   /   {run.id[:8]}"
    if run.capture and run.capture.changes:
        title += " (bias changed)"
    if run.state != "complete":
        title += f" ({run.state})"
    plot = run.folder / ("iv.png" if chart == "I-V" else "time_series.png")
    figure = render_scientific_plot(source.name, output_path=plot.name, root_dir=run.folder,
                                    x_col=x, y_cols=["sense"], kind=kind, title=title, **axes)
    if figure["points"]["sense"]["valid"] != count:
        raise ValueError("Plotted point count differs from recorded sample count")
    return dict(base, chart=chart,
                unknown_trip_count=sum(r["tripped"] is None for r in run.rows),
                repeated_targets=count - len({r["target"] for r in run.rows}),
                branches=_branches(run.rows), x_col=x, y_col="sense", **axes,
                quality=info, kind=kind,
                plot=str(plot), dpi=PLOT_DPI)


def _comparison_source(run, folder):
    run.verify()
    if not run.gaps:
        return str(run.path)
    # A missing row is absent from the raw CSV. Mark the discontinuity explicitly
    # so PyOmnix's standalone replay never joins samples across the gap.
    path = folder / f"{run.id}.csv"
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(*COLUMNS, "_plot_segment"))
        writer.writeheader()
        for index, row in enumerate(run.rows, 1):
            writer.writerow(dict(row, _plot_segment=row["point_id"] - index))
    return str(path)


def _compare(runs, folder):
    from pyomnix.data_process import DataManipulator
    from pyomnix.mcp import compare_series
    from pyomnix.pltconfig.static_style import LEGEND_FONT, PLOT_DPI, style_figure_text

    # Each run keeps its own X array and acquisition order, including repeated X.
    x = "actual" if all(row["actual"] is not None for run in runs for row in run.rows) else "setpoint"
    axes = _axes(runs[0].mode, x)
    labels = [f"{i}  {run.id[:8]}" + (" (incomplete)" if run.gaps else "")
              for i, run in enumerate(runs, 1)]
    bundle = compare_series(
        [_comparison_source(run, folder) for run in runs],
        root_dir=folder.parent.parent, output_dir=str(folder / "replay"),
        x_col=x, y_col="sense", labels=labels, **axes,
    )
    # The replay bundle uses standalone Matplotlib. Also provide the same
    # PyOmnix notebook style as the single-run plot for the Agent's preview.
    fig, ax, params = DataManipulator.init_canvas(
        1, 1, 14, 10, lines_per_fig=len(runs), headless=True, dpi=PLOT_DPI)
    series = []
    for i, (run, item) in enumerate(zip(runs, bundle["series"], strict=True)):
        if item["valid"] != len(run.rows):
            raise ValueError("Compared point count differs from recorded sample count")
        style = params[0, 0, i]
        style.update(color=item["color"], label=item["label"])
        if run.gaps or len(run.rows) == 1:
            style.update(linestyle="none")
        ax.plot([r[x] for r in run.rows], [r["sense"] for r in run.rows], **style)
        series.append(dict(item, id=run.id, samples=len(run.rows), missing_ids=list(run.gaps)))
    ax.set(title=f"{runs[0].model}   /   I-V comparison", **axes)
    ax.legend(prop=LEGEND_FONT, edgecolor="black")
    DataManipulator.polish_axes(ax, grid=True)
    style_figure_text(fig)
    path = folder / "comparison.png"
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    return dict(series=series, x_col=x, y_col="sense", **axes, replay=bundle["output_dir"],
                plot=str(path), dpi=PLOT_DPI)


def _produce(folder, runs):
    # Analysis errors must be observable, but cannot change a measurement result
    # or prevent a pending stop, hold expiry, or shutdown.
    report = folder / "analysis.json"
    try:
        if len(runs) == 1 and not runs[0].rows:
            run = runs[0]
            result = dict(ok=True, state="skipped", reason="no_samples", samples=0,
                          id=run.id, measurement_state=run.state, stop_reason=run.reason,
                          expected=len(run.points), missing_ids=list(run.gaps), report=str(report))
        elif len(runs) > 1:
            folder.mkdir(parents=True)
            result = dict(ok=True, state="ready", report=str(report), **_compare(runs, folder))
        else:
            result = dict(ok=True, state="ready", report=str(report), **_single(runs[0]))
    except Exception as exc:
        log.exception("Could not analyze %s", folder)
        result = dict(ok=False, state="failed", error="analysis_failed",
                      reason=f"{type(exc).__name__}: {exc}")
    try:
        write_json(report, result)
    except (OSError, TypeError, ValueError) as exc:
        log.exception("Could not persist %s", report)
        return dict(ok=False, state="failed", error="analysis_write_failed", reason=str(exc))
    return result


def _schedule(folder, runs):
    try:
        return _reports.submit(_produce, folder, runs)
    except RuntimeError as exc:
        # The executor can shut down before the instrument worker exits.
        # Keep archiving and shutdown independent of report scheduling.
        log.exception("Could not queue analysis for %s", folder)
        future = Future()
        future.set_result(dict(ok=False, state="failed", error="analysis_unavailable",
                               reason=str(exc)))
        return future


def submit(run):
    if not run.counted:
        future = Future()
        future.set_result(dict(ok=True, state="skipped", reason="no_samples", samples=0))
        return future
    return _schedule(run.folder, [run])


def compare(runs, folder: Path):
    require(len(runs) >= 2, "need_two_runs")
    require(len({run.mode for run in runs}) == 1, "incompatible_modes")
    require(all(run.rows for run in runs), "no_samples")
    return _schedule(folder / "comparisons" / uuid4().hex, runs)
