"""AI-only files and point identities, independent of MeasureManager's writer."""
import csv
import json
from pathlib import Path
from time import time
from uuid import uuid4

from ..measure_flow import MeasurementRecipe, RecordSource
from .iv import SampleMissing
from .policy import UNIT, OTHER

COLUMNS = ("point_id", "original_id", "timestamp", "mode", "unit", "target",
           "setpoint", "actual", "readback", "sense", "sense_unit", "tripped")


def _cell(value):
    if isinstance(value, dict):
        return json.dumps(value, allow_nan=False)
    return "" if value is None else str(value)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class Run:
    def __init__(self, folder: Path, plan, config):
        self.id = uuid4().hex
        self.folder = folder / self.id
        self.path = self.folder / "data.csv"
        self.data_file = None
        self.plan = plan
        self.direct = plan is None
        self.capture = None
        self.auto_analysis = True
        self.target = None
        self.points = [] if self.direct else list(plan["points"])
        self.mode = None if self.direct else plan["mode"]
        self.rows = []
        self.commands = []
        self.gaps = {}
        self.state = "running"
        self.reason = None
        self.model = config["model"]
        self.instrument = config["instrument"]
        self.quantity = config.get("read")
        self.channel = config.get("channel")
        self.direct_only = config.get("direct_only", False)
        self.columns = COLUMNS + (("instrument", "channel", "quantity", "amplitude")
                                  if self.direct_only else ())
        if self.quantity == "lockin" and config["modes"]:
            self.columns += ("frequency_Hz",)
            if "max_peak" in config["modes"]["volt"]:
                self.columns += ("offset_V",)
        self.read_unit = config.get("read_unit")
        self.counted = False
        self.open_attempted = False
        self.final = None
        self.attempts = 0
        self.created = time()

    def capture_paths(self):
        """An allocated archive may never get a CSV if the first request is rejected."""
        return dict(archive=str(self.folder), data_file=self.data_file)

    def status(self):
        result = dict(id=self.id, state=self.state, reason=self.reason, points=len(self.rows),
                      expected=len(self.points), mode=self.mode, final=self.final,
                      missing_ids=list(self.gaps), remeasures=self.attempts)
        if self.capture:
            result.update(self.capture_paths())
            result["capture"] = self.capture.report()
        return result

    def result(self):
        return dict(self.status(), model=self.model, instrument=self.instrument,
                    quantity=self.quantity if self.direct_only else OTHER.get(self.mode),
                    channel=self.channel, plan=self.plan, created=self.created, auto_analysis=self.auto_analysis,
                    kind="direct" if self.direct else "recipe", targets=self.points.copy(),
                    gaps=self.gaps.copy(), data=self.rows.copy(), commands=self.commands.copy())

    def open(self):
        self.open_attempted = True
        self.folder.mkdir()
        with self.path.open("x", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(self.columns)
        self.data_file = str(self.path)
        write_json(self.folder / "metadata.json", self.result())

    def take(self, smu, index):
        original_id = self.plan["point_ids"][index - 1] if (
            self.plan and "point_ids" in self.plan) else index
        try:
            reading = smu.sample()
        except SampleMissing as exc:
            if not str(exc).strip():
                raise
            smu.monitor()
            self.gaps[index] = str(exc)
            return None
        report = smu.report()
        row = (index, original_id, time(), self.mode, UNIT.get(self.mode), self.points[index - 1],
               report["setpoint"], report["actual"], report["readback"], reading,
               self.read_unit if self.direct_only else UNIT[OTHER[self.mode]], report["tripped"])
        if self.direct_only:
            row += (self.instrument, self.channel, self.quantity, report.get("amplitude"))
        if "frequency_Hz" in self.columns:
            row += (report["frequency"],)
        if "offset_V" in self.columns:
            row += (report["offset_V"],)
        return row

    def recipe(self, smu, wait):
        def generate():
            for index, point in enumerate(self.points, 1):
                smu.move(self.mode, point)
                wait(self.plan.get("wait_s", 0))
                row = self.take(smu, index)
                if row is not None:
                    yield row

        return MeasurementRecipe(measure_mods=(), wrapper_lst=[smu.meter],
                                 record_source=RecordSource(generate, COLUMNS, self.path))

    def save(self, row):
        with self.path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(map(_cell, row))
            file.flush()
        self.rows.append(dict(zip(self.columns, row, strict=True)))

    def verify(self):
        with self.path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(self.columns):
                raise OSError("Invalid persisted columns")
            for saved, row in zip(reader, self.rows, strict=True):
                if saved != {k: _cell(v) for k, v in row.items()}:
                    raise OSError("Persisted sample mismatch")
        if [r["point_id"] for r in self.rows] != [
                i for i in range(1, len(self.points) + 1) if i not in self.gaps]:
            raise OSError("Unexplained missing samples")

    def finish(self, smu, reason=None):
        self.final = smu.report()
        self.reason = reason
        if self.capture and not self.capture.reason:
            self.capture.finish(reason or "cancelled")
        if reason:
            self.state = "stopped"
            saved = {row["point_id"] for row in self.rows}
            for i in range(1, len(self.points) + 1):
                if i not in saved:
                    self.gaps.setdefault(i, reason)
        elif self.capture and self.capture.reason == "cancelled":
            self.state = "cancelled"
        elif self.capture and not self.capture.goal_met:
            self.state = "incomplete"
        else:
            self.state = "incomplete" if self.gaps else "complete"
        if self.counted:
            write_json(self.folder / "metadata.json", self.result())
