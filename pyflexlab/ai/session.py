"""One owner thread per grant. Heartbeat and emergency stop never queue behind I/O."""
from concurrent.futures import Future
from pathlib import Path
from threading import Event, RLock, Thread
from time import monotonic, time
from uuid import uuid4
import json
import logging

from pyflexlab_ai.conditions import CaptureMonitor, validate_window

from .._ownership import exclusive
from . import analysis
from .devices import AC_KEYS, adapter, bus_for, check_ac_request
from .policy import (OTHER, Rejected, check_hold, fields, label, mode_limits, number, recipe, require,
                     set_process_limits, target, within_step)
from .records import Run, write_json

log = logging.getLogger(__name__)


class Stopped(RuntimeError):
    pass


class Session:
    def __init__(self, project, meter, config, serve, *, group=None):
        self.config = config
        self.group = group
        self.folder = (group.folder if group else Path(project) / "AI") / uuid4().hex
        self.file = self.server = None
        self.active = self.job = self.reason = None
        self.hold = self.progress_at = None
        self.alerts = []
        self.runs = {}
        self.requests = group.requests if group else {}
        self._reports, self._comparisons = {}, {}
        self.rounds = 0
        self.lock = group.lock if group else RLock()
        self._capture_io = RLock()
        self.cancel, self.wake, self.closed = Event(), Event(), Event()
        self.smu = adapter(config)(meter, config, self.check, self.progress, self.wait)
        if group:
            self.smu.bus = group.buses.setdefault(id(bus_for(meter)), RLock())
        self.last_beat = monotonic()
        self._received_beat = False
        ready = Future()
        self.worker = Thread(target=self._worker, args=(ready, serve), daemon=True)
        self.worker.start()
        ready.result()

    def _revoke(self, reason):
        with self.lock:
            if self.group:
                self.group.revoke(f"{self.config['instrument']}: {reason}")
            self._cancel(reason)

    def _cancel(self, reason):
        if not self.reason:
            self.reason = reason
        self.cancel.set()
        self.wake.set()

    def reclaim(self, *, wait=True):
        self._revoke("human_reclaim")
        if wait:
            self.closed.wait()
        return self.status()

    def status(self):
        active = self.active
        return dict(reason=self.reason, closed=self.closed.is_set(), alerts=self.alerts.copy(),
                    output=self.smu.output, run=active.id if active else None,
                    points=len(active.rows) if active else 0,
                    heartbeat_age_s=monotonic() - self.last_beat if self._received_beat else None)

    def result(self, run_id):
        result = self.runs[run_id].result()
        report = self._reports.get(run_id)
        if report is not None:
            result["analysis"] = report.result() if report.done() else {"state": "pending"}
        return result

    def analysis(self, run_id):
        """Wait for the archived run's report, even after human reclaim."""
        with self.lock:
            reply = self._report_request("analysis", {"id": run_id})
        return reply.result()

    def _report_request(self, action, data):
        if action == "analysis":
            fields(data, ["id"])
            ids = [label(data["id"])]
        else:
            fields(data, ["ids"])
            ids = data["ids"]
            require(isinstance(ids, list) and len(ids) >= 2, "need_two_runs")
            require(len({label(i) for i in ids}) == len(ids), "duplicate_run")
        for i in ids:
            require(i in self.runs, "unknown_run")
            require(i in self._reports, "run_not_finished")
        if action == "analysis":
            if self._reports[ids[0]] is None:
                self._reports[ids[0]] = analysis.submit(self.runs[ids[0]])
            return self._reports[ids[0]]
        require(not self.config.get("direct_only"), "use_agent_analysis")
        key = tuple(ids)
        if key not in self._comparisons:
            self._comparisons[key] = analysis.compare([self.runs[i] for i in ids], self.folder)
        return self._comparisons[key]

    def _timeouts(self):
        now = monotonic()
        if now - self.last_beat >= self.config["disconnect_s"]:
            self._revoke("heartbeat_timeout")
        if self.progress_at is not None and now - self.progress_at >= self.config["stall_s"]:
            self._revoke("no_progress")

    def _watch(self):
        while not self.cancel.wait(0.05):
            with self.lock:
                self._timeouts()

    def check(self):
        with self.lock:
            self._timeouts()
            if self.reason:
                raise Stopped(self.reason)

    def progress(self):
        self.check()
        self.progress_at = monotonic()

    def wait(self, duration, *, ramp=False):
        end = monotonic() + duration
        while True:
            self.check()
            remaining = end - monotonic()
            if remaining <= 0:
                return
            self.cancel.wait(min(remaining, 0.05))
            if self.smu.output == "on" and monotonic() < end:
                if ramp:
                    self.smu.observe()
                else:
                    self.smu.protection()

    def _planned(self, duration):
        self.check()
        # Shift the deadline only by the planned pause. Heartbeat is independent.
        self.progress_at += duration
        self.wait(duration)
        self.smu.monitor()

    def _plan(self, plan):
        require(not self.config.get("direct_only"), "direct_only")
        recipe(plan, self.config)
        if "retry_of" not in plan:
            require(self.rounds < self.config["max_rounds"], "round_limit")
            return
        parent = self.runs.get(plan["retry_of"])
        require(parent and parent.state == "incomplete" and
                not (parent.plan and "retry_of" in parent.plan), "retry_not_allowed")
        require(parent.attempts < self.config["max_remeasures"], "retry_limit")
        require(plan["mode"] == parent.mode and set(plan["missing_ids"]) <= parent.gaps.keys(),
                "invalid_retry_parent")
        for index, value in zip(plan["point_ids"], plan["points"], strict=True):
            require(index <= len(parent.points) and parent.points[index - 1] == value,
                    "invalid_retry_path")

    def _capture(self, plan):
        fields(plan, ["quantity", "mode", "value", "amplitude", "interval_s", "count",
                      "duration_s", "until"], ["frequency", "offset"])
        count = plan["count"]
        require(type(count) is int and 1 <= count <= self.config["max_points"], "point_count")
        interval = number(plan["interval_s"], "interval_s", positive=True)
        mode = plan["mode"]
        if mode is None:
            require("frequency" not in plan and "offset" not in plan and
                    plan["value"] is None and plan["amplitude"] is None and
                    (not self.config["modes"] or self.config.get("read") == "lockin"),
                    "invalid_capture_mode")
        else:
            spec = mode_limits(self.config, mode)
            number(plan["value"], "value")
            require(plan["amplitude"] == spec.get("amplitude"), "wrong_amplitude_basis")
            if "frequency" in plan or "offset" in plan or "max_peak" in spec:
                require(self.config.get("read") == "lockin", "ac_source_required")
                check_ac_request(self.smu, plan)
            require(count == 1 or interval < spec.get("call_hold_s", 0), "insufficient_hold")
        quantity = self.config.get("read", OTHER.get(mode))
        require(quantity and quantity == plan["quantity"], "wrong_quantity")
        try:
            validate_window(quantity, count, plan["duration_s"], plan["until"])
        except ValueError as exc:
            raise Rejected("invalid_capture", reason=str(exc)) from exc
        return CaptureMonitor(plan)

    def _direct(self, action, data):
        run = self.active
        require(run and run.direct and data.get("id") == run.id, "no_direct_run")
        if action == "end":
            fields(data, ["id"], ["hold_value"])
            if "hold_value" in data:
                require(not run.capture and run.counted and self.smu.output == "on",
                        "hold_requires_active_source")
                check_hold(data, self.smu.limits)
            return
        if action in ("off", "output-status"):
            fields(data, ["id"])
            if action == "off":
                require(self.config["modes"], "read_only")
            return
        capture = run.capture
        if capture:
            require(not capture.reason, "capture_finished")
            if capture.start is not None:
                require(capture.until or not capture.duration_reached(), "capture_finished")
                require(capture.plan["mode"] is None or self.smu.output == "on", "capture_bias_lost")
            if action != "sense":
                require(capture.plan["mode"] is not None, "capture_read_only")
                if capture.start is None:
                    require(data.get("mode") == capture.plan["mode"] and
                            data.get("value") == capture.plan["value"] and
                            data.get("frequency") == capture.plan.get("frequency") and
                            data.get("offset") == capture.plan.get("offset"), "capture_initial_target")
            elif capture.plan["mode"] is not None:
                require(capture.start is not None, "capture_not_started")
        if action in ("sense", "sample-at"):
            require(len(run.points) < self.config["max_points"], "point_count")
        if action == "sense":
            fields(data, ["id", "quantity"])
            if self.config.get("read") == "lockin" or not self.config["modes"]:
                if not run.counted:
                    require(self.rounds < self.config["max_rounds"], "round_limit")
            else:
                require(run.counted and self.smu.output == "on", "output_off")
            quantity = self.config.get("read", OTHER.get(run.mode))
            require(quantity and data["quantity"] == quantity, "wrong_quantity")
            return
        require(action in ("source", "ramp", "sample-at"), "unknown_action")
        require(self.config["modes"], "read_only")
        optional = ["amplitude", *AC_KEYS]
        if action in ("source", "sample-at"):
            optional.append("pulse")
        if action == "sample-at":
            optional.append("wait_s")
        fields(data, ["id", "mode", "value"], optional)
        if action == "sample-at":
            require(self.config.get("read", True), "no_sensor")
            duration = number(data.get("wait_s", 0), "wait_s")
            require(0 <= duration <= self.config["max_wait_s"], "wait_not_allowed")
        mode = data["mode"]
        limits = mode_limits(self.config, mode)
        require(run.mode in (None, mode), "finish_before_switch")
        goal = target(data["value"], limits)
        pulse = data.get("pulse", False)
        require(type(pulse) is bool, "invalid_flag", field="pulse")
        require(not pulse or limits.get("allow_pulse") is True, "pulse_not_allowed")
        require(data.get("amplitude") == limits.get("amplitude"), "wrong_amplitude_basis")
        if "max_peak" in limits or any(key in data for key in AC_KEYS):
            require(limits.get("amplitude"), "ac_source_required")
            check_ac_request(self.smu, data)
        if "floor" in limits:
            require(goal >= limits["floor"], "below_driver_floor")
        if self.config["model"] == "SR830":
            require(round(goal*500)/500 == goal, "requires_2mV_grid")
        if self.config["model"] == "SR860":
            require(goal == float(f"{goal:.3g}"), "requires_three_significant_digits")
        if self.config["model"] == "6221":
            require(goal == float(f"{goal:.6g}"), "requires_six_significant_digits")
        start = self.smu.level if self.smu.mode == mode else 0
        if action == "source":
            require(pulse or within_step(goal - start, limits["max_step"]), "use_ramp",
                    max_step=limits["max_step"])
            if "offset" in data:
                step = limits["max_offset_step"]
                require(within_step(data["offset"] - self.smu.offset, step), "use_ramp",
                        max_offset_step=step)
        if not run.counted:
            require(self.rounds < self.config["max_rounds"], "round_limit")

    def _new_run(self, plan):
        run = Run(self.folder, plan, self.config)
        self.runs[run.id] = self.active = run
        return run

    def request(self, message):
        """Validate all inputs, including local supervised requests, before dispatch."""
        active = self.active
        if active and active.capture and isinstance(message, dict) and message.get("action") in (
                "ramp", "source", "sense", "sample-at", "off", "end", "output-status"):
            # Order concurrent adjustments and scheduled reads per instrument. Never
            # hold the group lock while waiting for a pending command to finish.
            with self._capture_io:
                return self._request(message)
        return self._request(message)

    def _request(self, message):
        try:
            with self.lock:
                self._timeouts()
                require(not self.reason, "revoked", reason=self.reason)
                fields(message, ["action", "data"], ["request_id"])
                action, data = label(message["action"]), message["data"]
                require(isinstance(data, dict))
                if action == "set-session-limits":
                    return self._set_limits(data, [self])
                if action in ("capabilities", "heartbeat", "end-session"):
                    fields(data)
                    if action == "heartbeat":
                        self.last_beat = monotonic()
                        self._received_beat = True
                    elif action == "end-session":
                        self._revoke("end_session")
                    else:
                        active = self.active
                        # A snapshot for coordinating independent drivers, never a
                        # lock or a physical readback for out-of-process commands.
                        shared = [name for name, member in self.group.members.items()
                                  if member is not self and member.smu.bus is self.smu.bus] if self.group else []
                        native = dict(
                            boundary_check="agent", host_enforced=False,
                            host_busy=bool(active or self.job or self.hold is not None),
                            host_output_cached=self.smu.output, shared_with=shared,
                            not_guaranteed=["command_validation", "exclusive_io", "output_monitoring",
                                            "quota_tracking", "command_logging", "program_abort", "shutdown"])
                        reads = ([self.config["read"]] if self.config.get("read") else
                                 [] if self.config.get("direct_only") else
                                 [OTHER[m] for m in self.config["modes"]])
                        return dict(ok=True, limits=self.config, mode=self.smu.mode, native=native,
                                    reads=reads, sources=list(self.config["modes"]),
                                    recipe=not self.config.get("direct_only"),
                                    remaining=self.config["max_rounds"] - self.rounds,
                                    active=active.id if active else None)
                    return dict(ok=True)
                if action == "capture-data":
                    fields(data, ["id", "offset"])
                    run = self.runs.get(label(data["id"]))
                    require(run and run.capture, "unknown_capture")
                    offset = data["offset"]
                    require(type(offset) is int and 0 <= offset <= len(run.capture.attempts),
                            "invalid_offset")
                    return dict(ok=True, **run.capture_paths(), **run.capture.report(),
                                samples=run.capture.attempts[offset:])
                if action in ("status", "stop", "result"):
                    fields(data, ["id"])
                    run = self.runs.get(label(data["id"]))
                    require(run is not None, "unknown_run")
                    if action == "stop":
                        require(run is self.active, "not_active")
                        self._revoke("stopped")
                        return dict(ok=True, state="stopping")
                    result = self.result(run.id) if action == "result" else run.status()
                    if action == "status" and run.id in self._reports:
                        report = self._reports[run.id]
                        result["analysis_state"] = ("on_request" if report is None else
                                                    report.result()["state"] if report.done() else "pending")
                    if run is self.active and self.job:
                        result["state"] = "running"
                    return dict(ok=True, **result)
                if action == "preflight":
                    self._plan(data)
                    require(not self.active and not self.job, "busy")
                    return dict(ok=True, points=len(data["points"]))
                if action in ("analysis", "compare"):
                    reply = self._report_request(action, data)
                else:
                    require(action in ("start", "begin", "source", "ramp", "sense", "sample-at",
                                       "output-status", "off", "end"), "unknown_action")
                    key = label(message.get("request_id"))
                    signature = json.dumps([self.config["instrument"], action, data], sort_keys=True)
                    if key in self.requests:
                        original, reply = self.requests[key]
                        require(original == signature, "request_id_conflict")
                    else:
                        reply = self._dispatch(action, data, key, signature)
            # Neither plotting nor a pending device action holds the control lock.
            return reply.result()
        except Rejected as exc:
            return exc.reply

    @staticmethod
    def _set_limits(data, members):
        # All members share the group lock. Never change an accepted run mid-flight.
        fields(data, ["changes", "user_approved"])
        require(data["user_approved"] is True, "user_approval_required")
        for member in members:
            member._timeouts()
            require(not member.reason, "revoked")
            require(not member.active and not member.job and member.hold is None, "busy")
        changes = data["changes"]
        overrides = set_process_limits(changes)
        for member in members:
            before = {key: member.config[key] for key in changes}
            member.config.setdefault("limit_changes", []).append(
                dict(time=time(), previous=before, changes=changes.copy(), user_approved=True))
            member.config.update(changes)
        return dict(ok=True, process_overrides=overrides)

    def _dispatch(self, action, data, key, signature):
        require(not self.job, "busy")
        require(self.hold is None or monotonic() < self.hold, "hold_expired")
        reply = Future()
        if action in ("start", "begin"):
            require(not self.active, "busy")
            if action == "start":
                self._plan(data)
                run = self._new_run(data)
                self._count(run)
            else:
                fields(data, ["instrument"], ["auto_analysis", "capture"])
                require(data["instrument"] == self.config["instrument"], "wrong_instrument")
                default = self.group is None and not self.config.get("direct_only")
                auto = data.get("auto_analysis", default)
                require(type(auto) is bool, "invalid_auto_analysis")
                capture = self._capture(data["capture"]) if "capture" in data else None
                run = self._new_run(None)
                run.capture = capture
                run.auto_analysis = auto
            reply.set_result(dict(ok=True, id=run.id, archive=str(run.folder)))
        else:
            self._direct(action, data)
        self.requests[key] = signature, reply
        if action != "begin":
            self.job = action, data, reply
            self.wake.set()
        return reply

    def _count(self, run):
        if run.plan and "retry_of" in run.plan:
            self.runs[run.plan["retry_of"]].attempts += 1
        else:
            self.rounds += 1
        run.counted = True

    def _finish_output(self, run, data):
        if run.counted:
            limits = self.smu.limits
            value = data.get("hold_value", limits.get("hold_value"))
            if self.smu.output == "on" and value is not None:
                self.smu.move(run.mode, value)
                self.hold = monotonic() + limits["hold_s"]
            elif self.smu.output not in ("off", "logical_off", "read_only"):
                self.smu.off()
            run.verify()

    def _execute(self, action, data):
        run, smu = self.active, self.smu
        self.check()
        self.progress_at = monotonic()
        if action == "expire":
            self.hold = None
            smu.off()
            if run and run.capture:
                run.capture.finish("hold_expired")
            return
        if action == "start":
            self.hold = None
            run.open()
            source = run.recipe(smu, self._planned).record_source
            for row in source.factory():
                run.save(row)
            self._finish_output(run, data)
            run.finish(smu)
            return
        capture = run.capture
        response = dict(ok=True, id=run.id)
        command = dict(action=action, time=time(), arguments=data)
        run.commands.append(command)
        if action in ("source", "ramp", "sense", "sample-at"):
            self.hold = None
            if not run.counted:
                run.mode = data.get("mode", smu.mode)
                self._count(run)
                run.open()
            if action != "sense":
                previous = run.target
                settings = {k: data[k] for k in AC_KEYS if k in data}
                before = smu.report() if settings else {}
                response["source"] = smu.move(run.mode, data["value"], pulse=data.get("pulse", False),
                                              **settings)
                run.target = data["value"]
                if capture and previous is not None:
                    if "offset" in settings:
                        before["offset"] = before["offset_V"]
                    changes = {k: dict(previous=before.get(k), target=v) for k, v in settings.items()
                               if before.get(k) != v}
                    capture.adjusted(previous, run.target, action, response["source"], changes)
            if capture:
                capture.begin()
            if action == "sample-at":
                self._planned(data.get("wait_s", 0))
            if action in ("sense", "sample-at"):
                run.points.append(run.target if smu.output == "on" else None)
                row = run.take(smu, len(run.points))
                if row is None:
                    response.update(missing_id=len(run.points))
                else:
                    run.save(row)
                    response.update(reading=row[9], point_id=row[0], sample=run.rows[-1])
                if capture:
                    with self.lock:
                        capture.observe(response.get("sample"))
            if smu.output == "on" and capture and capture.reason:
                smu.off()
            elif smu.output == "on" and "call_hold_s" in smu.limits:
                self.hold = monotonic() + smu.limits["call_hold_s"]
            elif smu.output == "on":
                smu.off()
        elif action == "off":
            self.hold = None
            if capture:
                capture.finish("cancelled")
            smu.off()
        elif action == "output-status":
            smu.monitor()
            if smu.output == "on":
                smu.actual = smu.read_actual()
                smu.protection()
        elif action == "end":
            if run.counted:
                self.hold = None
            if capture:
                if not capture.until and capture.duration_reached():
                    capture.finish("duration", True)
                else:
                    capture.finish("cancelled")
                if run.counted and smu.output == "on":
                    smu.off()
            self._finish_output(run, data)
        response["status"] = smu.report()
        if capture:
            response["capture"] = capture.progress()
        command["response"] = response
        if action == "end":
            run.finish(smu)
        return response

    def _loop(self):
        while True:
            timeout = 0.05 if self.hold is None else min(0.05, self.hold - monotonic())
            self.wake.wait(max(0, timeout))
            with self.lock:
                self.wake.clear()
                self.check()
                if self.hold is not None and monotonic() >= self.hold and not self.job:
                    self.job = "expire", {}, None
                job = self.job
            if not job:
                if self.hold is not None:
                    self.smu.monitor()
                continue
            action, data, reply = job
            response = self._execute(action, data)
            self.check()
            with self.lock:
                if action in ("start", "end"):
                    self._finish_report()
                    self.active = None
                self.job = None
                self.progress_at = None
                if reply is not None and not reply.done():
                    reply.set_result(response)

    def _finish_report(self):
        run = self.active
        self._reports[run.id] = analysis.submit(run) if run.auto_analysis else None

    def _alarm(self, context, exc):
        message = f"{context}: {exc!r}"
        self.alerts.append(message)
        log.error(message)

    def _archive(self):
        write_json(self.folder / "session.json", dict(limits=self.config, reason=self.reason,
                   alerts=self.alerts, output=self.smu.output,
                   runs=[run.status() for run in self.runs.values()]))

    def _shutdown(self):
        # Separate failure boundaries: no writer or RPC failure may prevent shutdown.
        try:
            self.smu.off(emergency=True)
        except Exception as exc:
            self._alarm(f"Shutdown error, output={self.smu.output}. Operator required", exc)
        try:
            if self.active:
                if self.active.counted and not self.active.open_attempted:
                    # A stop may precede the first worker dispatch.
                    self.active.open()
                self.active.finish(self.smu, self.reason)
                self._finish_report()
            self._archive()
        except Exception as exc:
            self._alarm("Archive failed", exc)
        if self.job:
            reply = self.job[2]
            if reply and not reply.done():
                reply.set_result(dict(ok=False, error="revoked", reason=self.reason,
                                      alerts=self.alerts, output=self.smu.output))

    def _worker(self, ready, serve):
        try:
            with exclusive(self.smu.meter, group=self.group):
                self.smu.handoff()
                self.folder.mkdir(parents=True)
                self._archive()
                if serve:
                    self.server, self.file = serve(self)
                self.last_beat = monotonic()
                Thread(target=self._watch, daemon=True).start()
                ready.set_result(None)
                try:
                    self._loop()
                except Stopped:
                    pass
                except Exception as exc:
                    self._revoke(f"{type(exc).__name__}: {exc}")
                finally:
                    if self.group and not self.reason:
                        self._revoke("worker_exit")
                    self._shutdown()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                self._alarm("Session failed", exc)
        finally:
            self.cancel.set()
            if self.file:
                try:
                    self.file.unlink(missing_ok=True)
                except OSError as exc:
                    self._alarm("Expired credential file not removed", exc)
            self.closed.set()
            if self.server:
                self.server.shutdown()
                self.server.server_close()
