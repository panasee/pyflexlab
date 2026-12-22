"""One local grant and cancellation domain, one worker per handed-off instrument."""
import json
from threading import Event, RLock, Thread
from uuid import uuid4

from .host import _serve
from .devices import bus_for
from .policy import Rejected, fields, label, require
from .records import write_json
from .session import Session


class GroupHost:
    def __init__(self, *hosts):
        require(len(hosts) >= 2, "need_two_instruments")
        require(len({h._project for h in hosts}) == 1, "different_projects")
        self.hosts = {h._id: h for h in hosts}
        require(len(self.hosts) == len(hosts), "duplicate_name")
        require(len({id(h._instrument) for h in hosts}) == len(hosts), "duplicate_instrument")
        self.project = hosts[0]._project
        self._review = None

    def preview(self, limits, *, supervised=False):
        self._review = None
        fields(limits, self.hosts)
        configs = {name: h._config(limits[name], supervised) for name, h in self.hosts.items()}
        seen, resources = set(), {}
        for name, cfg in configs.items():
            device = self.hosts[name]._instrument
            bus = id(bus_for(device))
            for address in cfg["addresses"]:
                require(resources.setdefault(address, bus) == bus, "duplicate_resource")
            key = (bus, cfg.get("channel"))
            require(key not in seen, "duplicate_channel")
            seen.add(key)
        require(len({c["heartbeat_s"] for c in configs.values()}) == 1, "different_heartbeats")
        config = dict(supervised=supervised, instruments=configs,
                      heartbeat_s=next(iter(configs.values()))["heartbeat_s"],
                      stop_scope="group")
        self._review = json.dumps(config, sort_keys=True, allow_nan=False)
        return json.loads(self._review)

    def authorize(self, review):
        require(self._review is not None and
                json.dumps(review, sort_keys=True, allow_nan=False) == self._review,
                "review_changed")
        config = json.loads(self._review)
        self._review = None
        return GroupSession(self, config)


class GroupSession:
    def __init__(self, host, config):
        self.config = config
        self.folder = host.project / "AI" / uuid4().hex
        self.members = {}
        self.buses = {}
        self.requests = {}
        self.lock = RLock()
        self.stopping, self.closed = Event(), Event()
        self.reason = self.server = self.file = None
        self.alerts = []
        try:
            for name, member in host.hosts.items():
                cfg = config["instruments"][name]
                session = Session(host.project, member._instrument, cfg, None, group=self)
                with self.lock:
                    self.members[name] = session
                    if self.reason:
                        session._cancel(self.reason)
                        raise RuntimeError(self.reason)
            self._archive()
            if not config["supervised"]:
                self.server, self.file = _serve(self)
            Thread(target=self._close, daemon=True).start()
        except BaseException:
            # No partial grant survives even if the operator interrupts handoff.
            self.reclaim(wait=False)
            self._close()
            raise

    def _archive(self):
        write_json(self.folder / "group.json", dict(
            limits=self.config, reason=self.reason,
            members={n: dict(folder=s.folder.name, **s.status()) for n, s in self.members.items()}))

    def revoke(self, reason):
        with self.lock:
            if self.reason is None:
                self.reason = reason
                for s in self.members.values():
                    s._cancel(reason)
                self.stopping.set()

    def _close(self):
        self.stopping.wait()
        for s in self.members.values():
            s.closed.wait()
        try:
            if self.members:
                self._archive()
        except OSError as exc:
            self.alerts.append(f"Group archive failed: {exc}")
        if self.file:
            try:
                self.file.unlink(missing_ok=True)
            except OSError as exc:
                self.alerts.append(f"Expired credential file not removed: {exc}")
        self.closed.set()
        if self.server:
            self.server.shutdown()
            self.server.server_close()

    def reclaim(self, *, wait=True):
        self.revoke("human_reclaim")
        if wait:
            self.closed.wait()
        return self.status()

    def status(self):
        return dict(reason=self.reason, closed=self.closed.is_set(), alerts=self.alerts.copy(),
                    instruments={n: s.status() for n, s in self.members.items()})

    def _owner(self, run_id):
        label(run_id)
        for s in self.members.values():
            if run_id in s.runs:
                return s
        raise Rejected("unknown_run")

    def result(self, run_id):
        return self._owner(run_id).result(run_id)

    def analysis(self, run_id):
        return self._owner(run_id).analysis(run_id)

    def request(self, message):
        try:
            fields(message, ["action", "data"], ["request_id"])
            action, data = label(message["action"]), message["data"]
            require(isinstance(data, dict))
            with self.lock:
                require(not self.reason, "revoked", reason=self.reason)
                if action == "set-session-limits":
                    return Session._set_limits(data, self.members.values())
                if action in ("end-session", "heartbeat", "capabilities"):
                    fields(data)
                    if action == "end-session":
                        self.revoke("end_session")
                        return dict(ok=True)
                    results = {}
                    for name, s in self.members.items():
                        reply = s.request(message)
                        if not reply["ok"]:
                            return reply
                        results[name] = reply
                    if action == "heartbeat":
                        return dict(ok=True)
                    return dict(ok=True, heartbeat_s=self.config["heartbeat_s"],
                                stop_scope="group", instruments=results)
                if action in ("begin", "preflight", "start"):
                    name = label(data.get("instrument"))
                    require(name in self.members, "wrong_instrument")
                    member = self.members[name]
                    if action != "begin":
                        fields(data, ["instrument", "plan"])
                        message = dict(message, data=data["plan"])
                elif action == "compare":
                    ids = data.get("ids")
                    require(isinstance(ids, list) and len(ids) >= 2, "need_two_runs")
                    member = self._owner(ids[0])
                else:
                    member = self._owner(data.get("id"))
            # Never wait for a device or report while holding the group lock.
            return member.request(message)
        except Rejected as exc:
            return exc.reply
