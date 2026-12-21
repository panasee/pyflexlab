"""Operator-only handoff and loopback transport."""
import json
from pathlib import Path
import secrets
from socketserver import StreamRequestHandler, ThreadingTCPServer
from tempfile import NamedTemporaryFile
from threading import Thread

from .. import constants
from .iv import MODELS
from .devices import PROFILES, profile
from .policy import label, policy, require, Rejected
from .session import Session


def _serve(session):
    secret = secrets.token_urlsafe(32)

    class Handler(StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(10)
            try:
                raw = self.rfile.readline(2**20)
                data = json.loads(raw)
                require(isinstance(data, dict), "invalid_message")
                token = data.pop("token", None)
                require(isinstance(token, str) and token.isascii()
                        and secrets.compare_digest(token, secret), "unauthorized")
            except (ValueError, RecursionError) as exc:
                result = exc.reply if isinstance(exc, Rejected) else dict(ok=False, error="invalid_json")
            else:
                result = session.request(data)
            self.wfile.write(json.dumps(result, allow_nan=False).encode() + b"\n")

    server = ThreadingTCPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    try:
        with NamedTemporaryFile(mode="w", prefix="pyflexlab-", suffix=".json",
                                delete=False, encoding="utf-8") as file:
            # The operator and MCP may have different Conda environments.
            endpoint = dict(port=server.server_address[1], token=secret)
            if constants.OUT_DB_PATH is not None:
                endpoint["database"] = str(Path(constants.OUT_DB_PATH).resolve())
            json.dump(endpoint, file)
        Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    except Exception:
        server.server_close()
        raise
    return server, Path(file.name)


class Host:
    """Create only in the process holding the initialized wrapper.

    acceptance maps (model, mode) to an operator's existing validation record.
    unsupported maps a mode to evidence that trip status cannot be queried.
    Neither is supplied through the Agent transport.
    """
    def __init__(self, *, project, instrument, instrument_id="smu",
                 acceptance=None, unsupported=None):
        require(type(instrument) in MODELS or type(instrument) in PROFILES, "unsupported_instrument")
        self._model = (MODELS[type(instrument)] if type(instrument) in MODELS
                       else PROFILES[type(instrument)][0])
        self._project = Path(project).resolve(strict=True)
        require(self._project.is_dir(), "project_directory_required")
        self._instrument = instrument
        self._id = label(instrument_id)
        self._acceptance = dict(acceptance or {})
        self._unsupported = dict(unsupported or {})
        for evidence in self._unsupported.values():
            label(evidence)
        self._review = None

    def _config(self, limits, supervised):
        require(type(supervised) is bool, "invalid_supervised")
        evidence = self._acceptance.copy()
        if supervised:
            for mode in ("volt", "curr"):
                evidence[self._model, mode] = "operator-only validation"
        if type(self._instrument) in PROFILES:
            require(not self._unsupported, "unsupported_exception")
            config = profile(self._instrument, limits, evidence, supervised)
        else:
            config = policy(limits, self._instrument.safe_step, self._model, evidence,
                            self._unsupported)
        resource = getattr(self._instrument, "_pylab_resource", None)
        addresses = [resource] if resource else list(getattr(self._instrument, "_pylab_addresses", ()))
        config.update(instrument=self._id, supervised=supervised,
                      unsupported=self._unsupported, project=str(self._project),
                      resource=resource, addresses=addresses)
        return config

    def preview(self, limits, *, supervised=False):
        self._review = None
        config = self._config(limits, supervised)
        self._review = json.dumps(config, sort_keys=True, allow_nan=False)
        return json.loads(self._review)

    def authorize(self, review):
        require(self._review is not None and json.dumps(
            review, sort_keys=True, allow_nan=False) == self._review, "review_changed")
        config = json.loads(self._review)
        self._review = None
        return Session(self._project, self._instrument, config,
                       None if config["supervised"] else _serve)
