"""Local stdio MCP tools for operator-authorized experiments."""
import argparse
import asyncio
from contextlib import asynccontextmanager
from functools import wraps
import json
import os
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent
from pydantic import StrictBool, StrictFloat, StrictInt

from .experiment import Experiment


def create_server(lab=None, *, structured_only=False):
    on_demand = lab is None
    client = None if on_demand else lab.client
    connecting = ended = False
    in_flight = 0

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield {}
        finally:
            if on_demand and lab is not None:
                await asyncio.to_thread(lab.close)

    server = FastMCP("PyFlexLab", lifespan=lifespan, instructions=(
        ("Use connect_session with the operator-provided local session file first. "
         if on_demand else "") +
        "Read capabilities before use. The external runner must send heartbeat independently. "
        "Choose or combine measurement methods within the grant. For native drivers, PyVISA "
        "or instrument programs the Agent must check limits, log operations and verify shutdown. "
        "Host stop revokes the group but cannot guarantee native program abort. "
        "Never retry uncertain cell execution."
    ))

    if on_demand:
        @server.tool()
        async def connect_session(session_file: str) -> dict:
            """Attach one existing grant using the absolute session.file path supplied by the operator.
            Never search for files, send a token, or replace a live grant.
            """
            nonlocal lab, client, connecting, ended
            if connecting or in_flight:
                raise RuntimeError("Session busy")
            if lab is not None and not ended and lab._session.exists():
                raise RuntimeError("Already connected. End the current grant before connecting another.")
            path = Path(session_file)
            if not path.is_absolute() or not path.name.startswith("pyflexlab-") or path.suffix != ".json":
                raise ValueError("Expected the operator's absolute PyFlexLab session.file path")
            if path.as_posix().removeprefix("//?/").startswith(("//", "UNC/")):
                raise ValueError("Session file must be local")
            connecting = True
            try:
                if lab is not None:
                    await asyncio.to_thread(lab.close)
                    lab = client = None
                try:
                    lab = await asyncio.to_thread(Experiment, path)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"Cannot open the supplied grant ({type(exc).__name__})") from None
                client = lab.client
                ended = False
                return dict(ok=True, connected=True)
            finally:
                connecting = False

    def tool(fn):
        # Device I/O, plotting and long cells must not block heartbeat or emergency stop.
        @wraps(fn)
        async def invoke(*args, **kwargs):
            nonlocal in_flight, ended
            if connecting or lab is None:
                raise RuntimeError("No grant attached. Use connect_session first.")
            if on_demand and ended and fn.__name__ not in (
                    "export_notebook", "close_kernel", "interrupt_kernel", "capture_data"):
                raise RuntimeError("Grant ended. Use connect_session with a new operator grant.")
            in_flight += 1
            try:
                result = await asyncio.to_thread(fn, *args, **kwargs)
                if on_demand and fn.__name__ in ("end_session", "stop") and result.get("ok"):
                    ended = True
                return result
            finally:
                in_flight -= 1

        server.tool()(invoke)
        return fn

    @tool
    def capabilities() -> dict:
        """Read device limits and Host operations. See native for Agent-managed I/O and cached status."""
        return client.capabilities()

    @tool
    def set_session_limits(changes: dict, user_approved: StrictBool) -> dict:
        """Only on explicit user instruction. Changes the idle grant and subsequent grants
        in this Host process. Allowed keys: max_points, max_rounds, max_remeasures,
        max_wait_s, stall_s. Confirm scope and values with the user before calling."""
        return client.set_session_limits(changes, user_approved=user_approved)

    @tool
    def heartbeat() -> dict:
        """External runner liveness signal. Call at heartbeat_s even while a cell runs."""
        return client.heartbeat()

    @tool
    def begin(instrument: str, request_id: str, auto_analysis: bool = False) -> dict:
        """Open a direct round. Keep the returned id for subsequent instrument operations."""
        return client.call("begin", dict(instrument=instrument, auto_analysis=auto_analysis),
                           request_id=request_id)

    @tool
    def source(run_id: str, mode: Literal["volt", "curr"], value: StrictFloat, request_id: str,
               action: Literal["ramp", "source", "sample-at"],
               amplitude: Literal["peak", "rms"] | None = None, wait_s: StrictFloat = 0,
               frequency: StrictFloat | None = None,
               waveform: Literal["sine", "square", "ramp"] | None = None,
               duty: StrictFloat | None = None, offset: StrictFloat | None = None,
               pulse: StrictBool | None = None) -> dict:
        """Ramp, step or sample. AC frequency in Hz, SR860 offset in V, 6221 waveform and duty in percent.
        Only use pulse=true for an authorized pulse edge with source or sample-at."""
        data = dict(id=run_id, mode=mode, value=value)
        if amplitude is not None:
            data["amplitude"] = amplitude
        for key, setting in (("frequency", frequency), ("waveform", waveform), ("duty", duty),
                             ("offset", offset), ("pulse", pulse)):
            if setting is not None:
                data[key] = setting
        if action == "sample-at" or wait_s != 0:
            data["wait_s"] = wait_s
        return client.call(action, data, request_id=request_id)

    @tool
    def read(run_id: str, quantity: str, request_id: str) -> dict:
        """Take one timestamped reading or return its missing_id."""
        return client.call("sense", dict(id=run_id, quantity=quantity), request_id=request_id)

    @tool
    def direct(run_id: str, action: Literal["output-status", "off", "end"],
               request_id: str, hold_value: StrictFloat | None = None) -> dict:
        """Check output, switch off, or end. Only end may request a granted hold in V or A."""
        data = dict(id=run_id)
        if hold_value is not None:
            data["hold_value"] = hold_value
        return client.call(action, data, request_id=request_id)

    @tool
    def preflight(plan: dict, instrument: str | None = None) -> dict:
        """Validate an optional ordered I-V plan. Specify instrument for a group."""
        return client.preflight(plan, instrument=instrument)

    @tool
    def start(plan: dict, request_id: str, instrument: str | None = None) -> dict:
        """Submit a validated I-V plan and return the run ID. Poll status until finished."""
        return client.start(plan, request_id=request_id, instrument=instrument)

    @tool
    def status(run_id: str) -> dict:
        """Inspect a run's state, point counts, missing IDs and final output."""
        return client.status(run_id)

    @tool
    def result(run_id: str) -> dict:
        """Read samples, commands and gaps. Background captures include archive and data_file."""
        return client.result(run_id)

    @tool
    def analysis(run_id: str) -> dict:
        """Request a basic report for a finished run."""
        return client.analysis(run_id)

    @tool
    def compare(run_ids: list[str]) -> dict:
        """Compare compatible finished sweeps on one instrument."""
        return client.compare(run_ids)

    @tool
    def start_capture(instrument: str, quantity: str, interval_s: StrictFloat,
                      request_id: str, count: StrictInt | None = None,
                      mode: Literal["volt", "curr"] | None = None,
                      value: StrictFloat | None = None,
                      amplitude: Literal["peak", "rms"] | None = None,
                      duration_s: StrictFloat | None = None, until: dict | None = None,
                      frequency: StrictFloat | None = None, offset: StrictFloat | None = None) -> dict:
        """Count caps attempts. Duration alone ends capture, with until it gates evaluation.
        Until takes kind (above, below, stable), window, value, and for lockin, component.
        Optional initial lock-in frequency in Hz and SR860 offset in V. Use source for adjustments.
        Inspect changes, goal_met and stop_reason in capture_data.
        """
        run_id = lab.start_capture(instrument, quantity, count, interval_s, request_id=request_id,
                                   mode=mode, value=value, amplitude=amplitude,
                                   duration_s=duration_s, until=until, frequency=frequency, offset=offset)
        return dict(id=run_id, archive=lab.capture(run_id).archive)

    @tool
    def capture_data(run_id: str, offset: StrictInt = 0) -> dict:
        """Read attempts, archive and data_file. Use cursor as the next offset."""
        return lab.capture(run_id).snapshot(offset)

    @tool
    def cancel_capture(run_id: str) -> dict:
        """Finish sampling gracefully after in-flight I/O. Check final state with capture_data."""
        job = lab.capture(run_id)
        job.cancel()
        return job.snapshot()

    @tool
    def stop(run_id: str) -> dict:
        """Emergency stop of an active run. Revokes the entire grant, including all members."""
        return client.stop(run_id)

    @tool
    def end_session() -> dict:
        """End the operator grant for all instruments. Check final states with the operator."""
        return client.end_session()

    @tool
    def export_notebook() -> dict:
        """Flush the automatically saved experiment Notebook and return its local path."""
        return dict(path=lab.notebook.save())

    if not structured_only:
        @tool
        def start_kernel() -> dict:
            """Start or reuse an independent local Python Kernel with client and proj_path injected."""
            return lab.start_kernel()

        @tool
        def execute_cell(code: str):
            """Run one cell as the local OS user. Preserve variables, text, images and errors.
            Custom recipes, drivers, instrument programs, PyVISA and manual data files are supported.
            Check the grant yourself for native I/O. The Host cannot enforce arbitrary commands.
            Preview changes to existing project or database files using file_changes.preview, ask the user
            in chat, then use file_changes.confirmed once in a separate cell only if approved.
            """
            reply = lab.execute_cell(code)
            images = []
            for output in reply["outputs"]:
                data = output.get("data", {})
                for mime in ("image/png", "image/jpeg"):
                    if mime in data:
                        images.append(ImageContent(type="image", data=data.pop(mime), mimeType=mime))
            return [TextContent(type="text", text=json.dumps(reply, ensure_ascii=False)), *images]

        @tool
        def interrupt_kernel() -> dict:
            """Interrupt Python only. Call stop for an instrument emergency."""
            return lab.interrupt_kernel()

        @tool
        def close_kernel() -> dict:
            """Discard the idle Python namespace. Background captures have a separate lifetime."""
            return lab.close_kernel()

    return server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pyflexlab-ai-mcp")
    handoff = parser.add_mutually_exclusive_group()
    handoff.add_argument("--session", default=os.environ.get("PYFLEXLAB_AI_SESSION"))
    handoff.add_argument("--on-demand", action="store_true",
                         help="Start disconnected and require an explicit connect_session call")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--structured-only", action="store_true", help="Disable all Python tools")
    mode.add_argument("--start-kernel", action="store_true", help="Prestart the Agent Kernel")
    args = parser.parse_args(argv)
    if args.on_demand:
        if args.start_kernel:
            parser.error("--start-kernel requires a startup grant")
        create_server(structured_only=args.structured_only).run(transport="stdio")
        return
    if not args.session:
        parser.error("Provide --on-demand, --session or PYFLEXLAB_AI_SESSION")
    with Experiment(args.session) as lab:
        if args.start_kernel:
            lab.start_kernel()
        create_server(lab, structured_only=args.structured_only).run(transport="stdio")


if __name__ == "__main__":
    main()
