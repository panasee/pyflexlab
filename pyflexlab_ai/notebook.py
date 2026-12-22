"""Private Jupyter process and automatic history for an external Agent."""
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
from queue import Empty
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
from uuid import uuid4

import nbformat as nb

from . import Client

_OPERATION = "application/vnd.pyflexlab.operation+json"


def recording_client(session_file, record):
    """Record the wire-level action and reply, never the transport credential."""
    transport = Client.connect(session_file)

    def send(message):
        if message["action"] == "heartbeat":
            return transport._send(message)
        event = dict(time=datetime.now(timezone.utc).isoformat(), **message)
        try:
            response = transport._send(message)
        except (OSError, ValueError) as exc:
            record(dict(event, error=str(exc)))
            raise
        record(dict(event, response=response))
        return response

    return Client(send)


def kernel_client():
    from IPython.display import display

    def record(event):
        display({_OPERATION: event}, raw=True)

    return recording_client(os.environ["PYFLEXLAB_AI_SESSION"], record)


class Notebook:
    def __init__(self, project, session_file):
        self.project = Path(project).resolve(strict=True)
        folder = self.project / "AI" / "interactive"
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{uuid4().hex}.ipynb"
        self.lock = Lock()
        self.document = nb.v4.new_notebook(
            metadata=dict(kernelspec=dict(name="python3", language="python", display_name="Python 3")),
            cells=[nb.v4.new_markdown_cell(
                "# PyFlexLab 实验记录\n\n"
                "时间为 UTC。每个 Kernel 中的 `client` 由运行程序注入，凭据不随记录保存。"
                "重新执行前请检查所有加源步骤并取得新的人工授权。\n\n"
                "Host 仅记录经其发出的操作。独立驱动、PyVISA 和仪器程序由 Agent 核对授权边界，"
                "另行记录原始读数、运行条件和停机回读。Host 状态不能证明外部程序已停止。")])
        endpoint = json.loads(session_file.read_text(encoding="utf-8"))
        self.database = endpoint.get("database")
        self.secrets = [endpoint["token"], str(session_file), session_file.as_posix(), session_file.name]
        self.save()

    def clean(self, value):
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[redacted]")
            return value
        if isinstance(value, dict):
            return {self.clean(k): self.clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.clean(item) for item in value]
        return value

    def save(self, cell=None):
        with self.lock:
            if cell is not None:
                self.document.cells.append(nb.from_dict(self.clean(cell)))
            temp = self.path.with_suffix(".tmp")
            nb.write(self.document, temp, version=4)
            temp.replace(self.path)
        return str(self.path)

    def record(self, event):
        event.setdefault("time", datetime.now(timezone.utc).isoformat())
        text = json.dumps(self.clean(event), ensure_ascii=False, indent=2, allow_nan=False)
        title = f"{event['action']}   ·   {event['time']}"
        self.save(nb.v4.new_markdown_cell(
            f"<details><summary>{escape(title)}</summary>\n"
            f"<pre>{escape(text, quote=False)}</pre>\n</details>"))


class Kernel:
    """All Jupyter operations, including interrupts, run on one dedicated thread."""
    def __init__(self, session_file, notebook):
        from jupyter_client import KernelManager
        from jupyter_core.utils import ensure_event_loop

        self.notebook = notebook
        # ZeroMQ needs a selector on Windows. Keep the operator's event loop untouched.
        self.loop = ensure_event_loop(prefer_selector_loop=True)
        self.interrupt = Event()
        self.temp = TemporaryDirectory()
        self.manager = KernelManager(connection_file=str(Path(self.temp.name) / "kernel.json"))
        self.manager.kernel_spec.argv = [
            sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        self.channels = None
        env = dict(os.environ, PYFLEXLAB_AI_SESSION=str(session_file),
                   IPYTHONDIR=self.temp.name, JUPYTER_RUNTIME_DIR=self.temp.name,
                   MPLBACKEND="module://matplotlib_inline.backend_inline")
        # The notebook working directory differs from a source checkout.
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (
            str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH"))))
        try:
            self.manager.start_kernel(env=env, cwd=str(notebook.path.parent),
                                      stdout=sys.stderr, stderr=sys.stderr)
            self.channels = self.manager.blocking_client()
            self.channels.start_channels()
            self.channels.wait_for_ready(timeout=30)
            reply = self.channels.execute_interactive(
                "from pathlib import Path\n"
                f"proj_path = Path({str(notebook.project)!r})\n"
                "from pyflexlab_ai._project_guard import protect_project\n"
                f"file_changes = protect_project(proj_path, {notebook.database!r})\n"
                "from pyflexlab_ai.notebook import kernel_client\n"
                "client = kernel_client()\n%matplotlib inline",
                store_history=False, allow_stdin=False, timeout=30, output_hook=lambda msg: None)
            if reply["content"]["status"] != "ok":
                raise RuntimeError(notebook.clean(str(reply["content"])))
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            if self.channels is not None:
                self.channels.stop_channels()
            if self.manager.has_kernel:
                self.manager.shutdown_kernel(now=True)
        finally:
            self.loop.close()
            self.temp.cleanup()

    def _message(self, receive, msg_id):
        while True:
            if self.interrupt.is_set():
                self.interrupt.clear()
                self.manager.interrupt_kernel()
            try:
                msg = receive(timeout=.2)
            except Empty:
                if not self.manager.is_alive():
                    raise RuntimeError("Kernel exited before the cell completed")
            else:
                if msg["parent_header"].get("msg_id") == msg_id:
                    return msg

    def execute(self, code):
        self.interrupt.clear()
        cell = nb.v4.new_code_cell(code, metadata=dict(started=datetime.now(timezone.utc).isoformat()))
        operations = []
        try:
            msg_id = self.channels.execute(code, allow_stdin=False)
            while True:
                msg = self._message(self.channels.get_iopub_msg, msg_id)
                kind, content = msg["msg_type"], msg["content"]
                if kind == "status" and content["execution_state"] == "idle":
                    break
                if kind == "display_data" and _OPERATION in content["data"]:
                    operations.append(content["data"][_OPERATION])
                elif kind == "clear_output":
                    cell.outputs.clear()
                elif kind in {"stream", "error", "display_data", "execute_result"}:
                    cell.outputs.append(nb.v4.output_from_msg(msg))
            reply = self._message(self.channels.get_shell_msg, msg_id)["content"]
            cell.execution_count = reply.get("execution_count")
            ok = reply["status"] == "ok"
        except Exception as exc:
            # A dead Kernel cannot send an error message of its own.
            cell.outputs.append(nb.v4.new_output("error", ename=type(exc).__name__,
                                                evalue=str(exc), traceback=[]))
            raise
        finally:
            self.notebook.save(cell)
            if operations:
                self.notebook.record(dict(action="cell_operations", operations=operations))
        return self.notebook.clean(dict(ok=ok, execution_count=cell.execution_count,
                                        outputs=cell.outputs))
