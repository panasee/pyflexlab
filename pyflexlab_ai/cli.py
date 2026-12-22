"""Structured JSON commands for an already authorized session."""
import argparse
import json
from pathlib import Path
import os

from . import Client


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pyflexlab-ai")
    parser.add_argument("--session", default=os.environ.get("PYFLEXLAB_AI_SESSION"))
    root = parser.add_subparsers(dest="action", required=True)
    setup = root.add_parser("setup", help="Configure and test the Codex Skill and MCP server",
                            allow_abbrev=False)
    scope = setup.add_mutually_exclusive_group()
    scope.add_argument("--global", dest="global_install", action="store_true",
                       help="Register for this user in CODEX_HOME (default: ~/.codex)")
    scope.add_argument("--local", action="store_true",
                       help="Register only in the current directory (default)")
    scope.add_argument("--project", type=Path, help="Register locally in an existing workspace")
    setup.add_argument("--copy-skill", action="store_true",
                       help="Copy the bundled Skill instead of creating a directory symlink")
    setup.add_argument("--structured-only", action="store_true", help="Omit Python Kernel tools")
    for name in ("capabilities", "heartbeat", "end-session"):
        root.add_parser(name)
    limits = root.add_parser("set-session-limits", help="Only after explicit user approval")
    limits.add_argument("--user-approved", action="store_true", required=True)
    for key in ("max-points", "max-rounds", "max-remeasures", "max-wait-s", "stall-s"):
        limits.add_argument("--" + key, type=float if key.endswith("-s") else int,
                            default=argparse.SUPPRESS)
    for name in ("status", "result", "analysis", "stop"):
        root.add_parser(name).add_argument("id")
    root.add_parser("compare").add_argument("ids", nargs="+")
    for name in ("preflight", "start"):
        cmd = root.add_parser(name)
        cmd.add_argument("plan", type=Path)
        cmd.add_argument("--instrument", default=argparse.SUPPRESS)
        if name == "start":
            cmd.add_argument("--request-id", required=True)
    direct = root.add_parser("direct").add_subparsers(dest="op", required=True)
    for name in ("begin", "ramp", "source", "sample-at", "sense", "status", "off", "end"):
        cmd = direct.add_parser(name)
        cmd.add_argument("instrument" if name == "begin" else "id")
        if name == "begin":
            cmd.add_argument("--auto-analysis", action=argparse.BooleanOptionalAction,
                             default=argparse.SUPPRESS)
        if name == "end":
            cmd.add_argument("--hold-value", type=float, default=argparse.SUPPRESS,
                             help="Authorized between-round setpoint in V or A")
        if name in ("ramp", "source", "sample-at"):
            cmd.add_argument("mode", choices=("volt", "curr"))
            cmd.add_argument("value", type=float)
            cmd.add_argument("--amplitude", choices=("peak", "rms"), default=argparse.SUPPRESS)
            cmd.add_argument("--frequency", type=float, default=argparse.SUPPRESS, help="AC frequency in Hz")
            cmd.add_argument("--offset", type=float, default=argparse.SUPPRESS, help="SR860 DC offset in V")
            cmd.add_argument("--waveform", choices=("sine", "square", "ramp"), default=argparse.SUPPRESS)
            cmd.add_argument("--duty", type=float, default=argparse.SUPPRESS, help="6221 duty in percent")
        if name in ("source", "sample-at"):
            cmd.add_argument("--pulse", action="store_true", default=argparse.SUPPRESS,
                             help="Request one authorized pulse edge without intermediate steps")
        if name == "sample-at":
            cmd.add_argument("--wait-s", type=float, default=0)
        elif name == "sense":
            cmd.add_argument("quantity", choices=("volt", "curr", "lockin", "temperature", "field", "angle"))
        cmd.add_argument("--request-id", required=name in ("begin", "ramp", "source", "sample-at", "sense"))
    data = vars(parser.parse_args(argv))
    if data["action"] == "setup":
        from .setup import configure

        try:
            report = configure(data["project"], structured_only=data["structured_only"],
                               global_install=data["global_install"], copy_skill=data["copy_skill"])
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    path = data.pop("session")
    if not path:
        parser.error("Provide --session or PYFLEXLAB_AI_SESSION")
    action = data.pop("action")
    if action == "set-session-limits":
        approved = data.pop("user_approved")
        data = dict(changes=data, user_approved=approved)
    if action == "direct":
        action = data.pop("op")
        if action == "status":
            action = "output-status"
    key = data.pop("request_id", None)
    try:
        if "plan" in data:
            plan = json.loads(data["plan"].read_text(encoding="utf-8-sig"))
            data = dict(data, plan=plan) if "instrument" in data else plan
        reply = Client.connect(path).call(action, data, request_id=key)
    except (ValueError, KeyError, OSError) as exc:
        reply = dict(ok=False, error="client_error", reason=str(exc))
    print(json.dumps(reply, allow_nan=False))
    return 0 if reply["ok"] else 1
