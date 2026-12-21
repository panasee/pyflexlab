"""Project-only registration from an installed PyFlexLab distribution."""
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
from tempfile import NamedTemporaryFile, TemporaryDirectory
import tomllib
import venv

from ._database import output_database


SKILL = "pyflexlab-measure"
DOCUMENTS = ("SKILL.md", "references/instruments.md", "references/interactive.md",
             "references/capture.md", "references/operator.md")
FLAGS = ["-I", "-B", "-X", "utf8"]
SOURCE = Path(__file__).resolve().parents[1] / "pyflexlab" / "ai" / "skills" / SKILL


def _documents(folder):
    return {name: (folder / name).read_bytes() for name in DOCUMENTS}


def _versions(documents):
    packages = [metadata.version(name) for name in ("pyflexlab", "pyomnix")]
    # Only literal version tokens may enter the PowerShell command.
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._+!-]*", v) for v in packages):
        raise ValueError("Invalid package version for the shared launcher")
    digest = sha256()
    for name in DOCUMENTS:
        digest.update(sha256(documents[name].replace(b"\r\n", b"\n")).digest())
    return [*packages, digest.hexdigest()]


def check_shared_versions(expected):
    actual = _versions(_documents(SOURCE))
    if actual != expected:
        raise ValueError(f"Shared PyFlexLab, PyOmnix or Skill mismatch. Expected {expected}, "
                         f"installed {actual}. Match the packages and rerun setup --shared.")


def _run(command, *, cwd):
    # Never hand a live grant to the installer, the SDK or the simulator.
    env = os.environ.copy()
    env.pop("PYFLEXLAB_AI_SESSION", None)
    try:
        result = subprocess.run(command, cwd=cwd, env=env, timeout=300, stdout=sys.stderr)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Setup timed out running {command[0]}") from exc
    if result.returncode:
        raise RuntimeError(f"Setup failed (exit {result.returncode}). See the preceding diagnostic.")


def _prepare_environment(root, python):
    requires = metadata.requires("pyflexlab") or []
    sdk = [item.split(";")[0].strip() for item in requires
           if item.startswith("mcp") and "ai-mcp" in item]
    if len(sdk) != 1:
        raise ValueError("Missing ai-mcp requirement. Install the current PyFlexLab distribution.")
    if not root.exists():
        venv.EnvBuilder(system_site_packages=True, with_pip=False).create(root)
        if sys.prefix != sys.base_prefix:
            # A nested venv inherits only the base interpreter's packages.
            # Include the installed packages of the invoking venv as well.
            site = Path(sysconfig.get_path("purelib", scheme="venv",
                                           vars={"base": str(root), "platbase": str(root)}))
            (site / "pyflexlab-parent.pth").write_text(
                sysconfig.get_path("purelib") + "\n", encoding="utf-8")
    if not (root / "pyvenv.cfg").is_file() or not python.is_file():
        raise ValueError(f"Invalid Agent environment at {root}")
    # Validate the target interpreter before running pip. Never use the manual
    # environment as the install target, even if its Python is on PATH.
    _run([str(python), *FLAGS, "-c",
          "import sys, pathlib; p = pathlib.Path; "
          "sys.exit(0 if sys.prefix != sys.base_prefix and "
          "p(sys.prefix).samefile(sys.argv[1]) and p(sys.base_prefix).samefile(sys.argv[2]) "
          "else 'Unexpected Agent environment')", str(root), sys.base_prefix], cwd=root)
    _run([str(python), *FLAGS, "-m", "pip", "--isolated", "--disable-pip-version-check",
          "install", "--no-user", "--no-input", "--quiet", *sdk], cwd=root)


def _section(server):
    return ("[mcp_servers.pyflexlab]\n" + "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in server.items()
    )).encode("utf-8")


def _merge_config(raw, server, previous):
    existing = tomllib.loads(raw.decode("utf-8-sig")).get("mcp_servers", {})
    if not isinstance(existing, dict):
        raise ValueError("Invalid mcp_servers configuration")
    if "pyflexlab" not in existing:
        merged = raw + (b"\n\n" if raw else b"") + _section(server)
    elif existing["pyflexlab"] == server:
        return raw
    elif previous and existing["pyflexlab"] == previous and raw.count(_section(previous)) == 1:
        merged = raw.replace(_section(previous), _section(server))
    else:
        raise ValueError("Conflicting mcp_servers.pyflexlab in .codex/config.toml. Review it first.")
    if tomllib.loads(merged.decode("utf-8-sig"))["mcp_servers"]["pyflexlab"] != server:
        raise ValueError("Unable to register the project MCP server")
    return merged


def _replace(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
        staged.write(data)
    try:
        os.replace(staged.name, path)
    finally:
        Path(staged.name).unlink(missing_ok=True)


def _verify(python, server):
    with TemporaryDirectory(prefix="pfl-check-") as work:
        report = Path(work) / "result.json"
        _run([str(python), *FLAGS, "-m", "pyflexlab_ai._setup_check",
              server["command"], *server["args"]], cwd=work)
        return json.loads(report.read_text(encoding="utf-8"))


def _shared_key(existing):
    # Only reuse a directory identifier. Never execute the synced command
    # during setup. The complete section is checked against a fresh one.
    if isinstance(existing, dict) and existing.get("command") == "powershell.exe":
        args = existing.get("args")
        if isinstance(args, list) and args and isinstance(args[-1], str):
            match = re.search(r"pyflexlab-agent-([0-9a-f]{16})\\Scripts\\python\.exe", args[-1])
            if match:
                return match[1]
    return None


def configure(project=None, *, structured_only=False, shared=False, update_shared=False):
    if update_shared and not shared:
        raise ValueError("--update-shared requires --shared")
    if shared and os.name != "nt":
        raise ValueError("Shared launchers require Windows")
    database = output_database() if shared and project is None else None
    if database is not None:
        project = database / "codex"
        if project.resolve() != project:
            raise ValueError(f"Refusing redirected workspace: {project}")
        project.mkdir(exist_ok=True)
    project = Path(project if project is not None else Path.cwd()).resolve(strict=True)
    home = Path.home().resolve()
    if not project.is_dir() or project == home:
        raise ValueError("Choose an experiment directory, not the global home directory.")
    config = project / ".codex" / "config.toml"
    if config.resolve() != config:
        raise ValueError(f"Refusing redirected project file: {config}")
    raw = config.read_bytes() if config.exists() else None
    servers = tomllib.loads((raw or b"").decode("utf-8-sig")).get("mcp_servers", {})
    if not isinstance(servers, dict):
        raise ValueError("Invalid mcp_servers configuration")
    existing = servers.get("pyflexlab")
    synced_key = _shared_key(existing)
    shared = shared or synced_key is not None
    if synced_key and os.name != "nt":
        raise ValueError("Shared launchers require Windows")
    key = synced_key or sha256(os.fsencode(os.path.normcase(str(project)))).hexdigest()[:16]
    root = home / ".venvs" / f"pyflexlab-agent-{key}"
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    manifest = root / "pyflexlab-setup.json"
    old = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if old and (old["project"] != str(project) or old["base_python"] != sys.executable):
        raise ValueError(f"Project already configured with {old['base_python']}. Check {manifest}.")
    structured_only = (structured_only or old.get("structured_only", False)
                       or bool(synced_key and existing["args"][-1].endswith(" --structured-only")))
    documents = _documents(SOURCE)
    args = [*FLAGS, "-m", "pyflexlab_ai.mcp", "--on-demand"]
    if shared:
        versions = _versions(documents)
        if synced_key and not update_shared:
            previous = existing["args"][-1].partition(" --shared-version ")[2].split()[:3]
            if previous != versions:
                raise ValueError("Shared version mismatch. Match PyFlexLab, PyOmnix and Skill "
                                 "or explicitly approve an upgrade with --shared --update-shared. "
                                 f"Installed: {versions}. Shared: {previous or 'unversioned'}")
        args.extend(["--shared-version", *versions])
    if structured_only:
        args.append("--structured-only")
    server = dict(command=str(python), args=args, startup_timeout_sec=30, tool_timeout_sec=180)
    if shared:
        launch = f"& (Join-Path $env:USERPROFILE '.venvs\\{root.name}\\Scripts\\python.exe')"
        server.update(command="powershell.exe",
                      args=["-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
                            launch + " " + " ".join(args)])
    target = project / ".agents" / "skills" / SKILL
    files = {target / name: data for name, data in documents.items()}
    for path in files:
        if path.resolve() != path:
            raise ValueError(f"Refusing redirected project file: {path}")
    originals = {path: path.read_bytes() if path.exists() else None for path in files}
    for path, content in files.items():
        current = originals[path]
        if current is not None and current != content:
            prior = old.get("skill", {}).get(path.relative_to(target).as_posix())
            if sha256(current).hexdigest() != prior:
                raise ValueError(f"Local Skill changes found at {path}. Review before setup.")
    originals[config] = raw
    merged = _merge_config(raw or b"", server, old.get("server"))
    _prepare_environment(root, python)
    result = _verify(python, server)
    if shared:
        result["versions"] = dict(zip(("pyflexlab", "pyomnix", "skill_sha256"), versions))

    # Keep machine-specific details outside the distributable Skill.
    info = dict(project=str(project), base_python=sys.executable, prefix=sys.prefix,
                server=server, structured_only=structured_only, agent_python=str(python),
                skill={p.relative_to(target).as_posix(): sha256(v).hexdigest()
                       for p, v in files.items()})
    for path, original in originals.items():
        if path.resolve() != path or (path.read_bytes() if path.exists() else None) != original:
            raise RuntimeError(f"File changed during setup. Review {path} before retrying.")
    for path, content in files.items():
        _replace(path, content)
    _replace(config, merged)
    _replace(manifest, json.dumps(info, ensure_ascii=False, indent=2).encode("utf-8"))
    return dict(ok=True, shared=shared, project=str(project), skill=str(target), config=str(config),
                local_settings=str(manifest), **result)
