"""User and project registration from an installed PyFlexLab distribution."""
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import NamedTemporaryFile, TemporaryDirectory
import tomllib
import venv


SKILL = "pyflexlab-measure"
DOCUMENTS = ("SKILL.md", "references/instruments.md", "references/interactive.md",
             "references/capture.md", "references/operator.md")
FLAGS = ["-I", "-B", "-X", "utf8"]
SOURCE = Path(__file__).resolve().parents[1] / "pyflexlab" / "ai" / "skills" / SKILL


def _documents(folder):
    return {name: (folder / name).read_bytes() for name in DOCUMENTS}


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
    elif (previous and previous["command"] == server["command"]
          and existing["pyflexlab"] == previous and raw.count(_section(previous)) == 1):
        merged = raw.replace(_section(previous), _section(server))
    else:
        raise ValueError("Conflicting mcp_servers.pyflexlab in config.toml. Review it first.")
    if tomllib.loads(merged.decode("utf-8-sig"))["mcp_servers"]["pyflexlab"] != server:
        raise ValueError("Unable to register the MCP server")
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


def _check_link(target):
    if target.parent.resolve() != target.parent:
        raise ValueError(f"Refusing redirected Skill directory: {target.parent}")
    if target.is_symlink():
        if target.resolve() != SOURCE:
            raise ValueError(f"Skill link points elsewhere: {target}")
    elif target.exists() or target.is_junction():
        raise ValueError(f"Skill path already exists: {target}. Review it first. "
                         "For an existing copy, rerun with --copy-skill.")


def configure(project=None, *, structured_only=False, global_install=False, copy_skill=False):
    home = Path.home().resolve()
    if global_install:
        if project is not None:
            raise ValueError("Global setup cannot specify a project")
        base = Path(os.environ.get("CODEX_HOME", home / ".codex"))
        if not base.is_absolute():
            raise ValueError("CODEX_HOME must be an absolute directory")
        config = base / "config.toml"
        target = base / "skills" / SKILL
        scope = "global"
    else:
        project = Path(project if project is not None else Path.cwd()).resolve(strict=True)
        if not project.is_dir() or project == home:
            raise ValueError("Choose an experiment directory, not the global home directory.")
        base = project
        config = project / ".codex" / "config.toml"
        target = project / ".agents" / "skills" / SKILL
        scope = "local"
    if config.resolve() != config:
        raise ValueError(f"Refusing redirected config file: {config}")
    raw = config.read_bytes() if config.exists() else None
    key = sha256(os.fsencode(os.path.normcase(str(base)))).hexdigest()[:16]
    prefix = "pyflexlab-agent-global" if global_install else "pyflexlab-agent"
    root = home / ".venvs" / f"{prefix}-{key}"
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    manifest = root / "pyflexlab-setup.json"
    old = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if old and (old["project"] != (str(project) if project else None)
                or old["base_python"] != sys.executable):
        raise ValueError(f"Already configured with {old['base_python']}. Check {manifest}.")
    structured_only = structured_only or old.get("structured_only", False)
    args = [*FLAGS, "-m", "pyflexlab_ai.mcp", "--on-demand"]
    if structured_only:
        args.append("--structured-only")
    server = dict(command=str(python), args=args, startup_timeout_sec=30, tool_timeout_sec=180)
    merged = _merge_config(raw or b"", server, old.get("server"))

    documents = _documents(SOURCE)
    files = {}
    originals = {config: raw}
    if copy_skill:
        for name, content in documents.items():
            path = target / name
            if path.resolve() != path:
                raise ValueError(f"Refusing redirected Skill file: {path}")
            current = path.read_bytes() if path.exists() else None
            if current is not None and current != content:
                if sha256(current).hexdigest() != old.get("skill", {}).get(name):
                    raise ValueError(f"Local Skill changes found at {path}. Review before setup.")
            files[path] = content
            originals[path] = current
    else:
        _check_link(target)

    _prepare_environment(root, python)
    result = _verify(python, server)
    for path, original in originals.items():
        if path.resolve() != path or (path.read_bytes() if path.exists() else None) != original:
            raise RuntimeError(f"File changed during setup. Review {path} before retrying.")
    if copy_skill:
        for path, content in files.items():
            _replace(path, content)
    else:
        _check_link(target)
        if not target.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.symlink_to(SOURCE, target_is_directory=True)
            except OSError as exc:
                raise RuntimeError(f"Cannot link Skill at {target}: {exc}. "
                                   "Enable symlinks or explicitly use --copy-skill.") from exc

    locations = dict(scope=scope, project=str(project) if project else None,
                     config=str(config), skill_mode="copy" if copy_skill else "link")
    info = dict(**locations, base_python=sys.executable, prefix=sys.prefix,
                server=server, structured_only=structured_only, agent_python=str(python),
                skill={name: sha256(v).hexdigest() for name, v in documents.items()})
    _replace(config, merged)
    _replace(manifest, json.dumps(info, ensure_ascii=False, indent=2).encode("utf-8"))
    return dict(ok=True, **locations, skill=str(target), local_settings=str(manifest), **result)
