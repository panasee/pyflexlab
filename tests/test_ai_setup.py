"""Local registration must work without accepting or touching a lab grant."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import tomllib
import zipfile

import pytest

from pyflexlab_ai import cli, setup
from pyflexlab_ai._database import output_database


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "user"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setenv("PYFLEXLAB_AI_SESSION", "unrelated-session")
    folder = tmp_path / "实验 project"
    folder.mkdir()
    return folder


@pytest.fixture
def database(project, monkeypatch):
    for name in list(os.environ):
        if name.startswith("PYLAB_DB_OUT") or name == "PYLAB_OUT_SPECIFIC":
            monkeypatch.delenv(name)
    monkeypatch.setenv("PYLAB_DB_OUT_lab", str(project))
    return project


def test_database_selection(database, monkeypatch):
    assert output_database() == database
    monkeypatch.setenv("PYLAB_DB_OUT_other", str(database.parent))
    with pytest.raises(ValueError, match="Multiple"):
        output_database()
    monkeypatch.setenv("PYLAB_DB_OUT", str(database))
    assert output_database() == database
    monkeypatch.setenv("PYLAB_DB_OUT", "")
    with pytest.raises(ValueError, match="absolute"):
        output_database()


@pytest.fixture
def isolated_setup(project, monkeypatch):
    monkeypatch.setattr(setup, "_prepare_environment", lambda root, python: None)
    monkeypatch.setattr(setup, "_verify", lambda python, server: {"checked": True})
    monkeypatch.setattr(setup, "SOURCE", shutil.copytree(setup.SOURCE, project.parent / "docs"))
    monkeypatch.chdir(project)
    return project


@pytest.mark.parametrize("scope", ["global", "local"])
def test_setup_link_and_discovery_paths(isolated_setup, scope, monkeypatch, capsys):
    project = isolated_setup
    home = Path.home()
    # A stale database and a missing database must both be irrelevant.
    database = project.parent / "database"
    shared = database / "codex" / ".codex" / "config.toml"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"malformed shared file")
    monkeypatch.setenv("PYLAB_DB_OUT", str(database))
    args = ["setup", "--" + scope]
    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    global_install = scope == "global"
    assert report["scope"] == scope and report["skill_mode"] == "link"
    assert report["project"] == (None if global_install else str(project))
    config = (home if global_install else project) / ".codex" / "config.toml"
    skill = (home / ".codex" if global_install else project / ".agents") / "skills" / setup.SKILL
    assert Path(report["config"]) == config and Path(report["skill"]) == skill
    assert skill.is_symlink() and skill.resolve() == setup.SOURCE
    assert not ((project if global_install else home) / ".codex").exists()
    assert not (home / ".agents").exists()
    assert (project / ".agents").exists() != global_install
    server = tomllib.loads(config.read_text())["mcp_servers"]["pyflexlab"]
    assert server["args"] == [*setup.FLAGS, "-m", "pyflexlab_ai.mcp", "--on-demand"]
    assert Path(server["command"]).is_relative_to(home / ".venvs")
    (setup.SOURCE / "SKILL.md").write_bytes(b"new bundled instructions")
    assert (skill / "SKILL.md").read_bytes() == b"new bundled instructions"
    monkeypatch.setenv("PYLAB_DB_OUT", str(database / "missing"))
    assert cli.main(args if global_install else ["setup"]) == 0
    assert json.loads(capsys.readouterr().out) == report
    assert shared.read_bytes() == b"malformed shared file"
    with pytest.raises(ValueError, match="redirected"):
        setup.configure(global_install=global_install, copy_skill=True)


def test_global_copy_and_custom_codex_home(isolated_setup, monkeypatch):
    base = isolated_setup.parent / "custom"
    monkeypatch.setenv("CODEX_HOME", str(base))
    base.mkdir()
    config = base / "config.toml"
    other = b'[mcp_servers.other]\ncommand = "other"\n'
    config.write_bytes(other)
    report = setup.configure(global_install=True, copy_skill=True, structured_only=True)
    skill = base / "skills" / setup.SKILL
    assert report["skill_mode"] == "copy" and not skill.is_symlink()
    assert config.read_bytes().startswith(other)
    assert not (Path.home() / ".codex").exists()
    with pytest.raises(ValueError, match="already exists"):
        setup.configure(global_install=True)
    (setup.SOURCE / "SKILL.md").write_bytes(b"changed")
    assert (skill / "SKILL.md").read_bytes() != b"changed"
    assert setup.configure(global_install=True, copy_skill=True) == report
    assert (skill / "SKILL.md").read_bytes() == b"changed"
    assert b"--structured-only" in config.read_bytes()


def test_link_failure_requires_explicit_copy(isolated_setup, monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("symlinks disabled")

    monkeypatch.setattr(Path, "symlink_to", denied)
    with pytest.raises(RuntimeError, match="--copy-skill"):
        setup.configure()
    assert not (isolated_setup / ".codex").exists()
    assert not (isolated_setup / ".agents" / "skills" / setup.SKILL).exists()
    assert cli.main(["setup", "--local", "--copy-skill"]) == 0


def test_unrelated_skill_link_is_not_replaced(isolated_setup):
    link = isolated_setup / ".agents" / "skills" / setup.SKILL
    link.parent.mkdir(parents=True)
    link.symlink_to(Path.home(), target_is_directory=True)
    with pytest.raises(ValueError, match="elsewhere"):
        setup.configure()
    assert link.resolve() == Path.home()


@pytest.mark.parametrize("args", [["--global", "--local"], ["--global", "--project", "."],
                                  ["--shared"], ["--update-shared"]])
def test_setup_rejects_incompatible_options(project, args, monkeypatch):
    monkeypatch.chdir(project)
    with pytest.raises(SystemExit) as error:
        cli.main(["setup", *args])
    assert error.value.code == 2
    assert not list(project.iterdir()) and not list(Path.home().iterdir())


def test_setup_project_only_and_repeatable(project, monkeypatch, capsys):
    config = project / ".codex" / "config.toml"
    config.parent.mkdir()
    other = b'# preserve\r\n[mcp_servers.other]\r\ncommand = "other"\r\n'
    config.write_bytes(other)
    monkeypatch.setattr(setup, "_prepare_environment", lambda root, python: None)
    monkeypatch.setattr(setup, "_verify", lambda python, server: {"checked": True})
    assert cli.main(["setup", "--project", str(project), "--copy-skill"]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["ok"] and response["checked"]
    manifest = Path(response["local_settings"])
    assert manifest.is_relative_to(Path.home())
    assert json.loads(manifest.read_bytes())["base_python"] == sys.executable
    assert not (Path.home() / ".codex").exists()
    skill = Path(response["skill"])
    assert skill == project / ".agents" / "skills" / setup.SKILL
    for name in setup.DOCUMENTS:
        assert (skill / name).is_file()
    initial = config.read_bytes()
    assert initial.startswith(other)
    server = tomllib.loads(initial.decode())["mcp_servers"]["pyflexlab"]
    assert server["args"][-1] == "--on-demand"
    assert Path(server["command"]).is_absolute()
    assert b"unrelated-session" not in initial + manifest.read_bytes()
    assert setup.configure(project, copy_skill=True) == response
    assert config.read_bytes() == initial
    setup.configure(project, structured_only=True, copy_skill=True)
    assert config.read_bytes().count(b"[mcp_servers.pyflexlab]") == 1
    assert "--structured-only" in config.read_text()
    (skill / "SKILL.md").write_text("my instructions")
    with pytest.raises(ValueError, match="Local Skill changes"):
        setup.configure(project, copy_skill=True)
    assert (skill / "SKILL.md").read_text() == "my instructions"


def test_setup_preserves_preexisting_shared_configuration(isolated_setup):
    config = isolated_setup / ".codex" / "config.toml"
    config.parent.mkdir()
    raw = b'[mcp_servers.pyflexlab]\ncommand = "powershell.exe"\nargs = ["--shared-version 2.2 1.0 old"]\n'
    config.write_bytes(raw)
    with pytest.raises(ValueError, match="Conflicting"):
        setup.configure()
    assert config.read_bytes() == raw
    assert not (isolated_setup / ".agents").exists()


def test_setup_respects_existing_configuration(project):
    config = project / ".codex" / "config.toml"
    config.parent.mkdir()
    original = b'[mcp_servers.pyflexlab]\ncommand = "custom"\n'
    config.write_bytes(original)
    with pytest.raises(ValueError, match="Conflicting"):
        setup.configure(project)
    assert config.read_bytes() == original
    assert not (project / ".agents").exists()
    with pytest.raises(ValueError, match="home"):
        setup.configure(Path.home())


def test_failed_self_check_leaves_no_registration(project, monkeypatch):
    def fail(*args):
        raise RuntimeError("simulation failed")

    monkeypatch.setattr(setup, "_prepare_environment", lambda root, python: None)
    monkeypatch.setattr(setup, "_verify", fail)
    with pytest.raises(RuntimeError, match="simulation failed"):
        setup.configure(project)
    assert not (project / ".agents").exists()
    assert not (project / ".codex").exists()


def test_release_contents_with_local_artifacts():
    # Keep the staging path short for Windows builds of the nested drivers.
    with TemporaryDirectory(prefix="pf") as folder:
        _check_release(Path(folder))


def _check_release(src):
    root = Path(__file__).resolve().parents[1]
    for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "README.md", "LICENSE"):
        shutil.copyfile(root / name, src / name)
    (src / "docs").mkdir()
    shutil.copyfile(root / "docs/ai.md", src / "docs/ai.md")
    for name in ("pyflexlab", "pyflexlab_ai"):
        shutil.copytree(root / name, src / name, ignore=shutil.ignore_patterns(
            "__pycache__", "log", ".idea"))
    artifacts = ("tests/conftest.py", "tests/test_private.py", "tests/test_measurement.ipynb",
                 "pyflexlab/templates/log/local.log", "pyflexlab/templates/personal.json",
                 "benchmarks/local/check.py", "build/lib/old_package/local.py",
                 ".pytest_cache/capture.csv", ".test_tmp_recipe/out/project_record.json",
                 ".codex/config.toml", "pyflexlab/ai/skills/pyflexlab-measure/references/local.md")
    for relative in artifacts:
        path = src / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"PRIVATE_SENTINEL")
    # Setuptools can merge an earlier release's source list into the new sdist.
    manifest = src / "pyflexlab.egg-info" / "SOURCES.txt"
    manifest.parent.mkdir()
    manifest.write_text("\n".join(artifacts) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, "-B", "-c",
                    "from setuptools.build_meta import build_wheel, build_sdist; "
                    "build_wheel('dist'); build_sdist('dist')"], cwd=src, check=True)
    with zipfile.ZipFile(next((src / "dist").glob("*.whl"))) as wheel:
        contents = {p: wheel.read(p) for p in wheel.namelist()}
    with tarfile.open(next((src / "dist").glob("*.tar.gz"))) as archive:
        sources = {m.name.split("/", 1)[1]: archive.extractfile(m).read()
                   for m in archive if m.isfile()}
    assert "docs/ai.md" in sources
    assert set(artifacts).isdisjoint(sources["pyflexlab.egg-info/SOURCES.txt"].decode().splitlines())
    for path, data in contents.items():
        if path.startswith(("pyflexlab/", "pyflexlab_ai/")):
            assert sources[path] == data
    for files in (contents, sources):
        assert all(b"PRIVATE_SENTINEL" not in data for data in files.values())
        excluded = {"tests", "__pycache__", ".pytest_cache", "build", "benchmarks",
                    ".codex", ".agents", ".idea", ".vscode"}
        assert not any(p.endswith((".log", ".pyc", ".pyo")) or excluded.intersection(p.split("/"))
                       or Path(p).match("test_*.py") or Path(p).match("*_test.py") for p in files)
        assert {"pyflexlab_ai/mcp.py", "pyflexlab_ai/setup.py", "pyflexlab_ai/_database.py"} <= files.keys()
        assert {p for p in files if p.startswith("pyflexlab/templates/")} == {
            "pyflexlab/templates/" + name for name in
            ("assist_measure.ipynb", "assist_post.ipynb", "measure_types.json")}
        for name in setup.DOCUMENTS:
            path = "pyflexlab/ai/skills/" + setup.SKILL + "/" + name
            text = files[path].decode("utf-8")
            assert not re.search(r"(?i)\b[a-z]:[\\/](?!/)|/(?:users|home)/|[\w.-]+@[\w.-]+\.\w+", text)
            for link in re.findall(r"\]\(([^)]+)\)", text):
                if not link.startswith(("https://", "#")):
                    local = (src / path).parent / link.split("#")[0]
                    assert local.resolve().relative_to(src.resolve()).as_posix() in files
        for path, data in files.items():
            assert not re.search(rb"(?i)\b[a-z]:[\\/]+users[\\/]|/(users|home)/|"
                                 rb"-----BEGIN [A-Z ]*PRIVATE KEY-----", data), path
            addresses = re.findall(rb"TCPIP\d*::(\d+(?:\.\d+){3})::", data)
            assert set(addresses) <= {b"10.0.0.0"}, path
            if path.endswith(".ipynb"):
                notebook = json.loads(data)
                assert all(not c.get("outputs") and c.get("execution_count") is None
                           and "ExecuteTime" not in c["metadata"] for c in notebook["cells"])
                assert not re.search(rb"TCPIP\d?::\d+\.", data)
            if path.endswith(("METADATA", "PKG-INFO")):
                assert b"Author-email:" not in data
