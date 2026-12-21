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


@pytest.mark.skipif(os.name != "nt", reason="Windows shared launcher")
def test_shared_database_setup_and_version_upgrade(database, monkeypatch, capsys):
    monkeypatch.setattr(setup, "_prepare_environment", lambda root, python: None)
    monkeypatch.setattr(setup, "_verify", lambda python, server: {})
    monkeypatch.setattr(setup, "SOURCE", shutil.copytree(setup.SOURCE, database.parent / "docs"))
    versions = {"pyflexlab": "2.2", "pyomnix": "1.0"}
    monkeypatch.setattr(setup.metadata, "version", versions.__getitem__)
    assert cli.main(["setup", "--shared"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert Path(report["project"]) == database / "codex"
    config = Path(report["config"])
    raw = config.read_bytes()
    assert str(database).encode() not in raw
    assert b"--shared-version 2.2 1.0 " in raw
    expected = ["2.2", "1.0", report["versions"]["skill_sha256"]]
    setup.check_shared_versions(expected)
    versions["pyomnix"] = "1.1"
    with pytest.raises(ValueError, match="update-shared"):
        setup.configure(shared=True)
    with pytest.raises(ValueError, match="mismatch"):
        setup.check_shared_versions(expected)
    assert config.read_bytes() == raw
    setup.configure(shared=True, update_shared=True)
    assert b"--shared-version 2.2 1.1 " in config.read_bytes()
    (setup.SOURCE / "SKILL.md").write_bytes(b"new bundled skill")
    with pytest.raises(ValueError, match="update-shared"):
        setup.configure(shared=True)
    setup.configure(shared=True, update_shared=True)
    skill = Path(report["skill"]) / "SKILL.md"
    assert skill.read_bytes() == b"new bundled skill"
    skill.write_bytes(b"manual change")
    with pytest.raises(ValueError, match="Local Skill changes"):
        setup.configure(shared=True, update_shared=True)
    assert skill.read_bytes() == b"manual change"
    explicit = database / "independent"
    explicit.mkdir()
    assert setup.configure(explicit, shared=True)["project"] == str(explicit)


def test_shared_mcp_rejects_mismatch_before_start(monkeypatch):
    pytest.importorskip("mcp", reason="Install the optional ai-mcp extra for stdio tests")
    from pyflexlab_ai import mcp

    monkeypatch.setattr(mcp, "create_server", lambda **kw: pytest.fail("Server started"))
    with pytest.raises(ValueError, match="mismatch"):
        mcp.main(["--on-demand", "--shared-version", "0", "0", "old"])


def test_setup_project_only_and_repeatable(project, monkeypatch, capsys):
    config = project / ".codex" / "config.toml"
    config.parent.mkdir()
    other = b'# preserve\r\n[mcp_servers.other]\r\ncommand = "other"\r\n'
    config.write_bytes(other)
    monkeypatch.setattr(setup, "_prepare_environment", lambda root, python: None)
    monkeypatch.setattr(setup, "_verify", lambda python, server: {"checked": True})
    assert cli.main(["setup", "--project", str(project)]) == 0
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
    assert setup.configure(project) == response
    assert config.read_bytes() == initial
    setup.configure(project, structured_only=True)
    assert config.read_bytes().count(b"[mcp_servers.pyflexlab]") == 1
    assert "--structured-only" in config.read_text()
    (skill / "SKILL.md").write_text("my instructions")
    with pytest.raises(ValueError, match="Local Skill changes"):
        setup.configure(project)
    assert (skill / "SKILL.md").read_text() == "my instructions"


@pytest.mark.skipif(os.name != "nt", reason="Windows shared launcher")
def test_shared_setup_across_home_directories(project, monkeypatch):
    monkeypatch.setattr(setup, "_prepare_environment", lambda root, python: None)
    monkeypatch.setattr(setup, "_verify", lambda python, server: {"checked": True})
    setup.configure(project)
    result = setup.configure(project, shared=True)
    assert result["shared"]
    config = Path(result["config"])
    raw = config.read_bytes()
    entry = tomllib.loads(raw.decode())["mcp_servers"]["pyflexlab"]
    assert entry["command"] == "powershell.exe"
    assert "$env:USERPROFILE" in entry["args"][-1]
    assert str(Path.home()) not in entry["args"][-1]
    for n in (2, 3):
        home = project.parent / f"user{n}"
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        copy = shutil.copytree(project, project.parent / f"other machine {n}")
        second = setup.configure(copy, shared=n == 2)
        assert second["shared"] and Path(second["config"]).read_bytes() == raw
        settings = json.loads(Path(second["local_settings"]).read_bytes())
        assert Path(settings["agent_python"]).is_relative_to(home)
        assert settings["project"] == str(copy)
        assert settings["server"] == entry
        assert setup.configure(copy) == second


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
