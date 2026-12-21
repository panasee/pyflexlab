import os
from types import SimpleNamespace

import pytest

# PyOmnix initializes its logger when test modules import PyFlexLab.
os.environ.setdefault("PYOMNIX_DISABLE_FILE_LOG", "1")
# CLI and Jupyter subprocesses do not inherit the parent's -B flag.
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


@pytest.fixture
def instant_meter_io(monkeypatch):
    """Run real ramp steps and reads without hardware delays in offline tests."""
    from pyflexlab.equip_wrapper import meters

    # Keep the process clock and measurement deadlines untouched.
    monkeypatch.setattr(meters, "time", SimpleNamespace(sleep=lambda seconds: None))
