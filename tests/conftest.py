from types import SimpleNamespace

import pytest


@pytest.fixture
def instant_meter_io(monkeypatch):
    """Run real ramp steps and reads without hardware delays in offline tests."""
    from pyflexlab.equip_wrapper import meters

    # Keep the process clock and measurement deadlines untouched.
    monkeypatch.setattr(meters, "time", SimpleNamespace(sleep=lambda seconds: None))
