"""Shared fixtures."""

import pytest
from helpers import SetSmiOutput

import gputil.GPUtil as core


@pytest.fixture
def fake_smi(monkeypatch: pytest.MonkeyPatch) -> SetSmiOutput:
    """Make `getGPUs()` see the given nvidia-smi stdout (`None` = failure)."""

    def set_output(output: str | None) -> None:
        monkeypatch.setattr(core, "_run_nvidia_smi", lambda: output)

    return set_output
