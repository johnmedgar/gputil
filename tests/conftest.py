"""Shared fixtures."""

import shutil

import pytest
from helpers import SetSmiOutput

import gputil
import gputil._core as core


@pytest.fixture(scope="session")
def real_gpus() -> list[gputil.GPU]:
    """GPUs reported by the real nvidia-smi; skips the test if it is missing.

    Fetched once per session, so only static fields are reliable.
    """
    if shutil.which("nvidia-smi") is None:
        pytest.skip("nvidia-smi not found")
    gpus = gputil.getGPUs()
    assert gpus, "nvidia-smi is installed, but gputil found no GPUs"
    return gpus


@pytest.fixture
def no_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make gputil run an nvidia-smi executable that does not exist."""
    monkeypatch.setattr(core, "_find_nvidia_smi", lambda: "gputil-missing-smi")


@pytest.fixture
def fake_smi(monkeypatch: pytest.MonkeyPatch) -> SetSmiOutput:
    """Make `getGPUs()` see the given nvidia-smi stdout."""

    def set_output(output: str) -> None:
        monkeypatch.setattr(core, "_run_nvidia_smi", lambda: output)

    return set_output
