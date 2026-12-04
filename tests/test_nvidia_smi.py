"""Tests for locating, running and parsing nvidia-smi.

Tests using `real_gpus` run the installed nvidia-smi and are skipped without it.
"""

import math
import platform
import shutil
from pathlib import PureWindowsPath

import pytest
from helpers import query_smi, smi_output, smi_row

import gputil
import gputil._core as core

STATIC_TEXT_FIELDS = {
    "index": "id",
    "uuid": "uuid",
    "driver_version": "driver",
    "name": "name",
    "gpu_serial": "serial",
    "display_mode": "display_mode",
    "display_active": "display_active",
}
"""nvidia-smi fields that stay fixed during a test run, and their `GPU` attrs."""


def in_range_or_nan(value: float, low: float, high: float) -> bool:
    """Return whether `value` is NaN or lies within [low, high]."""
    return math.isnan(value) or low <= value <= high


class TestGetGpus:
    @pytest.mark.parametrize(("field", "attr"), STATIC_TEXT_FIELDS.items())
    def test_static_fields_match_nvidia_smi(
        self, real_gpus: list[gputil.GPU], field: str, attr: str
    ) -> None:
        assert [str(getattr(gpu, attr)) for gpu in real_gpus] == query_smi(field)

    def test_memory_total_matches_nvidia_smi(self, real_gpus: list[gputil.GPU]) -> None:
        expected = [core._parse_float(value) for value in query_smi("memory.total")]

        assert [gpu.memoryTotal for gpu in real_gpus] == pytest.approx(
            expected, nan_ok=True
        )

    def test_dynamic_fields_are_in_range(self, real_gpus: list[gputil.GPU]) -> None:
        for gpu in real_gpus:
            assert in_range_or_nan(gpu.load, 0, 1)
            assert in_range_or_nan(gpu.memoryUtil, 0, 1)
            assert in_range_or_nan(gpu.memoryUsed, 0, gpu.memoryTotal)
            assert in_range_or_nan(gpu.memoryFree, 0, gpu.memoryTotal)
            assert in_range_or_nan(gpu.temperature, 0, 150)

    @pytest.mark.usefixtures("no_nvidia_smi")
    def test_missing_nvidia_smi_returns_empty_list(self) -> None:
        assert gputil.getGPUs() == []


class TestRunNvidiaSmi:
    @pytest.mark.usefixtures("real_gpus")
    def test_failed_query_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """nvidia-smi exits non-zero when asked for an unknown field."""
        monkeypatch.setattr(core, "NVIDIA_SMI_QUERY", "not_a_field")

        assert core._run_nvidia_smi() is None

    @pytest.mark.usefixtures("no_nvidia_smi")
    def test_missing_executable_returns_none(self) -> None:
        assert core._run_nvidia_smi() is None


class TestParseGpus:
    def test_skips_non_gpu_lines(self, real_gpus: list[gputil.GPU]) -> None:
        output = core._run_nvidia_smi()
        assert output is not None
        noisy = f"WARNING: infoROM is corrupted at gpu 0000:01:00.0\n{output}"

        parsed = core._parse_gpus(noisy)

        assert [gpu.uuid for gpu in parsed] == [gpu.uuid for gpu in real_gpus]

    def test_unsupported_values_are_nan(self) -> None:
        output = smi_output(smi_row(util="[Not Supported]", temp="[N/A]"))

        [gpu] = core._parse_gpus(output)

        assert math.isnan(gpu.load)
        assert math.isnan(gpu.temperature)


class TestFindNvidiaSmi:
    def test_windows_falls_back_to_default_install(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        monkeypatch.setattr(shutil, "which", lambda _: None)
        monkeypatch.setenv("SystemDrive", "D:")

        assert PureWindowsPath(core._find_nvidia_smi()) == PureWindowsPath(
            r"D:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        )
