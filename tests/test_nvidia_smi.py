"""Tests for locating, running and parsing nvidia-smi (no GPU required)."""

import math
import os
import platform
import shutil
from typing import Any

import pytest
from helpers import SetSmiOutput, smi_output, smi_row

import gputil
import gputil.GPUtil as core


class FakePopen:
    """Stand-in for `subprocess.Popen` returning canned output."""

    def __init__(self, stdout: bytes, returncode: int) -> None:
        self._stdout = stdout
        self.returncode = returncode

    def communicate(self) -> tuple[bytes, None]:
        """Return the canned stdout and no stderr."""
        return self._stdout, None


def patch_popen(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stdout: bytes = b"",
    returncode: int = 0,
    error: BaseException | None = None,
) -> list[list[str]]:
    """Replace `Popen` in the module; return the list of recorded commands."""
    calls: list[list[str]] = []

    def fake(cmd: list[str], **_: Any) -> FakePopen:
        calls.append(cmd)
        if error is not None:
            raise error
        return FakePopen(stdout, returncode)

    monkeypatch.setattr(core, "Popen", fake)
    return calls


class TestParseGpus:
    def test_parses_all_fields(self) -> None:
        output = smi_output(
            smi_row(0, util="25", mem_total="1000", mem_used="250", mem_free="750"),
            smi_row(1, temp="71"),
        )

        gpus = core._parse_gpus(output)

        assert [gpu.id for gpu in gpus] == [0, 1]
        gpu = gpus[0]
        assert gpu.uuid == "GPU-00000000-0000-0000-0000-000000000000"
        assert gpu.load == 0.25
        assert gpu.memoryTotal == 1000.0
        assert gpu.memoryUsed == 250.0
        assert gpu.memoryFree == 750.0
        assert gpu.memoryUtil == 0.25
        assert gpu.driver == "560.35.03"
        assert gpu.name == "NVIDIA GeForce RTX 4090"
        assert gpu.serial == "[N/A]"
        assert gpu.display_active == "Disabled"
        assert gpu.display_mode == "Enabled"
        assert gpus[1].temperature == 71.0

    def test_unsupported_utilization_is_nan(self) -> None:
        """Upstream #2: '[Not Supported]' values must not crash parsing."""
        gpus = core._parse_gpus(smi_output(smi_row(util="[Not Supported]")))

        assert math.isnan(gpus[0].load)

    def test_unavailable_memory_total_gives_nan_memory_util(self) -> None:
        gpus = core._parse_gpus(smi_output(smi_row(mem_total="[N/A]")))

        assert math.isnan(gpus[0].memoryUtil)

    def test_empty_output_gives_no_gpus(self) -> None:
        assert core._parse_gpus("") == []

    @pytest.mark.xfail(reason="issues.md #7: last row dropped without newline")
    def test_output_without_trailing_newline(self) -> None:
        output = smi_output(smi_row(0), smi_row(1)).rstrip()

        assert len(core._parse_gpus(output)) == 2

    @pytest.mark.xfail(raises=ValueError, reason="issues.md #7: non-data lines")
    def test_skips_warning_lines(self) -> None:
        output = smi_output(
            "WARNING: infoROM is corrupted at gpu 0000:01:00.0", smi_row(0)
        )

        assert [gpu.id for gpu in core._parse_gpus(output)] == [0]

    @pytest.mark.xfail(raises=ZeroDivisionError, reason="issues.md #8")
    def test_zero_memory_total_gives_nan_memory_util(self) -> None:
        gpus = core._parse_gpus(smi_output(smi_row(mem_total="0")))

        assert math.isnan(gpus[0].memoryUtil)


class TestRunNvidiaSmi:
    def test_returns_decoded_stdout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(core, "_find_nvidia_smi", lambda: "nvidia-smi")
        calls = patch_popen(monkeypatch, stdout=b"0, GPU-x\n")

        assert core._run_nvidia_smi() == "0, GPU-x\n"
        assert calls == [
            [
                "nvidia-smi",
                f"--query-gpu={core.NVIDIA_SMI_QUERY}",
                "--format=csv,noheader,nounits",
            ]
        ]

    def test_nonzero_exit_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Upstream #26, #55: e.g. exit 9 when the driver is unreachable."""
        patch_popen(monkeypatch, stdout=b"NVIDIA-SMI has failed", returncode=9)

        assert core._run_nvidia_smi() is None

    def test_missing_executable_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        patch_popen(monkeypatch, error=FileNotFoundError("nvidia-smi"))

        assert core._run_nvidia_smi() is None

    @pytest.mark.xfail(reason="issues.md #5: bare except swallows Ctrl+C")
    def test_keyboard_interrupt_propagates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        patch_popen(monkeypatch, error=KeyboardInterrupt())

        with pytest.raises(KeyboardInterrupt):
            core._run_nvidia_smi()


class TestFindNvidiaSmi:
    def test_non_windows_uses_path_lookup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Linux")

        assert core._find_nvidia_smi() == "nvidia-smi"

    def test_windows_prefers_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        monkeypatch.setattr(shutil, "which", lambda _: r"C:\bin\nvidia-smi.exe")

        assert core._find_nvidia_smi() == r"C:\bin\nvidia-smi.exe"

    def test_windows_falls_back_to_default_install(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        monkeypatch.setattr(shutil, "which", lambda _: None)
        monkeypatch.setenv("systemdrive", "D:")

        assert core._find_nvidia_smi() == (
            r"D:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        )


class TestGetGpus:
    def test_returns_parsed_gpus(self, fake_smi: SetSmiOutput) -> None:
        fake_smi(smi_output(smi_row(0), smi_row(1)))

        assert [gpu.id for gpu in gputil.getGPUs()] == [0, 1]

    def test_failure_returns_empty_list(self, fake_smi: SetSmiOutput) -> None:
        """Upstream #62: no GPU / no driver must not raise."""
        fake_smi(None)

        assert gputil.getGPUs() == []


def test_smi_output_uses_platform_line_separator() -> None:
    """The legacy parser splits on `os.linesep`; fixtures must match it."""
    assert smi_output("a") == "a" + os.linesep
