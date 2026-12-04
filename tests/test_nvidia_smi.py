"""Tests for locating, running and parsing nvidia-smi (no GPU required)."""

import math
import platform
import shutil
import subprocess
import sys
from pathlib import PureWindowsPath
from typing import Any

import pytest
from helpers import SetSmiOutput, smi_output, smi_row

import gputil
import gputil._core as core

CREATE_NO_WINDOW = 0x08000000
"""Win32 process creation flag that suppresses the console window."""


def patch_run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stdout: bytes = b"",
    returncode: int = 0,
    error: BaseException | None = None,
) -> list[tuple[list[str], dict[str, Any]]]:
    """Replace `subprocess.run`; return the recorded (command, kwargs) calls."""
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append((cmd, kwargs))
        if error is not None:
            raise error
        return subprocess.CompletedProcess(cmd, returncode, stdout)

    monkeypatch.setattr(subprocess, "run", fake)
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

    @pytest.mark.parametrize("newline", ["\n", "\r\n"])
    def test_accepts_any_line_ending(self, newline: str) -> None:
        output = newline.join([smi_row(0), smi_row(1), ""])

        assert [gpu.id for gpu in core._parse_gpus(output)] == [0, 1]

    def test_output_without_trailing_newline(self) -> None:
        """Regression (issues.md #7): the last row was dropped."""
        output = smi_output(smi_row(0), smi_row(1)).rstrip()

        assert len(core._parse_gpus(output)) == 2

    @pytest.mark.parametrize(
        "message",
        [
            "WARNING: infoROM is corrupted at gpu 0000:01:00.0",
            "No devices were found",
        ],
    )
    def test_skips_non_gpu_lines(self, message: str) -> None:
        """Regression (issues.md #7, upstream #41, #46): non-data lines crashed."""
        output = smi_output(message, smi_row(0))

        assert [gpu.id for gpu in core._parse_gpus(output)] == [0]

    def test_zero_memory_total_gives_nan_memory_util(self) -> None:
        """Regression (issues.md #8): raised ZeroDivisionError."""
        gpus = core._parse_gpus(smi_output(smi_row(mem_total="0")))

        assert math.isnan(gpus[0].memoryUtil)


class TestRunNvidiaSmi:
    def test_returns_decoded_stdout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(core, "_find_nvidia_smi", lambda: "nvidia-smi")
        calls = patch_run(monkeypatch, stdout=b"0, GPU-x\n")

        assert core._run_nvidia_smi() == "0, GPU-x\n"
        [(command, _)] = calls
        assert command == [
            "nvidia-smi",
            f"--query-gpu={core.NVIDIA_SMI_QUERY}",
            "--format=csv,noheader,nounits",
        ]

    def test_passes_timeout_and_creation_flags(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression (issues.md #6, #12): no timeout; console window on Windows."""
        calls = patch_run(monkeypatch)

        core._run_nvidia_smi()

        [(_, kwargs)] = calls
        assert kwargs["timeout"] == core.NVIDIA_SMI_TIMEOUT
        assert kwargs["creationflags"] == core.CREATION_FLAGS

    def test_creation_flags_hide_console_only_on_windows(self) -> None:
        expected = CREATE_NO_WINDOW if sys.platform == "win32" else 0

        assert expected == core.CREATION_FLAGS

    def test_undecodable_bytes_are_replaced(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression (issues.md #16): non-UTF-8 output raised."""
        patch_run(monkeypatch, stdout=b"Warnung: \xfcberhitzt\n0, GPU-x\n")

        assert core._run_nvidia_smi() == "Warnung: �berhitzt\n0, GPU-x\n"

    def test_nonzero_exit_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Upstream #26, #55: e.g. exit 9 when the driver is unreachable."""
        patch_run(monkeypatch, stdout=b"NVIDIA-SMI has failed", returncode=9)

        assert core._run_nvidia_smi() is None

    @pytest.mark.parametrize(
        "error",
        [
            FileNotFoundError("nvidia-smi"),
            PermissionError("nvidia-smi"),
            subprocess.TimeoutExpired("nvidia-smi", core.NVIDIA_SMI_TIMEOUT),
        ],
        ids=["missing", "not-executable", "timeout"],
    )
    def test_launch_failure_returns_none(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception
    ) -> None:
        patch_run(monkeypatch, error=error)

        assert core._run_nvidia_smi() is None

    def test_keyboard_interrupt_propagates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression (issues.md #5): a bare except swallowed Ctrl+C."""
        patch_run(monkeypatch, error=KeyboardInterrupt())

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
        monkeypatch.setenv("SystemDrive", "D:")

        assert PureWindowsPath(core._find_nvidia_smi()) == PureWindowsPath(
            r"D:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        )

    def test_windows_fallback_without_system_drive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression (issues.md #15): a missing SystemDrive raised KeyError."""
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        monkeypatch.setattr(shutil, "which", lambda _: None)
        monkeypatch.delenv("SystemDrive", raising=False)

        assert PureWindowsPath(core._find_nvidia_smi()) == PureWindowsPath(
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        )


class TestGetGpus:
    def test_returns_parsed_gpus(self, fake_smi: SetSmiOutput) -> None:
        fake_smi(smi_output(smi_row(0), smi_row(1)))

        assert [gpu.id for gpu in gputil.getGPUs()] == [0, 1]

    def test_failure_returns_empty_list(self, fake_smi: SetSmiOutput) -> None:
        """Upstream #62: no GPU / no driver must not raise."""
        fake_smi(None)

        assert gputil.getGPUs() == []
