"""Tests for GPU availability filtering and selection (no GPU required)."""

import math
import time

import pytest
from helpers import SetSmiOutput, smi_output, smi_row

import gputil
import gputil._core as core

# Loads 30/10/20 % and memory use 10/30/20 %, all under the default limits.
ROWS = (
    smi_row(0, util="30", mem_used="100"),
    smi_row(1, util="10", mem_used="300"),
    smi_row(2, util="20", mem_used="200"),
)
BUSY_ROW = smi_row(0, util="90")


def parse(*rows: str) -> list[gputil.GPU]:
    """Build `GPU` objects from fake nvidia-smi rows."""
    return core._parse_gpus(smi_output(*rows))


class TestGetAvailability:
    def test_flags_gpus_within_load_and_memory_limits(self) -> None:
        gpus = parse(
            smi_row(0, util="10", mem_used="100"),
            smi_row(1, util="60", mem_used="100"),
            smi_row(2, util="10", mem_used="600"),
        )

        assert gputil.getAvailability(gpus) == [1, 0, 0]

    def test_limits_are_exclusive(self) -> None:
        gpus = parse(smi_row(util="50"), smi_row(mem_used="500"))

        assert gputil.getAvailability(gpus) == [0, 0]

    def test_requires_minimum_free_memory(self) -> None:
        gpus = parse(smi_row(mem_free="500"))

        assert gputil.getAvailability(gpus, memoryFree=500) == [1]
        assert gputil.getAvailability(gpus, memoryFree=501) == [0]

    def test_excludes_by_id_and_uuid(self) -> None:
        gpus = parse(*ROWS)

        availability = gputil.getAvailability(
            gpus, excludeID=[0], excludeUUID=[gpus[2].uuid]
        )

        assert availability == [0, 1, 0]

    def test_nan_metrics_need_include_nan(self) -> None:
        gpus = parse(smi_row(util="[Not Supported]"))

        assert gputil.getAvailability(gpus) == [0]
        assert gputil.getAvailability(gpus, includeNan=True) == [1]


class TestGetAvailable:
    @pytest.mark.parametrize(
        ("order", "expected"),
        [
            ("first", [0, 1, 2]),
            ("last", [2, 1, 0]),
            ("load", [1, 2, 0]),
            ("memory", [0, 2, 1]),
        ],
    )
    def test_orders_available_gpus(
        self, fake_smi: SetSmiOutput, order: gputil.Order, expected: list[int]
    ) -> None:
        fake_smi(smi_output(*ROWS))

        assert gputil.getAvailable(order=order, limit=3) == expected

    def test_random_order_returns_every_gpu(self, fake_smi: SetSmiOutput) -> None:
        fake_smi(smi_output(*ROWS))

        assert sorted(gputil.getAvailable(order="random", limit=3)) == [0, 1, 2]

    def test_limit_defaults_to_one(self, fake_smi: SetSmiOutput) -> None:
        fake_smi(smi_output(*ROWS))

        assert gputil.getAvailable() == [0]

    def test_infinite_limit_returns_every_available_gpu(
        self, fake_smi: SetSmiOutput
    ) -> None:
        fake_smi(smi_output(*ROWS))

        assert gputil.getAvailable(limit=math.inf) == [0, 1, 2]

    def test_skips_unavailable_gpus(self, fake_smi: SetSmiOutput) -> None:
        fake_smi(smi_output(BUSY_ROW, smi_row(1)))

        assert gputil.getAvailable(limit=2) == [1]

    def test_no_gpus_returns_empty_list(self, fake_smi: SetSmiOutput) -> None:
        fake_smi(None)

        assert gputil.getAvailable() == []

    def test_rejects_unknown_order(self, fake_smi: SetSmiOutput) -> None:
        """Regression (issues.md #10): typos were silently ignored."""
        fake_smi(smi_output(*ROWS))

        with pytest.raises(ValueError, match="order"):
            gputil.getAvailable(order="memroy")  # type: ignore[arg-type]


class TestGetFirstAvailable:
    def test_returns_first_available_id(self, fake_smi: SetSmiOutput) -> None:
        fake_smi(smi_output(BUSY_ROW, smi_row(1)))

        assert gputil.getFirstAvailable() == [1]

    def test_retries_then_raises(
        self, fake_smi: SetSmiOutput, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_smi(smi_output(BUSY_ROW))
        sleeps: list[float] = []
        monkeypatch.setattr(time, "sleep", sleeps.append)

        with pytest.raises(RuntimeError, match="after 3 attempts"):
            gputil.getFirstAvailable(attempts=3, interval=5)
        assert sleeps == [5, 5]

    def test_verbose_reports_progress(
        self, fake_smi: SetSmiOutput, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fake_smi(smi_output(smi_row(0)))

        gputil.getFirstAvailable(verbose=True)

        assert capsys.readouterr().out == (
            "Attempting (1/1) to locate available GPU.\nGPU [0] located!\n"
        )

    def test_rejects_non_positive_attempts(self, fake_smi: SetSmiOutput) -> None:
        """Regression (issues.md #4): raised UnboundLocalError."""
        fake_smi(smi_output(smi_row(0)))

        with pytest.raises(ValueError, match="attempts"):
            gputil.getFirstAvailable(attempts=0)

    def test_accepts_memory_free(self, fake_smi: SetSmiOutput) -> None:
        """Regression (issues.md #9): memoryFree was not supported."""
        fake_smi(smi_output(smi_row(0, mem_free="400"), smi_row(1)))

        assert gputil.getFirstAvailable(memoryFree=500) == [1]
