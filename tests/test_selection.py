"""Tests for GPU availability filtering and selection.

`TestOnRealGpus` runs the installed nvidia-smi; the other tests use fake output
with controlled loads and memory use.
"""

import math
import time
from typing import Any

import pytest
from helpers import SetSmiOutput, select_all, smi_output, smi_row

import gputil
import gputil._core as core

# Loads 30/10/20 % and memory use 10/30/20 %, all under the default limits.
ROWS = (
    smi_row(0, util="30", mem_used="100"),
    smi_row(1, util="10", mem_used="300"),
    smi_row(2, util="20", mem_used="200"),
)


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

    @pytest.mark.usefixtures("no_nvidia_smi")
    def test_no_gpus_returns_empty_list(self) -> None:
        assert gputil.getAvailable() == []

    def test_rejects_unknown_order(self) -> None:
        with pytest.raises(ValueError, match="order"):
            gputil.getAvailable(order="memroy")  # type: ignore[arg-type]


class TestGetFirstAvailable:
    def test_rejects_non_positive_attempts(self) -> None:
        with pytest.raises(ValueError, match="attempts"):
            gputil.getFirstAvailable(attempts=0)


class TestOnRealGpus:
    def test_lenient_limits_select_every_gpu(self, real_gpus: list[gputil.GPU]) -> None:
        assert select_all() == [gpu.id for gpu in real_gpus]

    def test_excluded_uuid_is_skipped(self, real_gpus: list[gputil.GPU]) -> None:
        excluded = real_gpus[0].uuid

        assert select_all(excludeUUID=[excluded]) == [gpu.id for gpu in real_gpus[1:]]

    def test_get_first_available_honours_order(
        self, real_gpus: list[gputil.GPU]
    ) -> None:
        first = gputil.getFirstAvailable(
            order="last", maxLoad=math.inf, maxMemory=math.inf, includeNan=True
        )

        assert first == [real_gpus[-1].id]

    @pytest.mark.usefixtures("real_gpus")
    @pytest.mark.parametrize(
        "requirement",
        [{"maxLoad": 0}, {"maxMemory": 0}, {"memoryFree": math.inf}],
        ids=["load", "memory", "memory-free"],
    )
    def test_unmet_requirement_raises(self, requirement: dict[str, Any]) -> None:
        with pytest.raises(RuntimeError, match="after 1 attempts"):
            gputil.getFirstAvailable(**requirement)

    @pytest.mark.usefixtures("real_gpus")
    def test_retries_with_interval_then_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(time, "sleep", sleeps.append)

        with pytest.raises(RuntimeError, match="after 3 attempts"):
            gputil.getFirstAvailable(maxLoad=0, attempts=3, interval=5)
        assert sleeps == [5, 5]

    def test_verbose_reports_progress(
        self, real_gpus: list[gputil.GPU], capsys: pytest.CaptureFixture[str]
    ) -> None:
        gputil.getFirstAvailable(
            maxLoad=math.inf, maxMemory=math.inf, includeNan=True, verbose=True
        )

        assert capsys.readouterr().out == (
            "Attempting (1/1) to locate available GPU.\n"
            f"GPU [{real_gpus[0].id}] located!\n"
        )
