"""Tests for the `GPU` data model."""

import dataclasses
import math

import pytest

import gputil


def make_gpu(memory_total: float = 1000, memory_used: float = 250) -> gputil.GPU:
    """Build a GPU positionally, in the pre-dataclass argument order."""
    return gputil.GPU(
        0,
        "GPU-0",
        0.5,
        memory_total,
        memory_used,
        memory_total - memory_used,
        "560.35.03",
        "NVIDIA GeForce RTX 4090",
        "[N/A]",
        "Enabled",
        "Disabled",
        40.0,
    )


def test_positional_arguments_keep_legacy_order() -> None:
    gpu = make_gpu()

    assert (gpu.id, gpu.uuid, gpu.load) == (0, "GPU-0", 0.5)
    assert (gpu.memoryTotal, gpu.memoryUsed, gpu.memoryFree) == (1000, 250, 750)
    assert (gpu.driver, gpu.name, gpu.serial) == (
        "560.35.03",
        "NVIDIA GeForce RTX 4090",
        "[N/A]",
    )
    assert (gpu.display_mode, gpu.display_active) == ("Enabled", "Disabled")
    assert gpu.temperature == 40.0


def test_memory_util_is_used_over_total() -> None:
    assert make_gpu(memory_total=1000, memory_used=250).memoryUtil == 0.25


@pytest.mark.parametrize("memory_total", [0, math.nan])
def test_memory_util_is_nan_without_a_known_total(memory_total: float) -> None:
    assert math.isnan(make_gpu(memory_total=memory_total).memoryUtil)


def test_is_immutable() -> None:
    gpu = make_gpu()

    with pytest.raises(dataclasses.FrozenInstanceError):
        gpu.load = 0.9  # type: ignore[misc]
