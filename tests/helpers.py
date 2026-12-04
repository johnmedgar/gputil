"""Helpers for querying the real nvidia-smi and building fake query output."""

import math
import os
import subprocess
from collections.abc import Callable
from typing import Any

import gputil

type SetSmiOutput = Callable[[str], None]
"""Signature of the `fake_smi` fixture."""


def query_smi(field: str) -> list[str]:
    """Return one value per GPU for `field`, queried from the real nvidia-smi.

    Runs nvidia-smi directly, independently of gputil, as a reference.
    """
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout.splitlines()


def select_all(**kwargs: Any) -> list[int]:
    """Call `getAvailable` with no limit and thresholds every GPU meets."""
    return gputil.getAvailable(
        limit=math.inf,
        maxLoad=math.inf,
        maxMemory=math.inf,
        includeNan=True,
        **kwargs,
    )


def smi_output(*rows: str) -> str:
    """Join rows as nvidia-smi prints them: one per line, trailing newline."""
    return "".join(row + os.linesep for row in rows)


def smi_row(
    index: int = 0,
    *,
    util: str = "0",
    mem_total: str = "1000",
    mem_used: str = "0",
    mem_free: str = "1000",
    temp: str = "40",
    name: str = "NVIDIA GeForce RTX 4090",
) -> str:
    """Return one fake CSV row in the field order of `NVIDIA_SMI_QUERY`."""
    return ", ".join(
        [
            str(index),
            f"GPU-{index:08d}-0000-0000-0000-000000000000",
            util,
            mem_total,
            mem_used,
            mem_free,
            "560.35.03",
            name,
            "[N/A]",
            "Disabled",
            "Enabled",
            temp,
        ]
    )
