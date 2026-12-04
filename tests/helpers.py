"""Builders for fake nvidia-smi query output, so tests need no GPU."""

import os
from collections.abc import Callable

type SetSmiOutput = Callable[[str | None], None]
"""Signature of the `fake_smi` fixture."""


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
    """Return one CSV row in the field order of `NVIDIA_SMI_QUERY`."""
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
