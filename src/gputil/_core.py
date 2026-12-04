"""Query NVIDIA GPU status via nvidia-smi and select available GPUs."""

import csv
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, NotRequired, TypedDict, get_args

# --- Data model --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GPU:
    """Status of one GPU as reported by nvidia-smi.

    Numeric fields are NaN when nvidia-smi reports them as unavailable
    (e.g. "[N/A]" or "[Not Supported]"). Memory values are in MiB.
    """

    id: int
    """Zero-based index of the GPU; can change at each boot."""
    uuid: str
    """Globally unique, immutable identifier of the GPU."""
    load: float
    """Fraction (0-1) of the last sample period a kernel was running."""
    memoryTotal: float
    memoryUsed: float
    memoryFree: float
    driver: str
    """Installed NVIDIA display driver version."""
    name: str
    """Official product name."""
    serial: str
    """Board serial number ("[N/A]" on most consumer GPUs)."""
    display_mode: str
    """Whether a physical display is connected ("Enabled"/"Disabled")."""
    display_active: str
    """Whether a display is initialized on the GPU ("Enabled"/"Disabled")."""
    temperature: float
    """Core temperature in degrees Celsius."""

    @property
    def memoryUtil(self) -> float:
        """Fraction (0-1) of memory in use; NaN if the total is 0 or unknown."""
        if not self.memoryTotal:
            return math.nan
        return self.memoryUsed / self.memoryTotal


# --- nvidia-smi --------------------------------------------------------------

NVIDIA_SMI_FIELDS = (
    "index",
    "uuid",
    "utilization.gpu",
    "memory.total",
    "memory.used",
    "memory.free",
    "driver_version",
    "name",
    "gpu_serial",
    "display_active",
    "display_mode",
    "temperature.gpu",
)
NVIDIA_SMI_QUERY = ",".join(NVIDIA_SMI_FIELDS)
NVIDIA_SMI_TIMEOUT = 10.0
"""Seconds to wait for nvidia-smi before treating it as failed."""

# Stop nvidia-smi from flashing a console window in Windows GUI apps.
if sys.platform == "win32":
    CREATION_FLAGS = subprocess.CREATE_NO_WINDOW
else:
    CREATION_FLAGS = 0


def getGPUs(cudaVisible: bool = False) -> list[GPU]:
    """Return a `GPU` for each device reported by nvidia-smi.

    Returns an empty list if nvidia-smi is missing or fails.

    Args:
        cudaVisible: Only return the GPUs visible to CUDA under
            `CUDA_VISIBLE_DEVICES`, in CUDA's order, with `id` set to the CUDA
            device ordinal (e.g. for `torch.device(f"cuda:{gpu.id}")`).
    """
    output = _run_nvidia_smi()
    if output is None:
        return []
    gpus = _parse_gpus(output)
    return _cuda_visible_gpus(gpus) if cudaVisible else gpus


def _run_nvidia_smi() -> str | None:
    """Run the nvidia-smi GPU query; return its stdout, or None on failure."""
    command = [
        _find_nvidia_smi(),
        f"--query-gpu={NVIDIA_SMI_QUERY}",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            timeout=NVIDIA_SMI_TIMEOUT,
            creationflags=CREATION_FLAGS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    # Undecodable bytes only occur in non-GPU lines, which parsing skips.
    return result.stdout.decode("utf-8", errors="replace")


def _find_nvidia_smi() -> str:
    """Return the nvidia-smi command, with a Windows default-install fallback."""
    if platform.system() != "Windows":
        return "nvidia-smi"
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        return nvidia_smi
    # The separator makes the path absolute; os.path.join("C:", ...) would be
    # relative to the current directory on drive C.
    drive_root = os.environ.get("SystemDrive", "C:") + os.sep
    return os.path.join(
        drive_root, "Program Files", "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"
    )


def _parse_gpus(output: str) -> list[GPU]:
    """Parse nvidia-smi CSV output (no header, no units) into `GPU` objects.

    Lines that are not complete GPU rows (e.g. warnings) are skipped.
    """
    rows = csv.reader(output.splitlines(), skipinitialspace=True)
    return [_parse_gpu_row(row) for row in rows if _is_gpu_row(row)]


def _is_gpu_row(row: list[str]) -> bool:
    """Return whether a CSV row has every queried field and a numeric index."""
    return len(row) == len(NVIDIA_SMI_FIELDS) and row[0].isdigit()


def _parse_gpu_row(row: list[str]) -> GPU:
    """Build a `GPU` from one row whose fields follow `NVIDIA_SMI_FIELDS`."""
    (
        index,
        uuid,
        utilization,
        memory_total,
        memory_used,
        memory_free,
        driver,
        name,
        serial,
        display_active,
        display_mode,
        temperature,
    ) = row
    return GPU(
        id=int(index),
        uuid=uuid,
        load=_parse_float(utilization) / 100,
        memoryTotal=_parse_float(memory_total),
        memoryUsed=_parse_float(memory_used),
        memoryFree=_parse_float(memory_free),
        driver=driver,
        name=name,
        serial=serial,
        display_mode=display_mode,
        display_active=display_active,
        temperature=_parse_float(temperature),
    )


def _parse_float(text: str) -> float:
    """Convert an nvidia-smi value to float; NaN for e.g. "[N/A]"."""
    try:
        return float(text)
    except ValueError:
        return math.nan


# --- CUDA visibility ---------------------------------------------------------

CUDA_ORDER_WARNING = (
    "CUDA_DEVICE_ORDER is not 'PCI_BUS_ID', so CUDA may number these differing "
    "GPUs fastest-first rather than in nvidia-smi order. Set "
    "CUDA_DEVICE_ORDER=PCI_BUS_ID for IDs that match CUDA."
)


def _cuda_visible_gpus(gpus: list[GPU]) -> list[GPU]:
    """Apply `CUDA_VISIBLE_DEVICES`; warn if CUDA may order GPUs differently."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if _may_misorder(gpus, visible, os.environ.get("CUDA_DEVICE_ORDER")):
        warnings.warn(CUDA_ORDER_WARNING, stacklevel=3)
    return _apply_cuda_visible_devices(gpus, visible)


def _apply_cuda_visible_devices(gpus: list[GPU], visible: str | None) -> list[GPU]:
    """Return the GPUs CUDA would see, with `id` set to the CUDA ordinal.

    Follows CUDA: devices are numbered in list order, and the first invalid
    entry (unknown index, unknown or ambiguous UUID, MIG device or duplicate)
    hides itself and every later entry. `None` (unset) shows every GPU.
    """
    if visible is None:
        return gpus
    selected: list[GPU] = []
    for entry in visible.split(","):
        gpu = _match_cuda_device(gpus, entry.strip())
        if gpu is None or gpu in selected:
            break
        selected.append(gpu)
    return [replace(gpu, id=ordinal) for ordinal, gpu in enumerate(selected)]


def _match_cuda_device(gpus: list[GPU], entry: str) -> GPU | None:
    """Return the GPU an entry names by index or by a unique UUID prefix."""
    if entry.isdigit():
        matches = [gpu for gpu in gpus if gpu.id == int(entry)]
    elif entry.startswith("GPU-"):
        matches = [gpu for gpu in gpus if gpu.uuid.startswith(entry)]
    else:
        return None
    return matches[0] if len(matches) == 1 else None


def _may_misorder(
    gpus: list[GPU], visible: str | None, device_order: str | None
) -> bool:
    """Return whether CUDA ordinals may differ from nvidia-smi's PCI bus order.

    CUDA numbers devices fastest-first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
    That only matters when the GPUs differ and are referenced by index (or
    `CUDA_VISIBLE_DEVICES` is unset); UUID entries are unambiguous.
    """
    if device_order == "PCI_BUS_ID" or len({gpu.name for gpu in gpus}) < 2:
        return False
    if visible is None:
        return True
    return any(entry.strip().isdigit() for entry in visible.split(","))


# --- Selection ---------------------------------------------------------------

Order = Literal["first", "last", "random", "load", "memory"]
"""How `getAvailable` ranks available GPUs."""
ORDERS: tuple[Order, ...] = get_args(Order)

SORT_KEYS: dict[Order, Callable[[GPU], float]] = {
    "first": lambda gpu: gpu.id,
    "last": lambda gpu: -gpu.id,
    "load": lambda gpu: _nan_last(gpu.load),
    "memory": lambda gpu: _nan_last(gpu.memoryUtil),
}


def getFirstAvailable(
    order: Order = "first",
    maxLoad: float = 0.5,
    maxMemory: float = 0.5,
    attempts: int = 1,
    interval: float = 900,
    verbose: bool = False,
    includeNan: bool = False,
    excludeID: Collection[int] = (),
    excludeUUID: Collection[str] = (),
    memoryFree: float = 0,
    cudaVisible: bool = False,
) -> list[int]:
    """Return a one-element list with the ID of the best available GPU.

    Polls up to `attempts` times, sleeping `interval` seconds between polls.
    The other arguments are as for `getAvailable`.

    Raises:
        ValueError: If `attempts` is less than 1 or `order` is invalid.
        RuntimeError: If no GPU became available.
    """
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    for attempt in range(1, attempts + 1):
        if verbose:
            print(f"Attempting ({attempt}/{attempts}) to locate available GPU.")
        available = getAvailable(
            order=order,
            limit=1,
            maxLoad=maxLoad,
            maxMemory=maxMemory,
            memoryFree=memoryFree,
            includeNan=includeNan,
            excludeID=excludeID,
            excludeUUID=excludeUUID,
            cudaVisible=cudaVisible,
        )
        if available:
            if verbose:
                print(f"GPU {available} located!")
            return available
        if attempt < attempts:
            time.sleep(interval)
    raise RuntimeError(
        f"Could not find an available GPU after {attempts} attempts "
        f"with {interval} seconds interval."
    )


def getAvailable(
    order: Order = "first",
    limit: float = 1,
    maxLoad: float = 0.5,
    maxMemory: float = 0.5,
    memoryFree: float = 0,
    includeNan: bool = False,
    excludeID: Collection[int] = (),
    excludeUUID: Collection[str] = (),
    cudaVisible: bool = False,
) -> list[int]:
    """Return the IDs of available GPUs, ranked by `order`.

    Args:
        order: "first" (lowest ID), "last" (highest ID), "random", "load"
            (lowest load first) or "memory" (lowest memory use first).
        limit: Maximum number of IDs to return; may be `math.inf`.
        maxLoad: See `getAvailability`.
        maxMemory: See `getAvailability`.
        memoryFree: See `getAvailability`.
        includeNan: See `getAvailability`.
        excludeID: See `getAvailability`.
        excludeUUID: See `getAvailability`.
        cudaVisible: Only consider GPUs visible to CUDA and return CUDA
            device ordinals; see `getGPUs`.

    Raises:
        ValueError: If `order` is not one of `ORDERS`.
    """
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
    gpus = getGPUs(cudaVisible=cudaVisible)
    availability = getAvailability(
        gpus,
        maxLoad=maxLoad,
        maxMemory=maxMemory,
        memoryFree=memoryFree,
        includeNan=includeNan,
        excludeID=excludeID,
        excludeUUID=excludeUUID,
    )
    available = [gpu for gpu, ok in zip(gpus, availability, strict=True) if ok]
    ranked = _rank(available, order)
    return [gpu.id for gpu in ranked[: int(min(limit, len(ranked)))]]


def getAvailability(
    GPUs: Iterable[GPU],
    maxLoad: float = 0.5,
    maxMemory: float = 0.5,
    memoryFree: float = 0,
    includeNan: bool = False,
    excludeID: Collection[int] = (),
    excludeUUID: Collection[str] = (),
) -> list[int]:
    """Return 1 for each available GPU and 0 for each unavailable one.

    Args:
        GPUs: GPUs to check, e.g. from `getGPUs`.
        maxLoad: Load (0-1) must be below this.
        maxMemory: Memory use (0-1) must be below this.
        memoryFree: Free memory in MiB must be at least this.
        includeNan: Treat an unknown (NaN) load or memory use as acceptable.
        excludeID: IDs of GPUs never considered available.
        excludeUUID: UUIDs of GPUs never considered available.
    """
    return [
        int(
            gpu.memoryFree >= memoryFree
            and _within(gpu.load, maxLoad, includeNan)
            and _within(gpu.memoryUtil, maxMemory, includeNan)
            and gpu.id not in excludeID
            and gpu.uuid not in excludeUUID
        )
        for gpu in GPUs
    ]


def _rank(gpus: list[GPU], order: Order) -> list[GPU]:
    """Return `gpus` sorted according to `order`."""
    if order == "random":
        return random.sample(gpus, len(gpus))
    return sorted(gpus, key=SORT_KEYS[order])


def _within(value: float, limit: float, include_nan: bool) -> bool:
    """Return whether `value` is below `limit` (or NaN, if allowed)."""
    return value < limit or (include_nan and math.isnan(value))


def _nan_last(value: float) -> float:
    """Sort key that puts NaN after every number."""
    return math.inf if math.isnan(value) else value


# --- Display -----------------------------------------------------------------


class AttrSpec(TypedDict):
    """One `showUtilization` column: a `GPU` attribute and how to show it."""

    attr: str
    """Name of the `GPU` attribute to show."""
    name: str
    """Column title."""
    suffix: NotRequired[str]
    """Appended to each value, e.g. "%"."""
    precision: NotRequired[int]
    """Digits after the decimal point for float values."""
    transform: NotRequired[Callable[[Any], object]]
    """Applied to the attribute value before formatting."""


def _percent(fraction: float) -> float:
    """Convert a 0-1 fraction to a percentage."""
    return fraction * 100


DEFAULT_ATTRS: tuple[tuple[AttrSpec, ...], ...] = (
    (
        {"attr": "id", "name": "ID"},
        {
            "attr": "load",
            "name": "GPU",
            "suffix": "%",
            "transform": _percent,
            "precision": 0,
        },
        {
            "attr": "memoryUtil",
            "name": "MEM",
            "suffix": "%",
            "transform": _percent,
            "precision": 0,
        },
    ),
)
"""Columns shown by `showUtilization()`."""

ALL_ATTRS: tuple[tuple[AttrSpec, ...], ...] = (
    (
        {"attr": "id", "name": "ID"},
        {"attr": "name", "name": "Name"},
        {"attr": "serial", "name": "Serial"},
        {"attr": "uuid", "name": "UUID"},
    ),
    (
        {"attr": "temperature", "name": "GPU temp.", "suffix": "C", "precision": 0},
        {
            "attr": "load",
            "name": "GPU util.",
            "suffix": "%",
            "transform": _percent,
            "precision": 0,
        },
        {
            "attr": "memoryUtil",
            "name": "Memory util.",
            "suffix": "%",
            "transform": _percent,
            "precision": 0,
        },
    ),
    (
        {"attr": "memoryTotal", "name": "Memory total", "suffix": "MB", "precision": 0},
        {"attr": "memoryUsed", "name": "Memory used", "suffix": "MB", "precision": 0},
        {"attr": "memoryFree", "name": "Memory free", "suffix": "MB", "precision": 0},
    ),
    (
        {"attr": "display_mode", "name": "Display mode"},
        {"attr": "display_active", "name": "Display active"},
    ),
)
"""Columns shown by `showUtilization(all=True)`."""


def showUtilization(
    all: bool = False,
    attrList: Sequence[Sequence[AttrSpec]] | None = None,
    cudaVisible: bool = False,
) -> None:
    """Print a table of GPU status.

    Args:
        all: Show every attribute (`ALL_ATTRS`); overrides `attrList`.
        attrList: Groups of columns to show; defaults to `DEFAULT_ATTRS`.
        cudaVisible: Number and filter GPUs as CUDA does; see `getGPUs`.
    """
    if all:
        attrList = ALL_ATTRS
    elif attrList is None:
        attrList = DEFAULT_ATTRS
    for line in _format_table(getGPUs(cudaVisible=cudaVisible), attrList):
        print(line)


def _format_table(
    gpus: Sequence[GPU], attr_groups: Sequence[Sequence[AttrSpec]]
) -> list[str]:
    """Return the header, a separator and one row per GPU."""
    header = ""
    rows = [""] * len(gpus)
    for group in attr_groups:
        for spec in group:
            title, cells = _format_column(gpus, spec)
            header += f"| {title} "
            rows = [f"{row}| {cell} " for row, cell in zip(rows, cells, strict=True)]
        header += "|"
        rows = [f"{row}|" for row in rows]
    return [header, "-" * len(header), *rows]


def _format_column(gpus: Sequence[GPU], spec: AttrSpec) -> tuple[str, list[str]]:
    """Return the padded title and cells of one column.

    Numbers are right-aligned and strings left-aligned; the suffix follows the
    padding.
    """
    suffix = str(spec.get("suffix", ""))
    precision = f".{spec['precision']}" if "precision" in spec else ""
    transform = spec.get("transform", _identity)
    values = [transform(getattr(gpu, spec["attr"])) for gpu in gpus]
    texts = [_format_value(value, precision, spec["name"]) for value in values]
    width = max([len(spec["name"]), *(len(text) + len(suffix) for text in texts)])
    value_width = width - len(suffix)
    cells = [
        (text.ljust if isinstance(value, str) else text.rjust)(value_width) + suffix
        for text, value in zip(texts, values, strict=True)
    ]
    return spec["name"].ljust(width), cells


def _format_value(value: object, precision: str, title: str) -> str:
    """Format a float, int or str cell value without padding."""
    if isinstance(value, float):
        return f"{value:{precision}f}"
    if isinstance(value, int):
        return f"{value:d}"
    if isinstance(value, str):
        return value
    raise TypeError(f"Unhandled object type ({type(value)}) for attribute '{title}'")


def _identity(value: object) -> object:
    """Return `value` unchanged."""
    return value
