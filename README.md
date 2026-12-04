# `gputil` | GPU monitoring utility
[![CI](https://github.com/johnmedgar/gputil/actions/workflows/ci.yml/badge.svg)](https://github.com/johnmedgar/gputil/actions/workflows/ci.yml)

`gputil` reports the status of NVIDIA GPUs using `nvidia-smi` and picks available
GPUs by load and memory use. It was written with deep-learning GPU selection in
mind, but nothing in it is framework-specific.

This is a modernized fork of [GPUtil](https://github.com/anderskm/gputil) by
Anders Krogh Mortensen. See [Changes from upstream GPUtil](#changes-from-upstream-gputil)
if you are migrating existing code.

**Contents**

1. [Requirements](#requirements)
1. [Installation](#installation)
1. [Quick start](#quick-start)
1. [API](#api)
1. [Matching CUDA device IDs](#matching-cuda-device-ids)
1. [Examples](#examples)
1. [Changes from upstream GPUtil](#changes-from-upstream-gputil)
1. [Development](#development)
1. [License](#license)

## Requirements

- Python 3.12 or newer. No third-party dependencies.
- An NVIDIA GPU and driver. `nvidia-smi` ships with the driver; it must be on
  `PATH`, or on Windows in `%SystemDrive%\Program Files\NVIDIA Corporation\NVSMI`.
- Linux or Windows.

## Installation

This fork is not published on PyPI (the `gputil` name there is the unmaintained
upstream package). Install a tagged release from Git with
[uv](https://docs.astral.sh/uv/):

```shell
uv add "gputil @ git+https://github.com/johnmedgar/gputil@v2.0.0"
```

To upgrade, replace `v2.0.0` with a later release tag.

## Quick start

```python
import gputil

gputil.showUtilization()
```

```
| ID | GPU | MEM |
------------------
|  0 |  3% |  5% |
|  1 | 97% | 85% |
```

`GPU` is the load and `MEM` the fraction of memory in use. To pick a GPU:

```python
device_ids = gputil.getAvailable()  # e.g. [0]; [] if none is available
```

## API

All functions are imported from the `gputil` package. GPU IDs are the indices
`nvidia-smi` uses (PCI bus order), unless `cudaVisible=True` is passed (see
[Matching CUDA device IDs](#matching-cuda-device-ids)).

If `nvidia-smi` is missing, fails or does not answer within 10 seconds, the
functions behave as if there were no GPUs.

### `getAvailable`

```python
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
) -> list[int]: ...
```

Returns the IDs of available GPUs (see [`getAvailability`](#getavailability)),
best first, at most `limit` of them (`math.inf` for all).

`order` ranks the available GPUs:

| `order` | Ranking |
|---|---|
| `"first"` | Lowest ID first (default) |
| `"last"` | Highest ID first |
| `"random"` | Random |
| `"load"` | Lowest load first |
| `"memory"` | Lowest memory use first |

Raises `ValueError` for any other `order`.

### `getFirstAvailable`

```python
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
) -> list[int]: ...
```

Returns a one-element list with the best available GPU, checking up to
`attempts` times and sleeping `interval` seconds between checks. `verbose`
prints each attempt. The other arguments are as for `getAvailable`.

Raises `RuntimeError` if no GPU became available and `ValueError` if
`attempts` is less than 1 or `order` is invalid.

### `getAvailability`

```python
def getAvailability(
    GPUs: Iterable[GPU],
    maxLoad: float = 0.5,
    maxMemory: float = 0.5,
    memoryFree: float = 0,
    includeNan: bool = False,
    excludeID: Collection[int] = (),
    excludeUUID: Collection[str] = (),
) -> list[int]: ...
```

Returns `1` for each GPU in `GPUs` that is available and `0` otherwise. A GPU is
available when all of these hold:

- its load is below `maxLoad` (0-1);
- its memory use is below `maxMemory` (0-1);
- it has at least `memoryFree` MiB of free memory;
- its ID is not in `excludeID` and its UUID is not in `excludeUUID`.

`nvidia-smi` reports some values as unsupported on some GPUs; these become NaN.
With `includeNan=True` a NaN load or memory use counts as within its limit.

### `getGPUs`

```python
def getGPUs(cudaVisible: bool = False) -> list[GPU]: ...
```

Returns the status of every GPU.

### `GPU`

An immutable record of one GPU's status. Numeric values are NaN when `nvidia-smi`
cannot report them; memory is in MiB.

| Attribute | Description |
|---|---|
| `id` | Index of the GPU (may change between boots) |
| `uuid` | Globally unique, immutable identifier |
| `load` | Fraction (0-1) of the last sample period in which a kernel was running |
| `memoryUtil` | Fraction (0-1) of memory in use: `memoryUsed / memoryTotal` |
| `memoryTotal`, `memoryUsed`, `memoryFree` | Memory in MiB |
| `temperature` | Core temperature in °C |
| `driver` | NVIDIA driver version |
| `name` | Product name |
| `serial` | Board serial number (`[N/A]` on most consumer GPUs) |
| `display_mode` | Whether a physical display is connected (`Enabled`/`Disabled`) |
| `display_active` | Whether a display is initialized on the GPU (`Enabled`/`Disabled`) |

### `showUtilization`

```python
def showUtilization(
    all: bool = False,
    attrList: Sequence[Sequence[AttrSpec]] | None = None,
    cudaVisible: bool = False,
) -> None: ...
```

Prints a table of GPU status: ID, load and memory use by default, or every
attribute with `all=True`. `attrList` chooses the columns: a list of groups,
each a list of column specs (`gputil.AttrSpec`). Groups are separated by `||`.

| Key | Required | Meaning |
|---|---|---|
| `attr` | Yes | `GPU` attribute to show |
| `name` | Yes | Column title |
| `suffix` | No | Text after each value, e.g. `"%"` |
| `precision` | No | Digits after the decimal point for floats |
| `transform` | No | Function applied to the value first |

```python
gputil.showUtilization(
    attrList=[
        [
            {"attr": "id", "name": "ID"},
            {"attr": "name", "name": "Name"},
            {"attr": "memoryFree", "name": "Free", "suffix": " MiB", "precision": 0},
            {"attr": "temperature", "name": "Temp", "suffix": " C", "precision": 0},
        ]
    ]
)
```

```
| ID | Name                    | Free      | Temp |
---------------------------------------------------
|  0 | NVIDIA GeForce RTX 4090 | 23336 MiB | 40 C |
|  1 | NVIDIA GeForce RTX 4090 |  3674 MiB | 40 C |
```

## Matching CUDA device IDs

`nvidia-smi` numbers GPUs in PCI bus order. CUDA (and so PyTorch, TensorFlow,
JAX, ...) may not:

- By default, CUDA numbers GPUs fastest first. Set
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` (before your framework initializes CUDA) to use
  PCI bus order, like `nvidia-smi`.
- `CUDA_VISIBLE_DEVICES` hides GPUs and renumbers the rest from 0.

Pass `cudaVisible=True` to see GPUs the way CUDA does: only GPUs listed in
`CUDA_VISIBLE_DEVICES` (all if it is unset), in its order, with `id` set to the
CUDA device number. IDs returned by `getAvailable` can then be passed straight to
your framework. Entries may be indices or GPU UUIDs (`GPU-...`, or a unique
prefix). As in CUDA, the first invalid entry hides itself and every later entry,
so `""` and `-1` hide all GPUs.

`gputil` cannot reproduce CUDA's fastest-first order. With `cudaVisible=True` it
warns when that could make IDs wrong: the GPUs differ, they are referenced by
index, and `CUDA_DEVICE_ORDER` is not `PCI_BUS_ID`.

## Examples

### Select a GPU in PyTorch

```python
import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # before CUDA initializes

import gputil
import torch

[device_id] = gputil.getFirstAvailable(order="memory", cudaVisible=True)
device = torch.device(f"cuda:{device_id}")
```

### Restrict a process to one GPU

Set `CUDA_VISIBLE_DEVICES` before importing your framework; it will then see the
chosen GPU as device 0. Using the UUID avoids any numbering mismatch.

```python
import os

import gputil

[device_id] = gputil.getFirstAvailable()
gpus = {gpu.id: gpu for gpu in gputil.getGPUs()}
os.environ["CUDA_VISIBLE_DEVICES"] = gpus[device_id].uuid

import tensorflow as tf  # or torch, jax, ...
```

### Wait for a GPU

Check every minute for up to an hour for a GPU with at least 8 GiB free:

```python
[device_id] = gputil.getFirstAvailable(
    memoryFree=8192, attempts=60, interval=60, verbose=True
)
```

### Monitor GPUs in a background thread

A monitoring thread keeps reporting while your main thread is busy (e.g.
training).

```python
import threading

import gputil


class Monitor(threading.Thread):
    """Print GPU utilization every `delay` seconds until stopped."""

    def __init__(self, delay: float) -> None:
        super().__init__(daemon=True)
        self.delay = delay
        self.stopped = threading.Event()

    def run(self) -> None:
        while not self.stopped.wait(self.delay):
            gputil.showUtilization()

    def stop(self) -> None:
        self.stopped.set()


monitor = Monitor(10)
monitor.start()
# ... train ...
monitor.stop()
```

## Changes from upstream GPUtil

- Import the package as `gputil` (was `GPUtil`).
- Python 3.12+ only; type hints included (`py.typed`).
- `showUtilization`: the `useOldCode` parameter was removed.
- `GPU` is an immutable dataclass. Its keyword arguments match its attribute
  names (`id`, `name`, `temperature` instead of `ID`, `gpu_name`, `temp_gpu`);
  positional construction is unchanged.
- An unknown `order`, or `attempts` below 1, raises `ValueError`.
- New: `memoryFree` on `getFirstAvailable` and `cudaVisible` on every query
  function.
- `nvidia-smi` handling: 10-second timeout, Ctrl+C is no longer swallowed, no
  console window flashes in Windows GUI apps, and warnings or unexpected lines in
  its output are skipped instead of crashing.

## Development

Tests that read GPU state run the installed `nvidia-smi` and are skipped where
it is missing. Tests that need exact values (thresholds, ordering, table
formatting) use canned output and run without a GPU.

```shell
uv sync
uv run pytest
uv run ruff format --check .
uv run ruff check .
uv run mypy
```

## License

MIT; see [LICENSE](LICENSE). Original work copyright (c) 2017 Anders Krogh
Mortensen.
