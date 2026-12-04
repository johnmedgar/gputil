import csv
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time


class GPU:
    def __init__(
        self,
        ID,
        uuid,
        load,
        memoryTotal,
        memoryUsed,
        memoryFree,
        driver,
        gpu_name,
        serial,
        display_mode,
        display_active,
        temp_gpu,
    ):
        self.id = ID
        self.uuid = uuid
        self.load = load
        self.memoryUtil = (
            float(memoryUsed) / float(memoryTotal) if memoryTotal else float("nan")
        )
        self.memoryTotal = memoryTotal
        self.memoryUsed = memoryUsed
        self.memoryFree = memoryFree
        self.driver = driver
        self.name = gpu_name
        self.serial = serial
        self.display_mode = display_mode
        self.display_active = display_active
        self.temperature = temp_gpu


def safeFloatCast(strNumber):
    try:
        number = float(strNumber)
    except ValueError:
        number = float("nan")
    return number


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


def getGPUs() -> list[GPU]:
    """Return a `GPU` for each device reported by nvidia-smi.

    Returns an empty list if nvidia-smi is missing or fails.
    """
    output = _run_nvidia_smi()
    if output is None:
        return []
    return _parse_gpus(output)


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
    return result.stdout.decode("utf-8")


def _find_nvidia_smi() -> str:
    """Return the nvidia-smi command, with a Windows default-install fallback."""
    if platform.system() != "Windows":
        return "nvidia-smi"
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        return nvidia_smi
    return (
        f"{os.environ['systemdrive']}"
        "\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"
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
        int(index),
        uuid,
        safeFloatCast(utilization) / 100,
        safeFloatCast(memory_total),
        safeFloatCast(memory_used),
        safeFloatCast(memory_free),
        driver,
        name,
        serial,
        display_mode,
        display_active,
        safeFloatCast(temperature),
    )


ORDERS = ("first", "last", "random", "load", "memory")
"""Valid values for the `order` argument of `getAvailable`."""


def getAvailable(
    order="first",
    limit=1,
    maxLoad=0.5,
    maxMemory=0.5,
    memoryFree=0,
    includeNan=False,
    excludeID=[],
    excludeUUID=[],
) -> list[int]:
    # order = first | last | random | load | memory
    #    first --> select the GPU with the lowest ID (DEFAULT)
    #    last --> select the GPU with the highest ID
    #    random --> select a random available GPU
    #    load --> select the GPU with the lowest load
    #    memory --> select the GPU with the most memory available
    # limit = 1 (DEFAULT), 2, ..., Inf
    #     Limit sets the upper limit for the number of GPUs to return. E.g. if limit = 2, but only one is available, only one is returned.
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got {order!r}")

    # Get device IDs, load and memory usage
    GPUs = getGPUs()

    # Determine, which GPUs are available
    GPUavailability = getAvailability(
        GPUs,
        maxLoad=maxLoad,
        maxMemory=maxMemory,
        memoryFree=memoryFree,
        includeNan=includeNan,
        excludeID=excludeID,
        excludeUUID=excludeUUID,
    )
    availAbleGPUindex = [
        idx for idx in range(len(GPUavailability)) if (GPUavailability[idx] == 1)
    ]
    # Discard unavailable GPUs
    GPUs = [GPUs[g] for g in availAbleGPUindex]

    # Sort available GPUs according to the order argument
    if order == "first":
        GPUs.sort(
            key=lambda x: float("inf") if math.isnan(x.id) else x.id, reverse=False
        )
    elif order == "last":
        GPUs.sort(
            key=lambda x: float("-inf") if math.isnan(x.id) else x.id, reverse=True
        )
    elif order == "random":
        GPUs = [GPUs[g] for g in random.sample(range(len(GPUs)), len(GPUs))]
    elif order == "load":
        GPUs.sort(
            key=lambda x: float("inf") if math.isnan(x.load) else x.load, reverse=False
        )
    elif order == "memory":
        GPUs.sort(
            key=lambda x: float("inf") if math.isnan(x.memoryUtil) else x.memoryUtil,
            reverse=False,
        )

    # Extract the number of desired GPUs, but limited to the total number of available GPUs
    GPUs = GPUs[0 : min(limit, len(GPUs))]

    # Extract the device IDs from the GPUs and return them
    deviceIds = [gpu.id for gpu in GPUs]

    return deviceIds


# def getAvailability(GPUs, maxLoad = 0.5, maxMemory = 0.5, includeNan = False):
#    # Determine, which GPUs are available
#    GPUavailability = np.zeros(len(GPUs))
#    for i in range(len(GPUs)):
#        if (GPUs[i].load < maxLoad or (includeNan and np.isnan(GPUs[i].load))) and (GPUs[i].memoryUtil < maxMemory  or (includeNan and np.isnan(GPUs[i].memoryUtil))):
#            GPUavailability[i] = 1


def getAvailability(
    GPUs,
    maxLoad=0.5,
    maxMemory=0.5,
    memoryFree=0,
    includeNan=False,
    excludeID=[],
    excludeUUID=[],
) -> list[int]:
    # Determine, which GPUs are available
    GPUavailability = [
        1
        if (gpu.memoryFree >= memoryFree)
        and (gpu.load < maxLoad or (includeNan and math.isnan(gpu.load)))
        and (gpu.memoryUtil < maxMemory or (includeNan and math.isnan(gpu.memoryUtil)))
        and ((gpu.id not in excludeID) and (gpu.uuid not in excludeUUID))
        else 0
        for gpu in GPUs
    ]
    return GPUavailability


def getFirstAvailable(
    order="first",
    maxLoad=0.5,
    maxMemory=0.5,
    attempts=1,
    interval=900,
    verbose=False,
    includeNan=False,
    excludeID=[],
    excludeUUID=[],
    memoryFree=0,
) -> list[int]:
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    for i in range(attempts):
        if verbose:
            print(
                "Attempting ("
                + str(i + 1)
                + "/"
                + str(attempts)
                + ") to locate available GPU."
            )
        # Get first available GPU
        available = getAvailable(
            order=order,
            limit=1,
            maxLoad=maxLoad,
            maxMemory=maxMemory,
            memoryFree=memoryFree,
            includeNan=includeNan,
            excludeID=excludeID,
            excludeUUID=excludeUUID,
        )
        if available:
            if verbose:
                print("GPU " + str(available) + " located!")
            return available
        # If this is not the last attempt, sleep for 'interval' seconds
        if i != attempts - 1:
            time.sleep(interval)
    raise RuntimeError(
        "Could not find an available GPU after "
        + str(attempts)
        + " attempts with "
        + str(interval)
        + " seconds interval."
    )


def showUtilization(all=False, attrList=None, useOldCode=False) -> None:
    GPUs = getGPUs()
    if all:
        if useOldCode:
            print(
                " ID | Name | Serial | UUID || GPU util. | Memory util. || Memory total | Memory used | Memory free || Display mode | Display active |"
            )
            print(
                "------------------------------------------------------------------------------------------------------------------------------"
            )
            for gpu in GPUs:
                print(
                    f" {gpu.id:2d} | {gpu.name:s}  | {gpu.serial:s} | {gpu.uuid:s} || {gpu.load * 100:3.0f}% | {gpu.memoryUtil * 100:3.0f}% || {gpu.memoryTotal:.0f}MB | {gpu.memoryUsed:.0f}MB | {gpu.memoryFree:.0f}MB || {gpu.display_mode:s} | {gpu.display_active:s}"
                )
        else:
            attrList = [
                [
                    {"attr": "id", "name": "ID"},
                    {"attr": "name", "name": "Name"},
                    {"attr": "serial", "name": "Serial"},
                    {"attr": "uuid", "name": "UUID"},
                ],
                [
                    {
                        "attr": "temperature",
                        "name": "GPU temp.",
                        "suffix": "C",
                        "transform": lambda x: x,
                        "precision": 0,
                    },
                    {
                        "attr": "load",
                        "name": "GPU util.",
                        "suffix": "%",
                        "transform": lambda x: x * 100,
                        "precision": 0,
                    },
                    {
                        "attr": "memoryUtil",
                        "name": "Memory util.",
                        "suffix": "%",
                        "transform": lambda x: x * 100,
                        "precision": 0,
                    },
                ],
                [
                    {
                        "attr": "memoryTotal",
                        "name": "Memory total",
                        "suffix": "MB",
                        "precision": 0,
                    },
                    {
                        "attr": "memoryUsed",
                        "name": "Memory used",
                        "suffix": "MB",
                        "precision": 0,
                    },
                    {
                        "attr": "memoryFree",
                        "name": "Memory free",
                        "suffix": "MB",
                        "precision": 0,
                    },
                ],
                [
                    {"attr": "display_mode", "name": "Display mode"},
                    {"attr": "display_active", "name": "Display active"},
                ],
            ]

    else:
        if useOldCode:
            print(" ID  GPU  MEM")
            print("--------------")
            for gpu in GPUs:
                print(
                    f" {gpu.id:2d} {gpu.load * 100:3.0f}% {gpu.memoryUtil * 100:3.0f}%"
                )
        elif attrList is None:
            # if `attrList` was not specified, use the default one
            attrList = [
                [
                    {"attr": "id", "name": "ID"},
                    {
                        "attr": "load",
                        "name": "GPU",
                        "suffix": "%",
                        "transform": lambda x: x * 100,
                        "precision": 0,
                    },
                    {
                        "attr": "memoryUtil",
                        "name": "MEM",
                        "suffix": "%",
                        "transform": lambda x: x * 100,
                        "precision": 0,
                    },
                ],
            ]

    if not useOldCode:
        if attrList is not None:
            headerString = ""
            GPUstrings = [""] * len(GPUs)
            for attrGroup in attrList:
                # print(attrGroup)
                for attrDict in attrGroup:
                    headerString = headerString + "| " + attrDict["name"] + " "
                    headerWidth = len(attrDict["name"])
                    minWidth = len(attrDict["name"])

                    attrPrecision = (
                        "." + str(attrDict["precision"])
                        if ("precision" in attrDict.keys())
                        else ""
                    )
                    attrSuffix = (
                        str(attrDict["suffix"]) if ("suffix" in attrDict.keys()) else ""
                    )
                    attrTransform = (
                        attrDict["transform"]
                        if ("transform" in attrDict.keys())
                        else lambda x: x
                    )
                    for gpu in GPUs:
                        attr = getattr(gpu, attrDict["attr"])

                        attr = attrTransform(attr)

                        if isinstance(attr, float):
                            attrStr = ("{0:" + attrPrecision + "f}").format(attr)
                        elif isinstance(attr, int):
                            attrStr = f"{attr:d}"
                        elif isinstance(attr, str):
                            attrStr = attr
                        elif sys.version_info[0] == 2:
                            if isinstance(attr, unicode):
                                attrStr = attr.encode("ascii", "ignore")
                        else:
                            raise TypeError(
                                "Unhandled object type ("
                                + str(type(attr))
                                + ") for attribute '"
                                + attrDict["name"]
                                + "'"
                            )

                        attrStr += attrSuffix

                        minWidth = max(minWidth, len(attrStr))

                    headerString += " " * max(0, minWidth - headerWidth)

                    minWidthStr = str(minWidth - len(attrSuffix))

                    for gpuIdx, gpu in enumerate(GPUs):
                        attr = getattr(gpu, attrDict["attr"])

                        attr = attrTransform(attr)

                        if isinstance(attr, float):
                            attrStr = (
                                "{0:" + minWidthStr + attrPrecision + "f}"
                            ).format(attr)
                        elif isinstance(attr, int):
                            attrStr = ("{0:" + minWidthStr + "d}").format(attr)
                        elif isinstance(attr, str):
                            attrStr = ("{0:" + minWidthStr + "s}").format(attr)
                        elif sys.version_info[0] == 2:
                            if isinstance(attr, unicode):
                                attrStr = ("{0:" + minWidthStr + "s}").format(
                                    attr.encode("ascii", "ignore")
                                )
                        else:
                            raise TypeError(
                                "Unhandled object type ("
                                + str(type(attr))
                                + ") for attribute '"
                                + attrDict["name"]
                                + "'"
                            )

                        attrStr += attrSuffix

                        GPUstrings[gpuIdx] += "| " + attrStr + " "

                headerString = headerString + "|"
                for gpuIdx, gpu in enumerate(GPUs):
                    GPUstrings[gpuIdx] += "|"

            headerSpacingString = "-" * len(headerString)
            print(headerString)
            print(headerSpacingString)
            for GPUstring in GPUstrings:
                print(GPUstring)
