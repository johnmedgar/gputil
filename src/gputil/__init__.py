"""Query NVIDIA GPU status via nvidia-smi and select available GPUs."""

from importlib.metadata import version

from ._core import (
    GPU,
    AttrSpec,
    Order,
    getAvailability,
    getAvailable,
    getFirstAvailable,
    getGPUs,
    showUtilization,
)

__version__ = version("gputil")

__all__ = [
    "GPU",
    "AttrSpec",
    "Order",
    "__version__",
    "getAvailability",
    "getAvailable",
    "getFirstAvailable",
    "getGPUs",
    "showUtilization",
]
