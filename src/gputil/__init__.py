"""Query NVIDIA GPU status via nvidia-smi and select available GPUs."""

from importlib.metadata import version

from .GPUtil import (
    GPU,
    getAvailability,
    getAvailable,
    getFirstAvailable,
    getGPUs,
    showUtilization,
)

__version__ = version("gputil")

__all__ = [
    "GPU",
    "__version__",
    "getAvailability",
    "getAvailable",
    "getFirstAvailable",
    "getGPUs",
    "showUtilization",
]
