"""Tests for the package's top-level public interface."""

from importlib.metadata import version

import gputil


def test_version_matches_distribution_metadata() -> None:
    """Regression: `__version__` was dropped in the uv build migration."""
    assert gputil.__version__ == version("gputil")


def test_public_api_is_exported() -> None:
    """Every name in `__all__` resolves on the package."""
    for name in gputil.__all__:
        assert hasattr(gputil, name), name
