"""Run decorated Python functions on the GPUs shared by your team on raiversed."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .client import RaiversedClient
from .errors import ERR, InsufficientCreditError, RaiversedError, RemoteExecutionError
from .runner import run

try:
    __version__ = version("raiversed")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0"

__all__ = [
    "ERR",
    "InsufficientCreditError",
    "RaiversedClient",
    "RaiversedError",
    "RemoteExecutionError",
    "__version__",
    "run",
]
