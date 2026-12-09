"""Supported GPU sandbox Python versions, shared by the decorator and the packager."""

from __future__ import annotations

import sys
from typing import Final

from .errors import ERR

SUPPORTED_PYTHON_VERSIONS: Final[tuple[str, ...]] = ("3.12", "3.13", "3.14")


def validate_python(python: object) -> str:
    if not isinstance(python, str) or python not in SUPPORTED_PYTHON_VERSIONS:
        supported = ", ".join(SUPPORTED_PYTHON_VERSIONS)
        raise ERR.RUN_013(f"python must be one of {supported}; got {python!r}")
    return python


def current_python() -> str:
    version = f"{sys.version_info[0]}.{sys.version_info[1]}"
    if version not in SUPPORTED_PYTHON_VERSIONS:
        supported = ", ".join(SUPPORTED_PYTHON_VERSIONS)
        raise ERR.RUN_013(
            f"Python {version} is not supported by the GPU sandbox; "
            f'pass python="3.14" (or one of {supported})'
        )
    return version


def feature_version(python: str) -> tuple[int, int]:
    major, minor = python.split(".")
    return (int(major), int(minor))
