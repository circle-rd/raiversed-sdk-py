from __future__ import annotations

from typing import get_type_hints

from raiversed.errors import (
    DEFAULT_MESSAGES,
    ERR,
    InsufficientCreditError,
    RaiversedError,
    RemoteExecutionError,
)


def test_public_exception_annotations_resolve_at_runtime() -> None:
    hints = get_type_hints(RaiversedError)

    assert "details" in hints
    assert get_type_hints(RaiversedError.__init__)
    assert get_type_hints(RemoteExecutionError.__init__)
    assert get_type_hints(InsufficientCreditError.__init__)


def test_run_013_and_run_015_are_registered() -> None:
    assert ERR.RUN_013().code == "RUN_013"
    assert ERR.RUN_015().code == "RUN_015"
    assert DEFAULT_MESSAGES["RUN_013"]
    assert DEFAULT_MESSAGES["RUN_015"]
