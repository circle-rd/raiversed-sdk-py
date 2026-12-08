from __future__ import annotations

from typing import get_type_hints

from raiversed.errors import InsufficientCreditError, RaiversedError, RemoteExecutionError


def test_public_exception_annotations_resolve_at_runtime() -> None:
    hints = get_type_hints(RaiversedError)

    assert "details" in hints
    assert get_type_hints(RaiversedError.__init__)
    assert get_type_hints(RemoteExecutionError.__init__)
    assert get_type_hints(InsufficientCreditError.__init__)
