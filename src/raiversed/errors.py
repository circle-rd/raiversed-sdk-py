"""Registry of every failure the SDK raises, with generic public messages."""

from __future__ import annotations

from collections.abc import Mapping, Sequence  # noqa: TC003 - resolved by get_type_hints
from typing import Final, Literal

type RunErrorCode = Literal[
    "RUN_001",
    "RUN_002",
    "RUN_003",
    "RUN_004",
    "RUN_005",
    "RUN_006",
    "RUN_007",
    "RUN_008",
    "RUN_009",
    "RUN_010",
    "RUN_011",
    "RUN_012",
    "RUN_013",
    "RUN_014",
    "RUN_015",
    "RUN_016",
    "RUN_017",
]

DEFAULT_MESSAGES: Final[dict[RunErrorCode, str]] = {
    "RUN_001": "The GPU service is not available",
    "RUN_002": "This function cannot run on a GPU",
    "RUN_003": "A value cannot be sent or returned by the GPU codec",
    "RUN_004": "The job is larger than the GPU service accepts",
    "RUN_005": "The GPU service sent an invalid response",
    "RUN_006": "The GPU resource refused the job",
    "RUN_007": "No GPU is available right now",
    "RUN_008": "The GPU service failed",
    "RUN_009": "The function raised an exception on the GPU",
    "RUN_010": "The wallet has no spendable credit",
    "RUN_011": "The local sign-in file cannot be used",
    "RUN_012": "Sign-in did not return a reusable grant",
    "RUN_013": "The GPU job parameters are invalid",
    "RUN_014": "Invalid SDK configuration",
    "RUN_015": "The GPU resource cannot run the requested Python version",
    "RUN_016": "No accessible GPU resource has capacity right now",
    "RUN_017": "No GPU resource is shared with you in this context",
}


class RaiversedError(Exception):
    """Every failure raised by the SDK.

    `details` never carries tokens, device codes or job data: it is meant for logs.
    """

    code: RunErrorCode
    message: str
    details: Mapping[str, str | int] | None

    def __init__(
        self,
        code: RunErrorCode,
        message: str,
        *,
        details: Mapping[str, str | int] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details
        if cause is not None:
            self.__cause__ = cause


class RemoteExecutionError(RaiversedError):
    """The function raised on the GPU; its sanitised traceback is kept."""

    ename: str
    evalue: str
    traceback: tuple[str, ...]

    def __init__(self, ename: str, evalue: str, traceback: Sequence[str]) -> None:
        super().__init__("RUN_009", f"{ename}: {evalue}")
        self.ename = ename
        self.evalue = evalue
        self.traceback = tuple(traceback)


class InsufficientCreditError(RaiversedError):
    """The wallet cannot pay for the job; `top_up_url` is where to refill it."""

    top_up_url: str

    def __init__(self, top_up_url: str) -> None:
        super().__init__("RUN_010", DEFAULT_MESSAGES["RUN_010"])
        self.top_up_url = top_up_url


class _ErrorFactory:
    """Builds the error of one code; a callable object so the registry attributes are not bound."""

    __slots__ = ("_code",)

    def __init__(self, code: RunErrorCode) -> None:
        self._code = code

    def __call__(
        self,
        message: str | None = None,
        *,
        details: Mapping[str, str | int] | None = None,
        cause: BaseException | None = None,
    ) -> RaiversedError:
        return RaiversedError(
            self._code,
            DEFAULT_MESSAGES[self._code] if message is None else message,
            details=details,
            cause=cause,
        )


class _ErrorRegistry:
    RUN_001: Final = _ErrorFactory("RUN_001")
    RUN_002: Final = _ErrorFactory("RUN_002")
    RUN_003: Final = _ErrorFactory("RUN_003")
    RUN_004: Final = _ErrorFactory("RUN_004")
    RUN_005: Final = _ErrorFactory("RUN_005")
    RUN_006: Final = _ErrorFactory("RUN_006")
    RUN_007: Final = _ErrorFactory("RUN_007")
    RUN_008: Final = _ErrorFactory("RUN_008")
    RUN_009: Final = _ErrorFactory("RUN_009")
    RUN_010: Final = _ErrorFactory("RUN_010")
    RUN_011: Final = _ErrorFactory("RUN_011")
    RUN_012: Final = _ErrorFactory("RUN_012")
    RUN_013: Final = _ErrorFactory("RUN_013")
    RUN_014: Final = _ErrorFactory("RUN_014")
    RUN_015: Final = _ErrorFactory("RUN_015")
    RUN_016: Final = _ErrorFactory("RUN_016")
    RUN_017: Final = _ErrorFactory("RUN_017")


ERR: Final = _ErrorRegistry()
