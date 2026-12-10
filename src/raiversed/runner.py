from __future__ import annotations

import asyncio
import functools
import inspect
import re
import threading
import types
from typing import TYPE_CHECKING, Final, ParamSpec, TypeVar, cast

from .client import RaiversedClient
from .errors import ERR
from .packaging import package_function
from .python_versions import current_python, validate_python

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")

_LOCATOR: Final = re.compile(r"gpu://(u-[a-z0-9_-]{1,63}/[a-z0-9][a-z0-9-]{0,62}|auto)")
_CONTEXT: Final = re.compile(r"mine|worldwide|org:[A-Za-z0-9_-]{1,128}")
_LOCATOR_MESSAGE: Final = "the locator must be gpu://u-<user>/<name> or gpu://auto"
_CONTEXT_MESSAGE: Final = "context must be 'mine', 'worldwide' or 'org:<id>'"
MAX_GPUS: Final = 8
MAX_TIMEOUT_SECONDS: Final = 86_400


def parse_locator(locator: str) -> str:
    if not isinstance(locator, str):
        raise ERR.RUN_013(_LOCATOR_MESSAGE)
    if _LOCATOR.fullmatch(locator) is None:
        raise ERR.RUN_013(_LOCATOR_MESSAGE)
    return locator


def parse_context(context: str) -> str:
    if not isinstance(context, str):
        raise ERR.RUN_013(_CONTEXT_MESSAGE)
    if _CONTEXT.fullmatch(context) is None:
        raise ERR.RUN_013(_CONTEXT_MESSAGE)
    return context


class _BackgroundLoop:
    """One event loop in a daemon thread: works the same from scripts, threads and Jupyter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    def run(self, coroutine: Coroutine[object, object, T]) -> T:
        future = asyncio.run_coroutine_threadsafe(coroutine, self._ensure_loop())
        try:
            return future.result()
        except KeyboardInterrupt:
            future.cancel()
            raise

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                threading.Thread(target=loop.run_forever, name="raiversed", daemon=True).start()
                self._loop = loop
            return self._loop


class _DefaultClient:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._client: RaiversedClient | None = None

    def get(self) -> RaiversedClient:
        with self._lock:
            if self._client is None:
                self._client = RaiversedClient.from_environment()
            return self._client


_LOOP: Final = _BackgroundLoop()
_CLIENT: Final = _DefaultClient()


def _checked_integer(name: str, value: object, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        suffix = " seconds" if name == "timeout" else ""
        raise ERR.RUN_013(f"{name} must be between 1 and {maximum}{suffix}")
    return value


def run(
    locator: str,
    *,
    gpus: int = 1,
    timeout: int = 3600,
    python: str | None = None,
    context: str = "mine",
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Runs the decorated function on a GPU resource.

    `locator` is a `gpu://u-<user>/<name>` URI of a resource shared with you,
    or `gpu://auto`, which routes to the cheapest accessible online resource
    in `context` (`mine` by default, `worldwide`, or `org:<id>`).

    The call is synchronous. The function's arguments and return value go through
    the safe codec; its standard output and error stream to the caller while it runs.

    `python` selects the sandbox runtime: "3.12", "3.13" or "3.14". When omitted,
    the local interpreter's version is used; anything else raises `RUN_013`.
    """
    resource = parse_locator(locator)
    context = parse_context(context)
    gpus = _checked_integer("gpus", gpus, MAX_GPUS)
    timeout = _checked_integer("timeout", timeout, MAX_TIMEOUT_SECONDS)
    target_python = validate_python(python) if python is not None else None

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        if not isinstance(func, types.FunctionType) or inspect.iscoroutinefunction(func):
            raise ERR.RUN_002("only plain synchronous functions can run on a GPU")

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            inspect.signature(func).bind(*args, **kwargs)
            target = target_python if target_python is not None else current_python()
            code = package_function(func, target)
            value = _LOOP.run(
                _CLIENT.get().execute(
                    resource,
                    code,
                    args,
                    dict(kwargs),
                    gpus=gpus,
                    timeout_secs=timeout,
                    python=target,
                    context=context,
                )
            )
            return cast("R", value)

        return wrapper

    return decorate
