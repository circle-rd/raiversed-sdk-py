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

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")

_LOCATOR_PREFIX: Final = "gpu://"
_SLUG: Final = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
MAX_GPUS: Final = 8
MAX_TIMEOUT_SECONDS: Final = 86_400


def parse_locator(locator: str) -> str:
    if not locator.startswith(_LOCATOR_PREFIX):
        raise ERR.RUN_013("the locator must be gpu://<team-slug>")
    slug = locator.removeprefix(_LOCATOR_PREFIX)
    if _SLUG.fullmatch(slug) is None:
        raise ERR.RUN_013("the team slug is not a valid GPU pool name")
    return slug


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
    locator: str, *, gpus: int = 1, timeout: int = 3600
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Runs the decorated function on the GPUs of a team pool, `gpu://<team-slug>`.

    The call is synchronous. The function's arguments and return value go through
    the safe codec; its standard output and error stream to the caller while it runs.
    """
    slug = parse_locator(locator)
    gpus = _checked_integer("gpus", gpus, MAX_GPUS)
    timeout = _checked_integer("timeout", timeout, MAX_TIMEOUT_SECONDS)

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        if not isinstance(func, types.FunctionType) or inspect.iscoroutinefunction(func):
            raise ERR.RUN_002("only plain synchronous functions can run on a GPU")

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            inspect.signature(func).bind(*args, **kwargs)
            code = package_function(func)
            value = _LOOP.run(
                _CLIENT.get().execute(
                    slug,
                    code,
                    args,
                    dict(kwargs),
                    gpus=gpus,
                    timeout_secs=timeout,
                )
            )
            return cast("R", value)

        return wrapper

    return decorate
