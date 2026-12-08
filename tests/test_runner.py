from __future__ import annotations

import asyncio
import os
import signal
import threading
from typing import TYPE_CHECKING, cast

import pytest

from raiversed import runner
from raiversed.errors import RaiversedError
from raiversed.runner import _BackgroundLoop, parse_locator, run

from .fakes import POOL, ndjson, result_event

if TYPE_CHECKING:
    from collections.abc import Callable

    from raiversed.client import RaiversedClient

    from .conftest import ClientFactory
    from .fakes import FakeWorld


class _Stub:
    def __init__(self, client: RaiversedClient) -> None:
        self._client = client

    def get(self) -> RaiversedClient:
        return self._client


@pytest.mark.parametrize(
    "locator", ["gpu://team-a", "gpu://a", "gpu://0-team", "gpu://" + "a" * 63]
)
def test_valid_locators_return_the_team_slug(locator: str) -> None:
    assert parse_locator(locator) == locator.removeprefix("gpu://")


@pytest.mark.parametrize(
    "locator",
    [
        "team-a",
        "http://team-a",
        "gpu://Team-A",
        "gpu://-team",
        "gpu://team_a",
        "gpu://",
        "gpu://" + "a" * 64,
    ],
)
def test_invalid_locators_are_refused(locator: str) -> None:
    with pytest.raises(RaiversedError) as caught:
        parse_locator(locator)

    assert caught.value.code == "RUN_013"


@pytest.mark.parametrize(("gpus", "timeout"), [(0, 60), (9, 60), (1, 0), (1, 86_401)])
def test_out_of_range_parameters_are_refused_at_decoration(gpus: int, timeout: int) -> None:
    with pytest.raises(RaiversedError) as caught:
        run("gpu://team-a", gpus=gpus, timeout=timeout)

    assert caught.value.code == "RUN_013"


@pytest.mark.parametrize(
    ("gpus", "timeout"),
    [
        (cast("int", 1.5), 60),
        (cast("int", True), 60),
        (1, cast("int", 1.5)),
        (1, cast("int", True)),
    ],
)
def test_non_integer_parameters_are_refused_at_decoration(gpus: int, timeout: int) -> None:
    with pytest.raises(RaiversedError) as caught:
        run("gpu://team-a", gpus=gpus, timeout=timeout)

    assert caught.value.code == "RUN_013"


def test_async_functions_are_refused_at_decoration() -> None:
    async def later() -> int:
        return 1

    with pytest.raises(RaiversedError) as caught:
        run("gpu://team-a")(later)

    assert caught.value.code == "RUN_002"


def test_decorated_call_runs_remotely_and_keeps_the_function_name(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.relay_bodies = [ndjson([result_event(5)])]
    monkeypatch.setattr(runner, "_CLIENT", _Stub(make_client()))

    @run(f"gpu://{POOL}", gpus=2, timeout=120)
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5
    assert add.__name__ == "add"
    body = world.relay_requests[-1].content
    assert b'"gpus":2' in body
    assert b'"timeoutSecs":120' in body


def test_wrong_arguments_fail_locally_like_a_normal_call(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "_CLIENT", _Stub(make_client()))

    @run(f"gpu://{POOL}")
    def one(a: int) -> int:
        return a

    untyped = cast("Callable[..., object]", one)
    with pytest.raises(TypeError):
        untyped(1, 2)
    assert world.relay_requests == []


def test_calls_work_inside_a_running_event_loop(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.relay_bodies = [ndjson([result_event("ok")])]
    monkeypatch.setattr(runner, "_CLIENT", _Stub(make_client()))

    @run(f"gpu://{POOL}")
    def echo() -> str:
        return "ok"

    async def notebook_cell() -> str:
        return echo()

    assert asyncio.run(notebook_cell()) == "ok"


def test_interrupt_cancels_the_remote_call() -> None:
    loop = _BackgroundLoop()
    cancelled = threading.Event()

    async def hang() -> None:
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.set()

    timer = threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            loop.run(hang())
    finally:
        timer.cancel()

    assert cancelled.wait(5)


def test_background_loop_returns_coroutine_values() -> None:
    async def value() -> int:
        return 42

    assert _BackgroundLoop().run(value()) == 42
