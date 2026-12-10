from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import threading
from typing import TYPE_CHECKING, cast

import pytest

from raiversed import runner
from raiversed.errors import RaiversedError
from raiversed.python_versions import SUPPORTED_PYTHON_VERSIONS
from raiversed.runner import _BackgroundLoop, parse_context, parse_locator, run

from .fakes import RESOURCE, ndjson, result_event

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
    "locator",
    [
        "gpu://u-ada/rig-1",
        "gpu://u-a/b",
        "gpu://u-a_b-c/d-e-f-9",
        "gpu://auto",
        "gpu://u-" + "a" * 63 + "/" + "b" * 63,
    ],
)
def test_valid_locators_returned_verbatim(locator: str) -> None:
    assert parse_locator(locator) == locator


@pytest.mark.parametrize(
    "locator",
    [
        "team-a",
        "http://team-a",
        "gpu://Team-A/a",
        "gpu://-team/a",
        "gpu://u-a/Rig",
        "gpu://u-a/a_b",
        "gpu://u-/a",
        "gpu://u-a/",
        "gpu://auto/",
        "gpu://a/b",
        "gpu://",
        "gpu://auto1",
        "gpu://u-" + "a" * 64 + "/x",
        "gpu://team-a",
    ],
)
def test_invalid_locators_are_refused(locator: str) -> None:
    with pytest.raises(RaiversedError) as caught:
        parse_locator(locator)

    assert caught.value.code == "RUN_013"


@pytest.mark.parametrize("locator", [None, 3, b"gpu://auto", ["gpu://auto"]])
def test_non_string_locators_are_refused(locator: object) -> None:
    with pytest.raises(RaiversedError) as caught:
        parse_locator(cast("str", locator))

    assert caught.value.code == "RUN_013"


@pytest.mark.parametrize("context", ["mine", "worldwide", "org:abc", "org:a-b_c-9"])
def test_valid_contexts_are_accepted(context: str) -> None:
    assert parse_context(context) == context


@pytest.mark.parametrize(
    "context", ["", "MINE", "org:", "org:a b", "org:a/b", "everyone", "org:" + "a" * 129]
)
def test_invalid_contexts_are_refused(context: str) -> None:
    with pytest.raises(RaiversedError) as caught:
        parse_context(context)

    assert caught.value.code == "RUN_013"


@pytest.mark.parametrize(("gpus", "timeout"), [(0, 60), (9, 60), (1, 0), (1, 86_401)])
def test_out_of_range_parameters_are_refused_at_decoration(gpus: int, timeout: int) -> None:
    with pytest.raises(RaiversedError) as caught:
        run("gpu://u-ada/rig-1", gpus=gpus, timeout=timeout)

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
        run("gpu://u-ada/rig-1", gpus=gpus, timeout=timeout)

    assert caught.value.code == "RUN_013"


def test_async_functions_are_refused_at_decoration() -> None:
    async def later() -> int:
        return 1

    with pytest.raises(RaiversedError) as caught:
        run("gpu://u-ada/rig-1")(later)

    assert caught.value.code == "RUN_002"


def test_decorated_call_runs_remotely_and_keeps_the_function_name(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.relay_bodies = [ndjson([result_event(5)])]
    monkeypatch.setattr(runner, "_CLIENT", _Stub(make_client()))

    @run(RESOURCE, gpus=2, timeout=120, python="3.14")
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5
    assert add.__name__ == "add"
    body = world.relay_requests[-1].content
    assert b'"gpus":2' in body
    assert b'"timeoutSecs":120' in body


def test_explicit_python_version_is_sent_in_the_job_body(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.relay_bodies = [ndjson([result_event(5)])]
    monkeypatch.setattr(runner, "_CLIENT", _Stub(make_client()))

    @run(RESOURCE, python="3.13")
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5
    body = json.loads(world.relay_requests[-1].content)
    assert body["pythonVersion"] == "3.13"


@pytest.mark.skipif(
    f"{sys.version_info.major}.{sys.version_info.minor}" not in SUPPORTED_PYTHON_VERSIONS,
    reason="the local interpreter is not a sandbox version, so the default is refused",
)
def test_local_python_version_is_sent_when_python_is_omitted(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.relay_bodies = [ndjson([result_event(5)])]
    monkeypatch.setattr(runner, "_CLIENT", _Stub(make_client()))

    @run(RESOURCE)
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5
    body = json.loads(world.relay_requests[-1].content)
    assert body["pythonVersion"] == f"{sys.version_info.major}.{sys.version_info.minor}"


@pytest.mark.parametrize("bad", ["3.11", "3.15", "3.10", "3.13.1", "banana", ""])
def test_unsupported_explicit_python_is_refused(bad: str) -> None:
    with pytest.raises(RaiversedError) as caught:
        run("gpu://u-ada/rig-1", python=bad)

    assert caught.value.code == "RUN_013"


def test_non_string_python_is_refused() -> None:
    with pytest.raises(RaiversedError) as caught:
        run("gpu://u-ada/rig-1", python=cast("str", 3))

    assert caught.value.code == "RUN_013"


def test_unsupported_local_python_is_refused_at_call_time(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "_CLIENT", _Stub(make_client()))
    monkeypatch.setattr(sys, "version_info", (3, 15, 0))

    @run(RESOURCE)
    def add(a: int, b: int) -> int:
        return a + b

    with pytest.raises(RaiversedError) as caught:
        add(1, 2)

    assert caught.value.code == "RUN_013"
    assert "python=" in caught.value.message
    assert world.relay_requests == []


def test_supported_local_python_is_accepted(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.relay_bodies = [ndjson([result_event(7)])]
    monkeypatch.setattr(runner, "_CLIENT", _Stub(make_client()))
    monkeypatch.setattr(sys, "version_info", (3, 13, 7))

    @run(RESOURCE)
    def add(a: int, b: int) -> int:
        return a + b

    assert add(3, 4) == 7
    body = json.loads(world.relay_requests[-1].content)
    assert body["pythonVersion"] == "3.13"


def test_wrong_arguments_fail_locally_like_a_normal_call(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "_CLIENT", _Stub(make_client()))

    @run(RESOURCE)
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

    @run(RESOURCE, python="3.14")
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
