from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from pathlib import Path

import auth_ai.device as auth_device
import httpx2
import pytest

from raiversed.client import RaiversedClient
from raiversed.config import Settings

from .fakes import RAIVERSED, FakeWorld, Recorder, http_client


@pytest.fixture(autouse=True)
def no_device_poll_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    async def immediate(interval: int, cancel: object) -> None:
        return None

    monkeypatch.setattr(auth_device, "_wait", immediate)


@pytest.fixture
def world() -> FakeWorld:
    return FakeWorld()


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(raiversed_url=RAIVERSED, grant_path=tmp_path / "raiversed" / "grants.json")


@pytest.fixture
async def http(world: FakeWorld) -> AsyncIterator[httpx2.AsyncClient]:
    client = http_client(world)
    yield client
    await client.aclose()


ClientFactory = Callable[[], RaiversedClient]


@pytest.fixture
def make_client(settings: Settings, http: httpx2.AsyncClient, recorder: Recorder) -> ClientFactory:
    def build() -> RaiversedClient:
        return RaiversedClient(
            settings=settings,
            http=http,
            announce=recorder.announce,
            stdout=recorder.stdout.append,
            stderr=recorder.stderr.append,
        )

    return build
