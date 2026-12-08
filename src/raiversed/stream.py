from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .errors import ERR

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import httpx2

#: Largest NDJSON line the relay accepts from a node, and the SDK accepts from the relay.
MAX_FRAME_BYTES: Final = 1024 * 1024


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class QueuedEvent(_Event):
    type: Literal["queued"]
    position: int = Field(ge=1)


class StartedEvent(_Event):
    type: Literal["started"]
    lease_secs: int = Field(ge=0, alias="leaseSecs")


class StdoutEvent(_Event):
    type: Literal["stdout"]
    text: str


class StderrEvent(_Event):
    type: Literal["stderr"]
    text: str


class ResultEvent(_Event):
    type: Literal["result"]
    data: str


class ErrorEvent(_Event):
    type: Literal["error"]
    ename: str
    evalue: str
    traceback: list[str]


class DoneEvent(_Event):
    type: Literal["done"]
    billed_seconds: int = Field(ge=0, alias="billedSeconds")


type StreamEvent = Annotated[
    QueuedEvent | StartedEvent | StdoutEvent | StderrEvent | ResultEvent | ErrorEvent | DoneEvent,
    Field(discriminator="type"),
]

_EVENT_ADAPTER: Final[TypeAdapter[StreamEvent]] = TypeAdapter(StreamEvent)


def parse_event(line: bytes) -> StreamEvent:
    try:
        return _EVENT_ADAPTER.validate_json(line)
    except ValidationError:
        raise ERR.RUN_005() from None


async def read_events(response: httpx2.Response) -> AsyncIterator[StreamEvent]:
    """Yields the events of an `application/x-ndjson` body, one bounded line at a time."""
    pending = bytearray()
    async for chunk in response.aiter_bytes():
        pending.extend(chunk)
        while (newline := pending.find(b"\n")) != -1:
            line = bytes(pending[:newline])
            del pending[: newline + 1]
            if len(line) > MAX_FRAME_BYTES:
                raise ERR.RUN_005("an event exceeds the frame limit")
            if line.strip():
                yield parse_event(line)
        if len(pending) > MAX_FRAME_BYTES:
            raise ERR.RUN_005("an event exceeds the frame limit")
    if pending.strip():
        yield parse_event(bytes(pending))
