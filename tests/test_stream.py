from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx2
import pytest

from raiversed.errors import RaiversedError
from raiversed.stream import (
    MAX_FRAME_BYTES,
    DoneEvent,
    ErrorEvent,
    StdoutEvent,
    parse_event,
    read_events,
)


class _Chunks(httpx2.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


async def _events(chunks: list[bytes]) -> list[object]:
    response = httpx2.Response(200, stream=_Chunks(chunks))
    return [event async for event in read_events(response)]


async def test_blank_lines_and_a_missing_final_newline_are_skipped() -> None:
    events = await _events([b'\n{"type":"stdout","text":"a"}\n\n{"type":"done","billedSeconds":2}'])

    assert [type(event) for event in events] == [StdoutEvent, DoneEvent]
    assert isinstance(events[1], DoneEvent)
    assert events[1].billed_seconds == 2


async def test_lines_split_across_chunks_are_reassembled() -> None:
    events = await _events([b'{"type":"std', b'out","text":"ab', b'c"}\n'])

    assert events == [StdoutEvent(type="stdout", text="abc")]


async def test_an_unterminated_stream_is_cut_before_it_is_fully_buffered() -> None:
    consumed = 0

    class Endless(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal consumed
            for _ in range(4096):
                consumed += 1
                yield b"x" * 1024
                await asyncio.sleep(0)

    with pytest.raises(RaiversedError) as caught:
        async for _ in read_events(httpx2.Response(200, stream=Endless())):
            pass

    assert caught.value.code == "RUN_005"
    assert consumed <= MAX_FRAME_BYTES // 1024 + 1


async def test_a_line_longer_than_the_frame_limit_is_refused() -> None:
    line = b'{"type":"stdout","text":"' + b"x" * MAX_FRAME_BYTES + b'"}\n'

    with pytest.raises(RaiversedError) as caught:
        await _events([line])

    assert caught.value.code == "RUN_005"


async def test_an_unterminated_line_beyond_the_limit_is_refused_before_it_grows() -> None:
    with pytest.raises(RaiversedError) as caught:
        await _events([b"x" * (MAX_FRAME_BYTES + 1)])

    assert caught.value.code == "RUN_005"


@pytest.mark.parametrize(
    "line",
    [
        b'{"type":"unknown"}',
        b'{"type":"stdout","text":"a","extra":1}',
        b'{"type":"stdout"}',
        b'{"type":"queued","position":0}',
        b'{"type":"started","leaseSecs":-1}',
        b"not json",
    ],
)
def test_malformed_events_are_refused(line: bytes) -> None:
    with pytest.raises(RaiversedError) as caught:
        parse_event(line)

    assert caught.value.code == "RUN_005"


def test_error_events_keep_their_traceback_lines() -> None:
    event = parse_event(
        json.dumps({"type": "error", "ename": "E", "evalue": "v", "traceback": ["a", "b"]}).encode()
    )

    assert isinstance(event, ErrorEvent)
    assert event.traceback == ["a", "b"]
