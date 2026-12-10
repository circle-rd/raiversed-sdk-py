from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import httpx2
from auth_ai import AuthAiError, GrantManager, UserAi, build_http_client

from .auth import announce_on_stderr, build_auth_client, sign_in
from .codec import decode_result, encode_call
from .config import load_settings
from .discovery import fetch_discovery
from .errors import ERR, InsufficientCreditError, RaiversedError, RemoteExecutionError
from .grant_store import FileGrantStore
from .stream import (
    DoneEvent,
    ErrorEvent,
    QueuedEvent,
    ResultEvent,
    StartedEvent,
    StderrEvent,
    StdoutEvent,
    read_events,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from auth_ai import AuthClient, GrantStore

    from .auth import Announce
    from .config import Settings

type Writer = Callable[[str], None]

DEFAULT_TIMEOUT_SECONDS: Final = 10.0
#: Time a job may wait for a free GPU before the relay sends its first byte.
QUEUE_MARGIN_SECONDS: Final = 600.0
MAX_JOB_BYTES: Final = 16 * 1024 * 1024
MAX_ERROR_BODY_BYTES: Final = 16 * 1024
_OK: Final = httpx2.codes.OK
_UNPROCESSABLE: Final = httpx2.codes.UNPROCESSABLE_CONTENT
_GRANT_UNUSABLE: Final = "TOK_002"


@dataclass(frozen=True, slots=True)
class _Session:
    relay_url: str
    grant_id: str
    auth: AuthClient
    grants: GrantManager


async def _read_error_body(response: httpx2.Response) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        async for chunk in response.aiter_bytes():
            chunks.append(chunk)
            total += len(chunk)
            if total >= MAX_ERROR_BODY_BYTES:
                break
    except httpx2.HTTPError:
        # The status already classifies the refusal; an unreadable body must not hide it.
        return b""
    return b"".join(chunks)[:MAX_ERROR_BODY_BYTES]


def _error_code(body: bytes) -> str | None:
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None
    code = error.get("code")
    return code if isinstance(code, str) else None


def _python_unavailable(body: bytes, python: str) -> RaiversedError | None:
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict) or error.get("code") != "python_unavailable":
        return None
    raw_available = error.get("available")
    available = (
        [item for item in raw_available if isinstance(item, str)]
        if isinstance(raw_available, list)
        else []
    )
    if available:
        listed = ", ".join(available)
        message = f"no GPU in this resource runs Python {python}; available versions: {listed}"
        details: dict[str, str] = {"requested": python, "available": listed}
    else:
        message = f"no GPU in this resource runs Python {python}"
        details = {"requested": python}
    return ERR.RUN_015(message, details=details)


def _write_stdout(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _write_stderr(text: str) -> None:
    sys.stderr.write(text)
    sys.stderr.flush()


def _printable(text: str) -> str:
    """Drops terminal control sequences from remote text; keeps line breaks and tabs."""
    return "".join(char for char in text if char in "\n\r\t" or char.isprintable())


class RaiversedClient:
    """Runs one function on a GPU resource, signing in on first use.

    The relay is the data path: the access token minted for the relay goes straight
    to it, and raiversed only publishes the discovery document. Nothing here debits
    a wallet; the relay does.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        grant_store: GrantStore | None = None,
        http: httpx2.AsyncClient | None = None,
        announce: Announce = announce_on_stderr,
        stdout: Writer = _write_stdout,
        stderr: Writer = _write_stderr,
    ) -> None:
        self._settings = settings
        self._owns_http = http is None
        self._http = http or build_http_client(timeout_seconds=DEFAULT_TIMEOUT_SECONDS)
        self._store: GrantStore = grant_store or FileGrantStore(settings.grant_path)
        self._announce = announce
        self._stdout = stdout
        self._stderr = stderr
        self._session_lock = asyncio.Lock()
        self._token_lock = asyncio.Lock()
        self._session: _Session | None = None

    @classmethod
    def from_environment(cls) -> RaiversedClient:
        return cls(settings=load_settings(os.environ))

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def execute(
        self,
        resource: str,
        code: str,
        args: tuple[object, ...],
        kwargs: dict[str, object],
        *,
        gpus: int,
        timeout_secs: int,
        python: str,
        context: str = "mine",
    ) -> object:
        encoded_args = encode_call(args, kwargs)
        if len(code.encode("utf-8")) + len(encoded_args) > MAX_JOB_BYTES:
            raise ERR.RUN_004()
        session = await self._get_session()
        token = await self._access_token(session)
        body = {
            "resource": resource,
            "context": context,
            "code": code,
            "args": encoded_args,
            "gpus": gpus,
            "timeoutSecs": timeout_secs,
            "pythonVersion": python,
        }
        try:
            async with self._http.stream(
                "POST",
                f"{session.relay_url}/gpu/v1/jobs",
                json=body,
                headers={
                    "authorization": f"Bearer {token}",
                    "accept": "application/x-ndjson",
                },
                timeout=httpx2.Timeout(
                    DEFAULT_TIMEOUT_SECONDS, read=timeout_secs + QUEUE_MARGIN_SECONDS
                ),
                follow_redirects=False,
            ) as response:
                if response.status_code != _OK:
                    error_body = await _read_error_body(response)
                    if response.status_code == _UNPROCESSABLE:
                        python_error = _python_unavailable(error_body, python)
                        if python_error is not None:
                            raise python_error
                    raise await self._refusal(response.status_code, error_body)
                confirmed = response.headers.get("x-raiversed-python")
                if confirmed != python:
                    reported = confirmed if confirmed is not None else "missing"
                    raise ERR.RUN_015(
                        f"the relay did not confirm Python {python} "
                        f"(reported: {reported}); the relay may be older than this SDK supports",
                        details={"requested": python, "reported": reported},
                    )
                return await self._collect(resource, response)
        except httpx2.HTTPError as err:
            raise ERR.RUN_001(cause=err) from err

    async def _get_session(self) -> _Session:
        async with self._session_lock:
            if self._session is None:
                discovery = await fetch_discovery(
                    self._http, self._settings.raiversed_url, DEFAULT_TIMEOUT_SECONDS
                )
                if discovery.relay_url is None:
                    raise ERR.RUN_001("GPU sharing is not configured on this raiversed deployment")
                auth = build_auth_client(
                    discovery.issuer, discovery.sdk_client_id, self._http, DEFAULT_TIMEOUT_SECONDS
                )
                self._session = _Session(
                    relay_url=discovery.relay_url,
                    grant_id=f"{discovery.issuer}#{discovery.sdk_client_id}",
                    auth=auth,
                    grants=GrantManager(auth=auth, store=self._store),
                )
            return self._session

    async def _access_token(self, session: _Session) -> str:
        async with self._token_lock:
            if not await session.grants.has(session.grant_id):
                await self._sign_in(session)
            try:
                token = await session.grants.get_access_token(
                    session.grant_id, resource=session.relay_url
                )
            except AuthAiError as err:
                if err.code != _GRANT_UNUSABLE:
                    raise
                await self._sign_in(session)
                token = await session.grants.get_access_token(
                    session.grant_id, resource=session.relay_url
                )
            return token.access_token

    async def _sign_in(self, session: _Session) -> None:
        await sign_in(
            session.auth, session.grants, session.grant_id, session.relay_url, self._announce
        )

    async def _refusal(self, status: int, body: bytes) -> RaiversedError:
        code = _error_code(body)
        if status == httpx2.codes.PAYMENT_REQUIRED:
            session = await self._require_session()
            top_up_url = UserAi(session.auth, session.grants, session.grant_id).wallet.topup_url()
            return InsufficientCreditError(top_up_url)
        if code == "no_accessible_gpu":
            return ERR.RUN_017(details={"status": status})
        if code in ("gpu_unavailable", "resource_unavailable"):
            return ERR.RUN_016(details={"status": status})
        if code in ("invalid_resource", "invalid_context"):
            return ERR.RUN_013(details={"status": status, "code": code})
        if code == "resource_busy":
            return ERR.RUN_007(details={"status": status})
        return await self._refusal_by_status(status)

    async def _refusal_by_status(self, status: int) -> RaiversedError:
        if status == httpx2.codes.UNAUTHORIZED:
            session = await self._require_session()
            session.grants.invalidate(session.grant_id, session.relay_url)
            return ERR.RUN_006(details={"status": status})
        if status in (httpx2.codes.FORBIDDEN, httpx2.codes.NOT_FOUND):
            return ERR.RUN_006(details={"status": status})
        if status == httpx2.codes.CONTENT_TOO_LARGE:
            return ERR.RUN_004(details={"status": status})
        if status in (httpx2.codes.TOO_MANY_REQUESTS, httpx2.codes.SERVICE_UNAVAILABLE):
            return ERR.RUN_007(details={"status": status})
        return ERR.RUN_008(details={"status": status})

    async def _require_session(self) -> _Session:
        session = self._session
        if session is None:
            session = await self._get_session()
        return session

    async def _collect(self, resource: str, response: httpx2.Response) -> object:
        results: list[object] = []
        failure: ErrorEvent | None = None
        async for event in read_events(response):
            match event:
                case StdoutEvent(text=text):
                    self._stdout(_printable(text))
                case StderrEvent(text=text):
                    self._stderr(_printable(text))
                case QueuedEvent(position=position):
                    self._stderr(f"Waiting for a GPU ({resource}), position {position}\n")
                case ResultEvent(data=data):
                    if results:
                        raise ERR.RUN_005("the GPU job sent more than one result")
                    results.append(decode_result(data))
                case ErrorEvent():
                    failure = event
                case StartedEvent() | DoneEvent():
                    pass
        if failure is not None:
            raise RemoteExecutionError(
                _printable(failure.ename),
                _printable(failure.evalue),
                [_printable(line) for line in failure.traceback],
            )
        if not results:
            raise ERR.RUN_005("the GPU job ended without a result")
        return results[0]
