from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs

import httpx2
from auth_ai import DeviceAuthorization

ISSUER = "https://auth.example"
RAIVERSED = "https://raiversed.example"
RELAY = "https://relay.example"
CLIENT_ID = "raiversed-sdk"
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
RESOURCE = "gpu://u-ada/rig-1"
DEVICE_CODE = "device-secret-7f3a"
USER_CODE = "ABCD-EFGH"


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def ndjson(events: list[dict[str, Any]]) -> bytes:
    return b"".join(json.dumps(event, separators=(",", ":")).encode() + b"\n" for event in events)


def result_event(value: object) -> dict[str, Any]:
    return {"type": "result", "data": b64url(json.dumps(value).encode())}


@dataclass
class FakeWorld:
    """An identity provider and a relay that behave like auth-service and the relay."""

    discovery: dict[str, Any] | None = None
    discovery_status: int = 200
    poll_script: list[str] = field(default_factory=list)
    omit_refresh_token: bool = False
    refresh_failures_left: int = 0
    refresh_status: int = 200
    relay_status: int = 200
    relay_transport_error: Exception | None = None
    relay_bodies: list[bytes] = field(default_factory=list)
    relay_chunks: list[bytes] | None = None
    relay_error_body: dict[str, Any] | None = None
    relay_error_chunks: list[bytes] | None = None
    relay_error_read_error: Exception | None = None
    relay_error_stream: _Chunks | None = None
    # "auto" echoes the requested pythonVersion; None omits the header.
    relay_python_header: str | None = "auto"
    relay_raw_body: bytes | None = None
    device_requests: int = 0
    token_requests: list[dict[str, str]] = field(default_factory=list)
    relay_requests: list[httpx2.Request] = field(default_factory=list)
    issued_tokens: list[str] = field(default_factory=list)
    revoked: list[str] = field(default_factory=list)

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        origin = f"{request.url.scheme}://{request.url.host}"
        path = request.url.path
        if origin == RAIVERSED and path == "/api/gpu/discovery":
            return self._discovery_answer()
        if origin == ISSUER and path == "/.well-known/openid-configuration":
            return httpx2.Response(200, json=_metadata())
        if origin == ISSUER and path == "/device":
            return self._device_code()
        if origin == ISSUER and path == "/token":
            return self._token(request)
        if origin == ISSUER and path == "/revoke":
            self.revoked.append(parse_qs(request.content.decode())["token"][0])
            return httpx2.Response(200, json={})
        if origin == RELAY and path == "/gpu/v1/jobs":
            return self._relay(request)
        return httpx2.Response(404, json={"error": "unknown"})

    def _discovery_answer(self) -> httpx2.Response:
        if self.discovery_status != 200:
            return httpx2.Response(self.discovery_status)
        body = (
            self.discovery
            if self.discovery is not None
            else {
                "issuer": ISSUER,
                "relayUrl": RELAY,
                "sdkClientId": CLIENT_ID,
                "install": [],
                "snippet": "",
            }
        )
        return httpx2.Response(200, json=body)

    def _device_code(self) -> httpx2.Response:
        self.device_requests += 1
        return httpx2.Response(
            200,
            json={
                "device_code": DEVICE_CODE,
                "user_code": USER_CODE,
                "verification_uri": f"{ISSUER}/device",
                "verification_uri_complete": f"{ISSUER}/device?user_code={USER_CODE}",
                "expires_in": 600,
                "interval": 1,
            },
        )

    def _token(self, request: httpx2.Request) -> httpx2.Response:
        form = {key: values[0] for key, values in parse_qs(request.content.decode()).items()}
        self.token_requests.append(form)
        if form["grant_type"] == DEVICE_GRANT:
            if self.poll_script:
                return httpx2.Response(400, json={"error": self.poll_script.pop(0)})
            return self._issue()
        if form["grant_type"] != "refresh_token":
            return httpx2.Response(400, json={"error": "unsupported_grant_type"})
        if self.refresh_status != 200:
            return httpx2.Response(self.refresh_status, json={"error": "server_error"})
        if self.refresh_failures_left:
            self.refresh_failures_left -= 1
            return httpx2.Response(400, json={"error": "invalid_grant"})
        return self._issue()

    def _issue(self) -> httpx2.Response:
        token = f"access-{len(self.issued_tokens) + 1}"
        self.issued_tokens.append(token)
        body: dict[str, Any] = {
            "access_token": token,
            "token_type": "Bearer",
            "expires_in": 3600,
            "scope": "openid offline_access gpu:execute",
        }
        if not self.omit_refresh_token:
            body["refresh_token"] = f"refresh-{len(self.token_requests)}"
        return httpx2.Response(200, json=body)

    def _relay(self, request: httpx2.Request) -> httpx2.Response:
        self.relay_requests.append(request)
        if self.relay_transport_error is not None:
            raise self.relay_transport_error
        if self.relay_status != 200:
            if self.relay_error_chunks is not None:
                self.relay_error_stream = _Chunks(
                    self.relay_error_chunks, self.relay_error_read_error
                )
                return httpx2.Response(
                    self.relay_status,
                    stream=self.relay_error_stream,
                    headers={"content-type": "application/json"},
                )
            if self.relay_raw_body is not None:
                return httpx2.Response(
                    self.relay_status,
                    content=self.relay_raw_body,
                    headers={"content-type": "application/json"},
                )
            body = (
                self.relay_error_body
                if self.relay_error_body is not None
                else {"error": {"code": "x"}}
            )
            return httpx2.Response(self.relay_status, json=body)
        headers = self._python_headers(request)
        if self.relay_chunks is not None:
            return httpx2.Response(200, stream=_Chunks(self.relay_chunks), headers=headers)
        return httpx2.Response(200, content=self.relay_bodies.pop(0), headers=headers)

    def _python_headers(self, request: httpx2.Request) -> dict[str, str]:
        if self.relay_python_header is None:
            return {}
        if self.relay_python_header != "auto":
            return {"x-raiversed-python": self.relay_python_header}
        try:
            requested = json.loads(request.content).get("pythonVersion")
        except ValueError:
            requested = None
        return {"x-raiversed-python": requested} if isinstance(requested, str) else {}


class _Chunks(httpx2.AsyncByteStream):
    def __init__(self, chunks: list[bytes], error: Exception | None = None) -> None:
        self._chunks = chunks
        self._error = error
        self.produced = 0

    async def __aiter__(self) -> Any:
        for chunk in self._chunks:
            self.produced += len(chunk)
            yield chunk
        if self._error is not None:
            raise self._error


def _metadata() -> dict[str, Any]:
    return {
        "issuer": ISSUER,
        "authorization_endpoint": f"{ISSUER}/authorize",
        "token_endpoint": f"{ISSUER}/token",
        "device_authorization_endpoint": f"{ISSUER}/device",
        "revocation_endpoint": f"{ISSUER}/revoke",
        "jwks_uri": f"{ISSUER}/jwks",
        "id_token_signing_alg_values_supported": ["ES256"],
    }


def http_client(world: FakeWorld) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(world.handler), follow_redirects=False)


@dataclass
class Recorder:
    stdout: list[str] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)
    stream: list[tuple[str, str]] = field(default_factory=list)
    announced: list[DeviceAuthorization] = field(default_factory=list)

    def write_stdout(self, text: str) -> None:
        self.stdout.append(text)
        self.stream.append(("stdout", text))

    def write_stderr(self, text: str) -> None:
        self.stderr.append(text)
        self.stream.append(("stderr", text))

    def announce(self, authorization: DeviceAuthorization) -> None:
        self.announced.append(authorization)
