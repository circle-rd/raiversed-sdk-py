from __future__ import annotations

import base64
import json
import stat
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
from auth_ai import AuthAiError, DeviceAuthorization

from raiversed.auth import announce_on_stderr
from raiversed.client import MAX_ERROR_BODY_BYTES, RaiversedClient
from raiversed.errors import InsufficientCreditError, RaiversedError, RemoteExecutionError
from raiversed.grant_store import FileGrantStore

from .fakes import (
    DEVICE_CODE,
    DEVICE_GRANT,
    ISSUER,
    RELAY,
    RESOURCE,
    USER_CODE,
    FakeWorld,
    Recorder,
    ndjson,
    result_event,
)

if TYPE_CHECKING:
    from raiversed.config import Settings

    from .conftest import ClientFactory

CODE = "def add(a, b):\n    return a + b\n"


async def call(
    client: RaiversedClient, *args: object, python: str = "3.12", **kwargs: object
) -> object:
    return await client.execute(
        RESOURCE,
        CODE,
        args,
        dict(kwargs),
        gpus=1,
        timeout_secs=60,
        python=python,
    )


def decode_job_args(world: FakeWorld) -> Any:
    body = json.loads(world.relay_requests[-1].content)
    padded = body["args"] + "=" * (-len(body["args"]) % 4)
    return json.loads(base64.urlsafe_b64decode(padded))


async def test_first_run_signs_in_then_returns_the_remote_value(
    world: FakeWorld, make_client: ClientFactory, recorder: Recorder, settings: Settings
) -> None:
    world.poll_script = ["authorization_pending"]
    world.relay_bodies = [ndjson([{"type": "stdout", "text": "hi\n"}, result_event(5)])]

    value = await call(make_client(), 2, 3)

    assert value == 5
    assert [item.user_code for item in recorder.announced] == [USER_CODE]
    assert world.device_requests == 1
    assert recorder.stdout == ["hi\n"]
    request = world.relay_requests[-1]
    assert request.url == f"{RELAY}/gpu/v1/jobs"
    body = json.loads(request.content)
    assert body["resource"] == RESOURCE
    assert body["context"] == "mine"
    assert request.headers["authorization"] == f"Bearer {world.issued_tokens[-1]}"
    body = json.loads(request.content)
    assert body["gpus"] == 1
    assert body["timeoutSecs"] == 60
    assert body["code"] == CODE
    assert decode_job_args(world) == [[2, 3], {}]
    assert stat.S_IMODE(settings.grant_path.stat().st_mode) == 0o600


async def test_second_run_reuses_the_stored_grant_without_approval(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_bodies = [ndjson([result_event(1)]), ndjson([result_event(2)])]

    assert await call(make_client(), 1, 0) == 1
    assert await call(make_client(), 2, 0) == 2

    assert world.device_requests == 1


async def test_device_code_and_access_token_never_reach_the_output(
    world: FakeWorld, make_client: ClientFactory, recorder: Recorder
) -> None:
    world.relay_bodies = [ndjson([result_event(1)])]

    await call(make_client(), 1, 0)

    output = "".join(recorder.stdout + recorder.stderr)
    assert DEVICE_CODE not in output
    assert all(DEVICE_CODE not in repr(item) for item in recorder.announced)
    assert all(token not in output for token in world.issued_tokens)


async def test_stdout_and_stderr_stream_in_order_with_terminal_sequences_removed(
    world: FakeWorld, make_client: ClientFactory, recorder: Recorder
) -> None:
    world.relay_bodies = [
        ndjson(
            [
                {"type": "stdout", "text": "\x1b[31mred\x1b[0m\n"},
                {"type": "stderr", "text": "warn\tx\r"},
                {"type": "stdout", "text": "done\n"},
                result_event(None),
            ]
        )
    ]

    assert await call(make_client()) is None

    assert recorder.stream == [
        ("stdout", "[31mred[0m\n"),
        ("stderr", "warn\tx\r"),
        ("stdout", "done\n"),
    ]


async def test_remote_exception_raises_with_a_sanitised_traceback(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_bodies = [
        ndjson(
            [
                {
                    "type": "error",
                    "ename": "ValueError",
                    "evalue": "bad\x1b]0;title\x07",
                    "traceback": ["Traceback", "\x1b[1mline\x1b[0m"],
                }
            ]
        )
    ]

    with pytest.raises(RemoteExecutionError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_009"
    assert caught.value.ename == "ValueError"
    assert "\x1b" not in caught.value.evalue
    assert caught.value.traceback == ("Traceback", "[1mline[0m")


async def test_stream_without_result_is_a_protocol_error(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_bodies = [ndjson([{"type": "stdout", "text": "partial"}])]

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_005"


async def test_two_results_are_a_protocol_error(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_bodies = [ndjson([result_event(1), result_event(2)])]

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_005"


async def test_oversized_event_line_is_refused(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    oversized = b'{"type":"stdout","text":"' + b"a" * (1024 * 1024 + 16) + b'"}\n'
    world.relay_bodies = [oversized]

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_005"


async def test_event_split_across_network_chunks_is_reassembled(
    world: FakeWorld, make_client: ClientFactory, recorder: Recorder
) -> None:
    body = ndjson([{"type": "stdout", "text": "joined"}, result_event(9)])
    world.relay_chunks = [body[:7], body[7:20], body[20:]]

    assert await call(make_client(), 1) == 9
    assert recorder.stdout == ["joined"]


async def test_payment_required_raises_insufficient_credit_with_top_up_url(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 402

    with pytest.raises(InsufficientCreditError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_010"
    assert caught.value.top_up_url == f"{ISSUER}/profile"


@pytest.mark.parametrize(
    ("status", "body_code", "code"),
    [
        (403, "no_accessible_gpu", "RUN_017"),
        (503, "gpu_unavailable", "RUN_016"),
        (503, "resource_unavailable", "RUN_016"),
        (400, "invalid_resource", "RUN_013"),
        (400, "invalid_context", "RUN_013"),
        (429, "resource_busy", "RUN_007"),
    ],
)
async def test_relay_refusal_codes_map_to_registry_codes(
    world: FakeWorld,
    make_client: ClientFactory,
    status: int,
    body_code: str,
    code: str,
) -> None:
    world.relay_status = status
    world.relay_error_body = {"error": {"code": body_code}}

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == code


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "RUN_006"),
        (403, "RUN_006"),
        (404, "RUN_006"),
        (413, "RUN_004"),
        (429, "RUN_007"),
        (503, "RUN_007"),
        (500, "RUN_008"),
    ],
)
async def test_relay_refusals_map_to_registry_codes(
    world: FakeWorld, make_client: ClientFactory, status: int, code: str
) -> None:
    world.relay_status = status

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == code


async def test_refused_grant_restarts_the_device_flow_once(
    world: FakeWorld, make_client: ClientFactory, settings: Settings
) -> None:
    store = FileGrantStore(settings.grant_path)
    await store.set(f"{ISSUER}#raiversed-sdk", "stale-refresh")
    world.refresh_failures_left = 1
    world.relay_bodies = [ndjson([result_event(3)])]

    assert await call(make_client(), 1) == 3
    assert world.device_requests == 1


async def test_missing_refresh_token_at_sign_in_is_refused(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.omit_refresh_token = True

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_012"


async def test_pending_and_slow_down_polls_are_retried_until_approval(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.poll_script = ["authorization_pending", "slow_down", "authorization_pending"]
    world.relay_bodies = [ndjson([result_event(4)])]

    assert await call(make_client(), 1) == 4
    polls = [form for form in world.token_requests if form["grant_type"] == DEVICE_GRANT]
    assert len(polls) == 4


async def test_denied_approval_raises_the_sign_in_error(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.poll_script = ["access_denied"]

    with pytest.raises(AuthAiError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "OIDC_005"


async def test_discovery_without_relay_is_unavailable(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.discovery = {"issuer": ISSUER, "relayUrl": None, "sdkClientId": "raiversed-sdk"}

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_001"


async def test_discovery_without_the_relay_field_is_unavailable(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.discovery = {"issuer": ISSUER, "sdkClientId": "raiversed-sdk"}

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_001"


async def test_empty_discovery_is_an_invalid_response(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.discovery = {}

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_005"


async def test_discovery_server_error_is_unavailable(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.discovery_status = 500

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_001"


async def test_discovery_with_an_insecure_issuer_is_an_invalid_response(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.discovery = {
        "issuer": "http://auth.example",
        "relayUrl": RELAY,
        "sdkClientId": "raiversed-sdk",
    }

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_005"


async def test_oversized_job_is_refused_before_any_request(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    payload = b"x" * (17 * 1024 * 1024)

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), payload)

    assert caught.value.code == "RUN_004"
    assert world.relay_requests == []
    assert world.device_requests == 0


async def test_the_job_size_limit_counts_utf8_bytes(
    world: FakeWorld, make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("raiversed.client.MAX_JOB_BYTES", 8)

    with pytest.raises(RaiversedError) as caught:
        await make_client().execute(
            RESOURCE, "ééééé", (), {}, gpus=1, timeout_secs=60, python="3.12"
        )

    assert caught.value.code == "RUN_004"
    assert world.relay_requests == []


async def test_relay_transport_failure_is_a_service_error(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_transport_error = httpx2.ConnectError("connection refused")

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_001"


async def test_unserialisable_argument_is_refused(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), {1, 2})

    assert caught.value.code == "RUN_003"


async def test_provider_failure_on_refresh_propagates_without_a_new_sign_in(
    world: FakeWorld, make_client: ClientFactory, settings: Settings
) -> None:
    store = FileGrantStore(settings.grant_path)
    await store.set(f"{ISSUER}#raiversed-sdk", "valid-refresh")
    world.refresh_status = 500

    with pytest.raises(AuthAiError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "OIDC_003"
    assert world.device_requests == 0


def test_device_prompt_names_the_page_and_the_code_only(capsys: pytest.CaptureFixture[str]) -> None:
    authorization = DeviceAuthorization(
        user_code=USER_CODE,
        verification_uri=f"{ISSUER}/device",
        verification_uri_complete=None,
        expires_in=600,
        expires_at=0,
        interval=5,
    )

    announce_on_stderr(authorization)

    err = capsys.readouterr().err
    assert f"{ISSUER}/device" in err
    assert USER_CODE in err
    assert DEVICE_CODE not in err


def test_device_prompt_strips_control_characters(capsys: pytest.CaptureFixture[str]) -> None:
    authorization = DeviceAuthorization(
        user_code=f"{USER_CODE}\x1b[2J",
        verification_uri=f"{ISSUER}/device\x1b]0;title\x07",
        verification_uri_complete=None,
        expires_in=600,
        expires_at=0,
        interval=5,
    )

    announce_on_stderr(authorization)

    err = capsys.readouterr().err
    assert "\x1b" not in err
    assert "\x07" not in err
    assert USER_CODE in err


async def test_closing_the_client_closes_its_own_http_client(settings: Settings) -> None:
    client = RaiversedClient(settings=settings)

    await client.aclose()

    assert client._http.is_closed


def test_environment_configuration_builds_a_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAIVERSED_URL", "http://localhost:3000")

    client = RaiversedClient.from_environment()

    assert client._settings.raiversed_url == "http://localhost:3000"


async def test_python_version_is_sent_in_the_job_body(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_bodies = [ndjson([result_event(1)])]

    assert await call(make_client(), 1, python="3.13") == 1
    body = json.loads(world.relay_requests[-1].content)
    assert body["pythonVersion"] == "3.13"


async def test_missing_python_header_fails_closed(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_bodies = [ndjson([result_event(1)])]
    world.relay_python_header = None

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_015"


async def test_mismatched_python_header_fails_closed(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_bodies = [ndjson([result_event(1)])]
    world.relay_python_header = "3.14"

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1, python="3.12")

    assert caught.value.code == "RUN_015"
    assert caught.value.details is not None
    assert caught.value.details["requested"] == "3.12"
    assert caught.value.details["reported"] == "3.14"


async def test_python_unavailable_422_maps_to_run_015_with_available_versions(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 422
    world.relay_error_body = {
        "error": {"code": "python_unavailable", "message": "nope", "available": ["3.14"]}
    }

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1, python="3.12")

    assert caught.value.code == "RUN_015"
    assert caught.value.details is not None
    assert caught.value.details["requested"] == "3.12"
    assert caught.value.details["available"] == "3.14"


async def test_python_unavailable_422_without_available_list(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 422
    world.relay_error_body = {"error": {"code": "python_unavailable"}}

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1, python="3.13")

    assert caught.value.code == "RUN_015"


@pytest.mark.parametrize(
    "error_body",
    [
        {"error": {"code": "something_else"}},
        {"error": "not-an-object"},
        {"unexpected": True},
        ["not", "an", "object"],
    ],
)
async def test_422_without_python_unavailable_keeps_run_008(
    world: FakeWorld, make_client: ClientFactory, error_body: object
) -> None:
    world.relay_status = 422
    world.relay_error_body = error_body  # type: ignore[assignment]

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_008"


async def test_422_with_unreadable_body_keeps_run_008(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 422
    world.relay_raw_body = b"\x00\xff not json" * 64

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_008"


async def test_streamed_422_without_python_unavailable_keeps_run_008(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 422
    world.relay_error_chunks = [b'{"error":', b'{"code":"something_else"}}']

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_008"


async def test_streamed_python_unavailable_422_maps_to_run_015(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 422
    world.relay_error_chunks = [
        b'{"error":{"code":"python_unavailable",',
        b'"available":["3.13","3.14"]}}',
    ]

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1, python="3.12")

    assert caught.value.code == "RUN_015"
    assert caught.value.details is not None
    assert caught.value.details["available"] == "3.13, 3.14"


async def test_refusal_body_read_stops_at_the_cap(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 500
    world.relay_error_chunks = [b"x" * 1024] * 64

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_008"
    assert world.relay_error_stream is not None
    assert world.relay_error_stream.produced == MAX_ERROR_BODY_BYTES


async def test_unreadable_payment_required_body_still_raises_insufficient_credit(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 402
    world.relay_error_chunks = [b'{"error":{"code":"x"}}']
    world.relay_error_read_error = httpx2.ReadError("connection reset")

    with pytest.raises(InsufficientCreditError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_010"
    assert caught.value.top_up_url == f"{ISSUER}/profile"


async def test_unreadable_unauthorized_body_still_refuses_the_resource(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 401
    world.relay_error_chunks = [b'{"error":{"code":"x"}}']
    world.relay_error_read_error = httpx2.ReadError("connection reset")

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_006"


async def test_unreadable_422_body_keeps_run_008(
    world: FakeWorld, make_client: ClientFactory
) -> None:
    world.relay_status = 422
    world.relay_error_chunks = [b'{"error":{"code":"python_unavailable"}}']
    world.relay_error_read_error = httpx2.ReadError("connection reset")

    with pytest.raises(RaiversedError) as caught:
        await call(make_client(), 1)

    assert caught.value.code == "RUN_008"
