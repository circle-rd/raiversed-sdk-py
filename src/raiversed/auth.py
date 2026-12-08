from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Final

from auth_ai import AuthClient, AuthClientConfig

from .errors import ERR

if TYPE_CHECKING:
    from collections.abc import Callable

    import httpx2
    from auth_ai import DeviceAuthorization, GrantManager

type Announce = Callable[[DeviceAuthorization], None]

# The device flow never redirects, but auth-ai validates a redirect URI at construction.
_UNUSED_REDIRECT_URI: Final = "http://127.0.0.1/"
DEVICE_SCOPES: Final = ("openid", "offline_access", "gpu:execute")


def build_auth_client(
    issuer: str, client_id: str, http: httpx2.AsyncClient, timeout_seconds: float
) -> AuthClient:
    config = AuthClientConfig(
        issuer=issuer,
        client_id=client_id,
        redirect_uri=_UNUSED_REDIRECT_URI,
        timeout_seconds=timeout_seconds,
    )
    return AuthClient(config, http_client=http)


def _printable(text: str) -> str:
    return "".join(char for char in text if char.isprintable())


def announce_on_stderr(authorization: DeviceAuthorization) -> None:
    target = _printable(authorization.verification_uri_complete or authorization.verification_uri)
    user_code = _printable(authorization.user_code)
    sys.stderr.write(
        f"Approve this machine on raiversed at {target} and enter the code {user_code}\n"
    )
    sys.stderr.flush()


async def sign_in(
    auth: AuthClient,
    grants: GrantManager,
    grant_id: str,
    relay_url: str,
    announce: Announce,
) -> None:
    authorization = await auth.request_device_code(DEVICE_SCOPES, resource=relay_url)
    announce(authorization)
    tokens = await auth.poll_device_token(authorization)
    if tokens.refresh_token is None:
        raise ERR.RUN_012()
    await grants.save(grant_id, tokens.refresh_token)
