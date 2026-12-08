from __future__ import annotations

from typing import Annotated

import httpx2
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from .config import validate_origin
from .errors import ERR


def _optional_origin(value: str | None) -> str | None:
    return None if value is None else validate_origin(value)


type _Origin = Annotated[str, AfterValidator(validate_origin)]
type _OptionalOrigin = Annotated[str | None, AfterValidator(_optional_origin)]


class Discovery(BaseModel):
    """What the public discovery endpoint tells a machine that wants to sign in."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    issuer: _Origin
    relay_url: _OptionalOrigin = Field(default=None, alias="relayUrl")
    sdk_client_id: str = Field(alias="sdkClientId", min_length=1, max_length=128)


async def fetch_discovery(
    http: httpx2.AsyncClient, raiversed_url: str, timeout_seconds: float
) -> Discovery:
    try:
        response = await http.get(
            f"{raiversed_url}/api/gpu/discovery",
            headers={"accept": "application/json"},
            timeout=timeout_seconds,
            follow_redirects=False,
        )
    except httpx2.HTTPError as err:
        raise ERR.RUN_001(cause=err) from None
    if response.status_code != httpx2.codes.OK:
        raise ERR.RUN_001(details={"status": response.status_code})
    try:
        return Discovery.model_validate(response.json())
    except (ValueError, ValidationError):
        raise ERR.RUN_005() from None
