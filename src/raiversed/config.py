from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

from .errors import ERR

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_RAIVERSED_URL: Final = "https://raiversed.com"
RAIVERSED_URL_ENV: Final = "RAIVERSED_URL"
_LOOPBACK_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1"})
_GRANT_FILE_NAME: Final = "grants.json"


@dataclass(frozen=True, slots=True)
class Settings:
    #: Origin of the raiversed deployment, without a trailing slash.
    raiversed_url: str
    #: File holding the refresh tokens of the signed-in machine.
    grant_path: Path


def validate_origin(value: str) -> str:
    """Returns the origin of an absolute URL; raises ValueError for anything else.

    https is required, except on loopback so that a local deployment needs no tunnel.
    """
    parts = urlsplit(value)
    is_loopback = parts.scheme == "http" and (parts.hostname or "") in _LOOPBACK_HOSTS
    if parts.scheme != "https" and not is_loopback:
        raise ValueError("must be https (http is only accepted for localhost)")
    if not parts.hostname:
        raise ValueError("must include a host")
    try:
        _ = parts.port
    except ValueError as err:
        raise ValueError("must contain a valid port") from err
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError("must be an origin: no path, query or fragment")
    if parts.username or parts.password:
        raise ValueError("must not contain credentials")
    return f"{parts.scheme}://{parts.netloc}"


def load_settings(env: Mapping[str, str]) -> Settings:
    try:
        url = validate_origin(env.get(RAIVERSED_URL_ENV, DEFAULT_RAIVERSED_URL))
    except ValueError as err:
        raise ERR.RUN_014(f"{RAIVERSED_URL_ENV} {err}", cause=err) from None
    return Settings(
        raiversed_url=url, grant_path=_config_home(env) / "raiversed" / _GRANT_FILE_NAME
    )


def _config_home(env: Mapping[str, str]) -> Path:
    configured = env.get("XDG_CONFIG_HOME", "")
    if configured and Path(configured).is_absolute():
        return Path(configured)
    return Path.home() / ".config"
