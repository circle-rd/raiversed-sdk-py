from __future__ import annotations

import asyncio
import os
import stat
import tempfile
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from .errors import ERR

_OWNER_ONLY_MASK: Final = 0o077
_DIRECTORY_MODE: Final = 0o700
_FILE_MODE: Final = 0o600


class _StoreFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1]
    grants: dict[str, str]


class FileGrantStore:
    """Refresh tokens kept in a JSON file readable by the owner only.

    The file is written atomically (temporary file, then rename) and refused when
    its mode lets other users read it. The provider rotates the refresh token on
    every use, so each write replaces the previous value of its grant.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    async def get(self, grant_id: str) -> str | None:
        return (await asyncio.to_thread(self._load)).get(grant_id)

    async def set(self, grant_id: str, refresh_token: str) -> None:
        grants = await asyncio.to_thread(self._load)
        grants[grant_id] = refresh_token
        await asyncio.to_thread(self._write, grants)

    async def delete(self, grant_id: str) -> None:
        grants = await asyncio.to_thread(self._load)
        if grants.pop(grant_id, None) is not None:
            await asyncio.to_thread(self._write, grants)

    def _load(self) -> dict[str, str]:
        try:
            mode = stat.S_IMODE(self._path.stat().st_mode)
        except FileNotFoundError:
            return {}
        except OSError as err:
            raise ERR.RUN_011(cause=err) from None
        if mode & _OWNER_ONLY_MASK:
            raise ERR.RUN_011("The sign-in file is readable by other users: restrict it to 0600")
        try:
            stored = _StoreFile.model_validate_json(self._path.read_bytes())
        except (OSError, ValidationError, ValueError):
            raise ERR.RUN_011() from None
        return dict(stored.grants)

    def _write(self, grants: dict[str, str]) -> None:
        directory = self._path.parent
        try:
            directory.mkdir(parents=True, exist_ok=True, mode=_DIRECTORY_MODE)
            body = _StoreFile(version=1, grants=grants).model_dump_json().encode("utf-8")
            descriptor, temporary = tempfile.mkstemp(dir=directory, prefix=".grants-")
        except OSError as err:
            raise ERR.RUN_011(cause=err) from None
        try:
            with os.fdopen(descriptor, "wb") as handle:
                os.fchmod(handle.fileno(), _FILE_MODE)
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self._path)
        except OSError as err:
            Path(temporary).unlink(missing_ok=True)
            raise ERR.RUN_011(cause=err) from None
