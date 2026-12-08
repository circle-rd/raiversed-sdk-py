from __future__ import annotations

import asyncio
import fcntl
import os
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from .errors import ERR

if TYPE_CHECKING:
    from collections.abc import Iterator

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
    every use, so each write replaces the previous value of its grant. Writers
    hold an inter-process lock so separate SDK processes cannot lose an update.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock_path = path.with_name(f".{path.name}.lock")

    async def get(self, grant_id: str) -> str | None:
        return (await asyncio.to_thread(self._load)).get(grant_id)

    async def set(self, grant_id: str, refresh_token: str) -> None:
        await asyncio.to_thread(self._set, grant_id, refresh_token)

    async def delete(self, grant_id: str) -> None:
        await asyncio.to_thread(self._delete, grant_id)

    def _set(self, grant_id: str, refresh_token: str) -> None:
        with self._locked():
            grants = self._load()
            grants[grant_id] = refresh_token
            self._write(grants)

    def _delete(self, grant_id: str) -> None:
        with self._locked():
            grants = self._load()
            if grants.pop(grant_id, None) is not None:
                self._write(grants)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True, mode=_DIRECTORY_MODE)
            descriptor = os.open(self._lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, _FILE_MODE)
        except OSError as err:
            raise ERR.RUN_011(cause=err) from None
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        except OSError as err:
            raise ERR.RUN_011(cause=err) from None
        finally:
            os.close(descriptor)

    def _load(self) -> dict[str, str]:
        try:
            # O_NONBLOCK keeps a FIFO placed at the sign-in path from blocking the
            # open; the fstat check then refuses anything that is not a regular file.
            descriptor = os.open(self._path, os.O_RDONLY | os.O_NONBLOCK)
        except FileNotFoundError:
            return {}
        except OSError as err:
            raise ERR.RUN_011(cause=err) from None
        try:
            with os.fdopen(descriptor, "rb") as handle:
                descriptor = -1
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ERR.RUN_011("The sign-in path is not a regular file")
                mode = stat.S_IMODE(info.st_mode)
                if mode & _OWNER_ONLY_MASK:
                    raise ERR.RUN_011(
                        "The sign-in file is readable by other users: restrict it to 0600"
                    )
                data = handle.read()
        except OSError as err:
            raise ERR.RUN_011(cause=err) from None
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        try:
            stored = _StoreFile.model_validate_json(data)
        except (ValidationError, ValueError):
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
