from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from raiversed.config import DEFAULT_RAIVERSED_URL, load_settings, validate_origin
from raiversed.errors import RaiversedError
from raiversed.grant_store import FileGrantStore


@pytest.mark.parametrize(
    ("value", "origin"),
    [
        ("https://raiversed.com", "https://raiversed.com"),
        ("https://raiversed.com/", "https://raiversed.com"),
        ("http://localhost:8000", "http://localhost:8000"),
        ("http://127.0.0.1", "http://127.0.0.1"),
    ],
)
def test_accepted_origins_are_normalised(value: str, origin: str) -> None:
    assert validate_origin(value) == origin


@pytest.mark.parametrize(
    "value",
    [
        "http://raiversed.example",
        "https://raiversed.com/app",
        "https://raiversed.com/?x=1",
        "https://raiversed.com/#frag",
        "https://user:secret@raiversed.com",
        "ftp://raiversed.com",
        "raiversed.com",
        "https://",
        "https://:443",
        "https://raiversed.com:bad",
        "",
    ],
)
def test_unsafe_origins_are_refused(value: str) -> None:
    with pytest.raises(ValueError, match="must"):
        validate_origin(value)


def test_default_origin_is_the_test_deployment() -> None:
    settings = load_settings({})

    assert settings.raiversed_url == DEFAULT_RAIVERSED_URL == "https://raiversed.com"


def test_environment_overrides_the_origin() -> None:
    assert load_settings({"RAIVERSED_URL": "http://localhost:3000"}).raiversed_url == (
        "http://localhost:3000"
    )


def test_invalid_environment_origin_is_a_configuration_error() -> None:
    with pytest.raises(RaiversedError) as caught:
        load_settings({"RAIVERSED_URL": "http://example.com"})

    assert caught.value.code == "RUN_014"


def test_grant_file_follows_the_xdg_config_home(tmp_path: Path) -> None:
    settings = load_settings({"XDG_CONFIG_HOME": str(tmp_path)})

    assert settings.grant_path == tmp_path / "raiversed" / "grants.json"


def test_relative_xdg_config_home_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    settings = load_settings({"XDG_CONFIG_HOME": "relative/path"})

    assert settings.grant_path == tmp_path / ".config" / "raiversed" / "grants.json"


async def test_grant_round_trip_is_owner_only_and_atomic(tmp_path: Path) -> None:
    path = tmp_path / "raiversed" / "grants.json"
    store = FileGrantStore(path)

    await store.set("issuer#client", "refresh-1")
    await store.set("issuer#client", "refresh-2")

    assert await store.get("issuer#client") == "refresh-2"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert not list(path.parent.glob(".grants-*"))


async def test_a_failed_replace_keeps_the_previous_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "raiversed" / "grants.json"
    store = FileGrantStore(path)
    await store.set("issuer#client", "refresh-1")

    def fail_replace(source: object, target: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("raiversed.grant_store.os.replace", fail_replace)

    with pytest.raises(RaiversedError) as caught:
        await store.set("issuer#client", "refresh-2")

    assert caught.value.code == "RUN_011"
    assert await store.get("issuer#client") == "refresh-1"
    assert not list(path.parent.glob(".grants-*"))


async def test_a_non_regular_sign_in_path_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "grants.json"
    os.mkfifo(path)
    path.chmod(0o600)

    with pytest.raises(RaiversedError) as caught:
        await FileGrantStore(path).get("any")

    assert caught.value.code == "RUN_011"


async def test_missing_grant_and_missing_file_read_as_absent(tmp_path: Path) -> None:
    store = FileGrantStore(tmp_path / "absent.json")

    assert await store.get("issuer#client") is None
    await store.delete("issuer#client")
    assert not (tmp_path / "absent.json").exists()


async def test_delete_removes_only_the_named_grant(tmp_path: Path) -> None:
    store = FileGrantStore(tmp_path / "grants.json")
    await store.set("a", "1")
    await store.set("b", "2")

    await store.delete("a")

    assert await store.get("a") is None
    assert await store.get("b") == "2"


async def test_file_readable_by_other_users_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "grants.json"
    path.write_text(json.dumps({"version": 1, "grants": {}}))
    path.chmod(0o644)

    with pytest.raises(RaiversedError) as caught:
        await FileGrantStore(path).get("any")

    assert caught.value.code == "RUN_011"


async def test_corrupt_file_is_refused_instead_of_reset(tmp_path: Path) -> None:
    path = tmp_path / "grants.json"
    path.write_text("{not json")
    path.chmod(0o600)

    with pytest.raises(RaiversedError) as caught:
        await FileGrantStore(path).set("a", "1")

    assert caught.value.code == "RUN_011"
    assert path.read_text() == "{not json"


async def test_unknown_file_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "grants.json"
    path.write_text(json.dumps({"version": 2, "grants": {}}))
    path.chmod(0o600)

    with pytest.raises(RaiversedError) as caught:
        await FileGrantStore(path).get("a")

    assert caught.value.code == "RUN_011"
