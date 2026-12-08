from __future__ import annotations

import base64
import importlib
import io
import json
import math
import zipfile
from typing import TYPE_CHECKING, Final

from .errors import ERR

if TYPE_CHECKING:
    from types import ModuleType

_MAX_DEPTH: Final = 64
_TAG_BYTES: Final = "__bytes__"
_TAG_NDARRAY: Final = "__ndarray__"
_TAG_ESCAPED: Final = "__escaped__"
_NDARRAY_FIELDS: Final = frozenset({_TAG_NDARRAY, "dtype", "shape"})
_RESERVED_KEYS: Final = frozenset({_TAG_BYTES, _TAG_NDARRAY, _TAG_ESCAPED})


def _numpy() -> ModuleType | None:
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    padded = text + "=" * (-len(text) % 4)
    try:
        return base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
    except ValueError as err:
        raise ERR.RUN_005(cause=err) from None


def _refuse_constant(name: str) -> object:
    raise ValueError(f"non-standard JSON constant: {name}")


def _encode(value: object, depth: int) -> object:
    if depth > _MAX_DEPTH:
        raise ERR.RUN_003("the value nests too deeply to be sent")
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ERR.RUN_003("non-finite numbers cannot be sent")
        return value
    if isinstance(value, bytes | bytearray):
        return {_TAG_BYTES: _b64encode(bytes(value))}
    if isinstance(value, list | tuple):
        return [_encode(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return _encode_dict(value, depth)
    numpy = _numpy()
    if numpy is not None and isinstance(value, numpy.ndarray):
        return _encode_array(numpy, value)
    raise ERR.RUN_003(f"unsupported type: {type(value).__name__}")


def _encode_dict(value: dict[object, object], depth: int) -> dict[str, object]:
    if not all(isinstance(key, str) for key in value):
        raise ERR.RUN_003("dictionary keys must be strings")
    if _RESERVED_KEYS.intersection(value):
        return {_TAG_ESCAPED: [[key, _encode(item, depth + 1)] for key, item in value.items()]}
    return {str(key): _encode(item, depth + 1) for key, item in value.items()}


def _encode_array(numpy: ModuleType, array: object) -> dict[str, object]:
    buffer = io.BytesIO()
    try:
        numpy.save(buffer, array, allow_pickle=False)
    except ValueError as err:
        raise ERR.RUN_003(
            "only arrays of plain numeric or string types can be sent", cause=err
        ) from None
    return {
        _TAG_NDARRAY: _b64encode(buffer.getvalue()),
        "dtype": str(numpy.asarray(array).dtype),
        "shape": list(numpy.asarray(array).shape),
    }


def _decode(payload: object, depth: int) -> object:
    if depth > _MAX_DEPTH:
        raise ERR.RUN_005()
    if payload is None or isinstance(payload, bool | int | str):
        return payload
    if isinstance(payload, float):
        if not math.isfinite(payload):
            raise ERR.RUN_005()
        return payload
    if isinstance(payload, list):
        return [_decode(item, depth + 1) for item in payload]
    if isinstance(payload, dict):
        return _decode_dict(payload, depth)
    raise ERR.RUN_005()


def _decode_dict(payload: dict[object, object], depth: int) -> object:
    if _TAG_ESCAPED in payload:
        return _decode_escaped(payload, depth)
    if _TAG_BYTES in payload:
        if set(payload) != {_TAG_BYTES}:
            raise ERR.RUN_005()
        return _b64decode(_text(payload[_TAG_BYTES]))
    if _TAG_NDARRAY in payload:
        if not set(payload) <= _NDARRAY_FIELDS:
            raise ERR.RUN_005()
        return _load_array(_b64decode(_text(payload[_TAG_NDARRAY])))
    return {str(key): _decode(item, depth + 1) for key, item in payload.items()}


def _decode_escaped(payload: dict[object, object], depth: int) -> dict[str, object]:
    pairs = payload[_TAG_ESCAPED]
    if set(payload) != {_TAG_ESCAPED} or not isinstance(pairs, list):
        raise ERR.RUN_005()
    decoded: dict[str, object] = {}
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
            raise ERR.RUN_005()
        decoded[pair[0]] = _decode(pair[1], depth + 1)
    return decoded


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise ERR.RUN_005()
    return value


def _load_array(data: bytes) -> object:
    numpy = _numpy()
    if numpy is None:
        raise ERR.RUN_003("reading arrays needs numpy: install raiversed[numpy]")
    try:
        loaded = numpy.load(io.BytesIO(data), allow_pickle=False)
    except (EOFError, OSError, ValueError, zipfile.BadZipFile) as err:
        raise ERR.RUN_005(cause=err) from None
    if not isinstance(loaded, numpy.ndarray):
        raise ERR.RUN_005()
    return loaded


def encode_call(args: tuple[object, ...], kwargs: dict[str, object]) -> str:
    """The job's `args`: URL-safe base64 of the JSON pair `[positional, keyword]`."""
    payload = [
        [_encode(argument, 0) for argument in args],
        {key: _encode(value, 0) for key, value in kwargs.items()},
    ]
    return _b64encode(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def decode_result(data: str) -> object:
    """The value of a `result` event: URL-safe base64 of the encoded JSON value."""
    try:
        payload: object = json.loads(_b64decode(data), parse_constant=_refuse_constant)
    except ValueError as err:
        raise ERR.RUN_005(cause=err) from None
    return _decode(payload, 0)
