from __future__ import annotations

import base64
import io
import json
import pickle
from typing import Any

import numpy as np
import pytest

from raiversed.codec import decode_result, encode_call
from raiversed.errors import RaiversedError


def _b64(payload: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")


def _unb64(text: str) -> Any:
    return json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))


def test_call_arguments_round_trip_through_the_node_format() -> None:
    encoded = encode_call((1, "two", None, [3.5, True]), {"key": {"nested": 2}})

    assert _unb64(encoded) == [[1, "two", None, [3.5, True]], {"key": {"nested": 2}}]


def test_bytes_use_the_bytes_tag_and_are_url_safe() -> None:
    encoded = encode_call((b"\xfb\xff",), {})

    assert _unb64(encoded) == [[{"__bytes__": "-_8"}], {}]


def test_tuples_are_sent_as_arrays() -> None:
    assert _unb64(encode_call(((1, 2),), {})) == [[[1, 2]], {}]


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_numbers_are_refused(value: float) -> None:
    with pytest.raises(RaiversedError) as caught:
        encode_call((value,), {})

    assert caught.value.code == "RUN_003"


def test_dictionary_keys_must_be_strings() -> None:
    with pytest.raises(RaiversedError) as caught:
        encode_call(({1: "x"},), {})

    assert caught.value.code == "RUN_003"


def test_unsupported_types_are_refused_by_name() -> None:
    with pytest.raises(RaiversedError) as caught:
        encode_call((object(),), {})

    assert caught.value.code == "RUN_003"
    assert "object" in caught.value.message


def test_nesting_beyond_the_limit_is_refused() -> None:
    value: list[object] = []
    for _ in range(80):
        value = [value]

    with pytest.raises(RaiversedError) as caught:
        encode_call((value,), {})

    assert caught.value.code == "RUN_003"


def test_results_decode_scalars_containers_and_bytes() -> None:
    data = base64.urlsafe_b64encode(
        json.dumps({"a": [1, 2.5, None], "raw": {"__bytes__": "AAE"}}).encode()
    ).decode()

    assert decode_result(data) == {"a": [1, 2.5, None], "raw": b"\x00\x01"}


def test_arrays_round_trip_through_npy_without_pickle() -> None:
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    buffer = _npy_bytes(array)
    payload = {
        "__ndarray__": base64.urlsafe_b64encode(buffer).decode().rstrip("="),
        "dtype": "float32",
        "shape": [2, 3],
    }
    data = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    decoded = decode_result(data)

    assert isinstance(decoded, np.ndarray)
    assert np.array_equal(decoded, array)


def test_pickled_arrays_are_refused_on_the_way_back() -> None:
    buffer = _npy_bytes(np.array([object()], dtype=object), allow_pickle=True)
    payload = {"__ndarray__": base64.urlsafe_b64encode(buffer).decode().rstrip("=")}
    data = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    with pytest.raises(RaiversedError) as caught:
        decode_result(data)

    assert caught.value.code == "RUN_005"


def test_pickle_payloads_are_never_decoded() -> None:
    blob = base64.urlsafe_b64encode(pickle.dumps({"x": 1})).decode().rstrip("=")

    with pytest.raises(RaiversedError) as caught:
        decode_result(blob)

    assert caught.value.code == "RUN_005"


@pytest.mark.parametrize("text", ["NaN", "Infinity", '{"a": NaN}'])
def test_non_standard_json_constants_are_refused(text: str) -> None:
    data = base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")

    with pytest.raises(RaiversedError) as caught:
        decode_result(data)

    assert caught.value.code == "RUN_005"


def test_invalid_base64_is_refused_instead_of_silently_dropped() -> None:
    with pytest.raises(RaiversedError) as caught:
        decode_result("!!!!")

    assert caught.value.code == "RUN_005"


def test_unknown_value_shapes_are_refused() -> None:
    data = base64.urlsafe_b64encode(b'{"__bytes__": 5}').decode().rstrip("=")

    with pytest.raises(RaiversedError) as caught:
        decode_result(data)

    assert caught.value.code == "RUN_005"


def test_dictionaries_with_marker_keys_are_escaped_and_round_trip() -> None:
    value = {"__bytes__": "AAE", "kind": "x"}
    argument = _unb64(encode_call((value,), {}))[0][0]

    assert "__escaped__" in argument
    data = base64.urlsafe_b64encode(json.dumps(argument).encode()).decode().rstrip("=")

    assert decode_result(data) == value


def test_tag_objects_with_extra_fields_are_refused() -> None:
    data = (
        base64.urlsafe_b64encode(json.dumps({"__bytes__": "AAE", "kind": "x"}).encode())
        .decode()
        .rstrip("=")
    )

    with pytest.raises(RaiversedError) as caught:
        decode_result(data)

    assert caught.value.code == "RUN_005"


def test_malformed_escaped_dictionaries_are_refused() -> None:
    data = (
        base64.urlsafe_b64encode(json.dumps({"__escaped__": "nope"}).encode()).decode().rstrip("=")
    )

    with pytest.raises(RaiversedError) as caught:
        decode_result(data)

    assert caught.value.code == "RUN_005"


def test_overflowed_json_floats_are_refused() -> None:
    data = base64.urlsafe_b64encode(b"1e9999").decode().rstrip("=")

    with pytest.raises(RaiversedError) as caught:
        decode_result(data)

    assert caught.value.code == "RUN_005"


def test_npz_archives_are_refused_instead_of_returned() -> None:
    buffer = io.BytesIO()
    np.savez(buffer, a=np.array([1]))
    payload = {
        "__ndarray__": base64.urlsafe_b64encode(buffer.getvalue()).decode().rstrip("="),
        "dtype": "int64",
        "shape": [1],
    }
    data = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    with pytest.raises(RaiversedError) as caught:
        decode_result(data)

    assert caught.value.code == "RUN_005"


@pytest.mark.parametrize("raw", [b"", b"PK\x03\x04"])
def test_truncated_array_payloads_are_refused(raw: bytes) -> None:
    payload = {"__ndarray__": base64.urlsafe_b64encode(raw).decode().rstrip("=")}
    data = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    with pytest.raises(RaiversedError) as caught:
        decode_result(data)

    assert caught.value.code == "RUN_005"


def _npy_bytes(array: np.ndarray[Any, Any], *, allow_pickle: bool = False) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=allow_pickle)
    return buffer.getvalue()


def test_arrays_are_sent_as_npy_without_pickle() -> None:
    encoded = encode_call((np.array([1, 2], dtype=np.int64),), {})

    argument = _unb64(encoded)[0][0]
    assert argument["dtype"] == "int64"
    assert argument["shape"] == [2]
    assert "__ndarray__" in argument


def test_object_arrays_cannot_be_sent() -> None:
    with pytest.raises(RaiversedError) as caught:
        encode_call((np.array([object()], dtype=object),), {})

    assert caught.value.code == "RUN_003"
