from __future__ import annotations

import ast
import math
from collections.abc import Callable
from math import pi
from typing import Any

import numpy as np
import pytest

from raiversed.errors import RaiversedError
from raiversed.packaging import package_function

PY = "3.14"

LIMIT = 3


def factorial(n: int) -> int:
    return 1 if n <= 1 else n * factorial(n - 1)


def passthrough(function: Callable[..., Any]) -> Callable[..., Any]:
    return function


def run_like_node(
    code: str, args: tuple[object, ...] = (), kwargs: dict[str, object] | None = None
) -> object:
    namespace: dict[str, object] = {}
    indented = "\n".join("    " + line for line in code.splitlines())
    exec(f"def __call__(*args, **kwargs):\n{indented}\n", namespace)  # noqa: S102
    call = namespace["__call__"]
    assert callable(call)
    return call(*args, **(kwargs or {}))


def _refusal(function: Callable[..., Any]) -> RaiversedError:
    with pytest.raises(RaiversedError) as caught:
        package_function(function, PY)
    return caught.value


def test_definition_is_sent_followed_by_the_call_of_its_arguments() -> None:
    def add(a: int, b: int = 2) -> int:
        return a + b

    code = package_function(add, PY)

    assert code.splitlines()[-1] == "return add(*args, **kwargs)"
    assert "def add(a, b=2):" in code
    assert run_like_node(code, (1,)) == 3
    assert run_like_node(code, (), {"a": 4, "b": 5}) == 9


def test_decorators_and_annotations_are_not_sent() -> None:
    @passthrough
    def tagged(value: str) -> str:
        return value.upper()

    code = package_function(tagged, PY)

    assert "@" not in code
    assert "->" not in code
    assert ": str" not in code
    assert run_like_node(code, ("abc",)) == "ABC"


def test_imported_modules_are_recreated_inside_the_sandbox() -> None:
    def total(values: list[float]) -> float:
        return float(np.sum(values))

    code = package_function(total, PY)

    assert "import numpy as np" in code
    assert run_like_node(code, ([1.0, 2.0],)) == 3.0


def test_nested_helpers_reuse_the_module_imports_of_the_function() -> None:
    def total(values: list[float]) -> float:
        def add(left: float, right: float) -> float:
            return float(np.sum([left, right]))

        result = 0.0
        for value in values:
            result = add(result, value)
        return result

    code = package_function(total, PY)

    assert "import numpy as np" in code
    assert run_like_node(code, ([1.0, 2.0, 3.0],)) == 6.0


def test_nested_helpers_cannot_read_module_constants() -> None:
    def uses_constant() -> int:
        def helper() -> int:
            return LIMIT

        return helper()

    refusal = _refusal(uses_constant)

    assert refusal.code == "RUN_002"
    assert "LIMIT" in refusal.message


def test_builtins_and_recursion_are_allowed() -> None:
    code = package_function(factorial, PY)

    assert run_like_node(code, (5,)) == 120


def test_multiline_strings_keep_their_content() -> None:
    def text() -> str:
        return """first
second"""

    assert run_like_node(package_function(text, PY)) == "first\nsecond"


def test_module_constants_are_refused_with_their_names() -> None:
    def uses_constant() -> int:
        return LIMIT

    refusal = _refusal(uses_constant)

    assert refusal.code == "RUN_002"
    assert "LIMIT" in refusal.message


def test_imported_names_that_are_not_modules_are_refused() -> None:
    def area(radius: float) -> float:
        return pi * radius * radius

    assert _refusal(area).code == "RUN_002"


def test_closures_are_refused() -> None:
    offset = 2

    def shifted(value: int) -> int:
        return value + offset

    refusal = _refusal(shifted)

    assert refusal.code == "RUN_002"
    assert "enclosing scope" in refusal.message
    assert "offset" in refusal.message


def test_async_functions_are_refused() -> None:
    async def later() -> int:
        return 1

    assert _refusal(later).code == "RUN_002"


def test_lambdas_and_callables_are_refused() -> None:
    assert _refusal(lambda value: value).code == "RUN_002"
    assert _refusal(math.sqrt).code == "RUN_002"


def test_functions_without_source_are_refused() -> None:
    namespace: dict[str, Any] = {}
    exec("def generated():\n    return 1\n", namespace)  # noqa: S102

    assert _refusal(namespace["generated"]).code == "RUN_002"


def test_default_values_must_be_literals() -> None:
    def with_default(value: int = LIMIT) -> int:
        return value

    assert _refusal(with_default).code == "RUN_002"


def test_literal_defaults_are_sent() -> None:
    def greet(name: str = "team", *, times: int = 2) -> str:
        return name * times

    code = package_function(greet, PY)

    assert run_like_node(code) == "teamteam"


def test_the_package_is_valid_python() -> None:
    def echo(value: object) -> object:
        return value

    ast.parse(package_function(echo, PY))


def test_python_target_is_validated() -> None:
    def add(a: int, b: int) -> int:
        return a + b

    for bad in ("3.11", "3.15", "3.13.1", "3", "banana", ""):
        with pytest.raises(RaiversedError) as caught:
            package_function(add, bad)
        assert caught.value.code == "RUN_013"


def test_source_newer_than_the_target_grammar_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def add(a: int, b: int) -> int:
        return a + b

    class FakeAst:
        def __getattr__(self, name: str) -> object:
            return getattr(ast, name)

        def unparse(self, node: object) -> str:
            return 'total = t"total {a}"'

    monkeypatch.setattr("raiversed.packaging.ast", FakeAst())

    for target in ("3.12", "3.13"):
        with pytest.raises(RaiversedError) as caught:
            package_function(add, target)
        assert caught.value.code == "RUN_013"
        assert isinstance(caught.value.__cause__, SyntaxError)
        assert "(line" not in caught.value.message


def test_explicit_supported_python_versions_are_accepted() -> None:
    def add(a: int, b: int) -> int:
        return a + b

    for target in ("3.12", "3.13", "3.14"):
        code = package_function(add, target)
        assert "def add(a, b):" in code
