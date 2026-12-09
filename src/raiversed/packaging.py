from __future__ import annotations

import ast
import builtins
import inspect
import symtable
import types
from typing import TYPE_CHECKING, Final

from .errors import ERR
from .python_versions import feature_version, validate_python

if TYPE_CHECKING:
    from collections.abc import Callable

_RETURN_STATEMENT: Final = "return {name}(*args, **kwargs)"


def package_function(func: Callable[..., object], python: str) -> str:
    """Source sent to the GPU: the definition alone, then the call of its arguments.

    The decorator is dropped, annotations are removed and default values must be
    literals. Module-level modules the function reads become `import` statements;
    any other global, and any closure variable, is refused because it would not
    exist on the GPU. Pickle is never involved: the code is text. The emitted
    code is parsed again with the grammar of the target `python` so syntax the
    sandbox cannot run is refused locally.
    """
    target = validate_python(python)
    if not isinstance(func, types.FunctionType):
        raise ERR.RUN_002("only plain functions can run on a GPU")
    if inspect.iscoroutinefunction(func):
        raise ERR.RUN_002("async functions cannot run on a GPU")
    if func.__closure__:
        names = ", ".join(sorted(func.__code__.co_freevars))
        raise ERR.RUN_002(f"the function reads variables of its enclosing scope: {names}")
    try:
        source = inspect.getsource(func)
    except (OSError, TypeError) as err:
        raise ERR.RUN_002("the source of the function is not available", cause=err) from None

    definition = _definition(source, func.__name__)
    definition.decorator_list = []
    definition.returns = None
    for argument in _arguments(definition.args):
        argument.annotation = None
    _check_literal_defaults(definition.args)
    normalized = ast.unparse(definition)
    _check_grammar(normalized, target)

    imports = _module_imports(func, _global_references(normalized, func.__name__))
    body = "\n".join([*imports, normalized])
    return body + "\n" + _RETURN_STATEMENT.format(name=func.__name__) + "\n"


def _check_grammar(code: str, python: str) -> None:
    try:
        ast.parse(code, feature_version=feature_version(python))
    except SyntaxError as err:
        raise ERR.RUN_013(
            f"the function source cannot be parsed as Python {python}: {err.msg} "
            f"(line {err.lineno}); adjust the function or choose another python version",
            cause=err,
        ) from None


def _definition(source: str, name: str) -> ast.FunctionDef:
    # A nested function is indented; wrapping it in a block keeps the contents of
    # its multi-line strings untouched, which dedenting them would not.
    indented = source[:1].isspace()
    try:
        module = ast.parse(f"if True:\n{source}" if indented else source)
    except SyntaxError as err:
        raise ERR.RUN_002("the source of the function cannot be parsed", cause=err) from None
    statements = module.body
    if indented:
        if len(statements) != 1 or not isinstance(statements[0], ast.If):
            raise ERR.RUN_002("only a `def` statement can run on a GPU")
        statements = statements[0].body
    if len(statements) != 1 or not isinstance(statements[0], ast.FunctionDef):
        raise ERR.RUN_002("only a `def` statement can run on a GPU")
    definition = statements[0]
    if definition.name != name:
        raise ERR.RUN_002("the source does not define the function")
    return definition


def _arguments(arguments: ast.arguments) -> list[ast.arg]:
    collected = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg is not None:
        collected.append(arguments.vararg)
    if arguments.kwarg is not None:
        collected.append(arguments.kwarg)
    return collected


def _check_literal_defaults(arguments: ast.arguments) -> None:
    defaults = [*arguments.defaults, *(d for d in arguments.kw_defaults if d is not None)]
    for default in defaults:
        try:
            ast.literal_eval(default)
        except (ValueError, TypeError):
            raise ERR.RUN_002("default values must be literals to run on a GPU") from None


def _global_references(source: str, name: str) -> set[str]:
    table = symtable.symtable(source, "<raiversed>", "exec")
    for child in table.get_children():
        if child.get_name() == name and child.get_type() == "function":
            return _table_globals(child) - {name}
    raise ERR.RUN_002("the function could not be analysed")


def _table_globals(table: symtable.SymbolTable) -> set[str]:
    # Helpers, lambdas and comprehensions get their own symbol table: their
    # module references must travel with the function too.
    references = {
        symbol.get_name()
        for symbol in table.get_symbols()
        if symbol.is_global() and symbol.is_referenced()
    }
    for child in table.get_children():
        references |= _table_globals(child)
    return references


def _module_imports(func: types.FunctionType, references: set[str]) -> list[str]:
    imports: list[str] = []
    refused: list[str] = []
    for reference in sorted(references):
        if reference in func.__globals__:
            value = func.__globals__[reference]
            if isinstance(value, types.ModuleType):
                imports.append(_import_line(value, reference))
            else:
                refused.append(reference)
        elif not hasattr(builtins, reference):
            refused.append(reference)
    if refused:
        names = ", ".join(refused)
        raise ERR.RUN_002(
            f"the function reads names that cannot be sent: {names}; import modules "
            "at module level and move other values inside the function"
        )
    return imports


def _import_line(module: types.ModuleType, alias: str) -> str:
    if module.__name__ == alias:
        return f"import {alias}"
    return f"import {module.__name__} as {alias}"
