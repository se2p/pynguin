# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Builds the representation of the module under test that LLM prompts include.

The search-time prompts describe the module under test in one of the
representations of :class:`pynguin.configuration.ContextRepresentation`: its source,
its signatures, or a ``.pyi``-style stub.  A representation that exceeds the
character budget is reduced in stages, each applied only if the previous one did
not suffice:

1. comments are stripped;
2. function bodies are replaced by ``...``, keeping signatures and the first line
   of docstrings; the bodies of callables that are not targets of the query are
   replaced first;
3. the context is truncated.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import io
import logging
import tokenize
from pathlib import Path
from typing import TYPE_CHECKING

import typeshed_client

import pynguin.configuration as config
from pynguin.refinement.api_signatures import describe_module_api

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator
    from types import ModuleType

_logger = logging.getLogger(__name__)

TRUNCATION_MARKER = "\n# ... [truncated: source exceeds max_context_chars] ...\n"

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def read_module_source(module: ModuleType) -> str:
    """Reads the source code of a module.

    Prefers reading the source file on disk: ``inspect.getsource()`` triggers
    ``inspect.unwrap()``, which checks ``hasattr(module, '__wrapped__')``.  If the
    module defines a module-level ``__getattr__`` (PEP 562), that lookup executes
    instrumented code while the tracer is inactive, causing a
    ``TracingAbortedException``.

    Args:
        module: The module.

    Returns:
        The module's source code.

    Raises:
        OSError: If the source code cannot be retrieved.
        TypeError: If the module is a built-in module.
    """
    with contextlib.suppress(Exception):
        source_file = _source_file(module)
        if source_file is not None:
            return source_file.read_text(encoding="utf-8")
    return inspect.getsource(module)


def _source_file(module: ModuleType) -> Path | None:
    source_file = inspect.getsourcefile(module) or getattr(module, "__file__", None)
    if source_file and Path(source_file).exists():
        return Path(source_file)
    return None


def _docstring_first_line(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
        return None
    docstring = ast.get_docstring(node)
    if not docstring:
        return None
    return next((line.strip() for line in docstring.splitlines() if line.strip()), None)


def _docstring_literal(first_line: str) -> str | None:
    if '"""' in first_line or first_line.endswith(("\\", '"')):
        return None
    return f'"""{first_line}"""'


def _docstring_statement(node: ast.AST) -> list[ast.stmt]:
    first_line = _docstring_first_line(node)
    return [] if first_line is None else [ast.Expr(ast.Constant(first_line))]


def _ellipsis() -> ast.stmt:
    return ast.Expr(ast.Constant(Ellipsis))


def _child_blocks(node: ast.AST) -> Iterator[list[ast.stmt]]:
    """Yields the statement blocks nested in a compound statement.

    Args:
        node: A compound statement (``if``, ``try``, ``with``, ``match``, a loop), or
            an exception handler or match case of one.

    Yields:
        The statement lists of its blocks, including those of its exception
        handlers and match cases.
    """
    for field in ("body", "orelse", "finalbody"):
        children = getattr(node, field, None)
        if isinstance(children, list):
            yield children
    for field in ("handlers", "cases"):
        for clause in getattr(node, field, None) or ():
            yield from _child_blocks(clause)


def _value_free(node: ast.stmt, *, plain: bool) -> ast.stmt | None:
    """Turns a (class or module level) assignment into a declaration without value.

    Args:
        node: The statement.
        plain: Whether to also keep assignments without annotation.

    Returns:
        ``name: annotation`` for an annotated assignment, ``name = ...`` for an
        assignment to plain names if ``plain`` is set, None for any other statement.
    """
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return ast.AnnAssign(target=node.target, annotation=node.annotation, simple=1)
    if (
        plain
        and isinstance(node, ast.Assign)
        and all(isinstance(t, ast.Name) for t in node.targets)
    ):
        return ast.Assign(targets=node.targets, value=ast.Constant(Ellipsis), lineno=0)
    return None


def _skeleton(nodes: list[ast.stmt], *, stub: bool, in_class: bool = False) -> list[ast.stmt]:
    """Keeps the signatures of the classes and functions among some statements.

    Declarations nested in compound statements (e.g. a function defined in an
    ``if`` or ``try`` block) are kept in place of the compound statement.

    Args:
        nodes: The statements of a module or class body.
        stub: Whether to build a stub (imports and value-free declarations, no
            docstrings) instead of signatures (annotated declarations, value-free
            class attributes such as enum members, and first docstring lines).
        in_class: Whether the statements belong to a class body.

    Returns:
        The kept statements.
    """
    kept: list[ast.stmt] = []
    for node in nodes:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            docstring = [] if stub else _docstring_statement(node)
            node.body = [*docstring, _ellipsis()]
            kept.append(node)
        elif isinstance(node, ast.ClassDef):
            docstring = [] if stub else _docstring_statement(node)
            body = _skeleton(node.body, stub=stub, in_class=True)
            node.body = [*docstring, *body] or [_ellipsis()]
            kept.append(node)
        elif stub and isinstance(node, ast.Import | ast.ImportFrom):
            kept.append(node)
        elif (declaration := _value_free(node, plain=stub or in_class)) is not None:
            kept.append(declaration)
        else:
            for block in _child_blocks(node):
                kept.extend(_skeleton(block, stub=stub, in_class=in_class))
    return kept


def _unparse_skeleton(source: str, *, stub: bool) -> str:
    tree = ast.parse(source)
    skeleton = ast.unparse(ast.Module(body=_skeleton(tree.body, stub=stub), type_ignores=[]))
    first_line = None if stub else _docstring_first_line(tree)
    if first_line is not None and (literal := _docstring_literal(first_line)) is not None:
        skeleton = f"{literal}\n\n{skeleton}"
    return skeleton.strip() + "\n"


def signatures_view(source: str) -> str:
    """Renders the signatures of a module's classes and functions.

    Args:
        source: The module's source code.

    Returns:
        The module, class and function signatures with type hints and the first
        line of their docstrings, without function bodies.

    Raises:
        SyntaxError: If the source cannot be parsed.
    """
    return _unparse_skeleton(source, stub=False)


def generated_stub(source: str) -> str:
    """Generates a ``.pyi``-style stub from a module's source.

    Args:
        source: The module's source code.

    Returns:
        The imports, value-free module and class level declarations, and class and
        function signatures with ``...`` bodies.

    Raises:
        SyntaxError: If the source cannot be parsed.
    """
    return _unparse_skeleton(source, stub=True)


def find_stub_file(module: ModuleType) -> Path | None:
    """Finds an existing stub for a module.

    Args:
        module: The module.

    Returns:
        The ``.pyi`` file next to the module's source file if there is one,
        otherwise the stub typeshed (or an installed stub package) provides, or None.
    """
    with contextlib.suppress(Exception):
        source_file = _source_file(module)
        if source_file is not None and (local_stub := source_file.with_suffix(".pyi")).exists():
            return local_stub
    try:
        stub = typeshed_client.get_stub_file(module.__name__)
    except Exception:  # noqa: BLE001
        _logger.debug("Looking up a typeshed stub for %s failed", module.__name__, exc_info=True)
        return None
    # The lookup may also return a package's ``.py`` source, which is no stub.
    return stub if stub is not None and stub.suffix == ".pyi" else None


def _lines(source: str) -> list[str]:
    """Splits source code into lines, at the same line breaks as the tokenizer.

    ``str.splitlines`` also splits at characters such as form feeds, which would
    shift the line numbers relative to those of the tokenizer and parser.

    Args:
        source: The source code.

    Returns:
        The lines, with their line breaks.
    """
    return io.StringIO(source, newline="").readlines()


def strip_comments(source: str) -> str:
    """Removes the comments from source code.

    Lines that only held a comment are removed; code lines keep their content.

    Args:
        source: The source code.

    Returns:
        The source without comments, or the unchanged source if it cannot be
        tokenized.
    """
    comments: dict[int, int] = {}
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                comments[token.start[0]] = token.start[1]
    except (tokenize.TokenError, SyntaxError):
        return source
    if not comments:
        return source
    lines = _lines(source)
    stripped: list[str] = []
    for number, line in enumerate(lines, start=1):
        column = comments.get(number)
        if column is None:
            stripped.append(line)
        elif code := line[:column].rstrip():
            stripped.append(code + "\n")
    return "".join(stripped)


def _outermost_functions(
    nodes: list[ast.stmt], prefix: str = ""
) -> Iterator[tuple[str, _FunctionNode]]:
    """Yields the functions and methods that are not nested in another function.

    Args:
        nodes: The statements to search.
        prefix: The qualified name of the enclosing class, with a trailing dot.

    Yields:
        The qualified name and node of each function.
    """
    for node in nodes:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            yield f"{prefix}{node.name}", node
        elif isinstance(node, ast.ClassDef):
            yield from _outermost_functions(node.body, f"{prefix}{node.name}.")
        else:
            for block in _child_blocks(node):
                yield from _outermost_functions(block, prefix)


def collapse_bodies(source: str, collapse: Callable[[str], bool]) -> str:
    """Replaces function bodies by ``...``, keeping signatures and docstring first lines.

    Args:
        source: The source code.
        collapse: Decides, given its qualified name, whether to replace the body of
            a function or method.

    Returns:
        The source with the selected bodies replaced, or the unchanged source if it
        cannot be parsed.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    lines = _lines(source)
    replacements: list[tuple[int, int, list[str]]] = []
    for name, node in _outermost_functions(tree.body):
        first = node.body[0]
        end = node.end_lineno
        if not collapse(name) or end is None:
            continue
        # A body that starts on the line of the header cannot be cut by lines.  The
        # offset counts UTF-8 bytes, which equal characters in pure indentation.
        indent = lines[first.lineno - 1][: first.col_offset]
        if indent.strip():
            continue
        first_line = _docstring_first_line(node)
        literal = None if first_line is None else _docstring_literal(first_line)
        body = [] if literal is None else [f"{indent}{literal}\n"]
        replacements.append((first.lineno - 1, end, [*body, f"{indent}...\n"]))
    for start, end, body in reversed(replacements):
        lines[start:end] = body
    return "".join(lines)


def _is_target(name: str, targets: Collection[str]) -> bool:
    # A class is targeted through its constructor.
    return name in targets or (name.endswith(".__init__") and name[: -len(".__init__")] in targets)


def reduce_to_budget(source: str, max_chars: int, targets: Collection[str] = ()) -> str:
    """Reduces a context in stages until it fits the character budget.

    Args:
        source: The context.
        max_chars: The budget; a value <= 0 disables it.
        targets: The qualified names of the callables the query targets, whose
            bodies are kept longest.

    Returns:
        The context, unchanged if it fits the budget.
    """
    if max_chars <= 0 or len(source) <= max_chars:
        return source
    original_size = len(source)
    stages: list[tuple[str, Callable[[str], str]]] = [("comments stripped", strip_comments)]
    if targets:
        stages.append((
            "non-target bodies replaced",
            lambda code: collapse_bodies(code, lambda name: not _is_target(name, targets)),
        ))
    stages.append(("all bodies replaced", lambda code: collapse_bodies(code, lambda _: True)))
    for stage, reduce in stages:
        source = reduce(source)
        if len(source) <= max_chars:
            _logger.info(
                "Module context (%d chars) exceeds max_context_chars (%d); %s (%d chars).",
                original_size,
                max_chars,
                stage,
                len(source),
            )
            return source
    _logger.warning(
        "Module context (%d chars) exceeds max_context_chars (%d); truncating.",
        original_size,
        max_chars,
    )
    return source[:max_chars] + TRUNCATION_MARKER


def _representation(module: ModuleType, representation: config.ContextRepresentation) -> str:
    """Builds the unreduced representation of a module.

    Args:
        module: The module.
        representation: The requested representation.

    Returns:
        The representation.

    Raises:
        OSError: If no representation can be built from a source or stub file.
        TypeError: If the module is a built-in module without a stub.
        SyntaxError: If the module's source cannot be parsed.
    """
    if representation == config.ContextRepresentation.STUB:
        stub_file = find_stub_file(module)
        if stub_file is not None:
            return stub_file.read_text(encoding="utf-8")
        return generated_stub(read_module_source(module))
    source = read_module_source(module)
    if representation == config.ContextRepresentation.SIGNATURES:
        return signatures_view(source)
    return source


def build_module_context(
    module: ModuleType,
    representation: config.ContextRepresentation,
    max_chars: int,
    targets: Collection[str] = (),
) -> str:
    """Builds the context describing a module for a search-time prompt.

    Falls back to the signatures of the imported module's members if the requested
    representation cannot be built, e.g. because the source cannot be read.

    Args:
        module: The module under test.
        representation: The requested representation.
        max_chars: The character budget; a value <= 0 disables it.
        targets: The qualified names of the callables the query targets.

    Returns:
        The context.
    """
    try:
        context = _representation(module, representation)
    except (OSError, TypeError, SyntaxError, UnicodeDecodeError) as error:
        _logger.warning(
            "Could not build the %s context of %s (%s); sending its signatures instead.",
            representation.value,
            module.__name__,
            error,
        )
        context = describe_module_api(module, max_chars=None)
    return reduce_to_budget(context, max_chars, targets)
