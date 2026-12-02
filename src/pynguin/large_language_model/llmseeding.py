#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""LLM-based seeding of the constant pool and of a per-type object pool.

Before the search iterations start, the LLM can be asked for literals that are
relevant to the module under test (:func:`parse_llm_constants`) and for short
sequences that construct objects of the module's parameter types
(:func:`build_object_pool`).  The constants extend the constant provider of the
test factory; the construction sequences form an :class:`LLMObjectPool` that the
test factory reuses whenever it needs an object of a pooled type.
"""

from __future__ import annotations

import ast
import dataclasses
import logging
import re
import typing
from typing import TYPE_CHECKING

import libcst as cst

import pynguin.utils.statistics.stats as stat
from pynguin.analyses.constants import ConstantPool, ConstantTypes
from pynguin.analyses.typesystem import Instance, ProperType, UnionType
from pynguin.large_language_model.client import extract_python_code
from pynguin.large_language_model.parsing.deserializer import (
    ParseStatus,
    deserialize_code_to_testcases,
)
from pynguin.testcase.execution_observers import RemoteReturnTypeObserver
from pynguin.utils import randomness
from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pynguin.testcase.testcase as tc
    from pynguin.analyses.module import TestCluster
    from pynguin.testcase.execution import AbstractTestCaseExecutor

_LOGGER = logging.getLogger(__name__)

_CONSTANT_TYPES: dict[str, type] = {tp.__name__: tp for tp in typing.get_args(ConstantTypes)}

_BUILD_FUNCTION_PATTERN = re.compile(r"^test_build_(\d+)_\d+$")


def parse_llm_constants(response: str | None, max_per_type: int) -> ConstantPool:
    """Parse the LLM's answer to the constant pool prompt into a constant pool.

    The answer is expected to hold a Python dict literal mapping the type names
    ``int``, ``float``, ``str`` and ``bytes`` to lists of literals.  It is
    evaluated with :func:`ast.literal_eval`, so no code is executed.  Values
    whose exact type does not match their key (e.g., ``True`` under ``int``) are
    skipped, and at most *max_per_type* distinct values are kept per type.

    Args:
        response: The raw LLM response.
        max_per_type: The maximum number of values kept per type.

    Returns:
        A constant pool with the parsed values; empty if nothing could be parsed.
    """
    pool = ConstantPool()
    code = extract_python_code(response)
    if not code:
        return pool
    try:
        parsed = ast.literal_eval(code)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        _LOGGER.warning("Could not parse the LLM constant pool answer as a dict literal.")
        return pool
    if not isinstance(parsed, dict):
        _LOGGER.warning("The LLM constant pool answer is not a dict literal.")
        return pool
    for key, values in parsed.items():
        tp_ = _CONSTANT_TYPES.get(key) if isinstance(key, str) else None
        if tp_ is None or not isinstance(values, list | tuple | set):
            continue
        added = 0
        for value in values:
            if added >= max_per_type:
                break
            # Exact type check: bool is a subclass of int but not an int constant.
            if type(value) is not tp_ or value in pool.get_all_constants_for(tp_):
                continue
            pool.add_constant(typing.cast("ConstantTypes", value))
            added += 1
    return pool


def _raw_types_of(typ: ProperType) -> list[type]:
    if isinstance(typ, Instance):
        raw = typ.type.raw_type
        return [raw] if isinstance(raw, type) else []
    if isinstance(typ, UnionType):
        return [raw for item in typ.items for raw in _raw_types_of(item)]
    return []


def _is_poolable(raw: type) -> bool:
    # Builtins (int, str, list, object, ...) are produced by literal and
    # collection generation already.
    return raw.__module__ != "builtins"


def select_object_pool_types(test_cluster: TestCluster, max_types: int) -> list[type]:
    """Select the parameter types the LLM is asked to construct.

    Collects the non-builtin classes that parameters of the callables under test
    are annotated with, and orders them by how many parameters need them.

    Args:
        test_cluster: The test cluster of the module under test.
        max_types: The maximum number of types to return.

    Returns:
        At most *max_types* classes, most frequently needed first.
    """
    counts: dict[type, int] = {}
    for accessible in test_cluster.accessible_objects_under_test:
        if not isinstance(accessible, GenericCallableAccessibleObject):
            continue
        for param_type in accessible.inferred_signature.original_parameters.values():
            for raw in _raw_types_of(param_type):
                if _is_poolable(raw):
                    counts[raw] = counts.get(raw, 0) + 1
    ordered = sorted(counts, key=lambda raw: counts[raw], reverse=True)
    return ordered[: max(max_types, 0)]


def qualified_type_name(raw: type) -> str:
    """Return the fully qualified name of a class, as shown to the LLM.

    Args:
        raw: The class.

    Returns:
        The name ``module.QualifiedName``.
    """
    return f"{raw.__module__}.{raw.__qualname__}"


@dataclasses.dataclass(frozen=True)
class PooledSequence:
    """A self-contained statement sequence that constructs one object."""

    test_case: tc.TestCase
    """The statements; they only read variables they bind themselves."""

    variable: str
    """The variable of :attr:`test_case` that holds the constructed object."""


class LLMObjectPool:
    """Per-type pool of LLM-written object construction sequences."""

    def __init__(self) -> None:
        """Create an empty pool."""
        self._sequences: dict[type, list[PooledSequence]] = {}
        self._used = 0

    def add(self, raw: type, sequence: PooledSequence) -> None:
        """Add a construction sequence for a type.

        Args:
            raw: The type the sequence constructs.
            sequence: The construction sequence.
        """
        self._sequences.setdefault(raw, []).append(sequence)

    def sequences_for(self, raw: type) -> list[PooledSequence]:
        """Return every sequence whose type is *raw* or a subclass of it.

        Args:
            raw: The requested type.

        Returns:
            The matching sequences.
        """
        matches: list[PooledSequence] = []
        for pooled_type, sequences in self._sequences.items():
            try:
                is_match = issubclass(pooled_type, raw)
            except TypeError:
                is_match = False
            if is_match:
                matches.extend(sequences)
        return matches

    def has_sequence_for(self, raw: type) -> bool:
        """Is there a sequence for *raw* or one of its subclasses?

        Args:
            raw: The requested type.

        Returns:
            Whether the pool holds a matching sequence.
        """
        return bool(self.sequences_for(raw))

    def random_sequence_for(self, raw: type) -> PooledSequence | None:
        """Pick a random sequence for *raw* or one of its subclasses.

        Args:
            raw: The requested type.

        Returns:
            A matching sequence, or None if there is none.
        """
        matches = self.sequences_for(raw)
        if not matches:
            return None
        return randomness.choice(matches)

    def record_use(self) -> None:
        """Count one reuse of a pooled sequence and update the statistics."""
        self._used += 1
        stat.track_output_variable(RuntimeVariable.LLMObjectPoolSequencesUsed, self._used)

    @property
    def used(self) -> int:
        """The number of times a pooled sequence was reused.

        Returns:
            The number of reuses.
        """
        return self._used

    def __len__(self) -> int:
        return sum(len(sequences) for sequences in self._sequences.values())


def _split_build_functions(code: str) -> list[tuple[int, str]]:
    """Split LLM code into one source per ``test_build_<i>_<k>`` function.

    Every source keeps the module-level imports, so each function can be
    deserialized on its own and stays associated with its type index.

    Args:
        code: The extracted LLM code.

    Returns:
        Pairs of the type index and the function's source with the imports.
    """
    try:
        module = cst.parse_module(code)
    except cst.ParserSyntaxError:
        _LOGGER.warning("Could not parse the LLM object pool answer.")
        return []
    imports = [
        stmt
        for stmt in module.body
        if isinstance(stmt, cst.SimpleStatementLine)
        and all(isinstance(small, cst.Import | cst.ImportFrom) for small in stmt.body)
    ]
    functions: list[tuple[int, str]] = []
    for stmt in module.body:
        if not isinstance(stmt, cst.FunctionDef):
            continue
        match = _BUILD_FUNCTION_PATTERN.match(stmt.name.value)
        if match is None:
            continue
        source = module.with_changes(body=[*imports, stmt]).code
        functions.append((int(match.group(1)), source))
    return functions


def _to_candidate(test_case: tc.TestCase, raw: type) -> PooledSequence | None:
    """Turn a deserialized function into a construction sequence for *raw*.

    Drops raw ``assert`` statements and everything after the statement whose
    variable holds the constructed object: the last binding known to be of type
    *raw* (or a subclass of it), or else the last binding of unknown type.  The
    runtime type of an unknown binding is checked by :func:`build_object_pool`.

    Args:
        test_case: The deserialized function body.
        raw: The type the function was asked to construct.

    Returns:
        The candidate sequence, or None if the function cannot be used.
    """
    for index in reversed(range(test_case.size())):
        stmt = test_case.get_statement(index)
        if stmt.is_raw_assertion:
            test_case.remove_statement(index)
    last_known = last_unknown = None
    for index, stmt in enumerate(test_case.statements()):
        if not isinstance(stmt.node, cst.SimpleStatementLine):
            # Loops and conditionals are opaque to the search; keep sequences flat.
            return None
        if stmt.bound_variable is None:
            continue
        if stmt.bound_type is None:
            last_unknown = index
        elif _is_subclass(stmt.bound_type, raw):
            last_known = index
    last = last_known if last_known is not None else last_unknown
    if last is None:
        return None
    test_case.chop(last)
    target = test_case.get_statement(last)
    assert target.bound_variable is not None
    return PooledSequence(test_case=test_case, variable=target.bound_variable)


def _is_subclass(bound_type: type | None, raw: type) -> bool:
    if bound_type is None:
        return False
    try:
        return isinstance(bound_type, type) and issubclass(bound_type, raw)
    except TypeError:
        return False


def build_object_pool(
    response: str | None,
    types: Sequence[type],
    test_cluster: TestCluster,
    executor: AbstractTestCaseExecutor,
) -> LLMObjectPool:
    """Build the object pool from the LLM's answer to the object pool prompt.

    Every ``test_build_<i>_<k>`` function is deserialized on its own and turned
    into a construction sequence for ``types[i]``.  A sequence is kept only if
    it executes without an exception and without a timeout, and its result
    variable holds an instance of ``types[i]`` at runtime.

    Args:
        response: The raw LLM response.
        types: The requested types, in the order they were listed in the prompt.
        test_cluster: The test cluster used for deserialization.
        executor: The executor used to check that a sequence runs.

    Returns:
        The object pool; empty if no sequence could be used.
    """
    pool = LLMObjectPool()
    candidates: list[tuple[type, PooledSequence]] = []
    for type_index, source in _split_build_functions(extract_python_code(response)):
        if not 0 <= type_index < len(types):
            continue
        result = deserialize_code_to_testcases(source, test_cluster, create_assertions=False)
        if result.status is ParseStatus.UNPARSEABLE or not result.test_cases:
            continue
        result.test_cases[0].mark_llm_derived()
        candidate = _to_candidate(result.test_cases[0], types[type_index])
        if candidate is not None:
            candidates.append((types[type_index], candidate))
    if not candidates:
        return pool
    with executor.temporarily_add_remote_observer(RemoteReturnTypeObserver()):
        # execute_multiple may be lazy; run every candidate while the observer is added.
        executions = list(
            executor.execute_multiple(candidate.test_case for _, candidate in candidates)
        )
    for (raw, candidate), execution in zip(candidates, executions, strict=True):
        if execution.has_test_exceptions() or execution.timeout:
            continue
        result_index = candidate.test_case.size() - 1
        if not _is_subclass(execution.raw_return_types.get(result_index), raw):
            continue
        pool.add(raw, candidate)
    _LOGGER.info(
        "Added %d of %d LLM construction sequences to the object pool.",
        len(pool),
        len(candidates),
    )
    return pool
