# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Goal-level descriptions of the callables an uncovered-targets prompt asks for."""

from __future__ import annotations

import dataclasses
import inspect
import sys
from types import FunctionType
from typing import TYPE_CHECKING, Literal

import libcst as cst

from pynguin.analyses.type_inference import HintInference
from pynguin.ga.coveragegoals import AbstractCoverageGoal, BranchGoal, LineCoverageGoal
from pynguin.utils.generic.genericaccessibleobject import (
    GenericConstructor,
    GenericFunction,
    GenericMethod,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import pynguin.ga.computations as ff
    from pynguin.analyses.module import TestCluster
    from pynguin.analyses.typesystem import InferredSignature, TypeInfo
    from pynguin.instrumentation.tracer import SubjectProperties
    from pynguin.large_language_model.population_tests import PopulationTest
    from pynguin.large_language_model.problem_cards import ProblemCard
    from pynguin.testcase.testcase import Statement
    from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject

# How many uncovered lines and branch outcomes a prompt lists per callable.
MAX_GOALS_PER_TARGET = 20


@dataclasses.dataclass(frozen=True)
class TargetDiagnosis:
    """What a prompt tells the LLM about one uncovered callable.

    Attributes:
        cards: Problem cards: diagnoses of why the callable is uncovered.
        uncovered_lines: Line numbers of the uncovered line goals, ascending.
        missing_branches: ``(line, outcome)`` pairs of branch outcomes that were never
            taken, ascending.
        omitted_goals: How many further uncovered goals were left out of the two
            lists above to keep the prompt short.
        population_tests: Tests of the population that come close to covering the
            callable, which the prompt shows for the LLM to extend.
        previous_failure: How the LLM tests of the last answer for the callable
            failed, if all of them did.
    """

    cards: tuple[ProblemCard, ...] = ()
    uncovered_lines: tuple[int, ...] = ()
    missing_branches: tuple[tuple[int, bool], ...] = ()
    omitted_goals: int = 0
    population_tests: tuple[PopulationTest, ...] = ()
    previous_failure: str | None = None

    def __bool__(self) -> bool:
        """Whether the diagnosis tells the LLM anything.

        Returns:
            ``True`` if it has a problem card, a population test or a previous
            failure, or lists an uncovered goal.
        """
        return bool(
            self.cards
            or self.uncovered_lines
            or self.missing_branches
            or self.population_tests
            or self.previous_failure
        )


class PropertyTarget(GenericMethod):
    """The getter or setter of a property, as a target of an uncovered-targets prompt.

    The search never calls it: it only gives the LLM a target for the goals inside
    the accessor's code, which would otherwise belong to no target at all.
    """

    def __init__(
        self,
        owner: TypeInfo,
        accessor: Literal["getter", "setter"],
        function: FunctionType,
        inferred_signature: InferredSignature,
        property_name: str,
    ) -> None:
        """Initializes a new property target.

        Args:
            owner: The class that defines the property.
            accessor: Whether this is the getter or the setter of the property.
            function: The accessor function, i.e., ``fget`` or ``fset``.
            inferred_signature: The signature of the accessor function.
            property_name: The name of the property.
        """
        super().__init__(owner, function, inferred_signature, method_name=property_name)
        self._accessor: Literal["getter", "setter"] = accessor

    @property
    def accessor(self) -> Literal["getter", "setter"]:
        """Whether this is the getter or the setter of the property."""
        return self._accessor

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, PropertyTarget):
            return False
        return self._callable == other._callable and self._accessor == other._accessor

    def __hash__(self) -> int:
        return hash((self._callable, self._accessor))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.owner}, {self.method_name}, {self.accessor})"


def property_targets(test_cluster: TestCluster) -> list[PropertyTarget]:
    """The getters and setters of the properties of the classes under test.

    A class is under test if one of its constructors or methods is an accessible
    object under test. Only properties that the class itself defines and whose
    accessor is a Python function with source code are returned.

    Args:
        test_cluster: The test cluster.

    Returns:
        One target per getter and per setter, in test cluster order.
    """
    owners: dict[type, TypeInfo] = {}
    for accessible in test_cluster.accessible_objects_under_test:
        owner = accessible.owner
        if owner is not None and isinstance(owner.raw_type, type):
            owners.setdefault(owner.raw_type, owner)
    inference = HintInference()
    targets: list[PropertyTarget] = []
    for raw_type, owner in owners.items():
        for name, value in vars(raw_type).items():
            if not isinstance(value, property):
                continue
            accessors: tuple[tuple[Literal["getter", "setter"], object], ...] = (
                ("getter", value.fget),
                ("setter", value.fset),
            )
            for accessor, function in accessors:
                if not isinstance(function, FunctionType):
                    continue
                signature = test_cluster.type_system.infer_type_info(
                    function, type_inference_provider=inference
                )
                targets.append(PropertyTarget(owner, accessor, function, signature, name))
    return targets


class _PropertyAccessCollector(cst.CSTVisitor):
    """Collects the reads and the assignments of an attribute in a statement."""

    def __init__(self, name: str) -> None:
        """Initializes a new collector.

        Args:
            name: The name of the attribute.
        """
        super().__init__()
        self._name = name
        self._not_read: set[int] = set()
        self.reads: list[cst.Attribute] = []
        self.writes: list[cst.Attribute] = []

    def _matching(self, node: cst.BaseExpression) -> cst.Attribute | None:
        if isinstance(node, cst.Attribute) and node.attr.value == self._name:
            return node
        return None

    def visit_Assign(self, node: cst.Assign) -> None:  # noqa: N802
        for target in node.targets:
            if (attribute := self._matching(target.target)) is not None:
                self._not_read.add(id(attribute))
                self.writes.append(attribute)

    def visit_AugAssign(self, node: cst.AugAssign) -> None:  # noqa: N802
        # ``obj.a += x`` reads the attribute (collected below) and assigns it.
        if (attribute := self._matching(node.target)) is not None:
            self.writes.append(attribute)

    def visit_Del(self, node: cst.Del) -> None:  # noqa: N802
        self._not_read.add(id(node.target))

    def visit_Attribute(self, node: cst.Attribute) -> None:  # noqa: N802
        if node.attr.value == self._name and id(node) not in self._not_read:
            self.reads.append(node)


def accesses_target(
    statements: Sequence[Statement], position: int, target: GenericCallableAccessibleObject
) -> bool:
    """Whether the statement at a position calls a target.

    A property target is not called: its getter counts as used by any read of the
    property in the statement, e.g., ``x = obj.a``, ``assert obj.a == 1`` or
    ``with pytest.raises(E): obj.a``, and its setter by an assignment to it, unless
    the receiver is known to be of an unrelated type.

    Args:
        statements: The statements of a test case.
        position: The position of the statement.
        target: The target.

    Returns:
        Whether the statement calls, reads or assigns the target.
    """
    statement = statements[position]
    if not isinstance(target, PropertyTarget):
        return statement.accessible == target
    collector = _PropertyAccessCollector(target.method_name)
    statement.node.visit(collector)
    accesses = collector.reads if target.accessor == "getter" else collector.writes
    return any(_may_be_of(statements, position, access, target) for access in accesses)


def _may_be_of(
    statements: Sequence[Statement],
    position: int,
    attribute: cst.Attribute,
    target: PropertyTarget,
) -> bool:
    """Whether the receiver of an attribute access may be an instance of the target's class.

    Args:
        statements: The statements of a test case.
        position: The position of the statement that accesses the attribute.
        attribute: The attribute access.
        target: The property target.

    Returns:
        False only if the receiver is a variable bound to an unrelated type.
    """
    owner = target.owner.raw_type
    if not isinstance(attribute.value, cst.Name) or not isinstance(owner, type):
        return True
    receiver_type = next(
        (
            earlier.bound_type
            for earlier in reversed(statements[:position])
            if earlier.bound_variable == attribute.value.value
        ),
        None,
    )
    # The MRO, since issubclass raises for protocols that are not runtime-checkable.
    return not isinstance(receiver_type, type) or owner in receiver_type.__mro__


def describe_callable(gao: GenericCallableAccessibleObject) -> str | None:
    """Names a callable as an uncovered-targets prompt lists it.

    Args:
        gao: The callable.

    Returns:
        For example ``the method m of class C``, or ``None`` for a kind of callable
        that the prompt does not list.
    """
    if isinstance(gao, PropertyTarget):
        if gao.accessor == "getter":
            return f"the property {gao.method_name} of class {gao.owner.name}"
        return f"the setter of the property {gao.method_name} of class {gao.owner.name}"
    if gao.is_method() and isinstance(gao, GenericMethod):
        return f"the method {gao.method_name} of class {gao.owner.name}"
    if gao.is_function() and isinstance(gao, GenericFunction):
        return f"the function {gao.function_name}"
    if gao.is_constructor() and isinstance(gao, GenericConstructor):
        return f"the constructor of the class {gao.owner.name}"  # type: ignore[union-attr]
    return None


def describe_signature(gao: GenericCallableAccessibleObject) -> str:
    """The signature that an uncovered-targets prompt prints after a target's name.

    A property is not called, so its getter shows the type of the property and how
    to read it, and its setter shows how to assign it.

    Args:
        gao: The callable.

    Returns:
        The signature, for example ``(self, x: int) -> str``.
    """
    if not isinstance(gao, PropertyTarget):
        return str(gao.inferred_signature)
    if gao.accessor == "getter":
        return (
            f": {gao.inferred_signature.return_type}"
            f" (read it as `obj.{gao.method_name}`, do not call it)"
        )
    value_types = [
        str(typ)
        for name, typ in gao.inferred_signature.original_parameters.items()
        if name != "self"
    ]
    value_type = f": {value_types[0]}" if value_types else ""
    return f" (assign it as `obj.{gao.method_name} = value{value_type}`)"


def source_range(gao: GenericCallableAccessibleObject) -> tuple[int, int] | None:
    """The first and last source line of a callable.

    Args:
        gao: The callable.

    Returns:
        The inclusive line range, or ``None`` if the source is not available.
    """
    try:
        source_lines, start_line = inspect.getsourcelines(gao.callable)
    except (TypeError, OSError):
        return None
    return start_line, start_line + len(source_lines) - 1


def _goal_location(
    fitness: ff.FitnessFunction, subject_properties: SubjectProperties
) -> tuple[int, bool | None] | None:
    """The source line of a goal and, for a branch goal, its outcome.

    Args:
        fitness: The fitness function of the goal.
        subject_properties: The properties of the subject under test.

    Returns:
        ``(line, None)`` for a line goal, ``(line, outcome)`` for a branch goal, or
        ``None`` for any other goal or a goal without known location.
    """
    goal = getattr(fitness, "goal", None)
    if isinstance(goal, LineCoverageGoal):
        line_meta = subject_properties.existing_lines.get(goal.line_id)
        return None if line_meta is None else (line_meta.line_number, None)
    if isinstance(goal, BranchGoal):
        predicate_meta = subject_properties.existing_predicates.get(goal.predicate_id)
        return None if predicate_meta is None else (predicate_meta.line_no, goal.value)
    return None


def _innermost(
    ranges: Mapping[GenericCallableAccessibleObject, tuple[int, int]], line: int
) -> GenericCallableAccessibleObject | None:
    """The callable with the smallest source range that contains a line.

    Args:
        ranges: The source range of each callable.
        line: The line number.

    Returns:
        The callable, or ``None`` if no range contains the line.
    """
    best: GenericCallableAccessibleObject | None = None
    best_size = 0
    for gao, (start, end) in ranges.items():
        if start <= line <= end and (best is None or end - start < best_size):
            best, best_size = gao, end - start
    return best


def collect_uncovered_goals(
    ranges: Mapping[GenericCallableAccessibleObject, tuple[int, int]],
    uncovered_goals: Iterable[ff.FitnessFunction],
    subject_properties: SubjectProperties,
) -> dict[GenericCallableAccessibleObject, TargetDiagnosis]:
    """Groups uncovered line and branch goals by the callable that contains them.

    A goal belongs to the innermost callable whose source range contains its line,
    so goals of nested functions, lambdas and comprehensions count for the callable
    they are written in. Each callable lists at most ``MAX_GOALS_PER_TARGET`` goals,
    branch outcomes first: an uncovered line usually follows from a missing outcome.

    Args:
        ranges: The source range of each callable.
        uncovered_goals: The goals to group.
        subject_properties: The properties of the subject under test.

    Returns:
        A diagnosis without problem cards for every callable that has an uncovered goal.
    """
    lines: dict[GenericCallableAccessibleObject, set[int]] = {}
    branches: dict[GenericCallableAccessibleObject, set[tuple[int, bool]]] = {}
    for fitness in uncovered_goals:
        location = _goal_location(fitness, subject_properties)
        if location is None:
            continue
        line, outcome = location
        gao = _innermost(ranges, line)
        if gao is None:
            continue
        if outcome is None:
            lines.setdefault(gao, set()).add(line)
        else:
            branches.setdefault(gao, set()).add((line, outcome))

    result: dict[GenericCallableAccessibleObject, TargetDiagnosis] = {}
    for gao in ranges:
        diagnosis = _goal_diagnosis(lines.get(gao, set()), branches.get(gao, set()))
        if diagnosis:
            result[gao] = diagnosis
    return result


def _goal_diagnosis(lines: set[int], branches: set[tuple[int, bool]]) -> TargetDiagnosis:
    """Lists uncovered goals, at most ``MAX_GOALS_PER_TARGET``, branch outcomes first.

    Args:
        lines: The lines of the uncovered line goals.
        branches: The ``(line, outcome)`` pairs of the uncovered branch goals.

    Returns:
        The diagnosis that lists them; it is empty if there are no goals.
    """
    kept_branches = sorted(branches)[:MAX_GOALS_PER_TARGET]
    kept_lines = sorted(lines)[: MAX_GOALS_PER_TARGET - len(kept_branches)]
    return TargetDiagnosis(
        uncovered_lines=tuple(kept_lines),
        missing_branches=tuple(kept_branches),
        omitted_goals=len(lines) + len(branches) - len(kept_lines) - len(kept_branches),
    )


def _code_object_label(
    code_object_id: int, subject_properties: SubjectProperties
) -> tuple[str, int]:
    """Names the function or class that contains a code object, for a prompt.

    Lambdas, comprehensions and generator expressions are named after the code
    object they are written in, the module's own code as module-level code.

    Args:
        code_object_id: The id of the code object.
        subject_properties: The properties of the subject under test.

    Returns:
        The label, for example ``"`Parser._advance` (line 42)"``, and the first line
        of the named code object.
    """
    meta = subject_properties.existing_code_objects[code_object_id]
    while meta.code_object.co_name.startswith("<") and meta.parent_code_object_id is not None:
        meta = subject_properties.existing_code_objects[meta.parent_code_object_id]
    code = meta.code_object
    if code.co_name == "<module>":
        return "module-level code", 0
    if sys.version_info >= (3, 11):
        name = code.co_qualname
    else:
        name = code.co_name
    return f"`{name}` (line {code.co_firstlineno})", code.co_firstlineno


def describe_uncovered_code(
    uncovered_goals: Iterable[ff.FitnessFunction],
    subject_properties: SubjectProperties,
    target_ranges: Iterable[tuple[int, int]] = (),
) -> list[str]:
    """Lists the uncovered goals per function, for code that no target callable covers.

    Used when no callable or property of the test cluster has an uncovered goal left,
    while goals in code the tests cannot call directly remain uncovered, e.g., in
    private helpers, dunder methods, nested functions or module-level code.

    Args:
        uncovered_goals: The uncovered goals.
        subject_properties: The properties of the subject under test.
        target_ranges: The source ranges of the target callables. Goals in them are
            left out: the prompts for these callables ask for them, and a callable
            may be left out of those on purpose, e.g., after its answers kept failing.

    Returns:
        One prompt entry per function: its name, followed by one indented line per
        uncovered-goal list, ordered by the function's first line.
    """
    ranges = list(target_ranges)
    lines: dict[str, set[int]] = {}
    branches: dict[str, set[tuple[int, bool]]] = {}
    first_lines: dict[str, int] = {}
    for fitness in uncovered_goals:
        goal = getattr(fitness, "goal", None)
        if not isinstance(goal, AbstractCoverageGoal):
            continue
        code_object_id = goal.code_object_id
        if code_object_id not in subject_properties.existing_code_objects:
            continue
        location = _goal_location(fitness, subject_properties)
        line_no = (
            subject_properties.existing_code_objects[code_object_id].code_object.co_firstlineno
            if location is None
            else location[0]
        )
        if any(start <= line_no <= end for start, end in ranges):
            continue
        label, first_line = _code_object_label(code_object_id, subject_properties)
        first_lines[label] = first_line
        if location is None:
            continue  # E.g., a branchless function that was never called.
        line, outcome = location
        if outcome is None:
            lines.setdefault(label, set()).add(line)
        else:
            branches.setdefault(label, set()).add((line, outcome))

    entries = []
    for label in sorted(first_lines, key=first_lines.__getitem__):
        described = describe(_goal_diagnosis(lines.get(label, set()), branches.get(label, set())))
        entries.append(
            f"- Uncovered code in {label}"
            + ("".join(f"\n  - {line}" for line in described) or "\n  - Never executed")
        )
    return entries


def goals_by_target(
    ranges: Mapping[GenericCallableAccessibleObject, tuple[int, int]],
    goals: Iterable[ff.FitnessFunction],
    subject_properties: SubjectProperties,
) -> tuple[
    dict[GenericCallableAccessibleObject, list[ff.FitnessFunction]],
    dict[ff.FitnessFunction, tuple[int, bool | None]],
]:
    """Groups line and branch goals by the callable that contains them.

    Uses the same assignment as :func:`collect_uncovered_goals`.

    Args:
        ranges: The source range of each callable.
        goals: The goals to group.
        subject_properties: The properties of the subject under test.

    Returns:
        The goals of each callable that has one, and the location of each grouped
        goal as ``(line, outcome)``, where the outcome is ``None`` for a line goal.
    """
    grouped: dict[GenericCallableAccessibleObject, list[ff.FitnessFunction]] = {}
    locations: dict[ff.FitnessFunction, tuple[int, bool | None]] = {}
    for fitness in goals:
        location = _goal_location(fitness, subject_properties)
        if location is None:
            continue
        gao = _innermost(ranges, location[0])
        if gao is None:
            continue
        grouped.setdefault(gao, []).append(fitness)
        locations[fitness] = location
    return grouped, locations


def goals_of_targets(
    ranges: Mapping[GenericCallableAccessibleObject, tuple[int, int]],
    uncovered_goals: Iterable[ff.FitnessFunction],
    subject_properties: SubjectProperties,
) -> frozenset[ff.FitnessFunction]:
    """The uncovered line and branch goals that lie in one of the given callables.

    Uses the same assignment as :func:`collect_uncovered_goals`, but without its cap,
    so the result is every goal a query about these callables aims at.

    Args:
        ranges: The source range of each callable.
        uncovered_goals: The goals to choose from.
        subject_properties: The properties of the subject under test.

    Returns:
        The goals whose line lies in one of the ranges.
    """
    return frozenset(
        fitness
        for fitness in uncovered_goals
        if (location := _goal_location(fitness, subject_properties)) is not None
        and _innermost(ranges, location[0]) is not None
    )


def format_line_numbers(lines: Sequence[int]) -> str:
    """Formats ascending line numbers, joining consecutive runs into ranges.

    Args:
        lines: Ascending line numbers.

    Returns:
        For example ``"3, 7-9, 12"``.
    """
    parts: list[str] = []
    index = 0
    while index < len(lines):
        end = index
        while end + 1 < len(lines) and lines[end + 1] == lines[end] + 1:
            end += 1
        parts.append(str(lines[index]) if end == index else f"{lines[index]}-{lines[end]}")
        index = end + 1
    return ", ".join(parts)


def format_goals(goals: Iterable[tuple[int, bool | None]]) -> str:
    """Formats goal locations: line goals as line ranges, then branch outcomes.

    Args:
        goals: ``(line, outcome)`` pairs; the outcome is ``None`` for a line goal.

    Returns:
        For example ``lines 3-5, 9, line 4 (True)``.
    """
    goal_list = list(goals)
    lines = sorted({line for line, outcome in goal_list if outcome is None})
    branches = sorted((line, outcome) for line, outcome in goal_list if outcome is not None)
    parts = []
    if lines:
        prefix = "line" if len(lines) == 1 else "lines"
        parts.append(f"{prefix} {format_line_numbers(lines)}")
    parts.extend(f"line {line} ({outcome})" for line, outcome in branches)
    return ", ".join(parts)


def describe(diagnosis: TargetDiagnosis) -> list[str]:
    """The prompt lines that describe a diagnosis, one fact per line.

    Args:
        diagnosis: The diagnosis.

    Returns:
        The lines, without list markers or indentation.
    """
    described: list[str] = []
    if diagnosis.uncovered_lines:
        described.append(f"Uncovered lines: {format_line_numbers(diagnosis.uncovered_lines)}")
    if diagnosis.missing_branches:
        outcomes = ", ".join(
            f"line {line} ({outcome})" for line, outcome in diagnosis.missing_branches
        )
        described.append(f"Branch outcomes never taken: {outcomes}")
    if diagnosis.omitted_goals:
        described.append(f"... and {diagnosis.omitted_goals} more uncovered goals")
    described.extend(f"Hint: {card.text}" for card in diagnosis.cards)
    if diagnosis.previous_failure:
        described.append(
            f"Your last tests for it all failed: {diagnosis.previous_failure} -- "
            "fix this setup instead of repeating it"
        )
    return described
