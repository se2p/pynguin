# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Selects tests of the current population that an uncovered-targets prompt shows.

A test that already calls a target, or that comes close to one of its uncovered goals,
holds setup the search has found (a receiver, a valid argument object, ...). Shown in
the prompt, it lets the LLM extend or vary that test instead of starting from scratch.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from operator import itemgetter
from typing import TYPE_CHECKING, cast

import libcst as cst

import pynguin.configuration as config
from pynguin.large_language_model.targets import (
    accesses_target,
    describe_callable,
    format_goals,
    goals_by_target,
)
from pynguin.utils.naming import canonical_module_name, get_module_alias

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    import pynguin.ga.computations as ff
    import pynguin.ga.testcasechromosome as tcc
    from pynguin.instrumentation.tracer import SubjectProperties
    from pynguin.testcase.execution_result import ExecutionResult
    from pynguin.testcase.testcase import Statement
    from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject

# The share of ``max_context_chars`` that the shown tests may take up together.
CONTEXT_SHARE = 0.25


@dataclasses.dataclass(frozen=True)
class PopulationTest:
    """A test of the population, as an uncovered-targets prompt shows it.

    Attributes:
        test_id: A short hash of the test's code, for the LLM call trace.
        code: The statements of the test, without assertions.
        calls_target: Whether the test calls the target callable.
        covered_goals: The goal locations of the target where the test covers every
            goal, as ``(line, outcome)`` pairs; the outcome is ``None`` for a line
            goal.
        nearest_goal: The uncovered goal of the target that the test comes closest
            to covering, in the same form, or ``None`` if there is none.
    """

    test_id: str
    code: str
    calls_target: bool
    covered_goals: tuple[tuple[int, bool | None], ...] = ()
    nearest_goal: tuple[int, bool | None] | None = None

    def label(self, target_name: str) -> str:
        """Describes in one line what the test does for its target.

        Args:
            target_name: How the prompt names the target.

        Returns:
            The label, without comment marker.
        """
        parts = [f"Calls {target_name}." if self.calls_target else f"Does not call {target_name}."]
        if self.covered_goals:
            parts.append(f"Covers {format_goals(self.covered_goals)}.")
        if self.nearest_goal is not None:
            parts.append(f"Nearly covers {format_goals((self.nearest_goal,))}.")
        return " ".join(parts)

    def render(self, index: int, target_name: str) -> str:
        """Renders the test as a labelled pytest function.

        Args:
            index: The number in the test's name.
            target_name: How the prompt names the target.

        Returns:
            The label as a comment, followed by the function.
        """
        body = "\n".join(f"    {line}" for line in self.code.splitlines()) or "    pass"
        return f"# {self.label(target_name)}\ndef test_existing_{index}():\n{body}"


def _exception_name(exception: BaseException) -> str:
    """How a shown test names the type of an exception.

    Args:
        exception: The raised exception.

    Returns:
        The bare name for a builtin, the name under the module alias for a type of
        the module under test, the dotted path for another importable type, and
        ``Exception`` (``BaseException`` for a type outside that hierarchy) for a
        type that cannot be named (e.g. a local class).
    """
    exception_type = type(exception)
    module, name = exception_type.__module__, exception_type.__qualname__
    if "<locals>" in name:
        return "Exception" if isinstance(exception, Exception) else "BaseException"
    if module == "builtins":
        return name
    module_name = config.configuration.module_name
    if module in {module_name, canonical_module_name(module_name)}:
        return f"{get_module_alias(module_name)}.{name}"
    return f"{module}.{name}"


def _executed_statements(chromosome: tcc.TestCaseChromosome) -> list[tuple[Statement, bool]]:
    """The statements of a test that ran in its last execution.

    Args:
        chromosome: The executed test.

    Returns:
        Each statement up to the first one that raised, with whether it raised.
    """
    result = chromosome.get_last_execution_result()
    raised_at = None if result is None else result.get_first_position_of_thrown_exception()
    statements = chromosome.test_case.statements()
    if raised_at is None:
        return [(statement, False) for statement in statements]
    return [
        (statement, position == raised_at)
        for position, statement in enumerate(statements[: raised_at + 1])
    ]


def _test_code(chromosome: tcc.TestCaseChromosome) -> str:
    """The code of a test as it last ran, without its assertions.

    Lifted assertions are not part of the statements; raw ``assert`` statements from
    LLM test cases are left out here. The statement that raised is wrapped in
    ``pytest.raises`` and the statements after it, which did not run, are left out.

    Args:
        chromosome: The executed test.

    Returns:
        The code.
    """
    lines: list[str] = []
    for statement, raised in _executed_statements(chromosome):
        if statement.is_raw_assertion:
            continue
        code = cst.Module(body=[statement.node]).code
        if raised:
            result = cast("ExecutionResult", chromosome.get_last_execution_result())
            exception = result.exceptions[
                cast("int", result.get_first_position_of_thrown_exception())
            ]
            lines.append(f"with pytest.raises({_exception_name(exception)}):\n")
            lines.extend(f"    {line}\n" for line in code.splitlines())
        else:
            lines.append(code)
    return "".join(lines)


def _test_id(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()[:12]


def _calls(chromosome: tcc.TestCaseChromosome, target: GenericCallableAccessibleObject) -> bool:
    statements = [statement for statement, _ in _executed_statements(chromosome)]
    return any(accesses_target(statements, position, target) for position in range(len(statements)))


@dataclasses.dataclass(frozen=True)
class _Candidate:
    chromosome: tcc.TestCaseChromosome
    target: GenericCallableAccessibleObject
    calls_target: bool
    reaches_target: bool
    distance: float
    nearest: ff.FitnessFunction | None

    def key(self) -> tuple[bool, float, int]:
        return (not self.calls_target, self.distance, self.chromosome.size())


def _candidate(
    chromosome: tcc.TestCaseChromosome,
    target: GenericCallableAccessibleObject,
    goals: Sequence[ff.FitnessFunction],
    uncovered: Collection[ff.FitnessFunction],
) -> _Candidate:
    distances = [(chromosome.get_fitness_for(goal), goal) for goal in goals if goal in uncovered]
    open_goals = [(distance, goal) for distance, goal in distances if distance > 0]
    distance, nearest = min(open_goals, key=itemgetter(0), default=(math.inf, None))
    reaches = any(chromosome.get_is_covered(goal) for goal in goals)
    return _Candidate(chromosome, target, _calls(chromosome, target), reaches, distance, nearest)


def _render(
    candidate: _Candidate,
    goals: Sequence[ff.FitnessFunction],
    locations: Mapping[ff.FitnessFunction, tuple[int, bool | None]],
) -> PopulationTest:
    code = _test_code(candidate.chromosome)
    # Several goals can share a location (e.g. the predicates of a multi-line
    # condition); the test covers a location only if it covers all of them, so a
    # label never claims a location the prompt also lists as uncovered.
    missed = {locations[goal] for goal in goals if not candidate.chromosome.get_is_covered(goal)}
    covered = sorted(
        {locations[goal] for goal in goals} - missed,
        key=lambda location: (location[0], location[1] is not None, location[1] is True),
    )
    return PopulationTest(
        test_id=_test_id(code),
        code=code,
        calls_target=candidate.calls_target,
        covered_goals=tuple(covered),
        nearest_goal=None if candidate.nearest is None else locations[candidate.nearest],
    )


def _rank(
    ranges: Mapping[GenericCallableAccessibleObject, tuple[int, int]],
    chromosomes: Iterable[tcc.TestCaseChromosome],
    goals_of: Mapping[GenericCallableAccessibleObject, list[ff.FitnessFunction]],
    uncovered_goals: Collection[ff.FitnessFunction],
) -> dict[GenericCallableAccessibleObject, list[_Candidate]]:
    """Ranks the relevant tests of each target that the prompt lists.

    Args:
        ranges: The source range of each target.
        chromosomes: The tests; only executed, unchanged ones that did not time out
            count.
        goals_of: The goals of each target.
        uncovered_goals: The goals that are still uncovered.

    Returns:
        Per target with a relevant test, its relevant tests, most relevant first.
    """
    executed = {
        id(chromosome): chromosome
        for chromosome in chromosomes
        if not chromosome.changed
        and (result := chromosome.get_last_execution_result()) is not None
        and not result.timeout
    }
    ranked: dict[GenericCallableAccessibleObject, list[_Candidate]] = {}
    for target in ranges:
        if describe_callable(target) is None:
            continue  # The prompt does not list it.
        candidates = [
            candidate
            for chromosome in executed.values()
            if (
                candidate := _candidate(
                    chromosome, target, goals_of.get(target, []), uncovered_goals
                )
            ).calls_target
            or candidate.reaches_target
        ]
        if candidates:
            # Stable: ties keep the order of the population.
            ranked[target] = sorted(candidates, key=_Candidate.key)
    return ranked


def select_population_tests(  # noqa: PLR0917
    ranges: Mapping[GenericCallableAccessibleObject, tuple[int, int]],
    chromosomes: Iterable[tcc.TestCaseChromosome],
    goals: Iterable[ff.FitnessFunction],
    uncovered_goals: Collection[ff.FitnessFunction],
    subject_properties: SubjectProperties,
    with_cards: Collection[GenericCallableAccessibleObject],
    *,
    limit: int,
    max_chars: int,
) -> dict[GenericCallableAccessibleObject, tuple[PopulationTest, ...]]:
    """Chooses the population tests that are most relevant to the targets of a query.

    Only tests that call a target or cover one of its goals (so they reach its code)
    are relevant to it, and only targets the prompt lists get tests. Per target, tests
    that call it come first, then those with the smallest fitness on one of its
    uncovered goals, then those with fewer statements. The targets take turns, those
    without a problem card first, so a target the cards cannot explain gets tests
    instead. Each test is shown once; tests whose last run timed out are not shown.

    Args:
        ranges: The source range of each target.
        chromosomes: The tests to choose from; only executed, unchanged ones count.
        goals: All line and branch goals of the run, to describe what a test covers.
        uncovered_goals: The goals that are still uncovered.
        subject_properties: The properties of the subject under test.
        with_cards: The targets that have a problem card.
        limit: How many tests to choose at most; 0 or less chooses none.
        max_chars: How many characters the rendered tests may have together (not
            counting the callable names in their labels); 0 or less means no bound.

    Returns:
        The chosen tests per target, most relevant first; targets without a chosen
        test are left out.
    """
    if limit <= 0 or not ranges:
        return {}
    goals_of, locations = goals_by_target(ranges, goals, subject_properties)
    ranked = _rank(ranges, chromosomes, goals_of, uncovered_goals)
    chosen: dict[GenericCallableAccessibleObject, list[PopulationTest]] = {}
    shown: set[int] = set()
    shown_code: set[str] = set()
    chars = 0

    def take(candidate: _Candidate) -> bool:
        nonlocal chars
        if id(candidate.chromosome) in shown:
            return False
        test = _render(candidate, goals_of.get(candidate.target, ()), locations)
        # The callable's name in the label is not known here, so it is not counted.
        length = len(test.render(len(shown) + 1, "")) + 2
        # A test containing a code fence would break the prompt's code block.
        too_long = max_chars > 0 and chars + length > max_chars
        if test.code in shown_code or "```" in test.code or too_long:
            return False
        shown.add(id(candidate.chromosome))
        shown_code.add(test.code)
        chars += length
        chosen.setdefault(candidate.target, []).append(test)
        return True

    # Round-robin over the targets, those without a problem card first, so that one
    # target with many relevant tests does not take every slot.
    for with_card in (False, True):
        queues = {
            target: iter(candidates)
            for target, candidates in sorted(
                ranked.items(), key=lambda item: _Candidate.key(item[1][0])
            )
            if (target in with_cards) == with_card
        }
        while queues and len(shown) < limit:
            for target, queue in list(queues.items()):
                if len(shown) >= limit:
                    break
                if not any(take(candidate) for candidate in queue):
                    del queues[target]
    return {target: tuple(tests) for target, tests in chosen.items()}


def context_budget(max_context_chars: int) -> int:
    """The number of characters the shown tests may take up together.

    Args:
        max_context_chars: The configured ``max_context_chars``.

    Returns:
        Its ``CONTEXT_SHARE``, or 0 (no bound) if it does not bound the context.
    """
    return int(max_context_chars * CONTEXT_SHARE) if max_context_chars > 0 else 0
