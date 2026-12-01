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
from typing import TYPE_CHECKING

import libcst as cst

from pynguin.large_language_model.targets import format_goals, goals_by_target

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    import pynguin.ga.computations as ff
    import pynguin.ga.testcasechromosome as tcc
    from pynguin.instrumentation.tracer import SubjectProperties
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
        covered_goals: The goals of the target that the test covers, as
            ``(line, outcome)`` pairs; the outcome is ``None`` for a line goal.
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


def _code_without_assertions(chromosome: tcc.TestCaseChromosome) -> str:
    """The code of a test without its assertions.

    Lifted assertions are not part of the statements; raw ``assert`` statements from
    LLM test cases are left out here.

    Args:
        chromosome: The test.

    Returns:
        The code of its statements.
    """
    return cst.Module(
        body=[
            statement.node
            for statement in chromosome.test_case.statements()
            if not statement.is_raw_assertion
        ]
    ).code


def _test_id(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()[:12]


def _calls(chromosome: tcc.TestCaseChromosome, target: GenericCallableAccessibleObject) -> bool:
    return any(statement.accessible is target for statement in chromosome.test_case.statements())


@dataclasses.dataclass(frozen=True)
class _Candidate:
    chromosome: tcc.TestCaseChromosome
    target: GenericCallableAccessibleObject
    calls_target: bool
    distance: float
    nearest: ff.FitnessFunction | None

    def key(self, has_card: bool) -> tuple[bool, bool, float, int]:  # noqa: FBT001
        return (not self.calls_target, has_card, self.distance, self.chromosome.size())


def _candidate(
    chromosome: tcc.TestCaseChromosome,
    target: GenericCallableAccessibleObject,
    uncovered: Sequence[ff.FitnessFunction],
) -> _Candidate:
    distances = [(chromosome.get_fitness_for(goal), goal) for goal in uncovered]
    open_goals = [(distance, goal) for distance, goal in distances if distance > 0]
    distance, nearest = min(open_goals, key=itemgetter(0), default=(math.inf, None))
    return _Candidate(chromosome, target, _calls(chromosome, target), distance, nearest)


def _render(
    candidate: _Candidate,
    goals: Sequence[ff.FitnessFunction],
    locations: Mapping[ff.FitnessFunction, tuple[int, bool | None]],
) -> PopulationTest:
    code = _code_without_assertions(candidate.chromosome)
    covered = sorted(
        {locations[goal] for goal in goals if candidate.chromosome.get_is_covered(goal)},
        key=lambda location: (location[0], location[1] is not None, location[1] is True),
    )
    return PopulationTest(
        test_id=_test_id(code),
        code=code,
        calls_target=candidate.calls_target,
        covered_goals=tuple(covered),
        nearest_goal=None if candidate.nearest is None else locations[candidate.nearest],
    )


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

    Tests that call a target come first, then those with the smallest fitness on one
    of its uncovered goals, then shorter ones. Targets without a problem card come
    before those with one, so a target the cards cannot explain gets tests instead.
    Each test is shown once, for the target it is most relevant to.

    Args:
        ranges: The source range of each target.
        chromosomes: The tests to choose from; only executed, unchanged ones count.
        goals: All line and branch goals of the run, to describe what a test covers.
        uncovered_goals: The goals that are still uncovered.
        subject_properties: The properties of the subject under test.
        with_cards: The targets that have a problem card.
        limit: How many tests to choose at most; 0 or less chooses none.
        max_chars: How many characters of code the chosen tests may have together;
            0 or less means no bound.

    Returns:
        The chosen tests per target, most relevant first; targets without a chosen
        test are left out.
    """
    if limit <= 0 or not ranges:
        return {}
    goals_of, locations = goals_by_target(ranges, goals, subject_properties)
    executed = {
        id(chromosome): chromosome
        for chromosome in chromosomes
        if not chromosome.changed and chromosome.get_last_execution_result() is not None
    }
    ranked: list[tuple[tuple[bool, bool, float, int], _Candidate]] = []
    for target in ranges:
        uncovered = [goal for goal in goals_of.get(target, ()) if goal in uncovered_goals]
        for chromosome in executed.values():
            candidate = _candidate(chromosome, target, uncovered)
            if candidate.calls_target or candidate.nearest is not None:
                ranked.append((candidate.key(target in with_cards), candidate))
    ranked.sort(key=itemgetter(0))  # Stable: ties keep the order of the targets.

    chosen: dict[GenericCallableAccessibleObject, list[PopulationTest]] = {}
    shown: set[int] = set()
    shown_code: set[str] = set()
    chars = 0
    for _, candidate in ranked:
        if len(shown) >= limit:
            break
        if id(candidate.chromosome) in shown:
            continue
        test = _render(candidate, goals_of.get(candidate.target, ()), locations)
        if test.code in shown_code or (max_chars > 0 and chars + len(test.code) > max_chars):
            continue
        shown.add(id(candidate.chromosome))
        shown_code.add(test.code)
        chars += len(test.code)
        chosen.setdefault(candidate.target, []).append(test)
    return {target: tuple(tests) for target, tests in chosen.items()}


def context_budget(max_context_chars: int) -> int:
    """The number of characters the shown tests may take up together.

    Args:
        max_context_chars: The configured ``max_context_chars``.

    Returns:
        Its ``CONTEXT_SHARE``, or 0 (no bound) if it does not bound the context.
    """
    return int(max_context_chars * CONTEXT_SHARE) if max_context_chars > 0 else 0
