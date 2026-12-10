#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Remembers why the LLM tests for a target callable failed.

The continuous producer and the stall queries ask for the same target again as long
as it stays uncovered.  Their prompt is built from the population and the archive,
which keep no test that only raised, so without a memory the next prompt is the same
as the last one and its answer fails the same way.  The memory adds the last failure
to the next prompt for the target, and backs off from a target whose answers keep
failing until its coverage changes.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import TYPE_CHECKING

from pynguin.large_language_model.problem_cards import describe_exception, statement_code

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pynguin.ga.testcasechromosome as tcc


def describe_common_failure(failing: Iterable[tcc.TestCaseChromosome]) -> str | None:
    """Describes the most frequent failure among executed LLM test cases.

    Args:
        failing: Executed test cases that raised or timed out.

    Returns:
        The failing statement and its exception, or ``timed out``, of the most
        frequent failure; None if no test case has an execution result.
    """
    failures: collections.Counter[str] = collections.Counter()
    for chromosome in failing:
        result = chromosome.get_last_execution_result()
        if result is None:
            continue
        if isinstance(result.exceptions, dict) and result.exceptions:
            position = min(result.exceptions)
            statement = chromosome.test_case.get_statement(position)
            failures[
                f"`{statement_code(statement)}` raised "
                f"{describe_exception(result.exceptions[position])}"
            ] += 1
        elif result.timeout is True:
            failures["the test timed out"] += 1
    if not failures:
        return None
    return failures.most_common(1)[0][0]


@dataclasses.dataclass
class _TargetRecord:
    failure: str | None = None
    """The failure of the last answer whose test cases all failed."""
    streak: int = 0
    """How many answers in a row had only failing test cases."""
    coverage: float | None = None
    """The coverage ratio of the target when it was last selected."""


class TargetFailureMemory:
    """Remembers, per target callable, the failures of the LLM answers for it."""

    def __init__(self, limit: int) -> None:
        """Creates an empty memory.

        Args:
            limit: After this many answers in a row whose test cases all failed, the
                target is backed off until its coverage changes; 0 never backs off.
        """
        self._limit = limit
        self._records: dict[str, _TargetRecord] = {}
        self._failures_recorded = 0

    @property
    def failures_recorded(self) -> int:
        """How many answers with only failing test cases were recorded so far.

        Returns:
            The number; it changes whenever the next prompt for a target changes.
        """
        return self._failures_recorded

    def observe(self, target: str, coverage: float) -> None:
        """Notes the current coverage of a target that may be queried.

        A changed coverage means the search or another answer made progress in the
        target, so its failure streak starts again.

        Args:
            target: The target's name.
            coverage: Its current coverage ratio.
        """
        record = self._records.setdefault(target, _TargetRecord())
        if record.coverage is not None and record.coverage != coverage:
            record.streak = 0
        record.coverage = coverage

    def record_answer(self, targets: Iterable[str], failure: str | None) -> list[str]:
        """Records the outcome of an answer, after all its repairs.

        Args:
            targets: The targets the query asked for.
            failure: The most frequent failure if all test cases of the answer
                failed; None if one of them worked.

        Returns:
            The targets that the answer backed off.
        """
        backed_off = []
        if failure is not None:
            self._failures_recorded += 1
        for target in targets:
            record = self._records.setdefault(target, _TargetRecord())
            if failure is None:
                record.streak = 0
                continue
            record.failure = failure
            record.streak += 1
            if self._limit > 0 and record.streak == self._limit:
                backed_off.append(target)
        return backed_off

    def last_failure(self, target: str) -> str | None:
        """The failure of the last all-failing answer for a target.

        Args:
            target: The target's name.

        Returns:
            The failure, or None if no answer for the target failed so far or one
            worked after the last failure.
        """
        record = self._records.get(target)
        if record is None or record.streak == 0:
            return None
        return record.failure

    def is_backed_off(self, target: str) -> bool:
        """Whether the target is not to be queried until its coverage changes.

        Args:
            target: The target's name.

        Returns:
            Whether ``limit`` answers in a row for it had only failing test cases.
        """
        record = self._records.get(target)
        return record is not None and self._limit > 0 and record.streak >= self._limit
