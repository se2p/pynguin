#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
from __future__ import annotations

from unittest.mock import MagicMock

import libcst as cst

import pynguin.ga.testcasechromosome as tcc
from pynguin.large_language_model.target_failures import (
    TargetFailureMemory,
    describe_common_failure,
)


def _executed(*, exception=None, timeout=False, code="var_0 = module_0.Formatter()"):
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    statement = MagicMock()
    statement.node = cst.parse_statement(code)
    chromosome.test_case.get_statement.return_value = statement
    result = MagicMock()
    result.exceptions = {} if exception is None else {2: exception}
    result.timeout = timeout
    chromosome.get_last_execution_result.return_value = result
    return chromosome


def test_describe_common_failure_names_statement_and_exception():
    failing = [
        _executed(exception=KeyError("format_options")),
        _executed(exception=KeyError("format_options")),
        _executed(exception=ValueError("x"), code="var_1 = 1 / 0"),
    ]

    assert describe_common_failure(failing) == (
        "`var_0 = module_0.Formatter()` raised KeyError: 'format_options'"
    )
    failing[0].test_case.get_statement.assert_called_with(2)


def test_describe_common_failure_of_timeouts():
    assert describe_common_failure([_executed(timeout=True)]) == "the test timed out"


def test_describe_common_failure_without_results():
    unexecuted = MagicMock(spec=tcc.TestCaseChromosome)
    unexecuted.get_last_execution_result.return_value = None

    assert describe_common_failure([unexecuted, _executed()]) is None


def test_memory_shows_the_last_failure_until_an_answer_works():
    memory = TargetFailureMemory(limit=0)

    assert memory.record_answer(["f"], "first") == []
    assert memory.record_answer(["f"], "second") == []
    assert memory.last_failure("f") == "second"
    assert not memory.is_backed_off("f")
    assert memory.failures_recorded == 2

    memory.record_answer(["f"], None)

    assert memory.last_failure("f") is None
    assert memory.last_failure("unknown") is None
    assert memory.failures_recorded == 2


def test_memory_backs_off_after_the_limit_until_the_coverage_changes():
    memory = TargetFailureMemory(limit=2)
    memory.observe("f", 0.2)

    assert memory.record_answer(["f", "g"], "fails") == []
    assert memory.record_answer(["f"], "fails") == ["f"]
    assert memory.is_backed_off("f")
    assert not memory.is_backed_off("g")

    memory.observe("f", 0.2)
    assert memory.is_backed_off("f")

    memory.observe("f", 0.4)
    assert not memory.is_backed_off("f")
    assert memory.last_failure("f") is None
    assert not memory.is_backed_off("unknown")
